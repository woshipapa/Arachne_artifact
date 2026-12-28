"""CPU adapter for the pinned R108 equations and measured H200 observations."""

import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import math
import clock_segments
from pathlib import Path
from types import SimpleNamespace

from register import CLOCKS, pure, sha
from policy58 import BOARD_W, SWITCH_MS, MIN_MS, Graph, feedback_counts

DIGEST = "f6fe7e3d81e7241fb76d091997927fb87d995a5719adc0d399044a0851887446"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def phase(t):
    return (t["args"]["task_type"], *t["shape"], len(t["gpus"]))


def ema(old, measured):
    return measured if old is None else (old + 2 * measured) / 3


def handoff_slack(dag, ranks):
    # Compare local offsets from the existing synchronized start. Monotonic
    # epochs on two Linux hosts cannot be subtracted from each other.
    phases = defaultdict(list)
    for rank in ranks:
        for p in rank["phases"]:
            phases[p["phase"]].append(p)
            p["handoff_slack_ms"] = math.inf
    for t in dag.ordered:
        dep = t["args"].get("data_source_task")
        if dep is None:
            continue
        first = min(p["start_ms"] for p in phases[t["name"]])
        last = max(p["end_ms"] for p in phases[dep])
        for p in phases[dep]:
            p["handoff_slack_ms"] = min(p["handoff_slack_ms"], max(0.0, first - last))


@lru_cache(None)
def reference():
    name = "arachne_closed_loop_v2_r108.py"
    path = Path(__file__).with_name(name)
    if path.exists():
        data = path.read_bytes()
    else:
        from canonical58 import source, CLOSE

        data = source(CLOSE)
    assert sha(data) == DIGEST
    # The complete source is bound to the capsule. Load just the engine
    # because the distributed executors import private site-only modules.
    mod = ast.parse(data)
    names = {"identities", "critical_path", "State", "ClosedLoopL2_v2"}
    mod.body = [
        x
        for x in mod.body
        if (isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name in names)
        or (isinstance(x, ast.Assign) and getattr(x.targets[0], "id", "") == "COUNTERS")
    ]
    assert len(mod.body) == 5
    d = SimpleNamespace(
        v4=SimpleNamespace(
            _phase_key=phase, admit_phase=lambda ms, switch: ms >= 10 * switch
        ),
        target=lambda world, mhz: mhz,
    )
    ns = dict(
        __name__=__name__,
        d=d,
        require=require,
        Counter=Counter,
        defaultdict=defaultdict,
        dataclass=dataclass,
        ema=ema,
        math=math,
        handoff_slack=handoff_slack,
        RUNGS={8: CLOCKS, 16: CLOCKS},
    )
    exec(compile(mod, name, "exec"), ns)

    class H200(ns["ClosedLoopL2_v2"]):
        def _decide(self, task, key, peers, wall, slack, critical):
            info = super()._decide(task, key, peers, wall, slack, critical)
            st = self.states[key, info["plan_mhz"]]
            if info["max_wait_ms"] > 5.0:
                # The local queue limit is tighter than the reference limit.
                st.streak, st.target, st.slack = 0, 0, None
                self.veto.add(key)
                info.update(
                    action="rollbacks_or_vetoes", reason="queue_gt5", next_mhz=0
                )
            elif "candidate_mhz" in info:
                reason = None
                if min(slack, info["ema_ms"]) <= 0.03 * wall:
                    reason = "slack_le3pct"
                elif info["candidate_mhz"] not in task["allowed_mhz"]:
                    reason = "droop"
                if reason:
                    st.streak, st.target, st.slack = (
                        0,
                        info["target_mhz"],
                        info["ema_ms"],
                    )
                    info.update(action="holds", next_mhz=st.target, reason=reason)
            return info

    return H200


def dag_for(tasks, requested):
    ordered, parents, by_name = [], {}, {}
    seen, last = {}, {}
    for i, (t, f) in enumerate(zip(tasks, requested, strict=True)):
        n = t["name"]
        assert n not in seen and t["args"]["target_sm_mhz"] == 0
        assert f in t["allowed_mhz"] and t["gpus"] == sorted(set(t["gpus"]))
        edges = set(t.get("dependencies", []))
        if t["args"]["task_type"] == "DIT":
            parent = t["args"]["data_source_task"]
            assert parent in edges and phase(by_name[parent])[0] == "VAE"
            assert (
                by_name[parent]["slot"] == t["slot"]
                and by_name[parent]["shape"] == t["shape"]
            )
        assert edges.issubset(seen)
        predecessors = {seen[p] for p in edges} | {
            last[r] for r in t["gpus"] if r in last
        }
        assert sorted(predecessors) == t["parents"]
        parents[n] = edges
        by_name[n] = dict(t, args=dict(t["args"], target_sm_mhz=f))
        ordered.append(by_name[n])
        seen[n] = i
        last.update(dict.fromkeys(t["gpus"], i))
    return SimpleNamespace(ordered=ordered, parents=parents, by_name=by_name)


def validate(plan):
    assert len(plan["records"]) == 60 and plan["sp1_group"]
    hits = Counter()
    for rec in plan["records"]:
        for role, name in (("base", "l2_sm_mhz"), ("l1", "joint_sm_mhz")):
            p = rec[role]
            dag = dag_for(p["tasks"], p["targets"])
            assert len(dag.ordered) == 8
            assert [t["args"][name] for t in p["tasks"]] == p["targets"]
            pairs = set()
            for t in dag.ordered:
                w = len(t["gpus"])
                assert w == t["args"]["sp"] and max(t["gpus"]) < plan["world"]
                assert list(pure(plan["model"], w, plan["world"])) in plan["menu"]
                assert t["shape"] == rec["source"]["shapes"][t["slot"]]
                assert (
                    t["allowed_mhz"] == plan["fit"]["permitted"][phase(t)[0]]["rungs"]
                )
                pairs.add((t["slot"], phase(t)[0]))
                hits[w] += 1
            assert pairs == {(i, k) for i in range(4) for k in ("DIT", "VAE")}
    assert sum(hits.values()) == 960
    return hits


def record_warmup(warm, tasks, rows):
    # R102 takes the minimum over all Base/L1 participants and all warmups.
    for r in rows:
        for p in r["phases"]:
            key = phase(tasks[p["i"]])
            warm[key] = min(warm.get(key, math.inf), (p["end"] - p["start"]) / 1e6)


def admitted(task, warm):
    return task["eligible"] and warm.get(phase(task), 0.0) >= MIN_MS


def gate(tasks, targets, warm):
    veto = []
    for i, t in enumerate(tasks):
        if targets[i] and not admitted(t, warm):
            veto.append(i)
            targets[i] = 0
    return veto


class Controller:
    def __init__(self, plan):
        self.n, self.idle = plan["world"], plan["provenance"]["idle_w"]
        fit = plan["fit"]["details"]
        calibration = {
            op: {k: fit[op][k] for k in ("alpha", "gamma", "reserve")}
            for op in ("DIT", "VAE")
        }
        calibration.update(peak=1980, board_w=BOARD_W, idle_w=self.idle)
        self.engine = reference()(self.n, calibration, SWITCH_MS)

    def propose(self, tasks, initial, warm):
        offers = self.engine.targets(dag_for(tasks, initial), warm)
        targets = initial.copy()
        graph = Graph(tasks, self.n, self.idle)
        for i, t in enumerate(tasks):
            if offers.get(t["name"]) == 0:
                targets[i] = 0
        for i, t in enumerate(tasks):
            f = offers.get(t["name"])
            if f and admitted(t, warm):
                rec = graph.accept(targets, i, f)
                if rec:
                    targets = rec[0]
        assert graph.score(targets, True)["T_ms"] <= graph.boost["T_ms"] + 1e-8
        return targets

    def observe(self, tasks, initial, targets, warm, rows):
        dag = dag_for(tasks, initial)
        ranks = []
        for r in rows:
            phases = []
            pairs = (
                clock_segments.commands(r)
                if any(p.get("held_from") is not None for p in r["phases"])
                or any("superseded_reset" in w for w in r["writes"])
                else None
            )
            writes = iter(r["writes"] if pairs is None else [])
            for p in r["phases"]:
                i = p["i"]
                t = tasks[i]
                target = targets[i]
                assert target == p["target"]
                ack, wait = 0, 0.0
                if target:
                    if pairs is not None:
                        call, reset = pairs[i]
                    else:
                        call, reset = next(writes), next(writes)
                        assert (
                            call["phase"] == str(i)
                            and reset["phase"] == "release"
                            and reset["target"] == 0
                        )
                    ack = call["target"]
                    wait = (
                        max(
                            call["queue_ns"],
                            reset["queue_ns"],
                            call.get("superseded_reset", {}).get("queue_ns", 0),
                            reset.get("superseded_reset", {}).get("queue_ns", 0),
                        )
                        / 1e6
                    )
                phases.append(
                    dict(
                        phase=t["name"],
                        start_ms=(p["start"] - r["a"]) / 1e6,
                        end_ms=(p["end"] - r["a"]) / 1e6,
                        active_ms=(p["end"] - p["start"]) / 1e6,
                        requested_mhz=initial[i],
                        target_mhz=target,
                        ack_mhz=ack,
                        cw_wait_ms=wait,
                        admitted=admitted(t, warm),
                    )
                )
            assert next(writes, None) is None
            ranks.append(
                dict(
                    rank=r["rank"],
                    phases=phases,
                    energy_j=r["mj"] / 1000,
                    time_s=r["ns"] / 1e9,
                )
            )
        sample = dict(ranks=ranks, time_s=max(r["time_s"] for r in ranks))
        counts = self.engine.observe(dag, sample)
        out = []
        for a in sample["feedback_actions"]:
            result = a["action"]
            if result == "rollbacks_or_vetoes":
                result = "rollbacks" if a["target_mhz"] else "vetoes"
            out.append(
                dict(
                    task=a["phase"],
                    before=a["plan_mhz"],
                    after=a["target_mhz"],
                    result=result,
                    reason=a["reason"],
                    decision=a,
                )
            )
        stats = feedback_counts(out)
        assert counts["gated"] + len(out) == len(tasks)
        assert all(
            counts[k] == stats[k]
            for k in ("feedback_evals", "step_downs", "rollbacks_or_vetoes", "holds")
        )
        assert (
            counts["applied_step_downs"] + counts["applied_vetoes"] == stats["rewrites"]
        )
        return out
