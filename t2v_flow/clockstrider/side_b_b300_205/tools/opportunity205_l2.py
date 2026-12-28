"""Read-only support counts. No policy selection, retuning, imputation or gains."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json
import math
from audit205_cell import write


def require(x, why):
    if not x:
        raise ValueError(why)


def source(path):
    raw = path.read_bytes()
    return sha256(raw).hexdigest(), json.loads(raw)


def counts(rows):
    prior = Counter()
    more = Counter()
    usable = 0
    for groups in rows:
        for key, can_lower in groups:
            if can_lower and more[key] >= 2:
                usable += 1
        # Different gangs in one visit may not validate each other.
        prior.update(set(k for k, _ in groups))
        more.update(set(k for k, ok in groups if ok))
    return dict(
        keys=len(prior),
        observed_twice=sum(v >= 2 for v in prior.values()),
        lower_twice=sum(v >= 2 for v in more.values()),
        lower_with_two_prior_distinct_visits=usable,
    )


def flex(data, points, rungs):
    result = {}
    for ds, rows in data["cells"].items():
        exact, buckets = [], []
        rates = Counter()
        lower = 0
        for j, r in enumerate(rows):
            require(r["case"]["index"] == j, "tape order")
            if j < 10:
                continue
            a = r["actions"]["CS_L1L2_Full"]
            exact.append([])
            buckets.append([])
            if r["fallback"]:
                continue
            for g, q in zip(a["groups"], a["guards"], strict=True):
                f = g["target_sm_mhz"]
                if not f:
                    continue
                rates[f] += 1
                one_down = rungs[rungs.index(f) - 1]
                prices = {
                    x["quote"][1]
                    for x in q["menu"]
                    if x["guarded_j"] > 0 and x["net_j"] > 0
                }
                require(f in prices and 0 not in prices, "unpriced planned target")
                shape = tuple(q["shape"])
                # Use the ceiling training anchor of each document without touching held data.
                widths = tuple(next(z for z in points if z >= x) for x in shape)
                ok = one_down in prices
                lower += int(ok)
                exact[-1].append(((shape, tuple(sorted(g["ranks"])), g["sp"], f), ok))
                buckets[-1].append((("F+B", widths, g["sp"], f), ok))
        require(len(exact) == 50, "incomplete flex tape")
        result[ds] = dict(
            target_gangs=rates.total(),
            by_mhz=dict(sorted(rates.items())),
            legal_lower=lower,
            exact=counts(exact),
            bucket=counts(buckets),
        )
    return result


def sandwiches(g, clocks):
    summary = Counter(dict(local_dit_vae_dit=0, sandwich=0, short=0, same_target=0))
    tasks = g["tasks"]
    for rank in range(8):
        chain = [i for i, t in enumerate(tasks) if rank in t["gpus"]]
        for a, b, c in zip(chain, chain[1:], chain[2:]):
            if [tasks[i]["args"]["task_type"] for i in (a, b, c)] != [
                "DIT",
                "VAE",
                "DIT",
            ]:
                continue
            summary["local_dit_vae_dit"] += 1
            if clocks[a] and not clocks[b] and clocks[c]:
                summary["sandwich"] += 1
                edge = g["switch_ms"][b]
                if edge and g["prices"][b]["0"][0] < 2 * edge:
                    summary["short"] += 1
                    summary["same_target"] += clocks[a] == clocks[c]
    return summary


def planned_video(d):
    out = {}
    require([q["iter"] for q in d["plans"]] == list(range(60)), "video tape")
    for name in ("native", "joint"):
        after = Counter()
        prior = Counter()
        for r in d["plans"][10:]:
            g = r[name]
            after.update(sandwiches(g, g["clocks"]))
            if "release_guard" in g:
                prior.update(sandwiches(g, g["release_guard"][0]["targets"]))
        out[name] = dict(
            sealed=dict(after), before_release_screen=dict(prior) if prior else None
        )
    return out


def path(g, peers):
    durations = [max(p["cw_wait_ms"] + p["active_ms"] for p in gang) for gang in peers]
    parents = g["parents"]
    end = []
    for i, ms in enumerate(durations):
        require(
            ms > 0 and all(0 <= p < i for p in parents[i]),
            "invalid predecessor or duration",
        )
        end.append(ms + max((end[p] for p in parents[i]), default=0))
    latest = [max(end)] * len(durations)
    for i in reversed(range(len(latest))):
        for p in parents[i]:
            latest[p] = min(latest[p], latest[i] - durations[i])
    return [max(0, a - b) for a, b in zip(latest, end, strict=True)]


def recorded(d, ranks):
    records = ranks.read_bytes()
    rows = [json.loads(x) for x in records.splitlines()]
    require(
        len(rows) == 300
        and len({(z["iter"], z["arm"]) for z in rows}) == 300
        and all(z["FLOP_r"] == 1 for z in rows),
        "partial or unequal trace",
    )
    closed = sorted(
        [r for r in rows if r["iter"] >= 10 and r["arm"] == "Closed"],
        key=lambda r: r["iter"],
    )
    require([z["iter"] for z in closed] == list(range(10, 60)), "incomplete closed arm")
    totals = Counter(
        dict(
            tasks=0,
            on_critical_rank_but_off_path=0,
            evaluated=0,
            evaluated_off_path_flagged=0,
            task_and_handoff_slack_positive=0,
        )
    )
    items = []
    for row in closed:
        n = row["iter"]
        g = d["plans"][n]["joint"]
        tasks = g["tasks"]
        peers = [[] for _ in tasks]
        finish = {}
        ranks_of = [set() for _ in tasks]
        values = []
        for r in row["ranks"]:
            j = r["rank"]
            finish[j] = max((p["end_ms"] for p in r["phases"]), default=0.0)
            clocks = [0] * len(tasks)
            for p in r["phases"]:
                i = p["index"]
                require(tasks[i]["name"] == p["phase"], "unexpected task")
                peers[i].append(p)
                ranks_of[i].add(j)
                clocks[i] = p["target_mhz"]
            values.append(clocks)
        require(
            sorted(finish) == list(range(8))
            and all(
                sorted(q) == t["gpus"] for t, q in zip(tasks, ranks_of, strict=True)
            ),
            "incomplete peers",
        )
        assigned = []
        for i, gang in enumerate(peers):
            clocks = {values[j][i] for j in ranks_of[i]}
            require(len(clocks) == 1, "gang disagreement")
            assigned.append(clocks.pop())
        totals.update(sandwiches(g, assigned))
        slack = path(g, peers)
        critical = {
            r for t, x in zip(tasks, slack, strict=True) if x <= 1e-6 for r in t["gpus"]
        }
        last = max(finish.values())
        critical.update(j for j in finish if last - finish[j] <= 1e-6)
        for i, t in enumerate(tasks):
            totals["tasks"] += 1
            totals["on_critical_rank_but_off_path"] += int(
                not critical.isdisjoint(t["gpus"]) and slack[i] > 1e-6
            )
        for e in row["feedback"]:
            i = e["index"]
            flag = not critical.isdisjoint(tasks[i]["gpus"])
            require(flag == e["critical"], "criticality drift")
            free = min(slack[i], *(q["handoff_slack_ms"] for q in peers[i]))
            old = min(free, *(last - finish[j] for j in ranks_of[i]))
            require(math.isclose(old, e["slack_ms"], abs_tol=1e-6), "slack drift")
            totals["evaluated"] += 1
            totals["evaluated_off_path_flagged"] += int(flag and slack[i] > 1e-6)
            totals["task_and_handoff_slack_positive"] += int(free > 1e-6)
            items.append(
                dict(
                    index=n,
                    task=i,
                    applied_mhz=assigned[i],
                    slack_ms=round(old, 6),
                    critical=flag,
                    task_slack_ms=round(slack[i], 6),
                    including_handoff_ms=round(free, 6),
                    reason=e["reason"],
                )
            )
    return dict(
        trace_sha256=sha256(records).hexdigest(), totals=dict(totals), evaluations=items
    )


def analyze(plan, ranks=None):
    digest, d = source(plan)
    out = dict(
        scope="[C] Opportunity counts on frozen plans. Optional complete hardware trace is diagnostic only. No alternative executed or authorized. A terminal wait cannot establish completion of communication, DMA and publication.",
        plan_sha256=digest,
    )
    if "plans" in d:
        out.update(model=d["model"], cell=d["res"], rank_triplets=planned_video(d))
        if ranks:
            out.update(observed=recorded(d, ranks))
    else:
        require(ranks is None, "unexpected video trace")
        (model,) = d["models"]
        out.update(
            model=model,
            method="Per document ceiling among the fit anchors, in original order. Within a dataset, SP, F+B and static target. Use only adjacent paid lower offers in distinct earlier iterations. No measurement used.",
            cells=flex(d["models"][model], d["cs"], d["rungs"]),
        )
    return out


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("plan", type=Path)
    p.add_argument("--ranks", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    write(a.out, analyze(a.plan, a.ranks))
