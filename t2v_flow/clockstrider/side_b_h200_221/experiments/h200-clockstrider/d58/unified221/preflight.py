"""Fail early if a sealed plan changes the measured work or the arm schedule."""

from collections import Counter
from pathlib import Path
import sys

from canonical58 import digest
from plan58 import base_dir, check_list, committed
from register import read, filehash, pure, LANG
from unified221.decision import key, quantities
from unified221.feedback import Feedback
from unified221.program import Program
from unified221.replay import inputs, validate
from unified221.registry import widths


def check_video_wire(plan, task):
    from link58 import bytes_per_direction

    if plan["world"] != 16:
        return
    ranks = task["gpus"]
    sp = len(ranks)
    uniform = plan["scheme"] == "megatron"
    if uniform:
        assert sp == 4 and ranks == list(range(4 * task["slot"], 4 * task["slot"] + 4))
    elif plan["model"] == "cogvideox_5b":
        assert sp in (1, 2, 3, 6)
    if task["args"]["task_type"] == "DIT":
        b, f, h, w = task["shape"]
        shape = (plan["model"], plan["domain"], h, w, "DIT", b, f, sp, 0)
        expected = bytes_per_direction(shape, sum(r < 8 for r in ranks))
        actual = task["remote_bytes_per_direction"]
        assert type(actual) is int and actual == expected
        assert not uniform or expected == 0


def preflight(data):
    orders = validate(data)
    world = data["world"]
    flex = data["kind"] == "flex"
    uniform = data["scheme"] == "megatron"
    groups = Counter()
    total = Counter()
    idle = data["provenance"]["idle_w"]
    fb = Feedback.for_plan(data)
    wait = data["provenance"]["wait_w"]
    assert data["source_inputs"] == digest([r["source"] for r in data["records"]])
    for i, (record, arms) in enumerate(zip(data["records"], orders, strict=True)):
        source = record["source"]
        for path in ("base", "l1"):
            choice = record[path]
            tasks = choice["tasks"]
            assert len(tasks) == len(choice["targets"]) and tasks
            if not flex and "tcp124" in data["chronology"]:
                from video_replay import fence_routes

                routes = fence_routes(tasks)
                assert len({(a, b, t) for _, _, a, b, t in routes}) == len(routes)
                for p, q, sender, receiver, tag in routes:
                    assert 0 <= p < q and sender != receiver
                    assert sender in tasks[p]["gpus"] and receiver in tasks[q]["gpus"]
                    assert p in tasks[q]["parents"] and tag == 4000 + q * 32 + p
            assigned = []
            for j, t in enumerate(tasks):
                ranks = t["gpus"]
                w = len(ranks)
                assert (
                    ranks == sorted(set(ranks))
                    and w
                    and 0 <= min(ranks) <= max(ranks) < world
                )
                assert len(set(t["parents"])) == len(t["parents"]) and all(
                    0 <= x < j for x in t["parents"]
                )
                if flex:
                    assert all(x % w == 0 for x in LANG[data["model"]][-2:])
                    assert t["shape"] == [source["lengths"][k] for k in t["slots"]]
                    assert all(v % w == 0 for v in t["shape"])
                    assigned += t["slots"]
                else:
                    assert pure(data["model"], w, world) == (w, 1)
                    assert w in (
                        widths(world, data["model"]) if not uniform else [world // 4]
                    )
                    check_video_wire(data, t)
                    assert source["shapes"][t["slot"]] == t["shape"]
                    assert t["args"]["sp"] == w
                    if key(t).op_kind == "DIT":
                        assert t["args"]["data_source_task"] in [
                            tasks[p]["name"] for p in t["parents"]
                        ]
                    assigned.append((t["slot"], key(t).op_kind))
                groups[w] += 1
                f = choice["targets"][j]
                if f:
                    assert f < t["phys"]["delivered"] and t["slack_ms"] > 30
                    assert (
                        t["args"]["joint_sm_mhz" if path == "l1" else "l2_sm_mhz"] == f
                    )
                    if i >= 10:
                        total[path + "_locks"] += 1
            if flex:
                assert sorted(assigned) == list(range(len(source["lengths"])))
                assert sum(source["lengths"]) == source["sum_l"]
                assert sum(z * z for z in source["lengths"]) == source["sum_l2"]
            else:
                assert sorted(assigned) == sorted(
                    (s, op) for s in range(4) for op in ("VAE", "DIT")
                )
            guarded, _ = quantities(tasks, choice["targets"], world, idle, True)
            assert guarded == choice["guard"]
        for arm in arms:
            tasks, req, ena = inputs(arm, record)
            for rank in range(world):
                pr = Program(tasks, req, rank, fb, wait, ena)
                total["planned_rank_bridges"] += len(pr.actions)
            total["warmup" if i < 10 else "measured"] += 1
            total["boost_locked_ranks"] += (
                sum(bool(s) * len(t["gpus"]) for t, s in zip(tasks, req, strict=True))
                if not ena
                else 0
            )
    assert total["base_locks"] == data["control"]["l2_only_locks"]
    assert total["l1_locks"] == data["control"]["joint_locks"]
    assert not total["boost_locked_ranks"]
    assert total["measured"] == 50 * len(data["arms"])
    return dict(
        groups=sorted(groups.items()),
        checks=dict(total),
        control=data["control"],
        pure_ulysses=True,
        scheme=data["scheme"],
        world=world,
        model=data["model"],
        domain=data["domain"],
    )


def sealed(path):
    data = read(path)
    check_list(path.parent)
    committed(path.parent / "SHA256SUMS")
    assert data["chronology"]["registration"] == committed(base_dir() / "UNIFIED-1.md")
    assert data["chronology"]["plans"] == committed(
        base_dir() / "unified-reg-1/SHA256SUMS"
    )
    assert data["input_manifest"] == committed(base_dir() / "r108/SHA256SUMS")
    from unified221 import PIN
    from unified221.revision import DEEP, record

    from unified221.calibration import verify_plan, extended

    verify_plan(data)
    proof = data["provenance"]
    if data["pins"] == DEEP:
        assert data["chronology"]["revision"] == record(base_dir(), proof["pilot"])
    else:
        assert data["pins"] == PIN and "revision" not in data["chronology"]
    if data["kind"] == "flex":
        from unified221.flex_reg import pilot

        reg = pilot(data["world"], data["model"])
        assert reg["inputs"] == data["chronology"]["documents"]
        assert reg["chronology"]["inputs"][data["domain"]] == data["source_inputs"]
        assert reg["chronology"]["registration"] == proof["registration"]
        if not extended(data):
            assert proof["grids"] == committed(
                base_dir() / "unified-flex-reg-1/SHA256SUMS"
            )
        from primes58 import binding

        assert data["chronology"]["shape_init"] == binding(data)
    assert proof["manifest"] == committed(
        base_dir() / "raw" / proof["pilot"] / "SHA256SUMS"
    )
    if "tcp124" in data["chronology"]:
        from unified221.fabric124 import verify_training

        verify_training(base_dir(), data)
    extra = {}
    if "release_edge" in data["chronology"]:
        from unified221.edge_trial import verify_registration

        extra["fit_manifest"] = verify_registration(data)
    return dict(
        preflight(data),
        **extra,
        sha=committed(path),
        manifest=filehash(path.parent / "SHA256SUMS"),
    )


if __name__ == "__main__":
    import json

    for arg in sys.argv[1:]:
        print(json.dumps(sealed(Path(arg)), sort_keys=True))
