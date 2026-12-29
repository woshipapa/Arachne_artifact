"""Construct R123 five-arm and independent uniform plans before decoding oracle results."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import sys

from canonical58 import digest
import link58
from plan58 import base_dir, committed, check_list, check_source_env, seal, root
from register import ARMS, read, write, filehash, git, pure
from unified221 import VERSION
from unified221.revision import DEEP, record as revision_record
from unified221.decision import pair
from unified221.registry import DEVICE, verify_lock, prior_lock
from unified221.topology import joint_placement, search


def control(records):
    assert len(records) == 60 and [r["source"]["index"] for r in records] == list(
        range(60)
    )
    assert [r["source"]["warmup"] for r in records] == [True] * 10 + [False] * 50
    return dict(
        baseline_locked_points=0,
        baseline_targets=0,
        changed=sum(x["changed"] for x in records[10:]),
        order_changed=sum(x["order_changed"] for x in records[10:]),
        frequency_predictions=sum(
            len(t["phys"]["curve"])
            for row in records[10:]
            for path in ("base", "l1")
            for t in row[path]["tasks"]
        ),
        l2_only_locks=sum(
            bool(f) for row in records[10:] for f in row["base"]["targets"]
        ),
        joint_locks=sum(bool(f) for row in records[10:] for f in row["l1"]["targets"]),
    )


def protocol():
    base = base_dir()
    source = base / "unified-reg-1"
    check_list(source)
    settings = read(source / "protocol.json")
    assert settings["lock"] == prior_lock(base)
    verify_lock(base)
    return settings


def package(kind, spec, domain, records, provenance, model_fit, uniform=False):
    from unified221.megatron_uniform_l2_portable_r123 import abba_order

    base = base_dir()
    config = protocol()
    scheme = "megatron" if uniform else "five"
    key = f"{spec['world']}-{spec['model']}"
    plan = dict(
        kind=kind,
        unified=VERSION,
        pins=DEEP,
        canonical=spec["canonical"],
        source_inputs=spec["inputs"],
        input_manifest=committed(base / "r108/SHA256SUMS"),
        sp1_group=True,
        world=spec["world"],
        model=spec["model"],
        geometry=spec["geometry"],
        domain=domain,
        arms=abba_order(0) if uniform else ARMS,
        clocks=DEVICE.rungs,
        parameters=read(base / "registration/matrix.json"),
        records=records,
        provenance=provenance,
        acts=spec.get("acts", "resident"),
        control=control(records),
        fit=model_fit,
        scheme=scheme,
        chronology=dict(
            schedule=config[scheme],
            revision=revision_record(base, provenance["pilot"]),
            registration=committed(base / "UNIFIED-1.md"),
            plans=committed(base / "unified-reg-1/SHA256SUMS"),
        ),
    )
    if "direct" in spec:
        plan["direct"] = spec["direct"]
    if uniform:
        plan["uniform"] = config["layouts"][key]
        assert not plan["control"]["changed"]
    if kind == "video":
        plan.update(menu=spec["menu"], largest=spec["largest"])
        if spec["world"] == 16:
            plan["chronology"]["video_link"] = provenance["link"]
            from unified221.fabric124 import registration

            plan["chronology"]["tcp124"] = registration(base, spec["tcp124"], uniform)
    else:
        from primes58 import binding

        plan["chronology"]["shape_init"] = binding(plan)
        if plan["world"] == 16:
            plan["transport"] = provenance["link"]
    for k in ("warmup", "measured"):
        plan["parameters"][k] = config[k]
    return plan


def uniform_video(source, groups):
    from video_inputs import task

    rows = []
    for slot, (shape, gang) in enumerate(zip(source["shapes"], groups, strict=True)):
        vae, dit = [task(shape, slot, gang, op) for op in ("VAE", "DIT")]
        for t in (vae, dit):
            t["args"].update(sp=len(gang), target_sm_mhz=0)
            t["dependencies"] = [] if t is vae else [vae["name"]]
            rows.append(t)
    return rows


def describe_video(tasks, spec, table, *, uniform=False):
    items = deepcopy(tasks)
    for t in items:
        s = tuple(t["shape"])
        w = len(t["gpus"])
        op = t["args"]["task_type"]
        assert pure(spec["model"], w, spec["world"]) == (w, 1)
        row = table[s, op, w]
        t["phys"] = row["phys"]
        if row.get("uniform_only"):
            assert uniform and spec["world"] == 16 and spec["model"] == "cogvideox_5b"
            assert w == 4 and t["gpus"] == list(range(4 * t["slot"], 4 * t["slot"] + 4))
        if spec["world"] == 16 and op == "DIT":
            left = sum(r < 8 for r in t["gpus"])
            b, f, h, width = s
            k = (spec["model"], spec["res"], h, width, op, b, f, w, 0)
            size = link58.bytes_per_direction(k, left)
            if "physical" in row:
                t["phys"] = row["physical"][left]
            else:
                # The SP4 control has no five-arm tariff. Both endpoints are
                # local and the runtime still verifies explicit byte counts.
                assert row.get("uniform_only") and size == 0
            t["remote_bytes_per_direction"] = size
    return items


def build_video(folder, dest, workers):
    from ga58 import GA, SEEDS
    from unified221 import video_fit

    check_source_env()
    spec, raw, prov = video_fit.validated(folder)
    if spec["world"] == 16:
        from unified221.revision import PLANS124
        from unified221.fabric124 import PROTOCOL

        assert dest.resolve() == base_dir() / PLANS124 / folder.name
        committed(base_dir() / PROTOCOL)
    config = protocol()
    world = spec["world"]
    uniform = config["layouts"][f"{world}-{spec['model']}"]
    if world == 16:
        from unified221.network import link_receipt

        prov["link"] = link_receipt(folder)
        if "pair2" in spec:
            from unified221.pair_prices import measured_wait

            measured_wait(prov, prov["link"])
        spec["link"] = prov["link"]
    train = video_fit.training(spec, raw)
    del raw
    if world == 16:
        from unified221.fabric124 import calibration

        spec["tcp124"] = calibration(spec, train)
    inputs = read(base_dir() / "r108/videos.json")[spec["model"] + "-" + spec["res"]]
    assert digest(inputs) == spec["inputs"]
    shapes = sorted({tuple(s) for item in inputs for s in item["shapes"]})
    table, fit = video_fit.tables(spec, train, shapes)
    video_fit.extend_uniform(table, spec, train, shapes, uniform["sp"])
    prov.update(
        plan_code=git(root(), "rev-parse", "HEAD").decode().strip(),
        anchor_sha256=digest([list(k) for k in train]),
    )
    dest.mkdir(parents=True)
    searchdir = dest / "search"
    searchdir.mkdir()
    main = []
    even = []
    # The layout-only expansion (Cog SP4 on 16) never enters the GA jobs.
    args = [(spec, src, table, src["index"] == 0) for src in inputs]
    with ProcessPoolExecutor(workers) as pool:
        for src, runs in zip(inputs, pool.map(search, args), strict=True):
            native, other = runs
            write(searchdir / f"{src['index']:02d}.json", runs)
            old = min(native["trials"], key=lambda x: x["score"])
            base = describe_video(old["tasks"], spec, table)
            candidates = [
                describe_video(joint_placement(m["tasks"], world), spec, table)
                for m in [old, *other["trials"]]
            ]
            item = pair(src, base, candidates, world, prov["idle_w"])
            item.update(
                native_seed=old["seed"],
                l1_seed=next(
                    (
                        m["seed"]
                        for i, m in enumerate([old, *other["trials"]])
                        if i == item["l1"].get("candidate")
                    ),
                    None,
                ),
            )
            main.append(item)
            hold = describe_video(
                uniform_video(src, uniform["groups"]), spec, table, uniform=True
            )
            even.append(pair(src, hold, [], world, prov["idle_w"], uniform=True))
            print(
                src["index"],
                item["changed"],
                item["base"]["targets"],
                item["l1"]["targets"],
                flush=True,
            )
    plan = package("video", spec, spec["res"], main, prov, fit)
    plan.update(seeds=SEEDS, ga=GA)
    fixed = package("video", spec, spec["res"], even, prov, fit, True)
    write(dest / "plan.json", plan)
    write(dest / "uniform.json", fixed)
    write(
        dest / "table.json",
        [
            dict(shape=s, op=op, sp=w, **row)
            for (s, op, w), row in sorted(table.items())
        ],
    )
    seal(dest)
    print(plan["control"], fixed["control"], filehash(dest / "SHA256SUMS"))


if __name__ == "__main__":
    action, pilot, output, arg = sys.argv[1:]
    if action == "build":
        build_video(Path(pilot), Path(output), int(arg))
    elif action == "score":
        from unified221.video_fit import oracle

        write(Path(arg), oracle(Path(pilot), Path(output)))
    else:
        raise ValueError(action)
