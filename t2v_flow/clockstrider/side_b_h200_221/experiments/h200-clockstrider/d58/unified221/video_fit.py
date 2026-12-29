"""Strict separation of Boost-only native, sparse physical model and oracle."""

from collections import defaultdict
import csv
import math
from statistics import median

import link58
import price_video as video
from plan58 import base_dir, check_list, committed, root, score_fields
from register import read, FRAMES, VIDEO
from package58 import EXP
from site58 import workers, layout
from unified221 import VERSION
from unified221.registry import DEVICE, widths
from unified221.physics import profile, slope
from unified221.calibration import check_source, extended, DIRECT


def validated(folder):
    check_list(folder)
    manifest = committed(folder / "SHA256SUMS")
    receipt = read(folder / "receipt.json")
    assert receipt["process_pass"]
    source = root() / receipt["plan"]
    assert committed(source) == receipt["plan_sha256"]
    check_list(source.parent)
    spec = read(source)
    check_source(source, spec)
    if extended(spec):
        from pilot_audit import audit

        assert not audit(folder)["flagged"], "quarantine pilot with clock queue delay"
    assert spec["kind"] == "video-pilot" and spec["unified"] == VERSION
    assert spec["menu"] == [[sp, 1] for sp in widths(spec["world"], spec["model"])]
    assert len(workers(folder)) == spec["world"]
    primary = layout(receipt)[0]
    xp = folder / primary / EXP
    raw = read(xp / "result.json")
    assert (
        raw["plan"] == receipt["plan_sha256"] and raw["code"]["code"] == receipt["code"]
    )
    assert (
        len(raw["rows"]) == len(spec["grid"]) == receipt["sites"][primary]["progress"]
    )
    first = read(xp / "max-shape.json")["records"][0]["gradient"]
    assert first["peak_abs"] > 0 and first["bytes"] > 0
    idle = []
    for site in layout(receipt):
        with (folder / site / EXP / "pre.csv").open() as f:
            idle.extend(float(x["power.draw"]) for x in csv.DictReader(f))
    assert len(idle) == spec["world"] and all(0 < x < 150 for x in idle)
    for record in raw["rows"]:
        for r in record.get("backward", []):
            for b in r:
                assert (
                    b["payload_bytes"] == first["bytes"]
                    and not b["added_bytes"]
                    and b["micro"] == 1
                )
                assert b["blocking_ns"] > 0 and b["a2a_calls"] == 6 * VIDEO[
                    spec["model"]
                ][0] * int(record["sp"] > 1)
    wait = [
        lane["mj"] / lane["ns"] * 1e6
        for r in raw["rows"]
        if r["split"] == "fit" and not r["target"] and r["op"] == "DIT"
        for lane in r["ranks"][r["sp"] :]
        if lane["mj"] > 0 and lane["n"] > 0
    ]
    return (
        spec,
        raw["rows"],
        dict(
            pilot=folder.name,
            manifest=manifest,
            grids=committed(source.parent / "SHA256SUMS"),
            pilot_code=receipt["code"],
            sites=list(layout(receipt)),
            idle_w=math.fsum(idle) / len(idle),
            gradient=first,
            wait_w=median(wait) if wait else 0.0,
        ),
    )


def training(spec, raw):
    train = video.extract(spec, raw, "fit")
    for row in raw:
        if row["split"] != "fit":
            continue
        k = video.key(spec, row["op"], row["shape"], row["sp"], row["target"])
        x = train[k]
        copy = a2a = 0.0
        if k[4] == "DIT":
            lanes = row["backward"][: k[7]]
            assert all(len(b) == row["count"] for b in lanes)
            a2a = median(b["a2a_ms"] for lane in lanes for b in lane)
            copy = median(b["blocking_ns"] * 1e-6 for lane in lanes for b in lane)
        # The blocking copy can begin before queued backward kernels finish.
        # Its CPU span is an upper bound on D2H, not isolated wire time.
        x.update(comm_ms=min(x["ms"], a2a), host_ms=copy, a2a_ms=a2a)
    return train


def fit_service(rows, op, spec):
    if op == "VAE":
        from unified221.vae120 import VAERegime

        return VAERegime(rows, FRAMES[spec["res"]][1])
    return video.Boost(rows, op)


class VideoPhysics:
    def __init__(self, spec, train):
        self.spec = spec
        assert all(k[6] not in FRAMES[spec["res"]][1] for k in train)
        self.boost = {k: v for k, v in train.items() if not k[-1]}
        self.model = {}
        self.folds = {}
        self.slopes = {}
        self.audit = {}
        for op in ("VAE", "DIT"):
            rows = {k: v for k, v in self.boost.items() if k[4] == op}
            assert len(rows) == len(spec["menu"]) + 2
            targets = (spec["roles"]["locked_low_" + op.lower()],)
            if extended(spec):
                targets += DIRECT
            keys = [k for k in train if k[4] == op and k[-1]]
            assert sorted(k[-1] for k in keys) == sorted(targets)
            (locked,) = [k for k in keys if k[-1] == targets[0]]
            assert all(k[:-1] == locked[:-1] for k in keys)
            high = locked[:-1] + (0,)
            assert (
                high in rows and locked[-1] == spec["roles"]["locked_low_" + op.lower()]
            )
            self.model[op] = fit_service(rows, op, spec)
            pairs = {k[-1]: slope(rows[high], train[k]) for k in keys}
            self.slopes[op] = {
                f: [pairs[f]] if f in pairs else [pairs[locked[-1]]]
                for f in DEVICE.rungs[1:]
            }
            errors = []
            for out, obs in rows.items():
                loo = fit_service({k: v for k, v in rows.items() if k != out}, op, spec)
                t, e = loo(out)
                errors.append(
                    dict(
                        key=out,
                        t_ms=t,
                        e_j=e,
                        relative=abs(t / obs["ms"] - 1),
                        vae_selection=loo.audit if op == "VAE" else None,
                    )
                )
            self.folds[op] = median(x["relative"] for x in errors)
            self.audit[op] = dict(
                locked=locked,
                transfer=pairs[locked[-1]],
                **(dict(direct=pairs) if extended(spec) else {}),
                loo=errors,
                reserve=self.folds[op],
                anchors=[dict(key=k, **v) for k, v in train.items() if k[4] == op],
                model=self.model[op].audit,
            )

    def point(self, k, left=None):
        op = k[4]
        sp = k[7]
        assert not k[-1]
        model = self.model[op]
        t, e = model.local(k)
        # Same-width observations include real A2A and synchronous CPU time.
        # Select the nearest same-width training point, never a held value.
        points = [(a, b) for a, b in self.boost.items() if a[4] == op and a[7] == sp]
        if not points:
            # Independent uniform SP4 can be absent from Cog's five-arm menu.
            assert sp == 4 and self.spec["world"] == 16 and k[0] == "cogvideox_5b"
            points = [(a, b) for a, b in self.boost.items() if a[4] == op and a[7] == 3]

        def distance(pair):
            a = pair[0]
            return abs(
                math.log((a[5] * math.ceil(a[6] / 4)) / (k[5] * math.ceil(k[6] / 4)))
            )

        close = min(points, key=distance)[1]
        comm = 0.0
        if op == "DIT":
            if sp > 1:
                comm = t * close["a2a_ms"] / close["ms"]
            if "pair2" in self.spec and (sp > 8 or left is not None):
                from unified221.pair_prices import charge

                orig = t
                if sp > 8:
                    # Wide anchors already include inter-site time. Estimate the
                    # local A2A component from a node-local observation only.
                    local = [
                        (a, b)
                        for a, b in self.boost.items()
                        if a[4] == "DIT" and 1 < a[7] <= 8
                    ]
                    nearest = min(
                        local, key=lambda x: (abs(sp - x[0][7]), distance(x))
                    )[1]
                    comm = orig * nearest["a2a_ms"] / nearest["ms"]
                t, e = charge((t, e), self.spec["link"], model.link, k, left)
                comm += t - orig
            elif sp > 8 or left is not None:
                orig = t
                t, e = link58.apply((t, e), model.link, k, left)
                if sp <= 8:
                    comm += t - orig
                if left is not None and 0 < left < sp and not model.link["points"]:
                    # No cross-host anchor in the Cog primary menu. Use a
                    # separately measured, same-device transport probe.
                    bandwidth = self.spec["link"]["MiB_s"] * 2**20
                    extra = link58.bytes_per_direction(k, left) / bandwidth
                    t += extra * 1e3
                    comm += extra * 1e3
                    e += extra * self.spec["link"]["wait_w"] * sp
        result = profile(
            t,
            e,
            sp,
            comm,
            close["sm_mhz"],
            self.folds[op],
            self.slopes[op],
        )

        anchor = self.boost.get(k)
        # Only exact, node-local Boost support contributes a pre-run lower bound.
        if anchor and sp <= 8 and left in (None, 0, sp):
            result["anchor_ms"] = anchor["ms"]
        return result


def tables(spec, train, shapes):
    physics = VideoPhysics(spec, train)
    native, hashes = video.train_native(spec, physics.boost, "ms")
    table = {}
    for s in shapes:
        for op in ("DIT", "VAE"):
            for sp, _ in spec["menu"]:
                k = video.key(spec, op, s, sp)
                nt = native(k)
                assert math.isfinite(nt) and nt > 0
                p = physics.point(k)
                item = dict(native=nt, boost=p["ms"], phys=p)
                if spec["world"] == 16 and op == "DIT":
                    item["physical"] = {
                        a: physics.point(k, a)
                        for a in range(max(0, sp - 8), min(sp, 8) + 1)
                    }
                table[tuple(s), op, sp] = item
    return table, dict(
        native=[list(k) for k in physics.boost],
        native_hashes=hashes,
        native_locks=0,
        online_model=physics.audit,
    )


def oracle(folder, plans):
    check_list(plans)
    h = committed(plans / "SHA256SUMS")
    spec, data, info = validated(folder)
    from unified221.revision import DEEP, record

    plan = read(plans / "plan.json")
    assert plan["pins"] == DEEP and plan["chronology"]["revision"] == record(
        base_dir(), folder.name
    )
    provenance = plan["provenance"]
    assert provenance["manifest"] == info["manifest"]
    if spec["world"] == 16:
        spec["link"] = provenance["link"]
    mod = VideoPhysics(spec, training(spec, data))
    nt, _ = video.train_native(spec, mod.boost, "ms")
    ne, _ = video.train_native(spec, mod.boost, "energy_j")
    for row in read(plans / "table.json"):
        k = video.key(spec, row["op"], row["shape"], row["sp"])
        if not row.get("uniform_only"):
            assert nt(k) == row["native"]
        assert mod.point(k) == row["phys"]
    tests = defaultdict(list)
    for k, obs in video.extract(spec, data, "held").items():
        cs = mod.point(k)
        for name, pred in [("Base", [nt(k), ne(k)]), ("CS", [cs["ms"], cs["j"]])]:
            tests[name + "_" + k[4]].append(
                dict(key=k, predicted=pred, measured=[obs["ms"], obs["energy_j"]])
            )
    return dict(
        plan=h,
        tests=tests,
        forecast=plan["chronology"]["revision"]["forecast"],
        errors={k: score_fields(v) for k, v in tests.items()},
    )


def extend_uniform(table, spec, train, shapes, width):
    if [width, 1] in spec["menu"]:
        return
    assert spec["model"] == "cogvideox_5b" and spec["world"] == 16 and width == 4
    model = VideoPhysics(spec, train)
    for s in shapes:
        for op in ("VAE", "DIT"):
            p = model.point(video.key(spec, op, s, width))
            table[tuple(s), op, width] = dict(uniform_only=True, phys=p, boost=p["ms"])
