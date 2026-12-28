"""Canonical W8 calibration verifier. The older receipt reader remains pinned
to its original seven-length grid for byte-exact reconstruction of legacy notes.
"""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess

from check_sm_receipts import verify_snapshots

ROOT = Path(__file__).resolve().parents[1]
EXP = "b300-atc-26-video-varlen-dp4-all8gpu"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def lines(path):
    with path.open() as f:
        return [json.loads(row) for row in f]


def load(p):
    return json.loads(p.read_bytes())


def span(values):
    v = list(values)
    return (
        dict(n=len(v), minimum=min(v), median=median(v), maximum=max(v))
        if v
        else dict(n=0)
    )


def guards(scope):
    rows = [g for q in scope["requests"] for g in q["guards"]]
    names = ("inventory", "compute_list", "descriptor_scan", "session")
    out = {
        k: span((r["ns"][i + 1] - r["ns"][i]) / 1e6 for r in rows)
        for i, k in enumerate(names)
    }
    out["hardware"] = span((r[3] - r[2]) / 1e6 for r in scope["commands"])
    out["vector"] = span(
        (q["end_ns"] - q["begin_ns"]) / 1e6 for q in scope["requests"] if q["guards"]
    )
    return out


def check_calibration(raw):
    data = lines(raw / "cal.jsonl")
    video = data[0]["kind"] == "header"
    points = defaultdict(dict)
    by_mhz = defaultdict(list)
    windows = []
    power = []
    if video:
        header = data[0]
        check(
            header["schema"] == "b300.ara.r108.1"
            and header["canonical"]["tape_sha256"]
            == "0c1a5304b07364f8bbdac04da19d1576f48a39bb2b9527df14b7c7e226184476",
            "noncanonical video source",
        )
        check(header["rungs"] == [0, 1350, 1500, 1650, 1800], "partial sweep")
        keys = header["keys"]
        check(len(keys) == len(set(tuple(k) for k, roles in keys)), "duplicate anchor")
        for op, expected_low in (("VAE", 1650), ("DIT", 1350)):
            subset = [(tuple(k), r) for k, r in keys if k[0] == op]
            native = {k for k, r in subset if "native" in r}
            cs = {k for k, r in subset if "cs" in r}
            held = {k for k, r in subset if "held" in r}
            check(
                native == {k for k in cs if not k[-1]}
                and all(not k[-1] for k in native)
                and not held.intersection(cs)
                and len(held | cs) == len(subset),
                "role leakage",
            )
            (low,) = cs - native
            check(
                low[-1] == expected_low and low[:-1] + (0,) in native,
                "unpaired low anchor",
            )
        heads = {"wan21_1_3b": 12, "cogvideox_5b": 48, "hunyuan_60l": 24}[
            header["model"]
        ]
        ordered = header["keys"]
        measured = data[1:-1]
        check(data[-1]["complete"] and data[-1]["reset_ack"], "calibration end")
        check(
            [[x["key"], x["roles"]] for x in measured] == ordered + ordered[::-1],
            "video sweep",
        )
        for r in measured:
            k = tuple(r["key"])
            sp, freq = k[-2:]
            check(
                heads % sp == 0
                and (heads != 48 or sp in (1, 2, 3, 6))
                and r["attention"] == "pure_ulysses",
                "mixed ring",
            )
            check(not freq or "native" not in r["roles"], "locked Native point")
            p = r["parts"]["steady"]
            for phase in r["parts"].values():
                rows = phase["ranks"]
                check([j["rank"] for j in rows] == list(range(sp)), "missing gang rank")
                check(
                    math.isclose(
                        max(j["window_ms"] for j in rows) / phase["repeats"],
                        phase["ms"],
                    ),
                    "time",
                )
                check(
                    math.isclose(
                        sum(j["mJ"][1] - j["mJ"][0] for j in rows)
                        / 1000
                        / phase["repeats"],
                        phase["energy_j"],
                    ),
                    "energy",
                )
                for j in rows:
                    check(
                        j["mJ"][1] > j["mJ"][0] and j["window_ms"] >= 1500,
                        "incomplete window",
                    )
                    check(
                        k[0] != "DIT"
                        or (j["ngrad"] > 0 and 0 < j["latent_grad_l2"] < math.inf),
                        "gradient",
                    )
                    windows.append(j["window_ms"])
                    by_mhz[freq].append(j["sm_eff_mhz"])
                    power.append(j["active_power_w"])
            direction = {"forward": 0, "reverse": 1}[r["direction"]]
            check(direction not in points[k], "duplicate key")
            points[k][direction] = (p["ms"], p["energy_j"])
    else:
        meta = data[1]
        check(
            data[0]["kind"] == "runtime"
            and data[-1]["kind"] == "complete"
            and not meta["pilot"],
            "incomplete",
        )
        check(meta["sweeps"] == 2 and meta["window_ms"] >= 1500, "sweep contract")
        check(
            meta["schema"] == "flex.w8.r108.1"
            and meta["held"] == [512, 8192, 65536]
            and meta["tape_sha256"]
            == "fda9324210339dd05da1696c913032405d62904189ac049407bd4e449b9dea5f"
            and data[0]["prewarmed"] == [1, 2, 4, 8]
            and meta["rungs"] == [0, 1350, 1500, 1650, 1800],
            "text contract",
        )
        points_observed = []
        for r in data:
            if r["kind"] == "switch":
                target = r["receipt"]["targets"]
            if r["kind"] != "point":
                continue
            sp, freq = r["sp"], r["target_sm_mhz"]
            k = (r["model"], sp, r["s_full"], freq)
            check(
                r["sweep"] not in points[k] and target == [freq] * 8,
                "duplicate or frequency",
            )
            check(
                (32 if k[0] != "qwen25_7b" else 28) % sp == 0 and 8 % sp == 0,
                "impure SP",
            )
            for j in r["ranks"]:
                check(
                    j["ms"] == (j["t1_ns"] - j["t0_ns"]) / 1e6 >= meta["window_ms"],
                    "duration",
                )
                check(
                    j["joules"] == (j["e1_mj"] - j["e0_mj"]) / 1000 > 0
                    and math.isfinite(j["loss"]),
                    "joules",
                )
                check(len(j["samples"]) == r["count"], "sampling")
                by_mhz[freq].extend(s["sm_mhz"] for s in j["samples"])
                power.append(j["joules"] * 1000 / j["ms"])
                windows.append(j["ms"])
            check(len(r["ranks"]) == 8, "incomplete ranks")
            groups = [r["ranks"][g : g + sp] for g in range(0, 8, sp)]
            check(
                math.isclose(
                    r["ms"],
                    mean(max(j["ms"] for j in group) for group in groups) / r["count"],
                ),
                "F time",
            )
            check(
                math.isclose(
                    r["group_j"],
                    mean(math.fsum(j["joules"] for j in group) for group in groups)
                    / r["count"],
                ),
                "F energy",
            )
            points[k][r["sweep"]] = (r["ms"], r["group_j"])
            points_observed.append(k)
        order = [
            (m, w, length, f)
            for m in meta["models"]
            for f in meta["rungs"]
            for w in ((1, 2, 4) if m == "qwen25_7b" else (1, 2, 4, 8))
            for length in (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)
        ]
        check(
            meta["windows"] == len(points_observed)
            and points_observed == order + order[::-1],
            "text sweep",
        )
    flags = []
    for k, p in points.items():
        check(set(p) == {0, 1}, "incomplete mirror")
        dt, de = (
            100 * abs(b - a) / (a if video else (a + b) / 2) for a, b in zip(p[0], p[1])
        )
        if dt > 5 or de > 5:
            flags.append(dict(key=k, time_pct=dt, energy_pct=de))
    return dict(
        measurement="calibration",
        windows=len(points) * 2,
        pairs=len(points),
        primary_drift_gate="time" if video else "time and energy",
        denominator="forward" if video else "pair_mean",
        time_over5=sum(q["time_pct"] > 5 for q in flags),
        energy_over5=sum(q["energy_pct"] > 5 for q in flags),
        either_over5=len(flags),
        flags=flags,
        measured_rank_window_ms=span(windows),
        watts=span(power),
        over1100w_rank_windows=sum(v > 1100 for v in power),
        sm_mhz_by_target={str(f): span(values) for f, values in by_mhz.items()},
        pure_ulysses=True,
        scope="calibration only",
        cell_table_ineligible=True,
        native_locked_fit_rows=0,
        heldout_mape_pct=None,
        replanned_of_50=None,
        l2_only_locks=None,
        joint_locks=None,
        feedback_evals=None,
        step_downs=None,
        holds=None,
        rollbacks_or_vetoes=None,
        disjoint_role_labels=True
        if video
        and all(
            "held" not in row["roles"] or len(row["roles"]) == 1 for row in measured
        )
        else None,
        claim="No comparison from calibration windows.",
    )


def main(n):
    folder = ROOT / "results" / EXP / f"run-{n}"
    report = load(folder / "report.json")
    sha = report["hardware_env"]["code_sha"]

    def source(name):
        return subprocess.check_output(["git", "show", sha + ":" + name], cwd=ROOT)

    task_path = f"experiments/{EXP}/task.json"
    task = json.loads(source(task_path))
    check(
        task["registered_run"] == n and not report["hardware_env"]["code_dirty"],
        "provenance",
    )
    b = f"experiments/{EXP}/b300v58/registered/{task['block']['id']}"
    manifest = source(b + "/SHA256SUMS")
    check(digest(manifest) == task["block"]["manifest_sha256"], "registration")
    for line in manifest.decode().splitlines():
        pin, name = line.split("  ", 1)
        check(digest(source(name)) == pin, "unmatched source " + name)
    auth = verify_snapshots(folder, task, sha, n, task["reviewed_rungs_mhz"])
    for name, attr in load(folder / "collected_sources.json").items():
        data = (folder / name).read_bytes()
        check(attr == dict(bytes=len(data), sha256=digest(data)), "raw receipt " + name)
    post = list(
        csv.reader(
            (folder / "post_reset.csv").read_text().splitlines(), skipinitialspace=True
        )
    )[1:]
    check(
        len(post) == 8
        and all(
            r[:6]
            == [str(i), "NVIDIA B300 SXM6 AC", "0 MiB", "0 %", "2032 MHz", "3996 MHz"]
            and float(r[6].split()[0]) < 420
            and r[7] == "1100.00 W"
            for i, r in enumerate(post)
        ),
        "not idle",
    )
    rc = int((folder / "node_rcs.txt").read_text().split()[-1])
    check((auth["status"] == "success") == (rc == 0), "return code")
    result = dict(
        run=n,
        sha=sha,
        task_sha256=digest(source(task_path)),
        manifest_sha256=digest(manifest),
        receipt=auth,
        post_reset_mib=[0] * 8,
        node_rc=rc,
        table_eligible=False,
    )
    if rc:
        return result
    raw = folder / "artifacts/outputs"
    check(load(raw / "rank_exit.json") == dict(rc=[0] * 8, psm_left=[]), "rank exit")
    history = load(folder / "clock_recovery.json")["turns"][0]["scopes"][-1]
    journal = lines(raw / "clock.jsonl")
    commands = history["commands"]
    expanded = []
    last = [0] * 8
    for v in journal:
        targets = v["targets"]
        delta = [i for i in range(8) if last[i] != targets[i]]
        check(
            v["previous"] == last
            and v["changed"] == delta
            and v["clock_writes"] == len(delta)
            and v["lock_writes"] == sum(bool(targets[i]) for i in delta),
            "clock cardinality",
        )
        for i in delta:
            c = commands[len(expanded)]
            check(
                c[:2] == [i, targets[i]]
                and v["begin_ns"] <= c[2] <= c[3] <= v["end_ns"],
                "command pairing",
            )
            expanded.append(c)
        last = targets
    d = load(raw / "details.json")
    check(
        d["sha"] == sha
        and d["block"] == json.loads(source(b + "/block.json"))
        and d["error"] is None,
        "details",
    )
    check(
        last == [0] * 8
        and expanded == commands
        and len(commands) == d["actual_writes"]
        and d["actual_locks"] == sum(x[1] > 0 for x in commands),
        "actual writes",
    )
    result.update(
        guard_ms=guards(history),
        clock_writes=d["actual_writes"],
        lock_writes=d["actual_locks"],
        worker=d["block"]["worker"],
    )
    if (raw / "cal.jsonl").exists():
        cal = lines(raw / "cal.jsonl")
        check(cal[0]["nccl"] == d["block"]["video_nccl"], "communication mismatch")
        if cal[0]["kind"] == "header":
            commands = [
                r["writes"]
                for r in cal
                if r["kind"] == "window" and r["writes"] is not None
            ]
            for r in cal:
                if r["kind"] == "window" and r["writes"] is not None:
                    check(
                        r["writes"]["targets"] == [r["key"][-1]] * 8,
                        "video calibration target",
                    )
        else:
            commands = [r["receipt"] for r in cal if r["kind"] == "switch"]
        check(
            [q for q in commands if q["clock_writes"]]
            == [q for q in journal if q["clock_writes"]],
            "window/clock journal drift",
        )
        result.update(check_calibration(raw))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=int)
    print(json.dumps(main(p.parse_args().run), indent=2, allow_nan=False))
