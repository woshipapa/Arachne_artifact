"""Standalone R115 switch protocol. Default is dry-run. JSON on stdout only.

Live mode requires an explicit calibrated profile JSON (platform, clock, sigma,
source_sha256, u, T_s), unrestricted local boards starting unlocked and a fixed
saturated GEMM load. Use only with a profile for that load. Timing is nominal.
"""

import argparse
import json
import time
from collections import defaultdict
from hashlib import sha256
from statistics import mean

from unified_admission_r115 import (
    delivered_mhz,
    positive,
    power_w,
    ramp_switch_energy_j,
    require,
    retain_conservative,
    trapezoid_switch_energy_j,
    validate_calibration,
)


def schedule(world_size):
    require(world_size in (8, 16), "world size")
    phases = []

    def add(k, length, direction, base):
        phases.append(
            dict(
                k=k,
                phase_s=length,
                dir=direction,
                base=base,
                target=base if direction == "sham" else ("low" if direction == "down" else "boost"),
            )
        )

    for k in (1, 2, 4, 8, 16):
        if k > world_size:
            continue
        for i in range(10):
            if i % 2 == 0:
                add(k, 1.5, "sham", "boost")
            add(k, 1.5, "down", "boost")
            if i % 2:
                add(k, 1.5, "sham", "low")
            add(k, 1.5, "unlock", "low")
    for length in (0.5, 6.0):
        for _ in range(10):
            add(world_size, length, "down", "boost")
            add(world_size, length, "unlock", "low")
    return phases


def settled(samples, target):
    """Elapsed from ACK to second adjacent in-band sample."""
    last = None
    for elapsed, f in samples:
        if abs(f - target) <= 15:
            if last is not None and elapsed - last >= 0.020 - 1e-9:
                return elapsed
            if last is None:
                last = elapsed
        else:
            last = None
    raise ValueError("no two target samples")


def fixture():
    clock = dict(
        f_nom=1980,
        f_min=345,
        f_step=15,
        ladder=[0, 1650, 1500, 1350],
        f_opp=dict(x_hi=1926, x_lo=1958),
        theta=0.62,
        kappa=1.55,
        gamma_u=0.85,
        P_cap_w=700,
        P_static_w=92,
        P_dyn_w=640,
        lock_modes_observed=["UNLOCKED", "BAND"],
    )
    return dict(
        clock=clock,
        u=1,
        T_s=0.015,
        platform="SYNTHETIC",
        sigma={},
        source_sha256=sha256(json.dumps(clock, sort_keys=True).encode()).hexdigest(),
    )


def prices(cfg):
    c = cfg["clock"]
    return dict(
        boost=delivered_mhz(0, "UNLOCKED", cfg["u"], c),
        low=delivered_mhz(c["ladder"][1], "BAND", cfg["u"], c),
    )


def simulate(plan, cfg):
    """Synthetic counters from the trapezoid, evaluated by the exact integral."""
    f = prices(cfg)
    for phase in plan:
        a, b = f[phase["base"]], f[phase["target"]]
        k = phase["k"]
        delta = k * trapezoid_switch_energy_j(a, b, cfg["T_s"], cfg["u"], cfg["clock"])
        baseline = (
            k * power_w(a, cfg["u"], cfg["clock"])
            + (cfg["world_size"] - k) * power_w(f["boost"], cfg["u"], cfg["clock"])
        ) * phase["phase_s"]
        yield dict(
            phase,
            settle_s=settled([(0.02, b), (0.04, b)], b),
            exposed_s=0.002,
            window_J=baseline + delta,
        )


def live(plan, cfg):
    """Deferred dependencies. Local all-visible NVIDIA devices, one writer per rank."""
    from concurrent.futures import ThreadPoolExecutor

    import pynvml as nv
    import torch

    n = cfg["world_size"]
    require(torch.cuda.device_count() == n, "visible world mismatch")
    nv.nvmlInit()
    try:
        handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(n)]
        require(nv.nvmlDeviceGetCount() == n, "requires exclusive full node")
        cfg["nvml_driver"] = str(nv.nvmlSystemGetDriverVersion())
        arrays = []
        for i in range(n):
            a = torch.randn((4096, 4096), device=f"cuda:{i}", dtype=torch.float16)
            arrays.append((a, torch.empty_like(a)))

        def load():
            for a, b in arrays:
                torch.mm(a, a, out=b)
            for a, _ in arrays:
                torch.cuda.synchronize(a.device)

        def energy():
            return sum(nv.nvmlDeviceGetTotalEnergyConsumption(h) for h in handles) / 1000

        def write(i):
            h = handles[i]
            if phase["target"] == "low":
                target = cfg["clock"]["ladder"][1]
                nv.nvmlDeviceSetGpuLockedClocks(h, target, target)
            else:
                nv.nvmlDeviceResetGpuLockedClocks(h)

        def mhz(h):
            return nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)

        clocks = prices(cfg)
        with ThreadPoolExecutor(n) as pool:
            try:
                end = time.monotonic() + 2
                while time.monotonic() < end:
                    load()
                for phase in plan:
                    group = handles[: phase["k"]]
                    require(
                        all(abs(mhz(h) - clocks[phase["base"]]) <= 15 for h in group), "unsettled start"
                    )
                    e0 = energy()
                    start = time.monotonic()
                    # The ACK wait is deliberately blocking here: this calibration
                    # places the full service time on the critical path.
                    list(pool.map(write, range(len(group))))
                    ack = time.monotonic()
                    target = clocks[phase["target"]]
                    samples = []
                    poll = ack
                    settle = None
                    while time.monotonic() - start < phase["phase_s"]:
                        load()
                        now = time.monotonic()
                        if settle is None and now >= poll:
                            worst = max(abs(mhz(h) - target) for h in group)
                            samples.append((now - ack, target + worst))
                            poll = now + 0.020
                            if len(samples) >= 2 and all(
                                abs(f - target) <= 15 for _, f in samples[-2:]
                            ):
                                settle = settled(samples, target)
                    require(settle is not None, "settle timeout")
                    yield dict(phase, settle_s=settle, exposed_s=ack - start, window_J=energy() - e0)
            finally:
                results = [pool.submit(nv.nvmlDeviceResetGpuLockedClocks, h) for h in handles]
                for result in results:
                    result.result()
    finally:
        nv.nvmlShutdown()


def summarize(records, cfg):
    f = prices(cfg)
    buckets = defaultdict(list)
    for r in records:
        buckets[r["k"], r["phase_s"], r["dir"], r["base"]].append(r)
    table = []
    spots = []
    checks = []
    for (k, length, direction, base), rows in buckets.items():
        if direction == "sham":
            continue
        row = dict(
            k=k,
            dir=direction,
            n=len(rows),
            phase_s=length,
            settle_s=mean(r["settle_s"] for r in rows),
            exposed_s=mean(r["exposed_s"] for r in rows),
            window_J=mean(r["window_J"] for r in rows),
        )
        if length != 1.5:
            require(len(rows) == 10 and k == cfg["world_size"], "incomplete spot")
            row["phase_over_settle"] = length / positive(row["settle_s"])
            spots.append(row)
            continue
        sham = buckets[k, length, "sham", base]
        require(len(sham) == 5 and len(rows) == 10, "incomplete mask")
        row.update(sham_J=mean(r["window_J"] for r in sham), n_sham=len(sham))
        row["group_J"] = row["window_J"] - row["sham_J"]
        table.append(row)
        args = (f[base], f[rows[0]["target"]], cfg["T_s"], cfg["u"], cfg["clock"])
        exact = k * ramp_switch_energy_j(*args)
        # Section 2.1 quotes the signed increment. Section 2.3 compares
        # against total ramp energy. Preserve both quantities explicitly.
        total = exact + k * cfg["T_s"] * power_w(f[base], cfg["u"], cfg["clock"])
        keep = retain_conservative(row["group_J"], total)
        checks.append(
            dict(
                k=k,
                dir=direction,
                ramp_integral_J=exact,
                E_ramp_J=total,
                trapezoid_J=k * trapezoid_switch_energy_j(*args),
                measured_group_J=row["group_J"],
                ratio=row["group_J"] / exact if exact else None,
                rule="KEEP" if keep else "PASS",
                conservative_retained=keep,
            )
        )
    expected = {k for k in (1, 2, 4, 8, 16) if k <= cfg["world_size"]}
    require(
        {(r["k"], r["dir"]) for r in table} == {(k, d) for k in expected for d in ("down", "unlock")}
        and len(spots) == 4,
        "missing direction or width",
    )
    worst = max(
        checks,
        key=lambda x: (x["conservative_retained"], x["measured_group_J"] - 2 * abs(x["E_ramp_J"])),
    )
    return dict(
        schema="clockstrider.calibration.v1",
        protocol={
            "settle": "ACK to second in-band sample, 20 ms apart, ±15 MHz",
            "energy": "whole-world window minus same-mask, same-start sham",
            "safety": "group_J > 2 * abs(E_ramp_J); ramp_integral_J is signed delta",
            "spot": "paired down/unlock, raw window energies only",
        },
        switch_table=table,
        switch_safety=dict(worst, checks=checks),
        theta_spot_checks=spots,
        **{
            k: cfg[k]
            for k in (
                "platform",
                "clock",
                "source_sha256",
                "nvml_driver",
                "sigma",
                "world_size",
                "u",
                "T_s",
            )
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--simulate", action="store_true")
    modes.add_argument("--live-profile", type=argparse.FileType("r"))
    parser.add_argument("--world-size", "--world_size", type=int, choices=(8, 16), default=8)
    args = parser.parse_args()
    plan = schedule(args.world_size)
    duration = sum(row["phase_s"] for row in plan)
    cfg = json.load(args.live_profile) if args.live_profile else fixture()
    cfg.update(world_size=args.world_size, nvml_driver="SIMULATION")
    positive(cfg["T_s"])
    require(cfg["T_s"] < 0.5, "ramp longer than shortest phase")
    require(prices(cfg)["boost"] > prices(cfg)["low"], "expected down transition")
    preview = summarize(simulate(plan, cfg), cfg)
    validate_calibration(preview)
    if args.live_profile:
        result = summarize(live(plan, cfg), cfg)
        validate_calibration(result)
        result["evidence"] = "live"
    elif args.simulate:
        result = dict(preview, evidence="[C] synthetic CPU self-test")
    else:
        result = dict(
            schedule=plan,
            evidence="dry-run",
            schema=preview["schema"],
            schema_check="synthetic preview",
        )
    result.update(
        schema_ok=True,
        estimated_minutes=duration / 60,
        phase_seconds=duration,
        world_size=args.world_size,
    )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
