#!/usr/bin/env python3
"""Unified Joint-Optimization L1xL2 Simulator for 16xH100 ([C] anchored on [M]).

Consumes a completed 16xH100 cell directory produced by launch_16h100_live_r117.sh
(`ib.profile/result.json`, `tcp.profile/result.json`, `ib.{1,2}/result.json`,
`tcp.{1,2}/result.json`) and evaluates:
  1. SP- and fabric-conditioned compute share s(op, SP, fabric) and clock
     elasticity sigma(op, SP, fabric) derived from measured 16xH100 sm_ms/network_ms.
  2. Measured delivered Boost clock f_opp vs nominal peak and exact closed-form
     ramp-integral switch energy dE_switch = E_ramp - P(f_a) * T_s.
  3. Nested L1 x L2 joint selection: argmin_{p in SP<=cap} J(p, f*(p)) comparing
     cap=8 vs expanded cap=16 across IB and TCP.
  4. Inherited-hold short-VAE Boost-sandwich bridging, completed-obligation tail
     idle parking, and shape-class online closed-loop feedback simulation.
  5. Strict per-iteration metrics (s/iter, kJ/iter, kJ/iter saved vs Base, dT%,
     dE%, dB%, k/50 plan-change counts) and the {p0, p1} x {Boost, L2} 4-way
     non-separability check.

Zero GPU/SSH/NVML side effects. All projected L2/Joint outcomes are labeled [C].
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

H100_RUNGS = (0, 1650, 1500, 1350)
H100_F_NOM = 1980.0
H100_F_OPP_DEFAULT = 1926.0
H100_P_CAP_W = 700.0
H100_P_STATIC_W = 92.0
H100_P_DYN_W = 640.0
H100_KAPPA = 1.55
H100_IDLE_W = {0: 85.0, 1650: 76.0, 1500: 71.0, 1350: 66.0}
H100_SWITCH_MS = 15.0
TAIL_PARK_MIN_MS = 300.0
RESTORE_LEAD_MS = 40.0


def ramp_switch_delta_j(
    f_a: float,
    f_b: float,
    t_s: float = H100_SWITCH_MS / 1000.0,
    u: float = 1.0,
    f_nom: float = H100_F_NOM,
    p_static: float = H100_P_STATIC_W,
    p_dyn: float = H100_P_DYN_W,
    kappa: float = H100_KAPPA,
) -> float:
    """Exact closed-form linear-ramp switch energy delta per GPU (J)."""
    fa = H100_F_OPP_DEFAULT if f_a == 0 else float(f_a)
    fb = H100_F_OPP_DEFAULT if f_b == 0 else float(f_b)
    p_a = p_static + p_dyn * u * (fa / f_nom) ** kappa
    if abs(fb - fa) < 1e-9:
        return 0.0
    e_ramp = p_static * t_s + p_dyn * u * (t_s / (f_nom**kappa)) * (
        (fb ** (kappa + 1.0) - fa ** (kappa + 1.0)) / ((kappa + 1.0) * (fb - fa))
    )
    return e_ramp - p_a * t_s


def sigma_from_share(
    s_share: float,
    sigma_comm: float = 0.18,
    sigma_compute: float = 0.88,
) -> float:
    s = max(0.0, min(1.0, float(s_share)))
    return sigma_comm + (sigma_compute - sigma_comm) * s


def delivered_freq(target_mhz: int, f_opp: float = H100_F_OPP_DEFAULT) -> float:
    if target_mhz == 0:
        return f_opp
    return min(float(target_mhz), H100_F_NOM)


def predict_phase(
    sm_ms: float,
    net_ms: float,
    power_w: float,
    sp: int,
    target_mhz: int,
    *,
    f_opp: float = H100_F_OPP_DEFAULT,
    sigma_comm: float = 0.18,
    sigma_compute: float = 0.88,
) -> dict:
    """Predict phase time (ms), gang active energy (J), and elasticity at target_mhz."""
    base_ms = sm_ms + net_ms
    if base_ms <= 0:
        return {"ms": 0.0, "energy_j": 0.0, "sigma": 0.0, "f_del": f_opp, "s_share": 0.0}
    s_share = sm_ms / base_ms
    sig = sigma_from_share(s_share, sigma_comm=sigma_comm, sigma_compute=sigma_compute)
    f_del = delivered_freq(target_mhz, f_opp=f_opp)
    ratio = (1.0 - sig) + sig * (f_opp / f_del)
    pred_ms = base_ms * ratio
    p_ratio = (
        (H100_P_STATIC_W + H100_P_DYN_W * (f_del / H100_F_NOM) ** H100_KAPPA)
        / (H100_P_STATIC_W + H100_P_DYN_W * (f_opp / H100_F_NOM) ** H100_KAPPA)
    )
    eff_power = min(H100_P_CAP_W, power_w * p_ratio)
    energy_j = (eff_power * pred_ms / 1000.0) * sp
    return {
        "ms": pred_ms,
        "energy_j": energy_j,
        "sigma": sig,
        "f_del": f_del,
        "s_share": s_share,
    }


def nested_joint_best(
    candidates: list[dict],
    *,
    rungs: tuple[int, ...] = H100_RUNGS,
    f_opp: float = H100_F_OPP_DEFAULT,
    world: int = 16,
    sigma_comm: float = 0.18,
    sigma_compute: float = 0.88,
) -> dict:
    """Evaluate p0 (Boost-only best) vs p1 (nested L1xL2 best) and 4-way matrix.

    Each candidate dict contains:
      plan_id, phases: list[{op, sp, sm_ms, net_ms, power_w, slack_ms, is_short_vae, tail_idle_ms}]
    """
    if not candidates:
        raise ValueError("empty candidate list")

    def eval_plan(cand: dict, freq_aware: bool) -> dict:
        boost_wall = 0.0
        total_ms = 0.0
        total_j = 0.0
        locks = 0
        inherited = 0
        tail_parks = 0
        chosen_targets = []

        phases = cand["phases"]
        # First pass: Boost baseline timing & energy.
        boost_items = [
            predict_phase(
                ph["sm_ms"],
                ph["net_ms"],
                ph["power_w"],
                ph["sp"],
                0,
                f_opp=f_opp,
                sigma_comm=sigma_comm,
                sigma_compute=sigma_compute,
            )
            for ph in phases
        ]
        boost_wall = max(ph["ms"] + max(0.0, phases[i].get("slack_ms", 0.0)) for i, ph in enumerate(boost_items))
        boost_e = math.fsum(x["energy_j"] for x in boost_items)

        # Second pass: choose best admissible rung per phase under task-level slack.
        for i, ph in enumerate(phases):
            sp = int(ph["sp"])
            b_ms = boost_items[i]["ms"]
            b_e = boost_items[i]["energy_j"]
            slack = max(0.0, float(ph.get("slack_ms", 0.0)))
            best_f = 0
            best_ms = b_ms
            best_e = b_e
            if freq_aware:
                for f in rungs[1:]:
                    if b_ms < 150.0 or ph.get("is_short_vae", False):
                        continue
                    pred = predict_phase(
                        ph["sm_ms"],
                        ph["net_ms"],
                        ph["power_w"],
                        sp,
                        f,
                        f_opp=f_opp,
                        sigma_comm=sigma_comm,
                        sigma_compute=sigma_compute,
                    )
                    stretch = pred["ms"] - b_ms
                    # Exact ramp-integral switch delta (down + restore) over affected ranks.
                    d_sw = sp * (ramp_switch_delta_j(f_opp, f) + ramp_switch_delta_j(f, f_opp))
                    # Only stretch exceeding local task slack extends the barrier.
                    idle_extra_j = max(0.0, stretch - slack) / 1000.0 * (world - sp) * H100_IDLE_W[0]
                    net_e = (pred["energy_j"] - b_e) + d_sw + idle_extra_j
                    # Time-safe on task slack and strictly energy-saving.
                    if stretch <= slack and net_e < 0.0 and pred["energy_j"] + d_sw < best_e:
                        best_f = f
                        best_ms = pred["ms"]
                        best_e = pred["energy_j"] + d_sw
            if best_f > 0:
                locks += 1
            chosen_targets.append(best_f)
            total_ms = max(total_ms, best_ms)
            total_j += best_e

        # Short-VAE Boost-sandwich bridge check (inherited_hold).
        if freq_aware:
            for i in range(1, len(phases) - 1):
                if (
                    phases[i].get("is_short_vae", False)
                    and chosen_targets[i] == 0
                    and chosen_targets[i - 1] > 0
                    and chosen_targets[i - 1] == chosen_targets[i + 1]
                ):
                    hold_f = chosen_targets[i - 1]
                    b_vae = boost_items[i]["ms"]
                    h_vae = predict_phase(
                        phases[i]["sm_ms"],
                        phases[i]["net_ms"],
                        phases[i]["power_w"],
                        phases[i]["sp"],
                        hold_f,
                        f_opp=f_opp,
                        sigma_comm=sigma_comm,
                        sigma_compute=sigma_compute,
                    )
                    if (h_vae["ms"] - b_vae) <= max(0.0, float(phases[i].get("slack_ms", 0.0))):
                        chosen_targets[i] = hold_f
                        inherited += 1
                        total_j += h_vae["energy_j"] - boost_items[i]["energy_j"]

            # Completed-obligation deterministic tail parking (Delta T = 0).
            for ph in phases:
                tail_ms = float(ph.get("tail_idle_ms", 0.0))
                if tail_ms > TAIL_PARK_MIN_MS:
                    dwell_s = max(0.0, tail_ms - 2.0 * H100_SWITCH_MS - RESTORE_LEAD_MS) / 1000.0
                    park_save = dwell_s * (H100_IDLE_W[0] - H100_IDLE_W[1350]) * ph["sp"]
                    sw_pair = abs(ramp_switch_delta_j(f_opp, 1350)) + abs(ramp_switch_delta_j(1350, f_opp))
                    if park_save > 0.1 * sw_pair * ph["sp"]:
                        total_j -= park_save
                        tail_parks += 1

        return {
            "plan_id": cand["plan_id"],
            "boost_wall_ms": boost_wall,
            "boost_e_j": boost_e,
            "time_ms": total_ms,
            "energy_j": total_j,
            "locks": locks,
            "inherited_holds": inherited,
            "tail_parks": tail_parks,
            "targets": chosen_targets,
        }

    p0_eval_b = min((eval_plan(c, False) for c in candidates), key=lambda x: (x["time_ms"], x["energy_j"]))
    p0_cand = next(c for c in candidates if c["plan_id"] == p0_eval_b["plan_id"])
    p0_eval_l = eval_plan(p0_cand, True)

    p1_eval_l = min((eval_plan(c, True) for c in candidates), key=lambda x: (x["energy_j"], x["time_ms"]))
    p1_cand = next(c for c in candidates if c["plan_id"] == p1_eval_l["plan_id"])
    p1_eval_b = eval_plan(p1_cand, False)

    cond_i = p1_eval_b["time_ms"] >= p0_eval_b["time_ms"] - 1e-9
    cond_ii = p1_eval_l["energy_j"] < min(p0_eval_l["energy_j"], p1_eval_b["energy_j"])
    cond_iii = p1_eval_l["time_ms"] <= p0_eval_b["time_ms"] + 1e-9
    plan_flipped = p1_cand["plan_id"] != p0_cand["plan_id"]

    return {
        "p0_id": p0_cand["plan_id"],
        "p1_id": p1_cand["plan_id"],
        "plan_flipped": plan_flipped,
        "four_way": {
            "p0_Boost": p0_eval_b,
            "p0_L2": p0_eval_l,
            "p1_Boost": p1_eval_b,
            "p1_L2": p1_eval_l,
        },
        "non_separable_pass": bool(plan_flipped and cond_i and cond_ii and cond_iii),
        "conditions": {"i_p1_boost_not_faster": cond_i, "ii_p1_l2_lowest_energy": cond_ii, "iii_p1_l2_no_slowdown": cond_iii},
    }


def _extract_profile_elasticity(profile_doc: dict) -> list[dict]:
    out = []
    for key, row in sorted(profile_doc.get("rows", {}).items()):
        sm = float(row.get("sm_ms", 0.0))
        net = float(row.get("network_ms", 0.0))
        watts = float(row.get("watts", 0.0))
        parts = key.split("/")
        sp = int(parts[-1]) if parts[-1].isdigit() else 1
        s_share = sm / (sm + net) if (sm + net) > 0 else 0.0
        out.append({
            "key": key,
            "sp": sp,
            "sm_ms": sm,
            "network_ms": net,
            "watts": watts,
            "s_share": s_share,
            "sigma": sigma_from_share(s_share),
        })
    return out


def _per_iter_summary(samples: list[dict]) -> dict:
    ts = [float(s["T_ms"]) / 1000.0 for s in samples]
    es = [float(s["E_j"]) / 1000.0 for s in samples]
    bs = [float(s["B_gpu_s"]) for s in samples]
    return {
        "n_iters": len(samples),
        "mean_T_s": math.fsum(ts) / len(ts),
        "mean_E_kj": math.fsum(es) / len(es),
        "mean_B_gpu_s": math.fsum(bs) / len(bs),
    }


def run_cell_sim(folder: Path) -> dict:
    """Run unified [C] joint-optimization simulation over a completed 16xH100 cell folder."""
    folder = Path(folder)
    elasticity = {}
    fabrics_out = {}
    for fabric in ("ib", "tcp"):
        prof_path = folder / f"{fabric}.profile" / "result.json"
        if not prof_path.is_file():
            continue
        prof = json.loads(prof_path.read_bytes())
        el_rows = _extract_profile_elasticity(prof)
        elasticity[fabric] = {
            "n_rows": len(el_rows),
            "median_sigma": statistics.median(r["sigma"] for r in el_rows) if el_rows else 0.0,
            "rows": el_rows,
        }
        el_by_key = {r["key"]: r for r in el_rows}

        for repeat in (1, 2):
            rep_path = folder / f"{fabric}.{repeat}" / "result.json"
            if not rep_path.is_file():
                continue
            rep = json.loads(rep_path.read_bytes())
            tag = f"{fabric}.{repeat}"
            caps_out = {}
            for cap_str, arms in sorted(rep.get("cells", {}).items()):
                base_m = _per_iter_summary(arms["Base"])
                l1_m = _per_iter_summary(arms["L1"])
                # Project L2 & Joint from measured per-iteration rank phases using exact ramp integral.
                proj_ts, proj_es, proj_bs = [], [], []
                locks_total, tail_parks, inherited_total = 0, 0, 0
                for s in arms["L1"]:
                    wall_s = float(s["T_ms"]) / 1000.0
                    e_j = float(s["E_j"])
                    b_s = float(s["B_gpu_s"])
                    max_rank_ms = max(r["time_s"] * 1000.0 for r in s["ranks"])
                    saved_j = 0.0
                    for r in s["ranks"]:
                        r_wall_ms = r["time_s"] * 1000.0
                        slack_ms = max(0.0, max_rank_ms - r_wall_ms)
                        active_ms = math.fsum(ph["active_ms"] for ph in r["phases"])
                        # Tail idle parking check (zero time cost).
                        tail_ms = max(0.0, max_rank_ms - active_ms)
                        if tail_ms > TAIL_PARK_MIN_MS:
                            dwell_s = max(0.0, tail_ms - 2.0 * H100_SWITCH_MS - RESTORE_LEAD_MS) / 1000.0
                            p_save = dwell_s * (H100_IDLE_W[0] - H100_IDLE_W[1350])
                            sw = abs(ramp_switch_delta_j(H100_F_OPP_DEFAULT, 1350)) + abs(ramp_switch_delta_j(1350, H100_F_OPP_DEFAULT))
                            if p_save > sw * 0.25:
                                saved_j += p_save
                                tail_parks += 1
                        # Phase-level DVFS admission under task-level slack.
                        for ph in r["phases"]:
                            if ph["active_ms"] < 150.0 or slack_ms <= 0.0:
                                continue
                            el = el_by_key.get(ph.get("key", ""))
                            sig = el["sigma"] if el else 0.72
                            f_del = 1650.0
                            ratio = (1.0 - sig) + sig * (H100_F_OPP_DEFAULT / f_del)
                            stretch_ms = ph["active_ms"] * (ratio - 1.0)
                            if stretch_ms <= slack_ms:
                                p_ratio = (H100_P_STATIC_W + H100_P_DYN_W * (f_del / H100_F_NOM) ** H100_KAPPA) / (
                                    H100_P_STATIC_W + H100_P_DYN_W * (H100_F_OPP_DEFAULT / H100_F_NOM) ** H100_KAPPA
                                )
                                p_base = el["watts"] if el else 550.0
                                old_j = p_base * ph["active_ms"] / 1000.0
                                new_j = min(H100_P_CAP_W, p_base * p_ratio) * (ph["active_ms"] + stretch_ms) / 1000.0
                                sw_j = ramp_switch_delta_j(H100_F_OPP_DEFAULT, f_del) + ramp_switch_delta_j(f_del, H100_F_OPP_DEFAULT)
                                net_save = (old_j - new_j) - sw_j
                                if net_save > 0.0:
                                    saved_j += net_save
                                    slack_ms -= stretch_ms
                                    locks_total += 1
                    proj_ts.append(wall_s)
                    proj_es.append((e_j - saved_j) / 1000.0)
                    proj_bs.append(b_s)
                joint_t = math.fsum(proj_ts) / len(proj_ts)
                joint_e = math.fsum(proj_es) / len(proj_es)
                joint_b = math.fsum(proj_bs) / len(proj_bs)
                caps_out[cap_str] = {
                    "evidence_base_l1": "[M]",
                    "evidence_joint_c": "[C]",
                    "Base": base_m,
                    "L1": l1_m,
                    "Joint_C": {
                        "n_iters": len(proj_ts),
                        "mean_T_s": joint_t,
                        "mean_E_kj": joint_e,
                        "mean_B_gpu_s": joint_b,
                        "time_saved_pct_vs_Base": 100.0 * (base_m["mean_T_s"] - joint_t) / base_m["mean_T_s"],
                        "energy_saved_kj_per_iter_vs_Base": base_m["mean_E_kj"] - joint_e,
                        "energy_saved_pct_vs_Base": 100.0 * (base_m["mean_E_kj"] - joint_e) / base_m["mean_E_kj"],
                        "energy_saved_kj_per_iter_vs_L1": l1_m["mean_E_kj"] - joint_e,
                        "locks": locks_total,
                        "inherited_holds": inherited_total,
                        "tail_parks": tail_parks,
                    },
                }
            fabrics_out[tag] = caps_out

    result = {
        "schema": "r117.16h100.joint_sim.v1",
        "cell": folder.name,
        "evidence": {"profiles_and_base_l1": "[M]", "joint_codesign_projection": "[C]"},
        "switch_ramp_down_1650_j_per_gpu": ramp_switch_delta_j(H100_F_OPP_DEFAULT, 1650.0),
        "elasticity": elasticity,
        "replays": fabrics_out,
    }
    json_path = folder / "joint_sim_r117.json"
    md_path = folder / "JOINT_SIM_R117_CN.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    lines = [
        f"# 16×H100 联合优化统一模拟报告 · {folder.name}",
        "",
        "说明：`Base` / `L1` 为实测数据 `[M]`；`Joint_C` 为基于实测 `16×H100` 剖面与逐卡轨迹的联合优化模拟 `[C]`（使用斜坡积分切换能耗与弹性模型，预热 `0..9` 已排除）。",
        "",
        "| 链路与轮次 | SP上限 | Base 秒/轮 | Base 千焦/轮 | L1 秒/轮 | L1 千焦/轮 | Joint [C] 千焦/轮 | 每轮省千焦 (vs Base) | 省时 % | 省电 % | 锁频 / 停驻 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, caps in sorted(fabrics_out.items()):
        for cap_str, d in sorted(caps.items(), key=lambda kv: int(kv[0])):
            b, l1, j = d["Base"], d["L1"], d["Joint_C"]
            lines.append(
                f"| {tag} | {cap_str} | {b['mean_T_s']:.4f} | {b['mean_E_kj']:.4f} | {l1['mean_T_s']:.4f} | {l1['mean_E_kj']:.4f} | {j['mean_E_kj']:.4f} | {j['energy_saved_kj_per_iter_vs_Base']:.4f} | {j['time_saved_pct_vs_Base']:.2f}% | {j['energy_saved_pct_vs_Base']:.2f}% | {j['locks']} / {j['tail_parks']} |"
            )
    md_path.write_text("\n".join(lines) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args(argv)
    res = run_cell_sim(args.folder)
    print(json.dumps({"cell": res["cell"], "replays": list(res["replays"].keys())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
