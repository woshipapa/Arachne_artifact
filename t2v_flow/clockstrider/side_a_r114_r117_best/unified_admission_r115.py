"""R115 CPU admission primitives. Times in seconds unless suffixed, clocks in MHz."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from graphlib import TopologicalSorter
from math import ceil, expm1, isfinite, log1p
from statistics import mean


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def number(x, minimum=None):
    require(
        type(x) in (float, int) and isfinite(x) and (minimum is None or x >= minimum),
        f"invalid number: {x!r}",
    )
    return x


def positive(x):
    require(number(x) > 0, "expected positive number")
    return x


def fraction(x):
    require(number(x, 0) <= 1, "expected fraction")
    return x


def power_w(f, u, profile):
    p = profile
    return number(p["P_static_w"], 0) + positive(p["P_dyn_w"]) * fraction(u) ** positive(
        p["gamma_u"]
    ) * (positive(f) / positive(p["f_nom"])) ** positive(p["kappa"])


def delivered_mhz(f_req, mode, u, profile):
    positive(fraction(u))
    nom = positive(profile["f_nom"])
    if mode in ("UNLOCKED", "FLOOR"):
        anchor = profile["f_opp"]
        if isinstance(anchor, dict):
            anchor = anchor[profile.get("shape", "x_hi")]
        opp = positive(anchor(u) if callable(anchor) else anchor)
        if mode == "UNLOCKED":
            require(number(f_req) == 0, "unlock requires zero request")
            return opp
        require(positive(f_req) <= nom, "empty floor interval")
        return min(nom, max(f_req, opp))
    require(mode == "BAND", "unknown clock mode")
    f = min(positive(f_req), nom)
    ratio = positive(profile["P_cap_w"]) / power_w(f, u, profile)
    return f * min(1, ratio ** number(profile["theta"], 0))


def stretch_ratio(f_nom, f_opp, rung):
    """Ratio of *incremental* stretches. The common nonzero sigma cancels."""
    require(positive(rung) < positive(f_opp) and positive(f_nom) > rung, "no stretch")
    return (f_nom - rung) / (f_opp - rung)


def ramp_switch_energy_j(f_a, f_b, T_s, u, profile):
    """Per-rank signed increment over staying at f_a. Stable near equal rungs."""
    positive(f_a)
    positive(f_b)
    number(T_s, 0)
    start = power_w(f_a, u, profile)
    x = (f_b - f_a) / f_a
    if x == 0 or not T_s:
        return 0.0
    kappa = profile["kappa"]
    if abs(x) * (1 + kappa) < 1e-5:
        increment = kappa * x * (0.5 + (kappa - 1) * x / 6)
    else:
        increment = expm1((kappa + 1) * log1p(x)) / ((kappa + 1) * x) - 1
    return T_s * (start - profile["P_static_w"]) * increment


def trapezoid_switch_energy_j(f_a, f_b, T_s, u, profile):
    return number(T_s, 0) * (power_w(f_b, u, profile) - power_w(f_a, u, profile)) / 2


def retain_conservative(measured_group_J, E_ramp):
    return number(measured_group_J) > 2 * abs(number(E_ramp))


def sigma_op_sp(sigma_comm, sigma_compute, s_compute_share):
    return number(sigma_comm) + (number(sigma_compute) - sigma_comm) * fraction(s_compute_share)


def loso_gate(mae_loso_pp, mae_const_pp):
    return number(mae_loso_pp, 0) <= min(6.0, number(mae_const_pp, 0) - 2.0)


def fit_loso(rows):
    """Rows are (SP, analytic share, delivered clock ratio minus one, stretch fraction).
    Least squares on stretch. Hold out *all* rows of one width together.
    None for missing anchors avoids manufacturing a synthetic constant.
    """
    rows = list(rows)
    widths = sorted({sp for sp, *_ in rows})
    for sp, share, x, y in rows:
        positive(sp)
        if share is not None:
            fraction(share)
        positive(x)
        number(y)

    def fit(train):
        weight = sum(x * x for _, _, x, _ in train)
        sigma_bar = sum(x * y for _, _, x, y in train) / weight
        if any(s is None for _, s, _, _ in train):
            return sigma_bar, None
        center = sum(s * x * x for _, s, x, _ in train) / weight
        variance = sum(x * x * (s - center) ** 2 for _, s, x, _ in train)
        if variance <= 1e-14 * weight:
            return sigma_bar, None
        slope = sum((s - center) * x * y for _, s, x, y in train) / variance
        return sigma_bar, (sigma_bar - center * slope, sigma_bar + (1 - center) * slope)

    result = dict(
        gate="FALLBACK_CONST",
        sp_anchors=widths,
        n=len(rows),
        sigma_bar=None,
        loso_mae_pp=None,
        loso_mae_pp_const=None,
    )
    if not rows:
        return dict(result, reason="no matched anchors")
    result["sigma_bar"], params = fit(rows)
    if len(widths) < 3 or params is None:
        return dict(result, reason="need three widths and identifiable compute shares")
    errors, baseline = [], []
    for sp in widths:
        bar, pair = fit([r for r in rows if r[0] != sp])
        if pair is None:
            return dict(result, reason="singular held-out fold")
        for width, s, x, y in rows:
            if width == sp:
                errors.append(abs(y - x * sigma_op_sp(*pair, s)) * 100)
                baseline.append(abs(y - x * bar) * 100)
    result.update(loso_mae_pp=mean(errors), loso_mae_pp_const=mean(baseline))
    if loso_gate(mean(errors), mean(baseline)):
        result.update(gate="ACCEPT", sigma_comm=params[0], sigma_compute=params[1])
    else:
        result["reason"] = "LOSO gate failed"
    return result


def inherited_hold(prev_mhz, current_mhz, next_mhz, predicted_s, exposed_s, settle_s, delta_path_s):
    return (
        positive(predicted_s) < number(exposed_s, 0) + number(settle_s, 0)
        and number(prev_mhz, 0) > 0
        and prev_mhz == next_mhz
        and current_mhz == 0
        and number(delta_path_s) <= 0
    )


def tail_park(completed, delta_s, settle_s, exposed_s, park_j, restore_j):
    return (
        completed is True
        and number(delta_s, 0) > 2 * (number(settle_s, 0) + number(exposed_s, 0))
        and number(park_j) + number(restore_j) < 0
    )


def pre_unlock(predicted_phase_ms, lock_service_ms, pre_unlock_lead_ms):
    return 5 * positive(predicted_phase_ms) >= 11 * (
        number(lock_service_ms, 0) + number(pre_unlock_lead_ms, 0)
    )


def critical(task, path_slack, terminal=False, gang=(), critical_ranks=()):
    return number(path_slack[task]) <= 0 or (terminal and bool(set(gang).intersection(critical_ranks)))


def predicted_boost_wall(dag, estimates):
    """DAG maps task name to predecessor names. Durations include any edge charges."""
    finish = {}
    for task in TopologicalSorter(dag).static_order():
        finish[task] = positive(estimates[task]) + max((finish[t] for t in dag[task]), default=0.0)
    return positive(max(finish.values(), default=0.0))


@dataclass
class Evidence:
    streak: int = 0


@dataclass
class Safety:
    mode: str = "NORMAL"
    strikes: int = 0
    cooldown: int = 0
    failures: int = 0
    steps: int = 0


class ShapeClassController:
    """One cell. observe takes one sample per safety key per iteration.
    targets takes task estimates in per-rank sequence order, returns task -> MHz.
    Durations and slack use seconds. next_rung is an already priced candidate.
    """

    def __init__(self, initial_errors=(), q=0.95, epsilon_floor=0.005, alpha=0.2):
        self.q = positive(fraction(q))
        self.alpha = positive(fraction(alpha))
        self.epsilon_floor = number(epsilon_floor, 0)
        self.state = defaultdict(Evidence)
        self.safety = defaultdict(Safety)
        self.initial_errors = initial_errors
        self.boost_errors = {}
        self.bounds = {}
        self.ema = None
        self.counts = Counter(
            dict.fromkeys(
                (
                    "iterations",
                    "feedback_evals",
                    "step_downs",
                    "rollbacks_or_vetoes",
                    "applied_step_downs",
                    "applied_vetoes",
                    "inherited_holds",
                    "tail_parks",
                    "gated",
                ),
                0,
            )
        )
        self.reasons = Counter()

    @staticmethod
    def keys(task):
        phase = tuple(task["phase_key"])
        require(
            phase and task["gang"] and len(set(task["gang"])) == len(task["gang"]),
            "empty phase or invalid gang",
        )
        number(task["rung"], 0)
        safety = (phase, tuple(sorted(task["gang"])))
        return (*safety, task["rung"]), safety, (phase[0], phase[-1], task["rung"])

    def _quantile(self, errors):
        values = sorted(abs(number(e)) for e in errors)
        require(values, "missing calibration residuals")
        return values[min(len(values), ceil((len(values) + 1) * self.q)) - 1]

    def reserve(self, key, predicted_s, exposed_s):
        if key not in self.bounds:
            initial = self.initial_errors
            self.boost_errors[key] = list(initial[key] if isinstance(initial, dict) else initial)
            self.bounds[key] = self._quantile(self.boost_errors[key])
        return max(number(exposed_s, 0), self.bounds[key] * positive(predicted_s))

    def observe(self, dag, sample):
        key, safety, pool = self.keys(sample)
        state = self.state[key]
        guard = self.safety[safety]
        ratio = positive(sample["wall"]) / predicted_boost_wall(dag, sample["boost_durations"])
        overshoot = self.ema is not None and ratio > self.ema + max(
            self.epsilon_floor, 0.005 * self.ema
        )
        boost = sample["rung"] == 0
        if boost and not overshoot and not sample.get("severe_wait", False):
            self.ema = ratio if self.ema is None else self.ema + self.alpha * (ratio - self.ema)
        failed = overshoot or sample.get("severe_wait", False)
        if guard.mode == "NORMAL" and boost and not failed:
            guard.steps = 0
        if guard.mode == "BACKOFF":
            if boost and not failed:
                guard.cooldown -= 1
                if guard.cooldown == 0:
                    guard.mode = "PROBE"
        elif guard.mode != "PERMANENT_BOOST" and (guard.mode != "PROBE" or not boost):
            guard.failures = guard.failures + 1 if failed else 0
            state.streak = 0 if failed else state.streak + 1
            if guard.failures >= 2 or (guard.mode == "PROBE" and failed):
                guard.strikes += 1
                guard.mode = "PERMANENT_BOOST" if guard.strikes >= 2 else "BACKOFF"
                guard.cooldown = 3 if guard.mode == "BACKOFF" else 0
                guard.failures = 0
                for other, ev in self.state.items():
                    if other[:2] == safety:
                        ev.streak = 0
                for group in list(self.bounds):
                    if group[:2] == pool[:2]:
                        del self.bounds[group]
                        del self.boost_errors[group]
            elif not failed:
                guard.mode = "NORMAL"
                if "observed_stretch" in sample:
                    self.reserve(pool, 1, 0)
                    errors = self.boost_errors[pool]
                    errors.append(
                        abs(number(sample["observed_stretch"]) - number(sample["predicted_stretch"]))
                    )
                    self.bounds[pool] = min(self.bounds[pool], self._quantile(errors))
        self.counts["iterations"] += 1
        return dict(
            residual=ratio,
            overshoot=overshoot,
            mode=guard.mode,
            strikes=guard.strikes,
            cooldown=guard.cooldown,
            streak=state.streak,
        )

    def _decision(self, t):
        key, safety, pool = self.keys(t)
        guard = self.safety[safety]
        ev = self.state[key]
        if guard.mode in ("BACKOFF", "PERMANENT_BOOST"):
            return 0, guard.mode
        if critical(
            t["name"], t["path_slack"], t.get("terminal", False), t["gang"], t.get("critical_ranks", ())
        ):
            return 0, "critical"
        if not self.initial_errors or (
            isinstance(self.initial_errors, dict) and not self.initial_errors.get(pool)
        ):
            return 0, "uncalibrated"
        if t["path_slack"][t["name"]] < self.reserve(pool, t["predicted_s"], t["exposed_s"]):
            return 0, "reserve"
        if t.get("pre_unlock") and not pre_unlock(
            t["predicted_s"] * 1000, t["lock_service_ms"], t["pre_unlock_lead_ms"]
        ):
            return 0, "dwell"
        group_delta = number(t["delta_group_j"])
        if t.get("conservative_retained"):
            group_delta = number(t["conservative_delta_group_j"])
        if number(t["delta_path_s"]) > 0 or group_delta >= 0:
            return 0, "path_or_energy"
        if guard.mode == "PROBE":
            return positive(t["probe_rung"]), "probe"
        if guard.failures:
            return t["rung"], "confirm_failure"
        if ev.streak < 2 or guard.steps >= 2 or not t.get("next_rung"):
            return t["rung"], "hold"
        require(0 < t["next_rung"] < t["rung"] or (t["rung"] == 0 and t["next_rung"] > 0), "bad rung")
        guard.steps += 1
        ev.streak = 0
        return t["next_rung"], "step_down"

    def targets(self, dag, estimates):
        decisions = {}
        order = list(TopologicalSorter(dag).static_order())
        last = {}
        following = {}
        # A topological order alone cannot establish a per-rank sandwich.
        ancestors = {}
        for name in order:
            ancestors[name] = set(dag[name])
            for parent in dag[name]:
                ancestors[name].update(ancestors[parent])
            t = estimates[name]
            decisions[name] = self._decision(dict(t, name=name))
            for rank in t["gang"]:
                if rank in last:
                    following[last[rank], rank] = name
                last[rank] = name
        last.clear()
        for name in order:
            t = estimates[name]
            mhz, reason = decisions[name]
            if (
                not mhz
                and t["rung"] == 0
                and reason in ("hold", "reserve", "critical", "path_or_energy", "dwell")
                and self.safety[self.keys(t)[1]].mode == "NORMAL"
            ):
                if "bridge" in t and all(
                    r in last
                    and last[r] in ancestors[name]
                    and (name, r) in following
                    and name in ancestors[following[name, r]]
                    for r in t["gang"]
                ):
                    before = {decisions[last[r]][0] for r in t["gang"]}
                    after = {decisions[following[name, r]][0] for r in t["gang"]}
                    if len(before) == len(after) == 1 and inherited_hold(
                        next(iter(before)), 0, next(iter(after)), t["predicted_s"], **t["bridge"]
                    ):
                        mhz, reason = next(iter(before)), "inherited_hold"
                if (
                    not mhz
                    and all((name, r) not in following for r in t["gang"])
                    and "tail" in t
                    and tail_park(**t["tail"])
                ):
                    mhz, reason = positive(t["park_rung"]), "tail_park"
            for rank in t["gang"]:
                last[rank] = name
            decisions[name] = mhz, reason
            self.counts["feedback_evals"] += 1
            self.counts["active_locks"] += int(mhz > 0)
            if mhz == t["rung"]:
                self.reasons[reason] += 1
            else:
                self.counts[
                    "applied_step_downs"
                    if mhz and (not t["rung"] or mhz < t["rung"])
                    else "applied_vetoes"
                ] += 1
            if reason == "step_down":
                self.counts["step_downs"] += 1
            elif reason != "hold":
                self.counts["gated"] += 1
                if not mhz:
                    self.counts["rollbacks_or_vetoes"] += 1
            if reason in ("inherited_hold", "tail_park"):
                self.counts[reason + "s"] += 1
        return {name: v[0] for name, v in decisions.items()}

    def report(self):
        changed = bool(self.counts["applied_step_downs"] + self.counts["applied_vetoes"])
        return dict(
            self.counts,
            holds=sum(self.reasons.values()),
            active_locks=self.counts["active_locks"],
            targets_changed=changed,
            hold_reason_histogram=dict(self.reasons),
            zero_action_declared=not changed,
            zero_action_cause=None
            if changed
            else max(self.reasons, key=self.reasons.get, default="no_evaluations"),
        )


def fields(obj, names):
    require(isinstance(obj, dict), "object required")
    for name in names.split():
        require(name in obj, f"missing {name}")
    return obj


def count(n, low=0):
    require(type(n) is int and n >= low, "bad count")
    return n


def validate_calibration(data):
    fields(data, "schema platform nvml_driver source_sha256 clock sigma switch_table switch_safety")
    require(data["schema"] == "clockstrider.calibration.v1", "schema")
    require(
        all(isinstance(data[k], str) and data[k].strip() for k in ("platform", "nvml_driver")),
        "platform/driver",
    )
    require(
        isinstance(data["source_sha256"], str)
        and re.fullmatch("[0-9a-fA-F]{64}", data["source_sha256"]),
        "hash",
    )
    c = fields(
        data["clock"],
        "f_nom f_min f_step ladder f_opp theta kappa gamma_u P_cap_w P_static_w P_dyn_w lock_modes_observed",
    )
    require(positive(c["f_min"]) <= positive(c["f_nom"]), "clock limits")
    positive(c["f_step"])
    power_w(c["f_nom"], 1, c)
    positive(c["P_cap_w"])
    number(c["theta"], 0)
    require(
        isinstance(c["ladder"], list) and c["ladder"] and c["ladder"][0] == 0 and len(c["ladder"]) > 1,
        "ladder",
    )
    require(c["ladder"][1:] == sorted(set(c["ladder"][1:]), reverse=True), "rung order")
    for f in c["ladder"][1:]:
        require(c["f_min"] <= positive(f) <= c["f_nom"], "rung")
    for a in fields(c["f_opp"], "x_hi x_lo").values():
        positive(a)
    require(
        c["lock_modes_observed"] and set(c["lock_modes_observed"]) <= {"UNLOCKED", "BAND", "FLOOR"},
        "clock modes",
    )
    for fit in fields(data["sigma"], "").values():
        if fields(fit, "gate")["gate"] == "ACCEPT":
            fields(fit, "sigma_comm sigma_compute loso_mae_pp loso_mae_pp_const sp_anchors")
            require(
                len(set(fit["sp_anchors"])) >= 3
                and loso_gate(fit["loso_mae_pp"], fit["loso_mae_pp_const"]),
                "LOSO",
            )
            fraction(fit["sigma_comm"])
            fraction(fit["sigma_compute"])
        else:
            require(
                fit["gate"] == "FALLBACK_CONST" and fields(fit, "reason sigma_bar")["reason"],
                "fallback",
            )
            number(fit["sigma_bar"])
    require(isinstance(data["switch_table"], list) and data["switch_table"], "switch table")
    for r in data["switch_table"]:
        fields(r, "k dir settle_s exposed_s group_J sham_J n")
        count(r["k"], 1)
        count(r["n"], 1)
        require(r["dir"] in ("down", "up", "unlock", "restore", "sham"), "direction")
        for attr in ("settle_s", "exposed_s"):
            number(r[attr], 0)
        number(r["group_J"])
        number(r["sham_J"])
    safety = fields(
        data["switch_safety"], "ramp_integral_J measured_group_J rule conservative_retained"
    )
    keep = retain_conservative(
        safety["measured_group_J"], safety.get("E_ramp_J", safety["ramp_integral_J"])
    )
    require(
        safety["conservative_retained"] is keep and safety["rule"] == ("KEEP" if keep else "PASS"),
        "unsafe penalty",
    )
    observed = {(r["k"], r["dir"]): r["group_J"] for r in data["switch_table"]}
    require(len(observed) == len(data["switch_table"]), "duplicate switch table row")
    if "checks" in safety:
        require(
            {(r["k"], r["dir"]) for r in safety["checks"]} == set(observed), "incomplete safety checks"
        )
    for check in safety.get("checks", []):
        require(check["measured_group_J"] == observed[check["k"], check["dir"]], "mask energy mismatch")
        blocked = retain_conservative(
            check["measured_group_J"], check.get("E_ramp_J", check["ramp_integral_J"])
        )
        require(check["conservative_retained"] is blocked and (not blocked or keep), "unsafe mask")
    return True


def validate_phase_telemetry(data):
    fields(data, "delivered_mhz mode requested_mhz inherited_hold")
    freq = number(data["requested_mhz"], 0)
    require(
        data["mode"] in ("UNLOCKED", "BAND", "FLOOR") and (data["mode"] == "UNLOCKED") == (freq == 0),
        "mode",
    )
    d = fields(data["delivered_mhz"], "mean p05 p95 n_samples")
    positive(d["mean"])
    require(positive(d["p05"]) <= positive(d["p95"]), "percentiles")
    count(d["n_samples"], 1)
    hold = fields(data["inherited_hold"], "applied")["applied"]
    require(type(hold) is bool and (not hold or freq > 0), "invalid inherited hold")
    fields(
        data,
        "phase phase_key gang ack_mhz throttle_mask cap_fraction active_ms cw_wait_ms phase_ms tail_park admitted admit_reason",
    )
    key = data["phase_key"]
    require(
        isinstance(key, list) and len(key) == 6 and isinstance(key[0], str) and key[0].strip(),
        "phase key",
    )
    for dim in key[1:]:
        count(dim, 1)
    require(isinstance(data["gang"], list) and len(data["gang"]) == key[-1], "gang width")
    require(len({count(rank) for rank in data["gang"]}) == key[-1], "duplicate rank")
    fraction(data["cap_fraction"])
    mask = fields(data["throttle_mask"], "raw sw_power_cap hw_slowdown sw_thermal")
    require(
        all(type(mask[k]) is bool for k in ("sw_power_cap", "hw_slowdown", "sw_thermal")),
        "throttle flags",
    )
    require(isinstance(mask["raw"], str) and re.fullmatch("0[xX][0-9a-fA-F]+", mask["raw"]), "mask")
    require(bool(int(mask["raw"], 16) & 4) == mask["sw_power_cap"], "0x4 mismatch")
    for attr in ("ack_mhz", "active_ms", "cw_wait_ms", "phase_ms"):
        number(data[attr], 0)
    require(
        type(fields(data["tail_park"], "applied")["applied"]) is bool
        and type(data["admitted"]) is bool,
        "phase flags",
    )
    return True


def validate_feedback_summary(data):
    d = fields(data, "").get("feedback_summary", data)
    fields(d, "targets_changed active_locks")
    require(type(d["targets_changed"]) is bool, "targets_changed")
    if not d["targets_changed"]:
        fields(d, "zero_action_declared zero_action_cause")
        require(
            d["zero_action_declared"] is True
            and isinstance(d["zero_action_cause"], str)
            and d["zero_action_cause"].strip(),
            "missing zero action cause",
        )
        if "hold_reason_histogram" in d:
            for value in fields(d["hold_reason_histogram"], "").values():
                count(value)
            hist = d["hold_reason_histogram"]
            require(
                (not hist and d["zero_action_cause"] == "no_evaluations")
                or (hist and hist.get(d["zero_action_cause"]) == max(hist.values())),
                "dominant cause",
            )
    if d["targets_changed"]:
        require(d.get("zero_action_declared", False) is False, "conflicting zero action")
    if "applied_step_downs" in d or "applied_vetoes" in d:
        fields(d, "applied_step_downs applied_vetoes")
        require(
            d["targets_changed"] == (count(d["applied_step_downs"]) + count(d["applied_vetoes"]) > 0),
            "actions mismatch",
        )
    for name in (
        "iterations",
        "feedback_evals",
        "holds",
        "step_downs",
        "rollbacks_or_vetoes",
        "inherited_holds",
        "tail_parks",
        "gated",
    ):
        if name in d:
            count(d[name])
    if count(d["active_locks"]) == 0 and count(d.get("clock_writes", 0)) > 0:
        return "INVALID_L2_ARM"
    return "PASS"


def validate_per_iter(data, reference=None, l1=None):
    """Saved = reference minus candidate. Optional references validate even raw deltas."""
    d = fields(data, "").get("per_iter", data)
    fields(d, "n_iters warmups_excluded flop_r mean_T_s mean_E_kj vs ablation_vs_L1")
    count(d["n_iters"], 1)
    count(d["warmups_excluded"])
    positive(d["flop_r"])
    fields(d["vs"], "reference time_saved_pct energy_saved_pct edp_ratio")
    for key, ref in (("vs", reference), ("ablation_vs_L1", l1)):
        row = fields(d[key], "time_saved_s_per_iter energy_saved_kj_per_iter")
        for metric, unit, col in (("time", "s", "mean_T_s"), ("energy", "kj", "mean_E_kj")):
            actual = positive(d[col])
            delta = number(row[f"{metric}_saved_{unit}_per_iter"])
            base = positive(ref[col] if ref is not None else actual + delta)
            require(abs(base - actual - delta) <= 1.51e-4, "saved sign or magnitude")
            if metric + "_saved_pct" in row:
                pct = number(row[metric + "_saved_pct"])
                require(
                    delta * pct >= 0 and abs(pct * base / 100 - delta) <= 0.00016 + 0.00001 * base,
                    "saved percent sign or magnitude",
                )
    ratio = positive(d["vs"]["edp_ratio"])
    expected = (1 - d["vs"]["time_saved_pct"] / 100) * (1 - d["vs"]["energy_saved_pct"] / 100)
    require(abs(ratio - expected) <= 0.001, "EDP mismatch")
    return True


def saved_per_iter(candidate, reference, l1):
    """Build the signed deltas from the three means, checking both references."""

    def savings(ref):
        row = {}
        for metric, unit, column in (("time", "s", "mean_T_s"), ("energy", "kj", "mean_E_kj")):
            base = positive(ref[column])
            change = base - positive(candidate[column])
            row[f"{metric}_saved_{unit}_per_iter"] = change
            row[f"{metric}_saved_pct"] = 100 * change / base
        return row

    vs = savings(reference)
    vs.update(
        reference=reference["reference"],
        edp_ratio=(candidate["mean_T_s"] / reference["mean_T_s"])
        * (candidate["mean_E_kj"] / reference["mean_E_kj"]),
    )
    result = dict(candidate, vs=vs, ablation_vs_L1=savings(l1))
    validate_per_iter(result, reference, l1)
    return result
