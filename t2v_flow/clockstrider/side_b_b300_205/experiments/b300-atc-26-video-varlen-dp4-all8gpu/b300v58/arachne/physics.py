"""R100 compute/link features and R103 local encoder, LOO and placement guard."""

from bisect import bisect_right
from collections import defaultdict
from functools import lru_cache
import math
from statistics import median

from protocol import MODELS, TDP, WORLD, phase_key, require

SWITCH_FLOOR = 15.0
IDLE = 237.0
PEAK = 2032.0


def vae_work(k):
    _, b, f, _, _, sp, _ = k
    t = math.ceil(math.ceil(f / 4) / sp)
    late = (t + 1) // 2 if t >= 3 else t
    early_cost = (
        27 * (12 * 96 + 96**2) + (9 * 96 * 192 + 27 * 192**2) / 4 + 9 * 192**2 / 16
    )
    late_cost = (27 * 192 * 384 + (3 * 192**2 if t >= 3 else 0)) / 16 + (
        9 * 384**2 + 384 * 48
    ) / 64
    return b * (t + late * late_cost / early_cost)


def encoder(boost):
    dup = defaultdict(list)
    for k, v in boost.items():
        dup[vae_work(k)].append((v["ms"], v["energy_j"] / k[5]))
    xs = sorted(dup)
    require(len(xs) >= 2, "not enough encoder shapes")
    ys = [tuple(map(median, zip(*dup[x]))) for x in xs]

    def predict(key):
        x = vae_work(key)
        if not xs[0] <= x <= xs[-1]:
            i = 0 if x < xs[0] else -1
            return tuple(
                v + (x - xs[i]) * min(v / xs[i], max(0, (b - a) / (xs[-1] - xs[0])))
                for v, a, b in zip(ys[i], ys[0], ys[-1])
            )
        j = min(len(xs) - 1, bisect_right(xs, x))
        return tuple(
            a + (b - a) * (x - xs[j - 1]) / (xs[j] - xs[j - 1])
            for a, b in zip(ys[j - 1], ys[j])
        )

    return predict


def dit_features(model, k):
    import numpy as np

    _, b, f, h, w, sp, _ = k
    layers, heads, d = MODELS[model]
    width = heads * d
    n = ((f + 3) // 4) * (h // 16) * (w // 16)
    local = b * math.ceil(n / sp)
    return np.array(
        [
            1.0,
            4 * layers * local * 24 * width**2 / 989e9,
            4 * layers * local * 4 * width * n / 989e9,
            2 * layers * (12 * width**2 + 32 * local * width) / 3.35e9,
            2 * layers * 12 * local * width * (sp - 1) / sp / 450e6,
        ]
    )


def shares(terms):
    total = math.fsum(terms)
    return [1.0, (terms[1] + terms[2]) / total, terms[3] / total, terms[4] / total]


def nnls(X, y):
    import numpy as np
    from scipy.optimize import lsq_linear

    norms = np.maximum(np.linalg.norm(X, axis=0), 1e-9)
    result = lsq_linear(np.asarray(X) / norms, y, bounds=(0.0, np.inf), method="bvls")
    require(result.success, "nonnegative fit failed")
    return result.x / norms


def dit(model, boost):
    X = [dit_features(model, k) for k in boost]
    timing = nnls(X, [v["ms"] for v in boost.values()])
    power = nnls(
        [shares(timing * x) for x in X],
        [1000 * v["energy_j"] / (v["ms"] * k[5]) for k, v in boost.items()],
    )

    def predict(key):
        terms = timing * dit_features(model, key)
        ms = math.fsum(terms)
        watts = math.fsum(power * shares(terms))
        return ms, ms * watts / 1000

    return predict


class Physics:
    def __init__(self, model, train, switch_ms, reset_ms=None):
        from canonical import CLOCKS

        self.switch_ms = switch_ms
        self.reset_ms = switch_ms if reset_ms is None else reset_ms
        self.effective = {}
        self.fit_seen = set()
        self.fit, self.audit, self.reserve = {}, {}, {}
        for op in ("DIT", "VAE"):
            keys = [k for k in train if k[0] == op and not k[-1]]
            (low,) = [k for k in train if k[0] == op and k[-1]]
            high = low[:-1] + (0,)
            require(
                high in keys and low[-1] == CLOCKS["locked_low_" + op.lower()],
                "missing low/Boost pair",
            )
            fit = encoder if op == "VAE" else lambda data: dit(model, data)
            for phase in train[high]:
                boost = {k: train[k][phase] for k in keys}
                lo, hi = train[low][phase], boost[high]
                self.fit_seen.update([low, *keys])
                # Estimate the effective Boost ceiling with training rows only.
                # Each SP has its own reference even when clocks droop under load.
                self.effective[op, phase] = {
                    k: v["sm_eff_mhz"] for k, v in boost.items()
                }
                peak = min(PEAK, hi["sm_eff_mhz"])
                low_eff = lo["sm_eff_mhz"]
                identified = peak > low_eff + 30 and abs(low[-1] - low_eff) <= 30
                alpha = (
                    min(
                        1.0, max(0.15, (lo["ms"] / hi["ms"] - 1) / (peak / low_eff - 1))
                    )
                    if identified
                    else 0.0
                )
                gamma = (
                    math.log((lo["energy_j"] / lo["ms"]) / (hi["energy_j"] / hi["ms"]))
                    / math.log(low_eff / peak)
                    if identified
                    else 0.0
                )
                self.fit[op, phase] = fit(boost), alpha, gamma
                folds = []
                for key, v in boost.items():
                    # No low pair or validation keys enter any omitted-key fit.
                    ms = fit({k: x for k, x in boost.items() if k != key})(key)[0]
                    folds.append(
                        dict(
                            key=key,
                            ms=v["ms"],
                            pred_ms=ms,
                            relative=abs(ms / v["ms"] - 1),
                        )
                    )
                reserve = median(r["relative"] for r in folds)
                self.reserve[op] = max(self.reserve.get(op, 0), reserve)
                self.audit[op + "_" + phase] = dict(
                    alpha=alpha,
                    gamma=gamma,
                    folds=folds,
                    reserve=reserve,
                    effective_low_mhz=low_eff,
                    effective_boost_mhz=peak,
                    identified=identified,
                    training_keys=[*keys, low],
                )

    @lru_cache(None)
    def boost_sm(self, key, phase="steady"):
        ref = self.effective[key[0], phase]

        def scale(k):
            return (
                vae_work(k) if k[0] == "VAE" else k[1] * math.ceil(k[2] / 4) ** 2 / k[5]
            )

        matches = [k for k in ref if k[5] == key[5]]
        nearest = min(matches, key=lambda k: (abs(scale(k) - scale(key)), k))
        return min(PEAK, ref[nearest])

    def ceiling(self, key, first):
        k = key + (0,)
        parts = ("first", "steady") if first else ("steady",)
        return min(
            self.boost_sm(k, p) if self.audit[key[0] + "_" + p]["identified"] else 0
            for p in parts
        )

    @lru_cache(None)
    def predict(self, key, phase="steady"):
        fit, a, g = self.fit[key[0], phase]
        ms, j = fit(key)
        peak = self.boost_sm(key, phase)
        ratio = min(1.0, (key[-1] or peak) / peak)
        fac = 1 + a * (1 / ratio - 1)
        joules = j * fac * min(1, max(0.35, ratio**g)) * key[5]
        require(joules > 0 and ms > 0, "nonpositive prediction")
        return ms * fac, joules

    def cost(self, key, first):
        steady = self.predict(key)
        if not first:
            return steady
        return tuple(
            a + (b - a) * first for a, b in zip(steady, self.predict(key, "first"))
        )


def safe_cost(boost, locked, relative, switch, reset=None):
    if reset is None:
        reset = switch
    require(
        switch is not None and reset is not None and min(switch, reset) >= SWITCH_FLOOR,
        "unverified switching cost",
    )
    return max(boost, locked) + switch + reset + relative * (boost + locked)


def transition_energy(boost, locked, sp, lock_ms, reset_ms):
    """Price the increment over compute and idle already present in the DAG.

    The first 15 ms of each edge are bounded by whole board power. The entry
    is concurrent with work. Its remaining Boost prefix forfeits the expected
    board-power reduction. After a phase finishes the device is waiting, and
    its idle energy through the release is already integrated in 8T - busy.
    """
    t0, e0 = boost
    t1, e1 = locked
    require(
        min(t0, t1, e0, e1, sp) > 0 and min(lock_ms, reset_ms) >= SWITCH_FLOOR,
        "invalid edge",
    )
    cap = sp * TDP / 1000
    premium = max(0, cap - e1 / t1) * min(t1, SWITCH_FLOOR)
    prefix = max(0, e0 / t0 - e1 / t1) * max(0, min(t0, t1, lock_ms) - SWITCH_FLOOR)
    release = (TDP - IDLE) * sp * SWITCH_FLOOR / 1000
    return premium + prefix, release


def runs(tasks, targets):
    """Same ordered group, same nonzero cap, no intervening task on any member."""
    require(len(tasks) == len(targets), "incomplete frequency vector")
    first = list(range(len(tasks)))
    last = first.copy()
    previous = {}
    for i, (task, f) in enumerate(zip(tasks, targets, strict=True)):
        ranks = task["gpus"]
        j = previous.get(ranks[0])
        if (
            f
            and j is not None
            and targets[j] == f
            and tasks[j]["gpus"] == ranks
            and all(previous.get(r) == j for r in ranks)
        ):
            first[i] = first[j]
            last[first[i]] = i
        previous.update(dict.fromkeys(ranks, i))
    return [(a, last[a]) for a in first]


def edges(tasks):
    names, previous = {}, {}
    parents = []
    for i, t in enumerate(tasks):
        require(
            t["name"] not in names and set(t["dependencies"]) <= names.keys(),
            "repeated task or cyclic dependency",
        )
        deps = {names[n] for n in t["dependencies"]}
        deps.update(previous[r] for r in t["gpus"] if r in previous)
        parents.append(sorted(deps))
        names[t["name"]] = i
        previous.update(dict.fromkeys(t["gpus"], i))
    return parents


class Graph:
    def __init__(self, tasks, physics, warm, rungs):
        self.tasks, self.parents = tasks, edges(tasks)
        self.table, self.eligible, self.reserve = [], [], []
        self.switch, self.reset, self.ceilings, self.allowed_rungs = [], [], [], []
        seen = set()
        for t in tasks:
            key, ranks = phase_key(t), set(t["gpus"])
            first = 0
            if key[0] == "DIT":
                first = len(ranks - seen) / len(ranks)
                seen.update(ranks)
            row = {f: physics.cost(key + (f,), first) for f in rungs}
            self.table.append(row)
            switch = physics.switch_ms[str(len(ranks))]
            reset = getattr(physics, "reset_ms", physics.switch_ms)[str(len(ranks))]
            self.reset.append(reset)
            ceiling = physics.ceiling(key, first)
            self.switch.append(switch)
            self.ceilings.append(ceiling)
            # Stay inside the training pair's frequency support. Threshold on
            # measured effective Boost, not nominal clock or requested cap.
            lower = 1650 if key[0] == "VAE" else 1350
            feasible = [
                f
                for f in rungs
                if lower <= f < ceiling
                and switch is not None
                and reset is not None
                and min(row[0][0], row[f][0]) >= 10 * switch
                and row[f][1]
                + math.fsum(
                    transition_energy(row[0], row[f], len(ranks), switch, reset)
                )
                < row[0][1]
            ]
            self.allowed_rungs.append(feasible)
            self.eligible.append(key in warm and bool(feasible))
            self.reserve.append(physics.reserve[key[0]])
        self.zero = (0,) * len(tasks)
        self.base = self.score(self.zero)

    def score(self, clocks, guard=False):
        ends = []
        busy, cost, edge_cost = [], [], []
        spans = runs(self.tasks, clocks)
        for i, f in enumerate(clocks):
            ms, j = self.table[i][f]
            sp = len(self.tasks[i]["gpus"])
            duration = ms
            if f:
                start, stop = spans[i]
                incoming, outgoing = transition_energy(
                    self.table[i][0],
                    self.table[i][f],
                    sp,
                    self.switch[i],
                    self.reset[i],
                )
                edge_cost.extend(
                    [incoming if start == i else 0, outgoing if stop == i else 0]
                )
                # Guard all tasks as if a veto split every retained run. The
                # nominal entry overlaps work, and the release uses idle time.
                if guard:
                    duration = safe_cost(
                        self.table[i][0][0],
                        ms,
                        self.reserve[i],
                        self.switch[i],
                        self.reset[i],
                    )
                elif i == stop:
                    duration += self.reset[i]
            ends.append(max((ends[p] for p in self.parents[i]), default=0.0) + duration)
            busy.append(ms * sp)
            cost.append(j)
        active, energy, increment = (
            math.fsum(busy),
            math.fsum(cost),
            math.fsum(edge_cost),
        )
        wall = max(ends)
        bubble = max(0.0, WORLD * wall - active) / 1000
        return dict(
            T_ms=wall,
            E_j=energy + increment + IDLE * bubble,
            B_gpu_s=bubble,
            active_j=energy,
            transition_j=increment,
            wait_j=IDLE * bubble,
        )

    def choose(self):
        clocks, best = self.zero, self.base
        while True:
            winner = clocks
            for i, row in enumerate(self.table):
                if not self.eligible[i]:
                    continue
                for f in row:
                    if f == clocks[i] or (f and f not in self.allowed_rungs[i]):
                        continue
                    option = clocks[:i] + (f,) + clocks[i + 1 :]
                    if self.score(option, True)["T_ms"] > self.base["T_ms"]:
                        continue
                    cost = self.score(option)
                    if (
                        cost["E_j"] < best["E_j"]
                        and cost["active_j"] + cost["transition_j"]
                        <= self.base["active_j"]
                    ):
                        best, winner = cost, option
            if winner == clocks:
                return clocks
            clocks = winner

    def freeze(self):
        clocks = self.choose()
        score = self.score(clocks)
        guard = self.score(clocks, True)
        require(
            guard["T_ms"] <= self.base["T_ms"]
            and (not any(clocks) or score["E_j"] < self.base["E_j"]),
            "invalid locks",
        )
        return dict(
            tasks=self.tasks,
            clocks=clocks,
            boost=self.base,
            score=score,
            guarded_ms=guard["T_ms"],
            prices=self.table,
            eligible=self.eligible,
            switch_ms=self.switch,
            reset_ms=self.reset,
            retained_runs=runs(self.tasks, clocks),
            boost_sm_mhz=self.ceilings,
            allowed_rungs=self.allowed_rungs,
            reserve=self.reserve,
            parents=self.parents,
        )
