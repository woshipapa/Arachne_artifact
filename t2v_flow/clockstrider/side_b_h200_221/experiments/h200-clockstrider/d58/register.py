"""Deterministic study inputs, device-independent gates and pin verification for #221."""

import argparse
import hashlib
import json
import math
import random
import subprocess
from pathlib import Path
from itertools import product

BASE = "809af16ba58d802c4d53abcabc1ae452c24eec1c"
REF = "dc958f4a50d017dec90ef6453a6dc6bb88f4187c"
FLEX = "7fd5b4ce3d2fe7bfe22c0b6d5e4a7cd0a08921b3"
ARA = "187e85458b9758e0fefc1530821fc718b3227dff"
REFDIR = "references/side_a_clockstrider_r100_r105"
ARMS = ("Base", "L1", "L2-only", "L2-open", "L2-full")
VIDEO = {
    "wan21_1_3b": (30, 12, 128),
    "cogvideox_5b": (42, 48, 64),
    "hunyuan_60l": (60, 24, 128),
}
LANG = {
    "qwen3_8b": (36, 4096, 12288, 32, 8),
    "llama3_8b": (32, 4096, 14336, 32, 8),
    "qwen25_7b": (28, 3584, 18944, 28, 4),
}
S16 = {
    "wan21_1_3b": [1, 2, 3, 4, 6, 12],
    "cogvideox_5b": [1, 2, 3, 4, 6, 8, 12, 16],
    "hunyuan_60l": [1, 2, 3, 4, 6, 8, 12],
}
S8 = {
    "wan21_1_3b": [1, 2, 3, 4, 6],
    "cogvideox_5b": [1, 2, 3, 6],
    "hunyuan_60l": [1, 2, 3, 4, 6, 8],
}
FRAMES = {
    "360p": ([13, 65, 129], [97], 65),
    "720p": ([5, 49, 129], [81, 105], 49),
    "1080p": ([5, 33, 57], [45], 33),
}
CLOCKS = (0, 1650, 1500, 1350)
BASELEN = [1024, 2048, 4096]
FITLEN = BASELEN + [16384, 32768]
HELDLEN = [512, 8192]
PRE = "results/h200-clockstrider/"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def filehash(p):
    return sha(Path(p).read_bytes())


def write(p, v):
    with Path(p).open("x") as f:
        json.dump(v, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def read(p):
    return json.loads(Path(p).read_bytes())


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args])


def pure(model, sp, n):
    assert n in (8, 16) and type(sp) is int and sp in (S8 if n == 8 else S16)[model]
    assert 0 < sp <= n and math.gcd(VIDEO[model][1], sp) == sp
    return (sp, 1)


def verify_refs(repo, flex, arachne):
    pins = {}
    for loc, head, prior, files in [
        (
            flex,
            FLEX,
            "5a5ce75",
            [
                "examples/hydraulis/strategy/" + f + ".py"
                for f in ("new_dynamic", "cost_model")
            ],
        ),
        (
            arachne,
            ARA,
            "7f79aa5",
            [
                "t2v_flow/" + f + ".py"
                for f in (
                    "planner/scheduler",
                    "predictor/wan_vae_pre",
                    "predictor/wan_dit_pre",
                )
            ],
        ),
    ]:
        assert git(loc, "rev-parse", "HEAD").decode().strip() == head
        for name in files:
            assert not git(loc, "diff", prior, head, "--", name)
            b = git(loc, "show", head + ":" + name)
            assert (loc / name).read_bytes() == b
            pins[name] = sha(b)
    ref = git(repo, "show", REF + ":" + REFDIR + "/SHA256SUMS")
    for line in ref.decode().splitlines():
        digest, rel = line.split(maxsplit=1)
        data = git(repo, "show", REF + ":" + REFDIR + "/" + rel)
        assert sha(data) == digest
        pins[rel] = digest
        if rel.startswith("papers/"):
            assert (
                arachne / "t2v_flow/clockstrider/side_a_r101_r105" / rel
            ).read_bytes() == data
            copy = (
                flex
                / "examples/hydraulis/strategy/clockstrider/side_a_r72_r94_ref"
                / Path(rel).name
            )
            if copy.is_file():
                assert data == copy.read_bytes()
    return dict(
        commit={"h200": BASE, "reference": REF, "flex": FLEX, "video": ARA},
        sha256=pins,
        manifest=sha(ref),
    )


def docs(d, src):
    """Use the frozen eight plus a fresh stratified complement on sixteen."""
    import numpy as np

    out = {}
    for ds, c in d["cohorts"].items():
        warm_fix = []
        additional = [[] for _ in range(60)]
        if ds != "balanced":
            p = src / (ds + ".txt")
            assert filehash(p) == c["sha256"]
            x = np.loadtxt(p, dtype=np.int64)
            used = {i for r in c["cases"] for i in r["rows"]} | set(
                c["calibration_rows"].values()
            )
            assert len(used) == 480 + len(c["calibration_rows"])
            # Same upper stratum, original length. No clipping or rescaling.
            substitute = max(
                (
                    int(i)
                    for i in np.flatnonzero((x <= 32000) & (x % 8 == 0))
                    if i not in used
                ),
                key=lambda i: (x[i], -i),
            )
            used.add(substitute)
            rng = random.Random(22158 + sorted(d["cohorts"]).index(ds))
            for lo, hi, count in d["bands"]:
                allowed = np.flatnonzero(
                    (lo <= x) & (x < hi) & (x <= 32000) & (x % 8 == 0)
                )
                pool = [int(i) for i in allowed if i not in used]
                for t, i in enumerate(rng.sample(pool, count * 60)):
                    additional[t % 60].append(i)
            for ids in additional:
                rng.shuffle(ids)
        out[ds] = {}
        for n in (8, 16):
            series = []
            for i, b in enumerate(c["cases"]):
                if ds == "balanced":
                    ids = None
                    seq = [8192] * n
                else:
                    ids = b["rows"].copy()
                    assert x[ids].tolist() == b["lengths"]
                    for j, s in enumerate(b["lengths"]):
                        if s > 32000:
                            assert ds == "github" and i == 9 and s == 32120
                            if n == 8:
                                warm_fix.append(
                                    [i, j, ids[j], s, substitute, int(x[substitute])]
                                )
                            ids[j] = substitute
                    if n == 16:
                        ids += additional[i]
                    seq = x[ids].tolist()
                assert len(seq) == n and all(
                    512 <= s <= 32000 and s % 8 == 0 for s in seq
                )
                assert i < 10 or b["lengths"] == seq[:8]
                series.append(
                    dict(
                        index=i,
                        warmup=i < 10,
                        rows=ids,
                        lengths=seq,
                        sum_l=sum(seq),
                        sum_l2=sum(s * s for s in seq),
                    )
                )
            assert len(series) == 60
            if ds != "balanced":
                assert len({t for v in series for t in v["rows"]}) == n * 60
            out[ds][str(n)] = series
        out[ds]["warmup_substitution"] = warm_fix
        out[ds]["sha256"] = c.get("sha256")
    return out


def videos(d):
    out = {}
    for res, (fit, held, _) in FRAMES.items():
        q = d["cohorts"][res + ("_57" if res == "1080p" else "_129")]["cases"]
        assert len(q) == 60 and all(
            len(t["shapes"]) == 4 and t["warmup"] == (i < 10) for i, t in enumerate(q)
        )
        table = {f: (b, h, w) for t in q for b, f, h, w in t["shapes"]}
        assert set(fit).isdisjoint(held) and [min(table), max(table)] == [
            fit[0],
            fit[-1],
        ]
        assert all(table[f] == (b, h, w) for t in q for b, f, h, w in t["shapes"])
        out[res] = dict(
            cases=[
                {k: t[k] for k in ("index", "warmup", "shapes", "source_iteration")}
                for t in q
            ],
            shapes={str(f): [b, f, h, w] for f, (b, h, w) in table.items()},
            fit=fit,
            held=held,
        )
    return out


def micros(n):
    pairs = []
    for m, hz, r in product(VIDEO, (0, 1500), FRAMES):
        layers, heads, dim = VIDEO[m]
        h, w = {"360p": (352, 656), "720p": (1280, 720), "1080p": (1072, 1936)}[r]
        f = FRAMES[r][-1]
        raw = ((f + 3) // 4) * (h // 16) * (w // 16)
        # R104 pads all methods to the same 24-token multiple.
        total = math.ceil(raw / 24) * 24
        sp = 2
        arms = ["ulysses", "ring"]
        if len(pairs) % 2:
            arms.reverse()
        pairs.append(
            dict(
                model=m,
                h=h,
                w=w,
                res=r,
                frames=f,
                sp=sp,
                ranks=[0, 1 if n == 8 else 8],
                target=hz,
                raw=raw,
                total=total,
                arms=arms,
                flops=4 * layers * heads * dim * total**2,
            )
        )
    return dict(
        kind="matched",
        world=n,
        pairs=pairs,
        warmup=1,
        repeats=3,
        seed=2027,
        loss="squared_mean",
        gradient="discard-after-accumulation",
        ring="R104 shard-local SDPA mean",
        batch=1,
    )


def make(args):
    root = args.repo / PRE
    args.out.mkdir(parents=True, exist_ok=False)
    pins = verify_refs(args.repo, args.flex, args.arachne)
    pins["inputs"] = {
        f: filehash(root / f) for f in ["d46/documents.json", "d46/videos.json"]
    }
    for k, h in pins["inputs"].items():
        assert h == sha(git(args.repo, "show", BASE + ":" + PRE + k))
    write(args.out / "bindings.json", pins)
    write(
        args.out / "documents.json", docs(read(root / "d46/documents.json"), args.data)
    )
    vid = videos(read(root / "d46/videos.json"))
    write(args.out / "videos.json", vid)
    grids = {}
    for n in (8, 16):
        write(args.out / f"matched{n}.json", micros(n))
        for m, r in product(VIDEO, FRAMES):
            menu = S8 if n == 8 else S16
            primary = 3 if m == "cogvideox_5b" else 4
            key = f"{n}-{m}-{r}"
            grids[key] = dict(
                primary=primary,
                menu=[pure(m, sp, n) for sp in menu[m]],
                boost=[[f, primary] for f in FRAMES[r][0]]
                + [[FRAMES[r][0][1], s] for s in menu[m] if s != primary],
                lock=[FRAMES[r][0][1], primary, 1350],
                held=[[f, primary] for f in FRAMES[r][1]],
            )
    write(args.out / "video-anchors.json", grids)
    for n in (8, 16):
        for m in LANG:
            widths = [s for s in (1, 2, 4, 8) if LANG[m][-2] % s == 0]
            write(
                args.out / f"pilot{n}-{m}.json",
                dict(
                    kind="flexpilot",
                    world=n,
                    model=m,
                    widths=widths,
                    clocks=CLOCKS,
                    fit=FITLEN,
                    boost=BASELEN,
                    held=HELDLEN,
                    geometry=LANG[m],
                ),
            )
    write(
        args.out / "matrix.json",
        dict(
            arms=ARMS,
            warmup=10,
            measured=50,
            lang=LANG,
            domains=["github", "common_crawl", "wikipedia", "balanced"],
            video=VIDEO,
            worlds=[8, 16],
            resolutions=FRAMES,
            seed=2027,
            clocks=CLOCKS,
            switch_ms=15,
            ema=2 / 3,
            streak=2,
            down_gt=0.03,
            rollback_lt=0.01,
            overshoot_gt=0.005,
            cw_anomaly_ms=5,
            clock_control="SM only",
            flex_base=BASELEN,
            flex_train=FITLEN,
            flex_holdout=HELDLEN,
            transport=dict(
                multi_broker=True,
                parallel_h2d=True,
                prefetch=True,
                lookahead=2,
                max_inflight=1,
                timeout=120,
            ),
        ),
    )
    with (args.out / "SHA256SUMS").open("x") as f:
        for p in sorted(args.out.glob("*.json")):
            print(filehash(p), p.name, sep="  ", file=f)
    print(filehash(args.out / "SHA256SUMS"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for item in ["repo", "flex", "arachne", "data", "out"]:
        ap.add_argument(item, type=Path)
    make(ap.parse_args())
