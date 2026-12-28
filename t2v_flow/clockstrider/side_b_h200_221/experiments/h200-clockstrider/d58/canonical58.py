"""Validate R108 bundle and render executable H200 inputs without any device prices."""

from collections import Counter
from itertools import product
from pathlib import Path
import json
import os
import sys
from plan58 import root, base_dir, seal, check_list
from register import (
    LANG,
    VIDEO,
    CLOCKS,
    FRAMES,
    BASELEN,
    FITLEN,
    read,
    write,
    filehash,
    sha,
    git,
    pure,
)
from video_inputs import tokens

PIN = "0607f84a76384cea69c2874fb60f5c646f9470c4"
TREE = "references/side_a_clockstrider_canonical_tapes_and_r108"
BUNDLE = "06d47ee38679b38742f6801fbd2d0ab9ad7b355e28063745c9d1cb35f10f5642"
DOCS = "canonical_tapes/flexsp_tapes_w8_w16.json"
CLIPS = "canonical_tapes/arachne_stages_w8_w16.json"
CLOSE = "scripts/common/arachne_closed_loop_v2_r108.py"
D55 = "scripts/atc49_flexsp_real/build_flexsp_v2_sparse_d55.py"
LENGTH_TEST = [512, 8192, 65536]
ROLES = {"boost": 0, "locked_low_vae": 1650, "locked_low_dit": 1350}
SETS = {"wan21_1_3b": [1, 2, 3, 4, 6], "cogvideox_5b": [1, 2, 3, 6]}


def digest(x):
    return sha(json.dumps(x, sort_keys=True, separators=(",", ":")).encode())


def manifest():
    listing = git(root(), "show", f"{PIN}:{TREE}/SHA256SUMS")
    assert sha(listing) == BUNDLE
    files = {
        k: v
        for v, k in (line.split(maxsplit=1) for line in listing.decode().splitlines())
    }
    assert len(files) == 16
    return files


def source(path, files=None):
    raw = git(root(), "show", f"{PIN}:{TREE}/{path}")
    assert sha(raw) == (files or manifest())[path]
    return raw


def documents(doc, dest):
    import numpy as np

    split = doc["sparse_length_split"]
    assert (
        split["baseline_anchors"],
        split["cs_anchors"],
        split["heldout_lengths"],
    ) == (BASELEN, FITLEN, LENGTH_TEST)
    old = read(base_dir() / "registration/documents.json")
    info = read(base_dir().parent / "d46/documents.json")["cohorts"]
    org = Path(os.environ["DATA_SRC"])
    out = {}
    events = []
    checks = {}
    for ds in ("github", "common_crawl", "wikipedia", "balanced"):
        short = ds.replace("_", "")
        if ds != "balanced":
            path = org / (ds + ".txt")
            assert filehash(path) == info[ds]["sha256"]
            lens = np.loadtxt(path, dtype=np.int64)
        out[ds] = {}
        for n in [8, 16]:
            data = doc["worlds"][str(n)]
            assert set(data) == set(LANG)
            ref = data["qwen3_8b"][short]
            assert len(ref) == 60 and all(data[m][short] == ref for m in LANG)
            rows = []
            for i, item in enumerate(ref):
                assert item["iter"] == i and item["warmup"] == (i < 10)
                ids = item["row_ids"].copy()
                lengths = item["batch_seqs"].copy()
                assert len(ids) == len(lengths) == n and len(set(ids)) == n
                if ds != "balanced":
                    assert lens[ids].tolist() == lengths
                    for j, s in enumerate(lengths):
                        if s > 32000:
                            assert (
                                i < 10
                                and ds == "github"
                                and ids[j] == 328394
                                and s == 32120
                            )
                            swap = 542808
                            assert swap not in ids and lens[swap] == 32000
                            events.append(
                                dict(
                                    world=n,
                                    index=i,
                                    slot=j,
                                    old=[ids[j], s],
                                    new=[swap, int(lens[swap])],
                                )
                            )
                            lengths[j], ids[j] = int(lens[swap]), swap
                    assert lens[ids].tolist() == lengths
                else:
                    assert lengths == [8192] * n
                assert all(512 <= s <= 32000 and s % 8 == 0 for s in lengths)
                assert i < 10 or (
                    ids == item["row_ids"] and lengths == item["batch_seqs"]
                )
                if n == 8:
                    assert lengths == old[ds]["8"][i]["lengths"]
                rows.append(
                    dict(
                        index=i,
                        warmup=i < 10,
                        source_ids=item["source_case_ids"],
                        rows=ids,
                        lengths=lengths,
                        sum_l=sum(lengths),
                        sum_l2=sum(s * s for s in lengths),
                    )
                )
            out[ds][str(n)] = rows
            checks[f"{n}-{ds}"] = dict(
                source=digest(ref),
                measured_sequences=digest([r["lengths"] for r in rows[10:]]),
                sum_l=sum(r["sum_l"] for r in rows[10:]),
                sum_l2=sum(r["sum_l2"] for r in rows[10:]),
                unchanged_50=sum(
                    r["lengths"] == a["batch_seqs"]
                    for r, a in zip(rows[10:], ref[10:], strict=True)
                ),
            )
    assert len(events) == 3 and len(checks) == 8
    write(dest / "documents.json", out)
    for n, m in product([8, 16], LANG):
        spec = read(base_dir() / f"registration/pilot{n}-{m}.json")
        spec.update(
            held=LENGTH_TEST,
            canonical=PIN,
            inputs=filehash(dest / "documents.json"),
            sp1_group=True,
        )
        write(dest / f"pilot{n}-{m}.json", spec)
    return dict(exceptions=events, measured=checks)


def menu(n, m):
    return SETS.get(m, [2, 4, 6, 8] if n == 8 else [4, 6, 8])


def videos(doc, dest):
    assert doc["ga_seeds"] == [101, 211, 307, 409, 521, 631, 743, 857]
    cases = {}
    info = {}
    did = set()
    all_frames = {}
    for name, stage in sorted(doc["worlds"]["8"].items()):
        m = stage["model"]
        res = stage["anchors_template"][0]["resolution"]
        cell = f"{m}-{res}"
        shape_by_frame = {}
        assert stage["workload"]["layers_heads_head_dim"] == list(VIDEO[m])
        for n in (8, 16):
            v = doc["worlds"][str(n)][name]
            assert (
                v["iters"] == stage["iters"]
                and v["world_size"] == n
                and len(v["iters"]) == 60
            )
            assert v["pure_ulysses_sps"] == menu(n, m)
            assert v["workload"] == stage["workload"]
            mnu = []
            for sp in v["pure_ulysses_sps"]:
                assert pure(m, sp, n) == (sp, 1)
                mnu.append([sp, 1])
                did.add((n, m, sp))
            batch = []
            counted = Counter()
            for i, u in enumerate(v["iters"]):
                assert (
                    u["iter"] == i + int(res == "1080p" and i >= 35)
                    and u["warmup"] == (i < 10)
                    and len(u["clips"]) == 4
                )
                shapes = []
                for b, f in u["clips"]:
                    assert b > 0 and f % 4 == 1 and (m == "hunyuan_60l" or b == 1)
                    shape = [b, f, u["h"], u["w"]]
                    assert shape[2:] == v["workload"]["hw"]
                    assert shape_by_frame.setdefault(f, shape) == shape
                    shapes.append(shape)
                    if i >= 10:
                        counted[f"{b}x{f}"] += 1
                batch.append(
                    dict(
                        index=i,
                        source_iteration=u["iter"],
                        warmup=i < 10,
                        shapes=shapes,
                    )
                )
            assert (
                sum(counted.values()) == v["workload"]["count"] == 200
                and dict(counted) == v["workload"]["clips"]
            )
            assert (min(shape_by_frame), max(shape_by_frame)) == (
                min(FRAMES[res][0]),
                max(FRAMES[res][0]),
            )
            assert all_frames.setdefault(res, set(shape_by_frame)) == set(
                shape_by_frame
            )
            assert cases.setdefault(cell, batch) == batch
            grid = []
            primary = 3 if m == "cogvideox_5b" else 4
            for t in v["anchors_template"]:
                b, f, h, w, sp, op, role = (
                    t[k]
                    for k in (
                        "batch",
                        "frames",
                        "h",
                        "w",
                        "sp",
                        "task_type",
                        "clock_role",
                    )
                )
                assert [b, f, h, w] == shape_by_frame[f] and f in FRAMES[res][0]
                assert t["model"] == m and t["resolution"] == res and [sp, 1] in mnu
                assert op in ("VAE", "DIT") and role in (
                    "boost",
                    "locked_low_" + op.lower(),
                )
                if role != "boost":
                    assert sp == primary and f == FRAMES[res][2]
                grid.append(
                    dict(
                        split="fit",
                        shape=shape_by_frame[f],
                        sp=sp,
                        target=ROLES[role],
                        op=op,
                    )
                )
            for op in ("VAE", "DIT"):
                parts = [q for q in grid if q["op"] == op]
                assert (
                    len(parts) == len(mnu) + 3
                    and sum(q["target"] > 0 for q in parts) == 1
                )
                assert {(q["sp"], q["shape"][1]) for q in parts if not q["target"]} == (
                    {(primary, frames) for frames in FRAMES[res][0]}
                    | {(k, FRAMES[res][2]) for k, _ in mnu}
                )
                for f in FRAMES[res][1]:
                    grid.append(
                        dict(
                            split="held",
                            shape=shape_by_frame[f],
                            sp=primary,
                            target=0,
                            op=op,
                        )
                    )
            largest = max(
                shape_by_frame.values(), key=lambda s: (s[0] * tokens(s), s[1])
            )
            spec = dict(
                kind="video-pilot",
                model=m,
                world=n,
                geometry=VIDEO[m],
                menu=mnu,
                res=res,
                acts="resident",
                canonical=PIN,
                source=digest(v["iters"]),
                inputs=digest(batch),
                anchors=digest(v["anchors_template"]),
                roles=ROLES,
                clocks=CLOCKS,
                grid=grid,
                largest=largest,
                sp1_group=True,
            )
            key = f"{n}-{cell}"
            write(dest / (key + ".json"), spec)
            info[key] = dict(
                tape=digest(v["iters"]),
                stage_sha=digest(v),
                workload=v["workload"],
                menu=mnu,
                boost=sum(q["target"] == 0 and q["split"] == "fit" for q in grid),
                locked=2,
                held=sum(q["split"] == "held" for q in grid),
            )
    assert len(info) == 18 and len(cases) == 9 and len(did) == 25
    write(dest / "videos.json", cases)
    return dict(
        cells=info,
        pure_unique=len(did),
        pure_across_cells=sum(len(v["menu"]) for v in info.values()),
    )


def generate(dest):
    check_list(base_dir() / "registration")
    files = manifest()
    for k in files:
        source(k, files)
    dest.mkdir(parents=True)
    docs = documents(json.loads(source(DOCS, files)), dest)
    vids = videos(json.loads(source(CLIPS, files)), dest)
    write(
        dest / "bindings.json",
        dict(
            pin=PIN,
            root=TREE,
            manifest=BUNDLE,
            checksums=files,
            docs=docs,
            video=vids,
            roles=ROLES,
        ),
    )
    seal(dest)
    print(
        "16 bundles OK",
        docs["exceptions"],
        vids["pure_unique"],
        vids["pure_across_cells"],
        filehash(dest / "SHA256SUMS"),
    )


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
