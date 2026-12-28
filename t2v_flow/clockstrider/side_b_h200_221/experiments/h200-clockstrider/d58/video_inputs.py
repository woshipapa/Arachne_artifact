"""Render the preregistered sparse grids with the original D46 batch sizes."""

import math
import sys
from pathlib import Path
from register import read, write, filehash, CLOCKS, VIDEO, pure, FRAMES


def task(shape, index, ranks, op):
    b, f, h, w = shape
    name = f"{b}_{f}_{w}_{h}_{index}_"
    args = dict(task_type=op)
    if op == "DIT":
        args["data_source_task"] = name + "VAE"
    return dict(name=name + op, gpus=list(ranks), args=args, slot=index, shape=shape)


def tokens(shape):
    _, f, h, w = shape
    return math.ceil(f / 4) * (h // 16) * (w // 16)


def vid_grid(folder, world, model, res):
    membership = read(folder / "video-anchors.json")[f"{world}-{model}-{res}"]
    inputs = read(folder / "videos.json")[res]["cases"]
    shapes = {}
    for row in inputs:
        for shape in row["shapes"]:
            assert shapes.setdefault(shape[1], shape) == shape
    grid = []
    for split, values in [
        ("fit", [[f, w, 0] for f, w in membership["boost"]] + [membership["lock"]]),
        ("held", [[f, w, 0] for f, w in membership["held"]]),
    ]:
        for op in ["VAE", "DIT"]:
            for f, w, hz in values:
                assert pure(model, w, world) == (w, 1)
                assert (f in FRAMES[res][1]) == (split == "held")
                grid.append(dict(split=split, shape=shapes[f], sp=w, target=hz, op=op))
    # One worst-case activation geometry. Never enter the fit or MAPE.
    largest = max(shapes.values(), key=lambda s: (s[0] * tokens(s), s[1]))
    return dict(
        kind="video-pilot",
        model=model,
        res=res,
        world=world,
        geometry=VIDEO[model],
        clocks=CLOCKS,
        menu=membership["menu"],
        acts="resident",
        largest=largest,
        anchors=filehash(folder / "video-anchors.json"),
        source=filehash(folder / "videos.json"),
        grid=grid,
    )


def generate(folder, dest):
    dest.mkdir()
    for w in (8, 16):
        for model in VIDEO:
            for res in FRAMES:
                spec = vid_grid(folder, w, model, res)
                write(dest / f"{w}-{model}-{res}.json", spec)
    with (dest / "SHA256SUMS").open("x") as out:
        for p in sorted(dest.glob("*.json")):
            print(filehash(p), p.name, sep="  ", file=out)


if __name__ == "__main__":
    generate(*map(Path, sys.argv[1:]))
