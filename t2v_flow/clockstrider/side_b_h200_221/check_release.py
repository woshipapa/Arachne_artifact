"""Check the review snapshot. Optional --upstream roots are entirely local."""

import argparse
import csv
import hashlib
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parent


def read(name):
    path = BASE / name
    if (
        not path.is_file()
        or path.is_symlink()
        or not path.resolve().is_relative_to(BASE)
    ):
        raise ValueError(name)
    return path.read_bytes()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", action="append", default=[], metavar="NAME=PATH")
    options = parser.parse_args()
    roots = dict(p.split("=", 1) for p in options.upstream)
    seen = set()
    for line in read("SHA256SUMS").decode().splitlines():
        h, name = line.split("  ", 1)
        data = read(name)
        if name in seen or hashlib.sha256(data).hexdigest() != h:
            raise ValueError(name)
        if name.endswith(".py"):
            compile(data, name, "exec")
        seen.add(name)
    actual = {
        str(p.relative_to(BASE))
        for p in BASE.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    if actual != seen | {"SHA256SUMS"}:
        raise ValueError(sorted(actual ^ (seen | {"SHA256SUMS"})))
    print("Review files checked", len(seen))
    required = set()
    checked = 0
    for row in csv.DictReader(
        read("UPSTREAM.tsv").decode().splitlines(), delimiter="\t"
    ):
        label = row["repository"]
        required.add(label)
        if label in roots:
            obj = row["pin"] + ":" + row["source"]
            data = subprocess.check_output(["git", "-C", roots[label], "show", obj])
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(obj)
            checked += 1
    if set(roots) - required:
        raise ValueError("Unknown upstream repository")
    print("Pinned upstream files checked", checked)
    if required - set(roots):
        print("Not supplied", *sorted(required - set(roots)))


if __name__ == "__main__":
    main()
