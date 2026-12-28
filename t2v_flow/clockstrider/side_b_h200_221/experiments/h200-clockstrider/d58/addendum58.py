"""Pin the Side A addendum independently from the existing immutable tapes."""

from pathlib import Path
import sys
from canonical58 import TREE, PIN, DOCS, CLIPS, CLOSE, D55, manifest
from plan58 import root, seal
from register import git, sha, write

ADD = "9c47a0ea53f9d4154a779a58d6d4bd8ec2c7cf59"
LISTING = "164acd1885d2b9259360bd61f99c53c447242b9881b57c9098d000073288a40a"
NOTE = "ADDENDUM_20261228_CODEX_AUDIT.md"


def verify():
    def blob(k):
        return git(root(), "show", f"{ADD}:{TREE}/{k}")

    new = blob("SHA256SUMS")
    assert sha(new) == LISTING
    old = manifest()
    checks = {}
    for line in new.decode().splitlines():
        h, k = line.split(maxsplit=1)
        assert k not in checks and h == sha(blob(k))
        checks[k] = h
    assert len(checks) == 17 and set(checks) == set(old) | {NOTE}
    changed = sorted(k for k in old if checks[k] != old[k])
    assert changed == [
        "scripts/common/build_master_bigtable_r107.py",
        "scripts/common/prepare_r106_gate_from_r108_r110.py",
    ]
    assert all(checks[k] == old[k] for k in (DOCS, CLIPS, CLOSE, D55))
    return dict(
        commit=ADD, listing=LISTING, unchanged_source=PIN, changed=changed, files=checks
    )


if __name__ == "__main__":
    target = Path(sys.argv[1])
    proof = verify()
    target.mkdir(parents=True)
    write(target / "bindings.json", proof)
    seal(target)
    print(proof["listing"], len(proof["files"]))
