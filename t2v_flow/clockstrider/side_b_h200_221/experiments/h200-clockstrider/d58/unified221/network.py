"""Accept only a measured, pre-registered transport probe from the same two nodes."""

from plan58 import base_dir, check_list, committed
from register import read
from site58 import workers


def link_receipt(folder):
    manifest = base_dir() / "unified-link" / folder.name
    check_list(manifest)
    ref = read(manifest / "link.json")
    proof = base_dir() / "raw" / ref["probe"]
    assert ref["probe_sha"] == committed(proof / "SHA256SUMS")
    for a, b in zip(workers(proof), workers(folder), strict=True):
        assert a["identity"] == b["identity"] and a["rank"] == b["rank"]
    assert ref["medium"] in ("Gloo/TCP", "IB")
    assert ref["MiB_s"] > 0 and ref["wait_w"] > 0 and ref["channels"] in (0, 4, 8, 16)
    return dict(ref, manifest=committed(manifest / "SHA256SUMS"))
