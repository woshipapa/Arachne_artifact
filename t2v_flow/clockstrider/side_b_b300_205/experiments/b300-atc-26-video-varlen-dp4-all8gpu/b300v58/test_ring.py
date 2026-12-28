"""Offline invariants using ephemeral synthetic fixture data only."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ring import configuration, WORLD, SP, summarize, builder, audit, bench


def check():
    builder()
    with TemporaryDirectory() as td:
        root = Path(td)
        for model in bench.MODELS:
            cfg = configuration(model)
            assert len(cfg["pairs"]) == 6
            cfg.update(
                measured=True,
                post_reset=[
                    dict(reset_ack=True, loaded_peak_mhz=2032, highest_lock_mhz=1500)
                    for _ in range(WORLD)
                ],
            )
            steps = []
            for i, pair in enumerate(cfg["pairs"]):
                assert (
                    pair["heads"] % SP == 0
                    and pair["raw_tokens"]
                    <= SP * pair["local_tokens"]
                    == pair["global_tokens"]
                )
                for arm in pair["arms"]:
                    for j in range(60):
                        cost = 10000 if j < 10 else 1
                        ranks = [
                            dict(
                                rank=r,
                                wall_ms=cost,
                                fence_ms=2 * cost,
                                mJ=[1, 101, 105],
                                observed_mhz=1500,
                                a2a_ms=float(arm["r"] == 1),
                                ring_ms=float(arm["u"] == 1),
                                peak_vram_bytes=cost,
                            )
                            for r in range(WORLD)
                        ]
                        steps.append(
                            dict(
                                pair=i,
                                index=j,
                                method=arm["method"],
                                measured=j >= 10,
                                ranks=ranks,
                                target_mhz=pair["target_mhz"],
                            )
                        )
                    arm.update(summarize(arm, steps[-60:]))
                    assert arm["wall_ms"] == arm["peak_vram_bytes"] == 1
            target = root / (model + ".json")
            target.write_text(json.dumps(cfg))
            timeline = root / "iter_progress.jsonl"
            timeline.write_text("".join(json.dumps(q) + "\n" for q in steps))
            assert len(audit(target)) == 6
            for field, key in (("rank", 3), ("ring_ms", 9), ("mJ", [4, 3, 1])):
                q = steps[23]["ranks"][0]
                before = q[field]
                q[field] = key
                timeline.write_text("".join(json.dumps(s) + "\n" for s in steps))
                try:
                    audit(target)
                except ValueError:
                    pass
                else:
                    raise AssertionError(f"accepted damaged {field}")
                q[field] = before
            timeline.unlink()
    print("R104 CPU fixtures passed for all models")


if __name__ == "__main__":
    check()
