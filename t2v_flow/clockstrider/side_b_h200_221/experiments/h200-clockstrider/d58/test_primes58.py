from copy import deepcopy
from unittest import TestCase
from primes58 import binding, all_rows, coverage, unique
from register import ARMS


def fixture():
    # Mismatched groups between arms. Duplicate slot lengths within a group.
    base = dict(tasks=[dict(gpus=[0, 1], slots=[0, 1])])
    opt = dict(tasks=[dict(gpus=[0], slots=[0]), dict(gpus=[1], slots=[1])])
    records = [
        dict(
            source=dict(index=i, warmup=i < 10, lengths=[640 if i >= 10 else 712] * 2),
            base=base,
            l1=opt,
        )
        for i in range(60)
    ]
    p = dict(kind="flex", arms=list(ARMS), world=2, records=records, chronology={})
    p["chronology"]["shape_init"] = binding(p)
    return p


class Priming(TestCase):
    def test_unique(self):
        p = fixture()
        full = unique(all_rows(p))
        self.assertEqual(full, [(1, 640, (0,)), (1, 640, (1,)), (2, 640, (0, 1))])
        self.assertEqual(p["chronology"]["shape_init"]["rank_counts"], [2, 2])
        p["records"][59]["source"]["lengths"] = [113, 114]
        with self.assertRaises(AssertionError):
            all_rows(p)

    def test_guard(self):
        p = fixture()
        full = unique(all_rows(p))
        r = [
            dict(
                rank=i,
                n_before=50,
                n_after=50,
                shapes=[s for s in full if i in s[2]],
                layer_visits=4,
                delta_mj=10,
                start_ns=40,
                end_ns=42,
                rng_same=True,
                versions_same=True,
                timer_disabled=True,
                zero_grad=True,
            )
            for i in range(2)
        ]
        self.assertEqual(coverage(p, r), full)
        for k, v in [
            ("n_after", 51),
            ("n_before", 45),
            ("layer_visits", 3),
            ("zero_grad", False),
            ("shapes", r[0]["shapes"]),
            ("timer_disabled", False),
            ("versions_same", False),
            ("rng_same", False),
        ]:
            bad = deepcopy(r)
            bad[1][k] = v
            with self.assertRaises(AssertionError):
                coverage(p, bad)

    def test_uniform_audit_uses_20_warmup_windows(self):
        import gzip
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from primes58 import audit

        plan = fixture()
        plan.update(scheme="megatron", arms=["Megatron_Boost", "Megatron_L2_DVFS"])
        for row in plan["records"]:
            row["l1"] = row["base"]
        spec = plan["chronology"]["shape_init"] = binding(plan)
        self.assertEqual(spec["after"], 20)
        self.assertEqual(spec["rank_counts"], [1, 1])
        proof = [
            dict(
                rank=i,
                n_before=20,
                n_after=20,
                start_ns=38,
                end_ns=39,
                delta_mj=10,
                rng_same=True,
                versions_same=True,
                timer_disabled=True,
                zero_grad=True,
                layer_visits=2,
                shapes=[[2, 640, [0, 1]]],
            )
            for i in range(2)
        ]
        with TemporaryDirectory() as folder:
            path = Path(folder)
            src = path / "shape-init.json"
            src.write_text(json.dumps(proof))
            for i in range(2):
                with gzip.open(path / f"telemetry-{i:02d}.jsonl.gz", "xt") as f:
                    for j in range(120):
                        row = dict(i=j, pre=j * 2, post=j * 2, e0=j * 12, e1=j * 12 + 1)
                        print(json.dumps(row), file=f)
            self.assertEqual(audit(plan, [path])["calls"], 2)
            proof[1]["end_ns"] = 41
            src.write_text(json.dumps(proof))
            with self.assertRaises(AssertionError):
                audit(plan, [path])
