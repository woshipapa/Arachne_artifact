"""In-memory negative controls on released Side B calibration records."""

from unittest import TestCase, main

from elasticity205 import EXP, HELD, ROOT, lines, text, video


def rows(n):
    return lines(ROOT / "results" / EXP / f"run-{n}" / "artifacts/outputs/cal.jsonl")


class Tests(TestCase):
    def test_independent_text(self):
        data = rows(34)
        original = list(text(data))
        self.assertEqual(len(original), 200)
        for r in data:
            if r["kind"] == "point" and r["s_full"] in HELD:
                for k in ("ms", "group_j", "sm_eff_mhz_mean", "ranks", "c4_frac"):
                    del r[k]
        self.assertEqual(original, list(text(data)))
        point = next(r for r in data if r["kind"] == "point" and r["s_full"] == 2048)
        point["ranks"][1]["e0_mj"] += 1
        with self.assertRaisesRegex(ValueError, "rank counter"):
            list(text(data))

    def test_independent_video(self):
        data = rows(31)
        original = list(video(data))
        self.assertEqual(len(original), 42)
        for r in data:
            if r["kind"] == "window" and "held" in r["roles"]:
                del r["parts"]
        self.assertEqual(original, list(video(data)))
        held = next(r for r in data if r["kind"] == "window" and "held" in r["roles"])
        held["roles"].append("cs")
        with self.assertRaisesRegex(ValueError, "role"):
            list(video(data))

    def test_ulysses(self):
        data = rows(31)
        for key, _ in data[0]["keys"]:
            if key[-2] == 3:
                key[-2] = 5
        for r in data:
            if r["kind"] == "window" and r["key"][-2] == 3:
                r["key"][-2] = 5
        with self.assertRaisesRegex(ValueError, "SP drift"):
            list(video(data))

    def test_sweep(self):
        data = rows(32)
        missing = next(r for r in data if r.get("direction") == "reverse")
        data.remove(missing)
        with self.assertRaisesRegex(ValueError, "incomplete video"):
            list(video(data))
        data.insert(1, data[1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            list(video(data))


if __name__ == "__main__":
    main()
