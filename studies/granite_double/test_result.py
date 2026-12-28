"""Run in the offline analysis directory, using the synthetic fixture only."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

import make_cells_double as scorer
import make_cells_result as m
import make_cells_twins as twin


class DecisionTest(unittest.TestCase):
    def test_precedence_and_thresholds(self):
        for end, second, w, losses, t, f, verdict in (
            (0, 12, 12, 0, [3] * 4, [3, 3, 2, 2, 2], "non_discriminating"),
            (228, 240, 12, 0, [3] * 4, [3, 3, 2, 2, 2], "non_discriminating"),
            (1, 13, 12, 0, [3] * 4, [3, 3, 2, 2, 2], "second"),
            (13, 1, 0, 12, [-3] * 4, [-3, -3, -2, -2, -2], "end"),
            (22, 24, 7, 5, [2, 0, 0, 0], [1, 1, 0, 0, 0], "inconclusive"),
            (40, 52, 12, 0, [12, 0, 0, 0], [3, 3, 2, 2, 2], "inconclusive"),
            (40, 52, 12, 0, [3] * 4, [4, 4, 4, 0, 0], "inconclusive"),
            (82, 82, 0, 0, [0] * 4, [0] * 5, "non_discriminating"),
        ):
            self.assertEqual(m.direction(end, second, w, losses, t, f), verdict)

    def test_control_failure_overrides_advantage(self):
        for a, b, good, states, penalty, expected in (
            ("second", "second", True, True, True, "second"),
            ("second", "end", True, True, True, "inconclusive"),
            ("second", "non_discriminating", True, True, True, "non_discriminating"),
            ("second", "second", False, True, True, "suspended"),
            ("second", "second", True, False, True, "suspended"),
            ("second", "second", True, True, False, "suspended"),
        ):
            data = [
                dict(seed=s, controls_ok=(i == 0 or good), primary={"direction": v})
                for i, (s, v) in enumerate(zip(m.SEEDS, (a, b), strict=True))
            ]
            self.assertEqual(m.adjudicate(data, states, penalty), expected)

    def test_forced_pattern(self):
        result = m.reconcile(
            m.read("fixture-cells.json"),
            m.read("fixture-recount.json"),
            m.read("fixture-twins.json"),
            m.read("fixture-sanity.json"),
            "synthetic.jsonl.gz",
            28101,
        )
        self.assertTrue(result["controls_ok"])
        self.assertEqual(result["primary"]["direction"], "second")
        self.assertEqual(result["primary"]["only_second"], 240)
        self.assertEqual(result["strata"]["both_new"][m.END]["reversed_role"], 1920)
        self.assertEqual(result["strata"]["familiar"][m.END]["I8"], 240)
        self.assertEqual(result["strata"]["both_new"]["two_slot_positional"]["I8"], 0)

    def test_logit_corruption_and_dropped_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            corrupt = Path(tmp) / "corrupt.gz"
            partial = Path(tmp) / "partial.gz"
            changed = False
            with (
                gzip.open("synthetic.jsonl.gz", "rt") as source,
                gzip.open(corrupt, "wt", 1) as out,
                gzip.open(partial, "wt", 1) as short,
            ):
                for i, line in enumerate(source):
                    if i:
                        short.write(line)
                    if not changed and '"condition":"swapped"' in line:
                        row = json.loads(line)
                        row["label_logits"][row["predicted_label"]] += 0.05
                        line = json.dumps(row) + "\n"
                        changed = True
                    out.write(line)
            self.assertTrue(changed)
            with self.assertRaisesRegex(ValueError, "twin logits differ"):
                twin.analyze(corrupt)
            with self.assertRaises(ValueError):
                scorer.recount(m.read("design.json"), partial)


if __name__ == "__main__":
    unittest.main()
