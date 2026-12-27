"""Standalone contract tests for granite_checks; no model dependencies."""

import gzip
import hashlib
import importlib.util
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "superpowers"
    / "research"
    / "2026-12-20-latent-bridge-zo"
    / "granite_checks.py"
)
SPEC = importlib.util.spec_from_file_location("granite_checks", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"cannot load {MODULE_PATH}")
granite_checks = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(granite_checks)


def valid_design():
    names = [f"name-{index:03d}" for index in range(143)]
    templates = [10, 11, 12, 13]
    seeds = []
    for seed in range(5):
        held_out_splits = []
        partitions = [names[index::4] for index in range(4)]
        for test_names in partitions:
            test_set = set(test_names)
            held_out_splits.append(
                {
                    "train_names": [name for name in names if name not in test_set],
                    "test_names": list(test_names),
                    "test_templates": list(templates),
                    "train_templates": [20 + seed],
                }
            )
        seeds.append(
            {
                "seed": seed,
                "game_templates": list(templates),
                "regimes": {
                    "held_out_names": {"splits": held_out_splits},
                    "seen_names": {
                        "splits": [
                            {
                                "train_names": list(names),
                                "test_names": list(names),
                                "test_templates": list(templates),
                                "train_templates": [20 + seed],
                            }
                        ]
                    },
                },
            }
        )
    return names, seeds, templates


def valid_row(expected):
    target = "name-000"
    template = 10
    fold, label, pool = expected[0, "held_out_names", target, template]
    candidates = [name for name in sorted(pool) if name != target][:4]
    candidates[label] = target
    donor = next(name for index, name in enumerate(candidates) if index != label)
    return {
        "condition": "deranged_in_candidates",
        "fold": fold,
        "correct_label": label,
        "predicted_label": label,
        "template": template,
        "seed": 0,
        "regime": "held_out_names",
        "target": target,
        "candidates": candidates,
        "correct": True,
        "logp_correct": -0.5,
        "delta_accuracy_vs_no_message": 0.25,
        "delta_logp_vs_no_message": 0.125,
        "donor": donor,
    }


class RowStreamTests(unittest.TestCase):
    def test_reads_the_open_file_and_hashes_its_bytes_after_path_replacement(self):
        old_text = b'{"source":"old"}\n' + os.urandom(200_000).hex().encode() + b"\n"
        old_bytes = gzip.compress(old_text)
        replacement_bytes = gzip.compress(b'{"source":"new"}\n')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl.gz"
            replacement = Path(directory) / "replacement.gz"
            path.write_bytes(old_bytes)
            replacement.write_bytes(replacement_bytes)

            with granite_checks.row_stream(path) as (text, digest):
                self.assertEqual(text.readline(), '{"source":"old"}\n')
                os.replace(replacement, path)
                self.assertEqual(text.read().encode(), old_text.split(b"\n", 1)[1])

            self.assertEqual(digest.hexdigest(), hashlib.sha256(old_bytes).hexdigest())
            self.assertEqual(path.read_bytes(), replacement_bytes)

    def test_rejects_a_stream_that_the_caller_did_not_exhaust(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl.gz"
            path.write_bytes(gzip.compress(b"first\nsecond\n"))
            with self.assertRaisesRegex(ValueError, "rows stream not exhausted"):
                with granite_checks.row_stream(path) as (text, _digest):
                    self.assertEqual(text.readline(), "first\n")


class StrictPrimitiveTests(unittest.TestCase):
    def test_index_rejects_bool_and_out_of_range_values(self):
        self.assertIsNone(granite_checks.index(3, 4, "label"))
        for value in (True, False, -1, 4, 1.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                granite_checks.index(value, 4, "label")

    def test_finite_and_same_value_keep_numeric_types_strict(self):
        self.assertTrue(granite_checks.finite(1))
        self.assertTrue(granite_checks.finite(1.0))
        self.assertFalse(granite_checks.finite(True))
        self.assertFalse(granite_checks.finite(float("nan")))
        self.assertFalse(granite_checks.finite(float("inf")))
        self.assertTrue(granite_checks.same_value(1.0, 1.01, 0.02))
        self.assertFalse(granite_checks.same_value(float("nan"), float("nan"), 1.0))
        self.assertFalse(granite_checks.same_value(1, True, 0.0))
        self.assertFalse(granite_checks.same_value([1.0], [1], 0.0))


class DesignAndCoverageTests(unittest.TestCase):
    def test_accepts_complete_name_and_template_grid(self):
        names, seeds, templates = valid_design()
        expected = granite_checks.design(names, seeds)
        self.assertEqual(len(expected), 5 * 2 * len(names) * len(templates))
        key = (0, "held_out_names", names[7], templates[2])
        fold, label, pool = expected[key]
        self.assertEqual(fold, 3)
        self.assertEqual(label, (7 + 2) % 4)
        self.assertIn(names[7], pool)

    def test_rejects_name_template_seed_and_coverage_errors(self):
        names, seeds, _ = valid_design()

        duplicate_names = list(names)
        duplicate_names[-1] = duplicate_names[0]
        with self.assertRaisesRegex(ValueError, "invalid name inventory"):
            granite_checks.design(duplicate_names, seeds)

        bad_seed_order = [dict(item) for item in seeds]
        bad_seed_order[0] = dict(bad_seed_order[0], seed=True)
        with self.assertRaisesRegex(ValueError, "invalid summary seed"):
            granite_checks.design(names, bad_seed_order)

        bad_template = [dict(item) for item in seeds]
        bad_template[0] = dict(bad_template[0], game_templates=[10, 11, 12, True])
        with self.assertRaisesRegex(ValueError, "invalid template"):
            granite_checks.design(names, bad_template)

        missing_name = [dict(item) for item in seeds]
        first = dict(missing_name[0])
        first_regimes = dict(first["regimes"])
        held_out = dict(first_regimes["held_out_names"])
        splits = [dict(split) for split in held_out["splits"]]
        splits[0]["test_names"] = splits[0]["test_names"][:-1]
        held_out["splits"] = splits
        first_regimes["held_out_names"] = held_out
        first["regimes"] = first_regimes
        missing_name[0] = first
        with self.assertRaises(ValueError):
            granite_checks.design(names, missing_name)

        leaking_template = [dict(item) for item in seeds]
        first = dict(leaking_template[0])
        first_regimes = dict(first["regimes"])
        held_out = dict(first_regimes["held_out_names"])
        split = dict(held_out["splits"][0])
        split["train_templates"] = [split["test_templates"][0]]
        held_out["splits"] = [split, *held_out["splits"][1:]]
        first_regimes["held_out_names"] = held_out
        first["regimes"] = first_regimes
        leaking_template[0] = first
        with self.assertRaisesRegex(ValueError, "template leak"):
            granite_checks.design(names, leaking_template)


class MarkerAndRowTests(unittest.TestCase):
    def test_markers_accept_ordered_rows_and_reject_bad_types_or_order(self):
        self.assertFalse(granite_checks.marker({"seed": 2}, 2))
        self.assertTrue(granite_checks.marker({"seed_complete": 2}, 2))
        invalid = (
            ({"seed": True}, 1),
            ({"seed": 1}, 2),
            ({"seed_complete": 2}, 1),
            ({"seed_complete": 2, "extra": 0}, 2),
            ({"seed_complete": False}, 0),
        )
        for row, current in invalid:
            with self.subTest(row=row, current=current), self.assertRaises(ValueError):
                granite_checks.marker(row, current)

    def test_valid_row_and_invalid_draw_boolean_and_nonfinite_metrics(self):
        names, seeds, _ = valid_design()
        expected = granite_checks.design(names, seeds)
        row = valid_row(expected)
        self.assertIsNone(granite_checks.validate_row(row, expected))
        self.assertIsNone(
            granite_checks.validate_row(
                dict(row, condition="deranged", derangement=2), expected
            )
        )

        for draw in (True, 4):
            bad_draw = dict(row, condition="deranged", derangement=draw)
            with self.subTest(draw=draw), self.assertRaisesRegex(ValueError, "invalid draw"):
                granite_checks.validate_row(bad_draw, expected)

        for field, value in (
            ("logp_correct", math.nan),
            ("delta_accuracy_vs_no_message", math.inf),
            ("delta_logp_vs_no_message", -math.inf),
        ):
            bad_numeric = dict(row, **{field: value})
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, f"nonfinite {field}"),
            ):
                granite_checks.validate_row(bad_numeric, expected)

        bad_correct_type = dict(row, correct=1)
        with self.assertRaisesRegex(ValueError, "non-boolean correctness"):
            granite_checks.validate_row(bad_correct_type, expected)

        wrong_label = dict(row, correct=False)
        with self.assertRaisesRegex(ValueError, "incorrect correctness flag"):
            granite_checks.validate_row(wrong_label, expected)

    def test_row_coverage_and_marker_fields_match_design(self):
        names, seeds, _ = valid_design()
        expected = granite_checks.design(names, seeds)
        row = valid_row(expected)

        bad_fold = dict(row, fold=(row["fold"] + 1) % 4)
        with self.assertRaisesRegex(ValueError, "fold or label differs"):
            granite_checks.validate_row(bad_fold, expected)

        bad_candidates = dict(row, candidates=row["candidates"][:-1])
        with self.assertRaisesRegex(ValueError, "invalid candidates"):
            granite_checks.validate_row(bad_candidates, expected)

        missing_draw = dict(row, condition="deranged")
        with self.assertRaisesRegex(ValueError, "missing draw"):
            granite_checks.validate_row(missing_draw, expected)

        out_of_pool_donor = dict(row, donor="outside-pool")
        with self.assertRaisesRegex(ValueError, "invalid donor"):
            granite_checks.validate_row(out_of_pool_donor, expected)


class FitGridTests(unittest.TestCase):
    def test_accepts_held_out_fits_and_rejects_bad_coverage_or_penalty(self):
        grid = [0.01, 0.1, 1.0]
        records = [
            {"fold": fold, "alpha": 0.1, "lambda_at_grid_edge": False}
            for fold in range(4)
        ]
        self.assertIsNone(granite_checks.validate_fits(records, True, grid))

        with self.assertRaisesRegex(ValueError, "duplicate fit fold"):
            granite_checks.validate_fits([*records[:3], dict(records[0])], True, grid)

        wrong_edge = [dict(record) for record in records]
        wrong_edge[0] = dict(wrong_edge[0], alpha=0.01, lambda_at_grid_edge=False)
        with self.assertRaisesRegex(ValueError, "incorrect grid-edge flag"):
            granite_checks.validate_fits(wrong_edge, True, grid)

        bool_alpha = [dict(record, alpha=True) for record in records]
        with self.assertRaisesRegex(ValueError, "penalty not on grid"):
            granite_checks.validate_fits(bool_alpha, True, grid)

        with self.assertRaisesRegex(ValueError, "penalty grid order"):
            granite_checks.validate_fits(records, True, [0.1, 0.01, 1.0])

    def test_accepts_seen_name_fit_and_rejects_fold_or_empty_grid(self):
        record = {"alpha": 0.1, "lambda_at_grid_edge": False}
        self.assertIsNone(granite_checks.validate_fits([record], False, [0.01, 0.1, 1.0]))
        with self.assertRaisesRegex(ValueError, "unexpected seen-name fold"):
            granite_checks.validate_fits([dict(record, fold=0)], False, [0.01, 0.1, 1.0])
        with self.assertRaisesRegex(ValueError, "invalid penalty grid"):
            granite_checks.validate_fits([record], False, [])


if __name__ == "__main__":
    unittest.main()


def test_isolated_launch_reaches_argument_check_without_reading_archives(tmp_path):
    script = MODULE_PATH.with_name("make_cells21.py")
    result = subprocess.run(
        [sys.executable, "-I", str(script)], cwd=tmp_path, capture_output=True, text=True,
        timeout=20, check=False,
    )
    assert result.returncode == 1
    assert result.stderr.strip() == "STOP: expected <summary json> <rows jsonl.gz> <out json>"
    assert not list(tmp_path.iterdir())
