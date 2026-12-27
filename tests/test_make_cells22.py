"""Contract tests for make_cells22 on small fabricated runs; no model dependencies.

The fabricated design keeps one seed, one regime, two sources and one sender block.
The rows are built here from the definitions of compose_bridge.py. The summary of the
wiring tests is assembled with the script's own reports, so those tests only show that
a fault is caught; HandValueTests states the recounted values by hand.
"""

import contextlib
import copy
import gzip
import hashlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "superpowers"
    / "research"
    / "2026-12-20-latent-bridge-zo"
    / "make_cells22.py"
)
SPEC = importlib.util.spec_from_file_location("make_cells22", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"cannot load {SCRIPT}")
cells22 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = cells22
SPEC.loader.exec_module(cells22)

DESIGN = cells22.Design(
    seeds=(0,),
    sources=("two_slot", "delimiter_token"),
    sender_blocks=(11,),
    regimes=("seen_pairs",),
    forwards=30,
    rows=17280,
)
COLOURS = ("red", "blue", "green", "yellow", "black", "white")
NOUNS = (("cube", "ball"), ("box", "cup"), ("book", "chair"), ("bottle", "plate"))
PAIRS = [(i, (i + f) % 6) for f in range(1, 6) for i in range(6)]


def donor_of(condition, pid):
    pair, context = divmod(pid, 32)
    a, b = PAIRS[pair]
    absent = min(set(range(6)) - {a, b})
    donor = {
        "intact": (a, b),
        "deranged": ((a + 1) % 6, (b + 1) % 6),
        "swapped": (b, a),
        "single_change_first": (absent, b),
        "single_change_second": (a, absent),
    }[condition]
    return PAIRS.index(donor) * 32 + context, donor


def make_row(key, item, fold):
    """A coherent row: the receiver is always right, except without a message."""
    seed, source, sender_block, receiver_block, regime, condition = key
    pid, obj = divmod(item, 2)
    pair, context = divmod(pid, 32)
    base = context % 16
    colours = [COLOURS[i] for i in PAIRS[pair]]
    nouns = list(NOUNS[base % 4])
    reverse = context >= 16
    sender_nouns = nouns[::-1] if reverse else nouns
    correct = (pair + context + 2 * obj + seed) % 4
    candidates = [c for c in COLOURS if c not in colours][:2] + [colours[1 - obj]]
    candidates.insert(correct, colours[obj])
    predicted = correct if condition != "no_message" else 0
    logits = [1.0 if i == predicted else 0.0 for i in range(4)]
    logp = logits[correct] - math.log(math.fsum(math.exp(v) for v in logits))
    row = dict(
        seed=seed,
        condition=condition,
        profile_id=pid,
        context=context,
        nouns=nouns,
        sender_order="reversed" if reverse else "forward",
        fit_order=None if regime is None else "both",
        sender_nouns=sender_nouns,
        receiver_nouns=sender_nouns if condition == "full_text_sender_order" else nouns,
        template=(base // 4 + base % 4) % 4,
        ordered_pair=colours,
        object_index=obj,
        question_template=obj,
        candidates=candidates,
        correct_label="ABCD"[correct],
        predicted_label="ABCD"[predicted],
        correct=predicted == correct,
        logp_correct=logp,
        label_logits=dict(zip("ABCD", logits, strict=True)),
    )
    if condition in cells22.DONOR_CONDITIONS:
        donor, donor_pair = donor_of(condition, pid)
        row.update(
            source=source,
            sender_block=sender_block,
            donor_profile_id=donor,
            donor_pair=[COLOURS[i] for i in donor_pair],
            donor_offset=(donor_pair[1] - donor_pair[0]) % 6,
        )
    if receiver_block is not None:
        row.update(receiver_block=receiver_block, regime=regime)
    if fold is not None and condition != "receiver_to_receiver":
        row["fold"] = fold
    return row


def make_rows():
    groups = cells22.expected_groups(DESIGN)
    return [
        make_row(key, item, fold) for key, items in groups.items() for item, fold in items.items()
    ]


def loaded(rows):
    result = cells22.Rows(DESIGN)
    for row in rows:
        result.add(row)
    return result


def selection(source):
    keys = [str(a) for a in cells22.GRID]
    accuracy = {k: 0.5 for k in keys}
    accuracy["1.0"] = accuracy["10.0"] = 1.0
    logp = {k: -1.0 for k in keys}
    logp["10.0"] = -0.5
    error = {k: 0.5 for k in keys}
    error["0.01"] = 0.25

    def orders(curve):
        return {o: dict(curve) for o in ("forward", "reversed")}

    flags = dict(grid_edge=False, edge_saturated=False)
    return dict(
        fold=0,
        penalties=[2.0] * (2 if source.startswith("two_slot") else 1),
        game=dict(
            alpha=10.0,
            **flags,
            inner_criterion_by_alpha=logp,
            inner_best_second_gap=0.5,
            selection_criterion="accuracy",
            inner_accuracy_by_alpha=accuracy,
            n_tied_at_max_accuracy=2,
            inner_criterion_by_alpha_by_sender_order=orders(logp),
            inner_accuracy_by_alpha_by_sender_order=orders(accuracy),
        ),
        reconstruction=dict(
            alpha=0.01,
            **flags,
            inner_criterion_by_alpha=error,
            inner_best_second_gap=0.25,
            inner_criterion_by_alpha_by_sender_order=orders(error),
        ),
    )


def filled(value):
    """Stand-ins for what the script copies instead of recounting."""
    if isinstance(value, cells22.Copied):
        return [0.0, 1.0] if value.test([0.0, 1.0]) else 2000
    if isinstance(value, dict):
        return {k: filled(v) for k, v in value.items()}
    return value


def paired_block(items, left, right):
    def one(items, rates):
        out = filled(cells22.paired(items, left, right, rates))
        out["per_pair"] = [dict(value, pair=list(pair)) for pair, value in out["per_pair"].items()]
        return out

    block = one(items, False)
    block["per_query"] = [
        dict(one([i for i in items if i % 2 == obj], True), object_index=obj) for obj in (0, 1)
    ]
    return block


def make_summary(rows):
    g = rows.groups
    base = g[0, None, None, None, None, "no_message"]
    controls = {
        name: cells22.report(
            sorted(base),
            g[0, None, None, None, None, name],
            base,
            False,
            modal=name == "no_message",
        )
        for name in cells22.CONTROLS
    }
    control = g[0, None, None, 0, "seen_pairs", "receiver_to_receiver"]
    controls["receiver_to_receiver"] = dict(
        cells22.report(sorted(control), control, base, False), alpha=0.1
    )
    cells = []
    for source in DESIGN.sources:
        tables = {k: g[0, source, 11, 0, "seen_pairs", k] for k in cells22.DONOR_CONDITIONS}
        tables["mean_only"] = g[0, None, None, 0, "seen_pairs", "mean_only"]
        tables["no_message"] = base
        items = sorted(tables["intact"])
        conditions = {
            k: cells22.condition_report("seen_pairs", k, items, tables[k], base)
            if k in cells22.DONOR_CONDITIONS
            else cells22.report(items, tables[k], base, False)
            for k in cells22.CONDITIONS
        }
        names = ("intact_minus_deranged", "intact_minus_no_message")
        controls_of = dict(zip(names, ("deranged", "no_message"), strict=True))
        paired = {
            n: paired_block(items, tables["intact"], tables[k]) for n, k in controls_of.items()
        }
        paired["by_sender_order"] = {
            o: {
                n: paired_block(
                    [i for i in items if cells22.PROFILES[i // 2]["order"] == o],
                    tables["intact"],
                    tables[k],
                )
                for n, k in controls_of.items()
            }
            for o in ("forward", "reversed")
        }
        x = dict(
            fit_order="both",
            conditions=conditions,
            selections=[selection(source)],
            paired=paired,
        )
        if source == "delimiter_token":
            intact = cells22.report(items, tables["intact"], base, True)
            x["intact_by_alpha"] = {str(a): copy.deepcopy(intact) for a in cells22.GRID}
            x["intact_by_alpha_note"] = cells22.ALPHA_CURVE_NOTE
        cells.append(
            dict(source=source, sender_block=11, receiver_block=0, regimes=dict(seen_pairs=x))
        )
    contexts = [12, 13, 14, 15, 28, 29, 30, 31]
    return dict(
        complete=True,
        config=dict(
            seeds=[0],
            batch_size=88,
            smoke=False,
            game_alphas=list(cells22.GRID),
            noun_orders="both",
            receiver_blocks=[0],
            sender_blocks=[11],
            fit_orders=["forward", "reversed"],
            context_holdout=["template", "noun_pair"],
            mean_only_control=True,
            test_alpha_curve=True,
            selection_criterion="accuracy",
            matched_fit_size=True,
            regimes=["seen_pairs"],
            sender_rev="s" * 40,
            receiver_rev="r" * 40,
        ),
        measured_regimes=["seen_pairs"],
        noun_orders="both",
        game_alpha_grid=list(cells22.GRID),
        sender_blocks=[11],
        receiver_blocks=[0],
        seen_pairs_two_slot_sender_block=11,
        colours=list(COLOURS),
        control_thresholds=dict(cells22.CONTROL_THRESHOLDS),
        seed_dependence=cells22.SEED_DEPENDENCE,
        planned_forwards=dict(total=30, per_seed=30, cells=2),
        batched_forwards=30,
        matched_fit_assignment={
            tag: [
                dict(
                    base_context=base,
                    nouns=list(NOUNS[base % 4]),
                    template=(base // 4 + base % 4) % 4,
                    order="reversed" if context >= 16 else "forward",
                    context=context,
                )
                for base, context in enumerate(cells22.matched_contexts(tag))
            ]
            for tag in "ab"
        },
        code_sha256={},
        per_seed=[
            dict(
                seed=0,
                complete=True,
                batched_forwards=30,
                planned_forwards=30,
                batched_forwards_by_phase=dict(matrix=30),
                splits=[
                    dict(
                        regime="seen_pairs",
                        fold=0,
                        measured=True,
                        test_templates=contexts,
                        test_names=list(range(30)),
                    )
                ],
                controls=controls,
                cells=cells,
                seen_pairs_two_slot_at_least_0_80=[True, True],
            )
        ],
    )


class RowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = make_rows()

    def first(self, condition):
        return copy.deepcopy(next(r for r in self.rows if r["condition"] == condition))

    def rejects(self, row, reason):
        with self.assertRaisesRegex(cells22.Stop, reason):
            cells22.Rows(DESIGN).add(row)

    def test_accepts_the_complete_design(self):
        rows = loaded(self.rows)
        rows.finish()
        self.assertEqual(rows.count, 6 * 1920 + 480 + 480 + 2 * 5 * 480)

    def test_rejects_a_false_correctness_flag(self):
        row = self.first("intact")
        row["correct"] = False
        self.rejects(row, "correct flag")

    def test_rejects_labels_and_probabilities_that_differ_from_the_logits(self):
        row = self.first("intact")
        row["predicted_label"] = next(x for x in "ABCD" if x != row["predicted_label"])
        self.rejects(row, "not the argmax")
        row = self.first("intact")
        row["logp_correct"] -= 1e-6
        self.rejects(row, "logp_correct")

    def test_rejects_a_duplicate_row(self):
        rows = cells22.Rows(DESIGN)
        rows.add(self.first("intact"))
        with self.assertRaisesRegex(cells22.Stop, "duplicate row"):
            rows.add(self.first("intact"))

    def test_rejects_a_missing_row(self):
        with self.assertRaisesRegex(cells22.Stop, "incomplete group"):
            loaded(self.rows[:-1]).finish()

    def test_rejects_bool_and_float_indices(self):
        for field, value in (
            ("seed", False),
            ("profile_id", False),
            ("context", 0.0),
            ("object_index", False),
            ("fold", False),
            ("sender_block", 11.0),
            ("donor_offset", 1.0),
        ):
            row = self.first("intact")
            row[field] = value
            with self.subTest(field=field):
                self.rejects(row, f"non-integer {field}")

    def test_rejects_a_donor_of_the_wrong_form(self):
        row = self.first("swapped")
        row["donor_profile_id"] = row["profile_id"]
        self.rejects(row, "donor profile")

    def test_rejects_a_query_that_changes_between_conditions(self):
        rows = cells22.Rows(DESIGN)
        rows.add(self.first("full_text"))
        row = self.first("native_R0")
        row["question_template"] = 1 - row["question_template"]
        with self.assertRaisesRegex(cells22.Stop, "query differs"):
            rows.add(row)


class SummaryCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = loaded(make_rows())
        cls.summary = make_summary(cls.rows)

    def audit(self, change=None):
        d = copy.deepcopy(self.summary)
        if change:
            change(d["per_seed"][0])
        audit = cells22.Audit()
        cells22.check_shared(audit, DESIGN, d)
        cells22.recount(audit, DESIGN, d, self.rows)
        return audit

    def caught(self, change, text):
        found = self.audit(change).mismatches
        self.assertTrue(any(text in message for message in found), found[:5])

    @staticmethod
    def cell(seed, source=0):
        return seed["cells"][source]["regimes"]["seen_pairs"]


class SummaryTests(SummaryCase):
    def test_accepts_a_summary_that_matches_its_rows(self):
        audit = self.audit()
        self.assertEqual(audit.mismatches, [])
        intact = self.cell(self.summary["per_seed"][0])["conditions"]["intact"]
        self.assertEqual((intact["total"], intact["correct"], intact["accuracy"]), (480, 480, 1.0))
        self.assertEqual(intact["by_sender_order"]["reversed"]["per_query"][1]["total"], 120)

    def test_catches_a_shared_control_that_differs_between_cells(self):
        def change(seed):
            self.cell(seed, 1)["conditions"]["mean_only"]["accuracy"] = 0.5

        self.caught(change, "differs between cells")

    def test_catches_an_absent_by_sender_order(self):
        def change(seed):
            del self.cell(seed)["conditions"]["intact"]["by_sender_order"]

        self.caught(change, "by_sender_order")

    def test_catches_an_int_replaced_by_a_float_or_a_bool(self):
        for value in (480.0, True):

            def change(seed, value=value):
                self.cell(seed)["conditions"]["intact"]["total"] = value

            with self.subTest(value=value):
                self.caught(change, "'total') summary")

    def test_catches_absent_or_incoherent_selections(self):
        self.caught(lambda s: self.cell(s)["selections"].clear(), "one entry per fold")

        def ties(seed):
            self.cell(seed)["selections"][0]["game"]["n_tied_at_max_accuracy"] = 1

        def fold(seed):
            self.cell(seed)["selections"][0]["fold"] = False

        def order(seed):
            del self.cell(seed)["selections"][0]["game"]["inner_accuracy_by_alpha_by_sender_order"]

        def alpha(seed):
            self.cell(seed)["selections"][0]["game"]["alpha"] = 1.0

        for change, text in (
            (ties, "tie count"),
            (fold, "fold False"),
            (order, "game fields"),
            (alpha, "expected 10.0"),
        ):
            with self.subTest(text=text):
                self.caught(change, text)

    def test_catches_wrong_alpha_keys_and_curve_entries(self):
        def key(seed):
            curve = self.cell(seed, 1)["intact_by_alpha"]
            curve["1"] = curve.pop("1.0")

        def selected(seed):
            self.cell(seed, 1)["intact_by_alpha"]["10.0"]["presence"] = 0.5

        def elsewhere(seed):
            self.cell(seed, 1)["intact_by_alpha"]["0.1"]["correct"] = 479

        for change, text in ((key, "alpha keys"), (selected, "presence"), (elsewhere, "counts")):
            with self.subTest(text=text):
                self.caught(change, text)

    def test_catches_a_wrong_or_absent_paired_contrast(self):
        def mean(seed):
            self.cell(seed)["paired"]["intact_minus_no_message"]["accuracy"]["mean"] = 0.0

        def queries(seed):
            del self.cell(seed)["paired"]["by_sender_order"]["forward"]["intact_minus_deranged"][
                "per_query"
            ]

        for change, text in ((mean, "'mean') summary"), (queries, "per_query absent")):
            with self.subTest(text=text):
                self.caught(change, text)

    def test_catches_wrong_threshold_flags(self):
        def change(seed):
            seed["seen_pairs_two_slot_at_least_0_80"] = [True, 1]

        self.caught(change, "seen_pairs_threshold")


class CoherenceTests(SummaryCase):
    """Checks on values that have no rows of their own, and on constants."""

    def curve(self, seed, alpha="0.1"):
        return self.cell(seed, 1)["intact_by_alpha"][alpha]

    def test_thresholds_and_notes_are_constants(self):
        def note(d):
            d["per_seed"][0]["cells"][1]["regimes"]["seen_pairs"]["intact_by_alpha_note"] = "x"

        def lowered(d):
            d["control_thresholds"]["recorded_seen_pairs_min"] = 0.5

        def extra(d):
            d["control_thresholds"]["other"] = 1

        def dependence(d):
            d["seed_dependence"] += "."

        cells22.check_run(self.summary, DESIGN)
        for change, text in (
            (lowered, "control_thresholds"),
            (extra, "control_thresholds"),
            (dependence, "seed_dependence"),
            (note, "intact_by_alpha_note"),
        ):
            d = copy.deepcopy(self.summary)
            change(d)
            with self.subTest(text=text), self.assertRaisesRegex(cells22.Stop, text):
                cells22.check_run(d, DESIGN)

    def test_threshold_flags_ignore_the_threshold_of_the_summary(self):
        d = copy.deepcopy(self.summary)
        d["control_thresholds"]["recorded_seen_pairs_min"] = 2.0
        audit = cells22.Audit()
        cells22.recount(audit, DESIGN, d, self.rows)
        self.assertEqual(audit.mismatches, [])

    def test_catches_each_incoherent_value_of_an_unselected_curve_entry(self):
        for field, value, text in (
            ("presence", 1 - 1 / 960, "presence"),
            ("binding", 0.5, "binding"),
            ("binding", None, "binding"),
            ("other_present_rate", 0.25, "other_present_rate"),
            ("predicted_labels", dict(A=480, B=480, C=0, D=0), "predicted_labels"),
            ("donor_follow_rate", 0.5, "donor_follow_rate"),
            ("delta_accuracy_vs_no_message", 0.125, "delta_accuracy_vs_no_message"),
            ("delta_logp_vs_no_message", 0.125, "delta_logp_vs_no_message"),
            ("mean_logp_correct", 0.5, "mean_logp_correct"),
        ):

            def change(seed, field=field, value=value):
                self.curve(seed)[field] = value

            with self.subTest(field=field, value=value):
                self.caught(change, f"'0.1') {text}")

    def test_catches_queries_and_orders_that_do_not_add_up(self):
        def moved(block):
            top = max(block["predicted_labels"], key=block["predicted_labels"].get)
            other = next(x for x in "ABCD" if x != top)
            block["predicted_labels"][top] -= 1
            block["predicted_labels"][other] += 1

        for pick, text in (
            (lambda e: e, "queries do not add up"),
            (lambda e: e["per_query"][0], "queries do not add up"),
            (lambda e: e["by_sender_order"]["reversed"]["per_query"][1], "do not add up"),
        ):

            def change(seed, pick=pick):
                moved(pick(self.curve(seed)))

            with self.subTest(text=text):
                self.caught(change, text)

        def orders(seed):
            block = self.curve(seed)["by_sender_order"]["forward"]
            for part in (block, block["per_query"][0]):
                moved(part)

        self.caught(orders, "orders do not add up")

    def test_catches_per_order_curves_that_do_not_average_to_the_pooled_one(self):
        for name in ("inner_accuracy_by_alpha", "inner_criterion_by_alpha"):

            def change(seed, name=name):
                game = self.cell(seed)["selections"][0]["game"]
                game[name + "_by_sender_order"]["forward"]["0.1"] += 0.25

            with self.subTest(name=name):
                self.caught(change, f"{name} orders do not average")

    def test_catches_intervals_out_of_order_or_range(self):
        for name, value in (
            ("accuracy", [0.5, 0.25]),
            ("accuracy", [-1.5, 0.0]),
            ("binding", [0.0, 1.5]),
            ("presence", [1.0, 0.0]),
            ("mean_logp_correct", [2.0, 1.0]),
        ):

            def change(seed, name=name, value=value):
                block = self.cell(seed)["paired"]["intact_minus_deranged"]
                block["per_query"][0][name]["bootstrap_ci95"] = value

            with self.subTest(name=name, value=value):
                self.caught(change, "unexpected shape")


def entry(correct, predicted, present, other, donor, logp, label=0):
    return (correct, predicted, present, other, donor, logp, label)


class HandValueTests(unittest.TestCase):
    """Expected values written by hand, not produced by the script."""

    def same(self, got, want):
        for key, value in want.items():
            with self.subTest(key=key):
                self.assertAlmostEqual(got[key], value, places=12)

    def test_recounts_one_block(self):
        table = {
            0: entry(True, 0, True, False, True, -0.1),
            1: entry(False, 1, True, True, False, -1.0),
            2: entry(False, 2, False, False, True, -2.0, 3),
            3: entry(False, 1, True, True, True, -0.5, 2),
        }
        base = {
            0: entry(False, 0, False, False, None, -3.0),
            1: entry(True, 0, True, False, None, -0.25),
            2: entry(False, 0, False, False, None, -1.0),
            3: entry(True, 0, True, False, None, -0.75),
        }
        got = cells22.stats([0, 1, 2, 3], table, base, True)
        self.same(
            got,
            dict(
                total=4,
                correct=1,
                accuracy=0.25,
                presence=0.75,
                binding=1 / 3,
                other_present_rate=0.5,
                donor_follow_rate=0.75,
                delta_accuracy_vs_no_message=-0.25,
                delta_logp_vs_no_message=0.35,
                mean_logp_correct=-0.9,
            ),
        )
        self.assertEqual(got["predicted_labels"], dict(A=1, B=2, C=1, D=0))

    def test_splits_sender_orders(self):
        # profile 0 is forward, profile 16 (items 32 and 33) is reversed
        right = entry(True, 0, True, False, True, -0.5)
        wrong = entry(False, 1, False, False, False, -1.5)
        table = {0: right, 1: right, 32: wrong, 33: right}
        got = cells22.report([0, 1, 32, 33], table, table, False)["by_sender_order"]
        self.assertEqual((got["forward"]["correct"], got["reversed"]["correct"]), (2, 1))
        self.assertEqual(got["reversed"]["per_query"][0]["correct"], 0)

    def test_recounts_a_paired_contrast(self):
        def yes(logp):
            return entry(True, 0, True, False, None, logp)

        def near(logp):
            return entry(False, 1, True, True, None, logp)

        def no(logp):
            return entry(False, 2, False, False, None, logp)

        # items 0 and 1 are colour pair 0, items 64 and 65 colour pair 1
        left = {0: yes(-0.1), 1: yes(-0.2), 64: near(-1.0), 65: no(-2.0)}
        right = {0: near(-1.0), 1: no(-2.0), 64: yes(-0.1), 65: no(-2.0)}
        got = cells22.paired([0, 1, 64, 65], left, right, True)
        self.assertEqual(got["n_clusters"], 2)
        self.same(got["per_pair"]["red", "blue"], dict(accuracy=1.0, mean_logp_correct=1.35))
        self.same(got["per_pair"]["blue", "green"], dict(accuracy=-0.5, mean_logp_correct=-0.45))
        self.assertAlmostEqual(got["accuracy"]["mean"], 0.25, places=12)
        self.assertAlmostEqual(got["mean_logp_correct"]["mean"], 0.45, places=12)
        self.assertAlmostEqual(got["binding"]["mean"], 2 / 3 - 1 / 2, places=12)
        self.assertAlmostEqual(got["presence"]["mean"], 0.25, places=12)


class BuildCellsTests(unittest.TestCase):
    def test_keeps_orders_and_queries_apart(self):
        d = make_summary(loaded(make_rows()))
        x = d["per_seed"][0]["cells"][1]["regimes"]["seen_pairs"]
        marks = dict(forward=(11, 13, -0.25), reversed=(17, 19, -0.75))
        for order, (first, second, delta) in marks.items():
            block = x["conditions"]["intact"]["by_sender_order"][order]
            block["per_query"][0]["correct"] = first
            block["per_query"][1]["correct"] = second
            block["correct"] = first + second
            block["delta_logp_vs_no_message"] = delta
            block["predicted_labels"] = dict(A=first, B=0, C=0, D=0)
            x["intact_by_alpha"]["0.1"]["by_sender_order"][order]["per_query"][0]["correct"] = first
            paired = x["paired"]["by_sender_order"][order]["intact_minus_deranged"]
            paired["per_pair"][0]["accuracy"] = delta
            paired["per_query"][1]["binding"]["mean"] = delta
        controls, cells = cells22.build_cells(d)
        cell = cells["delimiter_token|S11|R0|seen_pairs"]
        for order, (first, second, delta) in marks.items():
            with self.subTest(order=order):
                got = cell["per_seed"]["0"]["intact"][order]
                self.assertEqual([q["correct"] for q in got], [[first, 120], [second, 120]])
                pooled = cell["per_seed_sender_order"]["0"]["intact"][order]
                self.assertEqual(pooled["correct"], [first + second, 240])
                self.assertEqual(cell["delta_logp_vs_no_message"]["0"]["intact"][order], delta)
                self.assertEqual(cell["predicted_labels"]["0"]["intact"][order]["A"], first)
                self.assertEqual(cell["intact_predicted_labels"]["0"][order]["A"], first)
                curve = cell["intact_by_alpha"]["0"]["0.1"][order]
                self.assertEqual(curve[0]["correct"], [first, 120])
                self.assertEqual(
                    cell["paired"]["0"][order]["intact_minus_deranged"]["min_pair"], delta
                )
                by_query = cell["paired_per_query"]["0"][order]["intact_minus_deranged"]
                self.assertEqual(by_query[1]["binding"]["mean"], delta)
        self.assertEqual((cell["game_alpha_counts"], cell["fits"]), ({"10.0": 1}, 1))
        self.assertEqual(controls["0"]["seen_pairs_two_slot_at_least_0_80"], [True, True])


class DeriveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = make_rows()
        cls.summary = make_summary(loaded(cls.rows))

    def run_derive(self, tmp, summary=None, **changed):
        source, rows, out = (Path(tmp) / n for n in ("s.json", "r.jsonl.gz", "o.json"))
        source.write_text(json.dumps(summary or self.summary))
        with gzip.open(rows, "wt", compresslevel=1) as f:
            f.writelines(json.dumps(row) + "\n" for row in self.rows)
        pins = dict(
            summary_sha=hashlib.sha256(source.read_bytes()).hexdigest(),
            rows_sha=hashlib.sha256(rows.read_bytes()).hexdigest(),
            design=DESIGN,
        )
        pins.update(changed)
        with contextlib.redirect_stdout(io.StringIO()):
            cells22.derive(str(source), str(rows), str(out), **pins)
        return out

    def stops(self, text, summary=None, **changed):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(cells22.Stop, text):
                self.run_derive(tmp, summary, **changed)
            self.assertFalse((Path(tmp) / "o.json").exists())

    def test_writes_the_cells_of_a_matching_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = json.loads(self.run_derive(tmp).read_text())
        self.assertEqual(len(result["cells"]), 2)
        self.assertEqual(result["source"]["rows"], 17280)
        self.assertEqual(
            {k: v for k, v in result["source"]["not_recounted"].items() if "bootstrap" not in k},
            {"selection of one fit": 2, "intact_by_alpha query block": 36},
        )
        self.assertIn("paired bootstrap interval", result["source"]["not_recounted"])
        self.assertIn("paired bootstrap draw count", result["source"]["not_recounted"])

    def test_writes_nothing_on_a_mismatch(self):
        summary = copy.deepcopy(self.summary)
        summary["per_seed"][0]["controls"]["full_text"]["correct"] -= 1
        self.stops("1 mismatches", summary)

    def test_writes_nothing_when_the_run_options_differ(self):
        summary = copy.deepcopy(self.summary)
        summary["config"]["batch_size"] = 64
        self.stops("config batch_size", summary)

    def test_writes_nothing_on_an_unpinned_input_or_row_count(self):
        self.stops("summary digest", summary_sha="0" * 64)
        self.stops("rows digest", rows_sha="0" * 64)
        self.stops("rows read", design=replace(DESIGN, rows=17281))

    def test_truncated_or_non_gzip_rows_stop_without_a_traceback(self):
        for error in (EOFError("truncated"), gzip.BadGzipFile("not gzip")):
            with self.subTest(error=error), mock.patch.object(cells22, "derive", side_effect=error):
                with self.assertRaisesRegex(SystemExit, "STOP: "):
                    cells22.main(["s", "r", "o"])


class InputTests(unittest.TestCase):
    def test_refuses_an_existing_output_and_an_unpinned_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary, rows, out = (Path(tmp) / n for n in ("s.json", "r.jsonl.gz", "o.json"))
            summary.write_text("{}")
            out.write_text("kept")
            with self.assertRaisesRegex(cells22.Stop, "output exists"):
                cells22.derive(str(summary), str(rows), str(out))
            self.assertEqual(out.read_text(), "kept")
            out.unlink()
            with self.assertRaisesRegex(cells22.Stop, "summary digest"):
                cells22.derive(str(summary), str(rows), str(out))
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
