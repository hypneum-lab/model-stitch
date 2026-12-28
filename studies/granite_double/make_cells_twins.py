#!/usr/bin/env python3
"""Verify swapped/intact-inverse twins and derive the implied R16 identity."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

COLOURS = ("red", "blue", "green", "yellow", "black", "white")
PAIRS = tuple((a, (a + offset) % 6) for offset in range(1, 6) for a in range(6))
PAIR_INDEX = {tuple(COLOURS[i] for i in pair): index for index, pair in enumerate(PAIRS)}
OBJECT_PAIRS = (
    ("cube", "ball"),
    ("box", "cup"),
    ("book", "chair"),
    ("bottle", "plate"),
)
SOURCES = ("delimiter_token", "second_colour_token", "two_slot", "two_slot_positional")
LABELS = ("A", "B", "C", "D")
STRATA = ("both_new", "noun_new", "template_new", "familiar")
MAX_LOGIT_DELTA = 0.001
EXPECTED_SOURCED_ROWS = 92160
EXPECTED_SWAP_ROWS = 30720


def fail(message: str) -> None:
    raise ValueError(message)


def object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            fail(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def reject_constant(value: str) -> None:
    fail(f"non-standard JSON constant {value}")


def parse_row(line: str, line_number: int) -> dict[str, Any]:
    try:
        row = json.loads(line, object_pairs_hook=object_pairs, parse_constant=reject_constant)
    except (json.JSONDecodeError, TypeError) as error:
        fail(f"invalid JSON at line {line_number}: {error}")
    if not isinstance(row, dict):
        fail(f"line {line_number} is not a JSON object")
    return row


def exact_int(value: Any, label: str) -> int:
    if type(value) is not int:
        fail(f"{label} must be an integer")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def profile(row: dict[str, Any]) -> tuple[int, int, int, int, int, str]:
    profile_id = exact_int(row.get("profile_id"), "profile_id")
    if profile_id < 0:
        fail("profile_id must be nonnegative")
    pair_index, context_id = divmod(profile_id, 32)
    if pair_index not in range(30) or context_id not in range(32):
        fail("profile_id lies outside the 30 by 32 design")
    base_context = context_id % 16
    noun = base_context % 4
    template = (base_context // 4 + noun) % 4
    order = "forward" if context_id < 16 else "reversed"
    return profile_id, pair_index, context_id, noun, template, order


def row_winner(row: dict[str, Any]) -> tuple[str, str, dict[str, float]]:
    candidates = row.get("candidates")
    if (
        not isinstance(candidates, list)
        or len(candidates) != 4
        or len(set(candidates)) != 4
        or any(value not in COLOURS for value in candidates)
    ):
        fail("candidates must contain four distinct colors")
    logits = row.get("label_logits")
    if not isinstance(logits, dict) or set(logits) != set(LABELS):
        fail("label_logits must contain exactly A, B, C and D")
    numbers: dict[str, float] = {}
    for label in LABELS:
        value = logits[label]
        if type(value) not in (int, float) or not math.isfinite(value):
            fail("label_logits contain a nonfinite or nonnumeric value")
        numbers[label] = float(value)
    winning_label = max(LABELS, key=numbers.__getitem__)
    return winning_label, candidates[LABELS.index(winning_label)], numbers


def ordered_pair(row: dict[str, Any]) -> tuple[str, str]:
    pair = row.get("ordered_pair")
    if (
        not isinstance(pair, list)
        or len(pair) != 2
        or any(type(value) is not str or value not in COLOURS for value in pair)
        or pair[0] == pair[1]
    ):
        fail("ordered_pair must contain two distinct colors")
    return pair[0], pair[1]


def stratum(noun: int, template: int, omit_noun: int, omit_template: int) -> str:
    noun_held = noun == omit_noun
    template_held = template == omit_template
    if noun_held and template_held:
        return "both_new"
    if noun_held:
        return "noun_new"
    if template_held:
        return "template_new"
    return "familiar"


def load_rows(path: Path) -> tuple[list[dict[str, Any]], str, int]:
    rows: list[dict[str, Any]] = []
    ignored = 0
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                fail(f"blank line at {line_number}")
            row = parse_row(line, line_number)
            if "source" not in row:
                ignored += 1
            else:
                rows.append(row)
    return rows, sha256(path), ignored


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(json.dumps({"valid": False, "error": "usage: make_cells_twins.py ROWS.jsonl.gz"}))
        return 2
    try:
        result = analyze(Path(args[0]))
    except (OSError, EOFError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({"valid": False, "error": str(error)}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    return 0


def analyze(path: Path) -> dict[str, Any]:
    rows, input_hash, ignored_preflight = load_rows(path)
    if len(rows) != EXPECTED_SOURCED_ROWS:
        fail(f"expected {EXPECTED_SOURCED_ROWS} sourced rows, observed {len(rows)}")
    seeds = {row.get("seed") for row in rows}
    if len(seeds) != 1 or any(type(seed) is not int for seed in seeds):
        fail("one integer seed is required per file")
    seed = next(iter(seeds))
    if seed not in (28101, 28102):
        fail(f"unexpected seed {seed}")

    counts = Counter()
    by_source = defaultdict(Counter)
    intact_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    swapped_rows: list[dict[str, Any]] = []
    units: dict[tuple[Any, ...], dict[str, dict[tuple[int, int, int], dict[str, Any]]]] = (
        defaultdict(lambda: defaultdict(dict))
    )
    max_abs_logit_delta = 0.0
    seen_rows: set[tuple[Any, ...]] = set()

    for row in rows:
        source = row.get("source")
        if source not in SOURCES:
            fail(f"unknown source {source!r}")
        condition = row.get("condition")
        if condition not in ("intact", "swapped", "deranged"):
            fail(f"unexpected condition {condition!r}")
        if row.get("regime") != "crossed":
            fail("unexpected regime")
        fold = exact_int(row.get("fold"), "fold")
        omit_noun = exact_int(row.get("omit_noun"), "omit_noun")
        omit_template = exact_int(row.get("omit_template"), "omit_template")
        if fold not in range(5) or omit_noun not in range(4) or omit_template not in range(4):
            fail("fit index outside the design")
        if exact_int(row.get("sender_block"), "sender_block") != 11:
            fail("unexpected sender block")
        if exact_int(row.get("receiver_block"), "receiver_block") != 0:
            fail("unexpected receiver block")

        profile_id, pair_index, context, noun, template, order = profile(row)
        pair = ordered_pair(row)
        if pair != tuple(COLOURS[i] for i in PAIRS[pair_index]):
            fail("ordered_pair disagrees with profile_id")
        if row.get("context") != context or row.get("sender_order") != order:
            fail("context/order disagrees with profile_id")
        if row.get("nouns") != list(OBJECT_PAIRS[noun]) or row.get("template") != template:
            fail("name pair or template disagrees with profile_id")
        object_index = exact_int(row.get("object_index"), "object_index")
        question_template = exact_int(row.get("question_template"), "question_template")
        if object_index not in (0, 1) or question_template not in (0, 1):
            fail("object and question indices must be binary")

        winning_label, winning_colour, logits = row_winner(row)
        if row.get("predicted_label") != winning_label:
            fail("predicted_label does not match the maximal logit")
        if row.get("correct_label") not in LABELS:
            fail("correct_label is not one of A-D")
        if row["candidates"][LABELS.index(row["correct_label"])] != pair[object_index]:
            fail("correct_label does not identify the native target")
        if type(row.get("correct")) is not bool:
            fail("correct must be boolean")
        if row["correct"] is not (winning_colour == pair[object_index]):
            fail("correct does not match the winning color")

        if condition in ("intact", "swapped"):
            donor = ordered_pair({**row, "ordered_pair": row.get("donor_pair")})
            donor_index = PAIR_INDEX.get(donor)
            if donor_index is None:
                fail("donor pair is absent from the classic pair table")
            donor_profile_id = exact_int(row.get("donor_profile_id"), "donor_profile_id")
            if donor_profile_id != donor_index * 32 + context:
                fail("donor_profile_id disagrees with donor pair and context")
            if condition == "intact" and donor != pair:
                fail("intact donor pair differs from the native pair")
            if condition == "swapped" and donor != pair[::-1]:
                fail("swapped donor pair is not the native pair in reverse")

        key = (source, fold, omit_noun, omit_template, condition, profile_id, object_index)
        if key in seen_rows:
            fail("duplicate condition/profile/object row")
        seen_rows.add(key)
        counts[condition] += 1
        by_source[source][condition] += 1

        if condition == "intact":
            intact_by_key[source, fold, omit_noun, omit_template, profile_id, object_index] = row
        elif condition == "swapped":
            swapped_rows.append(row)

        unordered = tuple(sorted(pair))
        stratum_name = stratum(noun, template, omit_noun, omit_template)
        unit = (source, stratum_name, fold, omit_noun, omit_template, unordered, noun, template)
        order_index = 0 if order == "forward" else 1
        pair_orientation = 0 if pair == unordered else 1
        if condition in ("intact", "swapped"):
            unit_key = (pair_orientation, order_index, object_index)
            if unit_key in units[unit][condition]:
                fail("duplicate order/orientation/object inside R16 unit")
            units[unit][condition][unit_key] = row

    if counts != Counter(
        {
            "intact": EXPECTED_SWAP_ROWS,
            "swapped": EXPECTED_SWAP_ROWS,
            "deranged": EXPECTED_SWAP_ROWS,
        }
    ):
        fail(f"condition counts differ from the expected 30,720 each: {dict(counts)}")
    if set(by_source) != set(SOURCES):
        fail("not all four sources are present")
    if len(swapped_rows) != EXPECTED_SWAP_ROWS:
        fail("swapped row count differs from 30,720")

    matches = Counter()
    per_source = defaultdict(Counter)
    for swapped in swapped_rows:
        source = swapped["source"]
        context = swapped["context"]
        reverse_index = PAIR_INDEX[ordered_pair(swapped)[::-1]]
        counterpart_profile_id = reverse_index * 32 + context
        counterpart_key = (
            source,
            swapped["fold"],
            swapped["omit_noun"],
            swapped["omit_template"],
            counterpart_profile_id,
            swapped["object_index"],
        )
        intact = intact_by_key.get(counterpart_key)
        if intact is None:
            fail("swapped row has no intact reverse-orientation counterpart")

        swap_label, swap_colour, swap_logits = row_winner(swapped)
        intact_label, intact_colour, intact_logits = row_winner(intact)
        donor_pair = ordered_pair({**swapped, "ordered_pair": swapped["donor_pair"]})
        if swapped["donor_profile_id"] != intact["profile_id"]:
            fail("swapped donor profile is not the intact reverse profile")
        if donor_pair != ordered_pair(intact):
            fail("swapped donor pair is not the intact reverse ordered pair")
        if swapped["predicted_label"] != intact["predicted_label"] or swap_label != intact_label:
            fail("winning A-D label differs from intact reverse")
        if swapped["candidates"] != intact["candidates"]:
            fail("swapped and intact reverse candidate menus differ")
        if swapped["question_template"] != intact["question_template"]:
            fail("swapped and intact reverse question templates differ")
        if swap_colour != intact_colour:
            fail("winning candidate color differs from intact reverse")

        delta = max(abs(swap_logits[label] - intact_logits[label]) for label in LABELS)
        if not math.isfinite(delta):
            fail("logit difference is nonfinite")
        max_abs_logit_delta = max(max_abs_logit_delta, delta)
        if delta > MAX_LOGIT_DELTA:
            fail(f"twin logits differ by {delta:.9g}, above {MAX_LOGIT_DELTA}")

        pair = ordered_pair(swapped)
        object_index = swapped["object_index"]
        if swapped["candidates"][LABELS.index(swapped["correct_label"])] != pair[object_index]:
            fail("swapped correct label does not identify its native target")
        if (
            intact["candidates"][LABELS.index(intact["correct_label"])]
            != ordered_pair(intact)[object_index]
        ):
            fail("intact reverse correct label does not identify its native target")

        matches[source] += 1
        per_source[source]["matches"] += 1
        per_source[source]["same_predicted_label"] += 1
        per_source[source]["same_winning_colour"] += 1
        per_source[source]["logit_twins_within_tolerance"] += 1
        per_source[source]["swapped_correct"] += int(swapped["correct"])
        per_source[source]["intact_reverse_correct"] += int(intact["correct"])
        per_source[source]["max_abs_logit_delta"] = max(
            per_source[source]["max_abs_logit_delta"], delta
        )

    r16_equivalence = defaultdict(Counter)
    r16_count = Counter()
    for unit, condition_rows in units.items():
        source, stratum_name = unit[:2]
        expected_keys = {
            (orientation, order, object_index)
            for orientation in (0, 1)
            for order in (0, 1)
            for object_index in (0, 1)
        }
        if (
            set(condition_rows.get("intact", {})) != expected_keys
            or set(condition_rows.get("swapped", {})) != expected_keys
        ):
            fail(f"incomplete 8+8 orientation/order unit: {unit}")
        intact8 = all(condition_rows["intact"][key]["correct"] for key in expected_keys)
        swapped8 = all(
            row_winner(condition_rows["swapped"][key])[1]
            == ordered_pair(condition_rows["swapped"][key])[::-1][
                condition_rows["swapped"][key]["object_index"]
            ]
            for key in expected_keys
        )
        if intact8 != swapped8:
            fail("8 intact successes do not agree with 8 swapped donor-follow successes")
        r16_equivalence[source, stratum_name]["units"] += 1
        r16_equivalence[source, stratum_name]["intact8_all_correct"] += int(intact8)
        r16_equivalence[source, stratum_name]["swapped8_all_follow"] += int(swapped8)
        r16_equivalence[source, stratum_name]["equivalent"] += int(intact8 == swapped8)
        r16_count[source, stratum_name] += int(intact8 and swapped8)

    cells = []
    for source in SOURCES:
        if matches[source] != EXPECTED_SWAP_ROWS // len(SOURCES):
            fail(f"{source}: expected 7,680 swapped-to-intact matches")
        for stratum_name in STRATA:
            record = r16_equivalence[source, stratum_name]
            if record["units"] != 240 or record["equivalent"] != 240:
                fail(f"{source}/{stratum_name}: expected 240 complete equivalent 8+8 units")
            cells.append(
                {
                    "source": source,
                    "stratum": stratum_name,
                    "n_units": 240,
                    "intact8_all_correct": record["intact8_all_correct"],
                    "swapped8_all_follow": record["swapped8_all_follow"],
                    "equivalent_8_to_16_units": record["equivalent"],
                    "R16": r16_count[source, stratum_name],
                }
            )

    return {
        "schema": "hypneum.granite.swap-intact-twins.v1",
        "seed": seed,
        "input_sha256": input_hash,
        "sourced_rows": len(rows),
        "ignored_preflight_rows": ignored_preflight,
        "swapped_rows_checked": len(swapped_rows),
        "matches_by_source": dict(matches),
        "max_abs_logit_delta": max_abs_logit_delta,
        "tolerance": MAX_LOGIT_DELTA,
        "all_logits_finite": True,
        "same_label_donor_and_winner_count": sum(matches.values()),
        "per_source": {source: dict(per_source[source]) for source in SOURCES},
        "cells": cells,
        "identity": (
            "For each R16 unit, eight distinct intact decisions are exactly paired with "
            "the eight swapped donor-follow decisions. Thus R16 is equivalent to all "
            "eight intact decisions being correct; the 16 checks are not independent."
        ),
    }


if __name__ == "__main__":
    raise SystemExit(main())
