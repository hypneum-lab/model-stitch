#!/usr/bin/env python3
"""Recount a crossed-pair, crossed-context Granite JSONL export."""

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
PAIR_INDEX = {pair: index for index, pair in enumerate(PAIRS)}
OBJECT_PAIRS = (
    ("cube", "ball"),
    ("box", "cup"),
    ("book", "chair"),
    ("bottle", "plate"),
)
SOURCES = ("delimiter_token", "second_colour_token", "two_slot", "two_slot_positional")
CONDITIONS = ("intact", "swapped", "deranged")
LABELS = ("A", "B", "C", "D")
STRATA = ("both_new", "noun_new", "template_new", "familiar")
EXPECTED_ROWS = 92160


def fail(message: str) -> None:
    raise ValueError(message)


def strict_json(line: str, line_number: int) -> dict[str, Any]:
    def object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                fail(f"duplicate JSON key {key!r} at line {line_number}")
            result[key] = value
        return result

    def bad_constant(value: str) -> None:
        fail(f"non-standard JSON constant {value} at line {line_number}")

    try:
        value = json.loads(line, object_pairs_hook=object_pairs, parse_constant=bad_constant)
    except (json.JSONDecodeError, TypeError) as error:
        fail(f"invalid JSON at line {line_number}: {error}")
    if not isinstance(value, dict):
        fail(f"JSON row {line_number} is not an object")
    return value


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def exact_int(value: Any, label: str) -> int:
    if type(value) is not int:
        fail(f"{label} must be an integer")
    return value


def pair_field(row: dict[str, Any], key: str) -> tuple[str, str]:
    value = row.get(key)
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(type(colour) is not str or colour not in COLOURS for colour in value)
    ):
        fail(f"{key} must contain two known colours")
    if value[0] == value[1]:
        fail(f"{key} must contain distinct colours")
    return value[0], value[1]


def winner(row: dict[str, Any]) -> tuple[str, str]:
    candidates = row.get("candidates")
    logits = row.get("label_logits")
    if (
        not isinstance(candidates, list)
        or len(candidates) != 4
        or len(set(candidates)) != 4
        or any(value not in COLOURS for value in candidates)
    ):
        fail("candidates must list four distinct colors")
    if not isinstance(logits, dict) or set(logits) != set(LABELS):
        fail("label_logits must contain exactly A, B, C and D")
    if any(
        type(logits[label]) not in (int, float) or not math.isfinite(logits[label])
        for label in LABELS
    ):
        fail("label_logits must be finite numbers")
    label = max(LABELS, key=logits.__getitem__)
    return label, candidates[LABELS.index(label)]


def profile_context(profile_id: int) -> tuple[int, int, int, int, str]:
    if profile_id < 0:
        fail("profile_id must be nonnegative")
    pair_index, context_id = divmod(profile_id, 32)
    if pair_index not in range(len(PAIRS)) or context_id not in range(32):
        fail(f"profile_id outside the 30-pair by 32-context design: {profile_id}")
    context = context_id % 16
    noun_index = context % 4
    template_index = (context // 4 + noun_index) % 4
    order = "forward" if context_id < 16 else "reversed"
    return pair_index, context_id, noun_index, template_index, order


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


def context_for(noun: int, template: int, order: str) -> int:
    forward_context = noun + 4 * ((template - noun) % 4)
    return forward_context + (16 if order == "reversed" else 0)


def matching_design(rows: list[dict[str, Any]]) -> dict[int, tuple[int, ...]]:
    """Validate and return the five perfect matchings recorded by the run."""
    folds: dict[int, tuple[int, ...]] = {}
    seen_unordered: Counter[tuple[int, int]] = Counter()
    for fold in range(5):
        fixed_edges = (
            (5, fold),
            ((fold + 1) % 5, (fold - 1) % 5),
            ((fold + 2) % 5, (fold - 2) % 5),
        )
        expected_indices = {
            PAIR_INDEX[edge]
            for first, second in fixed_edges
            for edge in ((first, second), (second, first))
        }
        indices = tuple(
            sorted(
                {
                    divmod(exact_int(row.get("profile_id"), "profile_id"), 32)[0]
                    for row in rows
                    if row.get("fold") == fold
                }
            )
        )
        if len(indices) != 6:
            fail(f"factor {fold} does not contain six oriented pairs")
        if set(indices) != expected_indices:
            fail(f"factor {fold} disagrees with the declared K6 factorization")
        observed_orientations = {tuple(PAIRS[index]) for index in indices}
        if any((b, a) not in observed_orientations for a, b in observed_orientations):
            fail(f"factor {fold} does not contain both orientations of each pair")
        unordered = {tuple(sorted(PAIRS[index])) for index in indices}
        vertices = [vertex for edge in unordered for vertex in edge]
        if len(unordered) != 3 or len(vertices) != 6 or set(vertices) != set(range(6)):
            fail(f"factor {fold} is not a perfect matching of K6")
        for edge in unordered:
            seen_unordered[edge] += 1
        folds[fold] = indices
    if len(seen_unordered) != 15 or any(count != 1 for count in seen_unordered.values()):
        fail("the five pair folds do not partition the 15 unordered color pairs")
    return folds


def ingest(path: Path) -> tuple[list[dict[str, Any]], str, int]:
    rows: list[dict[str, Any]] = []
    ignored_preflight = 0
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                fail(f"blank line at {line_number}")
            row = strict_json(line, line_number)
            if "source" not in row:
                ignored_preflight += 1
                continue
            rows.append(row)
    return rows, hash_file(path), ignored_preflight


def validate_rows(rows: list[dict[str, Any]]) -> tuple[int, dict[int, tuple[int, ...]]]:
    if len(rows) != EXPECTED_ROWS:
        fail(f"expected {EXPECTED_ROWS} sourced rows, observed {len(rows)}")
    seed_values = {row.get("seed") for row in rows}
    if len(seed_values) != 1 or any(type(seed) is not int for seed in seed_values):
        fail("one integer seed is required per JSONL file")
    seed = next(iter(seed_values))
    if seed not in (28101, 28102):
        fail(f"unexpected exploratory seed {seed}")

    folds = matching_design(rows)
    fit_groups: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
    stimuli: dict[tuple[Any, ...], tuple[tuple[str, ...], int]] = {}
    unique_rows: set[tuple[Any, ...]] = set()
    sources_seen: set[str] = set()

    for line_index, row in enumerate(rows):
        source = row.get("source")
        if source not in SOURCES:
            fail(f"unknown source {source!r}")
        sources_seen.add(source)
        if row.get("regime") != "crossed":
            fail(f"unexpected regime {row.get('regime')!r}")
        if exact_int(row.get("sender_block"), "sender_block") != 11:
            fail("sender_block must be 11")
        if exact_int(row.get("receiver_block"), "receiver_block") != 0:
            fail("receiver_block must be 0")
        fold = exact_int(row.get("fold"), "fold")
        omit_noun = exact_int(row.get("omit_noun"), "omit_noun")
        omit_template = exact_int(row.get("omit_template"), "omit_template")
        if fold not in folds or omit_noun not in range(4) or omit_template not in range(4):
            fail("fold or omitted context index outside the design")
        condition = row.get("condition")
        if condition not in CONDITIONS:
            fail(f"unexpected condition {condition!r}")
        profile_id = exact_int(row.get("profile_id"), "profile_id")
        pair_index, context_id, noun, template, order = profile_context(profile_id)
        if pair_index not in folds[fold]:
            fail(f"pair index {pair_index} is not held out in fold {fold}")
        expected_contexts = {
            context_for(omit_noun, omit_template, "forward"),
            context_for((omit_noun + 1) % 4, omit_template, "forward"),
            context_for(omit_noun, (omit_template + 1) % 4, "forward"),
            context_for((omit_noun + 1) % 4, (omit_template + 1) % 4, "forward"),
        }
        if context_id % 16 not in expected_contexts:
            fail("test context is not one of the four declared context strata")
        if row.get("context") != context_id:
            fail("context does not match profile_id")
        if row.get("sender_order") != order:
            fail("sender_order does not match profile context")
        if row.get("template") != template or row.get("nouns") != list(OBJECT_PAIRS[noun]):
            fail("noun pair or template does not match profile context")

        pair = pair_field(row, "ordered_pair")
        if pair != tuple(COLOURS[index] for index in PAIRS[pair_index]):
            fail("ordered_pair does not match classic pair index")
        object_index = exact_int(row.get("object_index"), "object_index")
        question_template = exact_int(row.get("question_template"), "question_template")
        if object_index not in (0, 1) or question_template not in (0, 1):
            fail("object_index and question_template must be binary")
        label, predicted_colour = winner(row)
        if row.get("predicted_label") != label:
            fail("predicted_label disagrees with label_logits")
        if row.get("correct_label") not in LABELS:
            fail("correct_label is not one of A-D")
        if row["candidates"][LABELS.index(row["correct_label"])] != pair[object_index]:
            fail("correct_label does not identify the native target colour")
        correct = predicted_colour == pair[object_index]
        if type(row.get("correct")) is not bool or row["correct"] is not correct:
            fail("correct flag disagrees with the logits and target")

        donor = pair_field(row, "donor_pair")
        if condition == "intact" and donor != pair:
            fail("intact donor does not equal the native pair")
        if condition == "swapped" and donor != pair[::-1]:
            fail("swapped donor is not the reverse native pair")
        donor_index = PAIR_INDEX.get(tuple(COLOURS.index(c) for c in donor))
        if donor_index is None:
            fail(f"{condition} donor is outside the classic pair table")
        donor_profile_id = exact_int(row.get("donor_profile_id"), "donor_profile_id")
        if donor_profile_id != donor_index * 32 + context_id:
            fail("donor_profile_id does not identify the recorded pair and context")
        donor_offset = (COLOURS.index(donor[1]) - COLOURS.index(donor[0])) % 6
        if exact_int(row.get("donor_offset"), "donor_offset") != donor_offset:
            fail("donor_offset disagrees with donor_pair")

        key = (source, fold, omit_noun, omit_template, condition, profile_id, object_index)
        if key in unique_rows:
            fail(f"duplicate source/fit/condition/profile/object row at index {line_index}")
        unique_rows.add(key)
        fit_groups[fold, omit_noun, omit_template].append(row)

        class_name = stratum(noun, template, omit_noun, omit_template)
        semantic_context = (noun, template)
        stimulus_key = (
            fold,
            omit_noun,
            omit_template,
            tuple(sorted(pair)),
            class_name,
            semantic_context,
            object_index,
        )
        stim_value = (tuple(row["candidates"]), question_template)
        previous = stimuli.setdefault(stimulus_key, stim_value)
        if previous != stim_value:
            fail(
                "candidate menu or question differs across condition, source, order or orientation"
            )

    if sources_seen != set(SOURCES):
        fail("not all four message sources are present")
    if len(fit_groups) != 80:
        fail(f"expected 80 fit groups, observed {len(fit_groups)}")
    for fit, group_rows in fit_groups.items():
        if len(group_rows) != 4 * 3 * 96:
            fail(f"fit {fit} has an unexpected number of rows")
        for source in SOURCES:
            for condition in CONDITIONS:
                subset = [
                    row
                    for row in group_rows
                    if row["source"] == source and row["condition"] == condition
                ]
                if len(subset) != 96:
                    fail(f"fit {fit}, {source}, {condition}: expected 96 rows")
                contexts = {row["context"] % 16 for row in subset}
                if contexts != {
                    context_for(fit[1], fit[2], "forward"),
                    context_for((fit[1] + 1) % 4, fit[2], "forward"),
                    context_for(fit[1], (fit[2] + 1) % 4, "forward"),
                    context_for((fit[1] + 1) % 4, (fit[2] + 1) % 4, "forward"),
                }:
                    fail(f"fit {fit}, {source}, {condition}: context coverage mismatch")
                pairs = {row["profile_id"] // 32 for row in subset}
                if pairs != set(folds[fit[0]]):
                    fail(f"fit {fit}, {source}, {condition}: pair fold mismatch")
                combinations = {
                    (row["context"], row["profile_id"] // 32, row["object_index"]) for row in subset
                }
                if len(combinations) != 4 * 2 * 6 * 2:
                    fail(f"fit {fit}, {source}, {condition}: orientation/order/query mismatch")
    return seed, folds


def scene_follow(row: dict[str, Any], target_pair: tuple[str, str]) -> bool:
    obj = exact_int(row["object_index"], "object_index")
    _, predicted = winner(row)
    return predicted == target_pair[obj]


def recount(
    rows: list[dict[str, Any]], seed: int, input_sha256: str, ignored_preflight: int
) -> dict[str, Any]:
    keyed: dict[tuple[Any, ...], dict[str, dict[int, dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in rows:
        pair_index, _, noun, template, _ = profile_context(row["profile_id"])
        label = stratum(noun, template, row["omit_noun"], row["omit_template"])
        scene_key = (
            row["source"],
            row["fold"],
            row["omit_noun"],
            row["omit_template"],
            label,
            tuple(row["ordered_pair"]),
            noun,
            template,
            row["context"],
        )
        condition = row["condition"]
        object_index = row["object_index"]
        if object_index in keyed[scene_key][condition]:
            fail("duplicate query inside scene")
        keyed[scene_key][condition][object_index] = row

    cell_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    r16_counts: dict[tuple[str, str, int, int, int, tuple[str, str], int, int], dict] = {}
    scenes_by_unit: dict[
        tuple[str, str, int, int, int, tuple[str, str], int, int], dict[tuple[int, str], bool]
    ] = defaultdict(dict)

    for scene_key, by_condition in keyed.items():
        source, fold, omit_noun, omit_template, label, oriented_pair, noun, template, context = (
            scene_key
        )
        if set(by_condition) != set(CONDITIONS):
            fail("scene lacks one of the three intervention conditions")
        for condition in CONDITIONS:
            if set(by_condition[condition]) != {0, 1}:
                fail(f"scene {scene_key} does not have both object queries")
        for object_index in (0, 1):
            reference = by_condition["intact"][object_index]
            for condition in CONDITIONS:
                row = by_condition[condition][object_index]
                if (
                    row["candidates"] != reference["candidates"]
                    or row["question_template"] != reference["question_template"]
                ):
                    fail("paired condition changed the candidate menu or question")

        pair = tuple(by_condition["intact"][0]["ordered_pair"])
        intact_ok = all(by_condition["intact"][q]["correct"] for q in (0, 1))
        swapped_ok = all(scene_follow(by_condition["swapped"][q], pair[::-1]) for q in (0, 1))
        r_scene = intact_ok and swapped_ok
        counters = cell_counts[source, label]
        counters["scenes"] += 1
        counters["intact_both"] += int(intact_ok)
        counters["swapped_both_follow"] += int(swapped_ok)
        counters["R_scene"] += int(r_scene)

        deranged_pair = tuple(by_condition["deranged"][0]["donor_pair"])
        if tuple(by_condition["deranged"][1]["donor_pair"]) != deranged_pair:
            fail("deranged donor differs across object queries")
        eligible = all(
            set(row["candidates"]) >= set(pair) | set(deranged_pair)
            for row in by_condition["deranged"].values()
        )
        if eligible:
            deranged_ok = all(
                scene_follow(by_condition["deranged"][q], deranged_pair) for q in (0, 1)
            )
            counters["deranged_eligible_scenes"] += 1
            counters["deranged_both_follow"] += int(deranged_ok)
        else:
            counters["deranged_ineligible_scenes"] += 1

        unordered_pair = tuple(sorted(oriented_pair))
        unit = (source, label, fold, omit_noun, omit_template, unordered_pair, noun, template)
        scene_tag = (oriented_pair, "reversed" if context >= 16 else "forward")
        if scene_tag in scenes_by_unit[unit]:
            fail("duplicate orientation/order scene inside R16 unit")
        scenes_by_unit[unit][scene_tag] = r_scene

        if eligible and deranged_ok:
            counters["deranged_eligible_R_scenes"] += 1

    for unit, observations in scenes_by_unit.items():
        source, label, fold, omit_noun, omit_template, unordered_pair, noun, template = unit
        oriented_pair = tuple(unordered_pair)
        reverse_pair = oriented_pair[::-1]
        require_tags = {
            (pair_value, order)
            for pair_value in (oriented_pair, reverse_pair)
            for order in ("forward", "reversed")
        }
        if set(observations) != require_tags:
            fail(f"R16 unit {unit} lacks one orientation/order")
        r16 = all(observations.values())
        cell_counts[source, label]["R16_units"] += 1
        cell_counts[source, label]["R16"] += int(r16)
        r16_counts[unit] = {"R16": r16}

    cells = []
    for source in SOURCES:
        for label in STRATA:
            counts = cell_counts[source, label]
            units = sum(1 for unit in r16_counts if unit[:2] == (source, label))
            if units != 240 or counts["R16_units"] != 240:
                fail(f"{source}/{label}: expected 240 complete R16 units, got {units}")
            if counts["scenes"] != 960:
                fail(f"{source}/{label}: expected 960 oriented scene/order units")
            cells.append(
                {
                    "source": source,
                    "stratum": label,
                    "n": 240,
                    "R16": counts["R16"],
                    "scenes": counts["scenes"],
                    "intact_both": counts["intact_both"],
                    "swapped_both_follow": counts["swapped_both_follow"],
                    "R_scene": counts["R_scene"],
                    "deranged_eligible_scenes": counts["deranged_eligible_scenes"],
                    "deranged_both_follow": counts["deranged_both_follow"],
                    "deranged_ineligible_scenes": counts["deranged_ineligible_scenes"],
                }
            )

    return {
        "schema": "hypneum.granite.double-recount.v1",
        "input_sha256": input_sha256,
        "seed": seed,
        "sourced_rows": len(rows),
        "ignored_preflight_rows": ignored_preflight,
        "outer_matching_count": 5,
        "fit_context_count": 16,
        "cells": cells,
        "note": (
            "R16 counts an unordered held-out pair and a name/template base context only "
            "when both pair orientations and both mention orders each pass R. Rows are "
            "dependent within each unit; pair-orientation and swap interventions can create "
            "deterministically linked observations. These counts do not estimate population "
            "uncertainty."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(json.dumps({"valid": False, "error": "usage: recount.py ROWS.jsonl.gz"}))
        return 2
    try:
        path = Path(args[0])
        rows, input_hash, preflight = ingest(path)
        seed, _ = validate_rows(rows)
        result = recount(rows, seed, input_hash, preflight)
    except (OSError, EOFError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({"valid": False, "error": str(error)}, ensure_ascii=False))
        return 1
    result["valid"] = True
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
