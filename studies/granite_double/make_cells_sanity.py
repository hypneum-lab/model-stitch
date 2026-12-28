#!/usr/bin/env python3
"""Audit the direct and fitted receiver controls in one Granite D1 rows file.

This is a read-only, standard-library audit. Scientific failures are reported in
the JSON result (valid=false) while malformed or unreadable files are errors.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

COLORS = ("red", "blue", "green", "yellow", "black", "white")
PAIRS = tuple((a, (a + offset) % 6) for offset in range(1, 6) for a in range(6))
LABELS = ("A", "B", "C", "D")
DIRECT = (
    "full_text",
    "full_text_sender_order",
    "no_message",
    "text_first_only",
    "text_second_only",
    "native_R0",
)
STRATA = ("template_new", "noun_new", "familiar", "both_new")
EXPECTED_DIRECT = 11520
EXPECTED_RECEIVER = 7680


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


def parse_json(text: str, where: str) -> Any:
    try:
        return json.loads(text, object_pairs_hook=object_pairs, parse_constant=reject_constant)
    except (json.JSONDecodeError, TypeError) as error:
        fail(f"invalid JSON in {where}: {error}")


def exact_int(value: Any, where: str) -> int:
    if type(value) is not int:
        fail(f"{where} must be an integer")
    return value


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def profile_parts(profile_id: int) -> tuple[int, int, int, int, str]:
    pair, ctx = divmod(profile_id, 32)
    if pair not in range(30) or ctx not in range(32):
        fail(f"profile_id outside design: {profile_id}")
    base = ctx % 16
    noun = base % 4
    template = (base // 4 + noun) % 4
    return pair, ctx, noun, template, "forward" if ctx < 16 else "reversed"


def query_index(design: dict[str, Any], seed: int) -> dict[tuple[int, int], dict[str, Any]]:
    queries = design.get("queries")
    if not isinstance(queries, list):
        fail("design queries must be a list")
    result: dict[tuple[int, int], dict[str, Any]] = {}
    for query in queries:
        if not isinstance(query, dict) or query.get("seed") != seed:
            continue
        key = (
            exact_int(query.get("profile_id"), "query profile_id"),
            exact_int(query.get("object_index"), "query object_index"),
        )
        if key in result:
            fail(f"duplicate design query {key}")
        if key[1] not in (0, 1):
            fail("design object_index must be 0 or 1")
        candidates = query.get("candidates")
        if (
            not isinstance(candidates, list)
            or len(candidates) != 4
            or len(set(candidates)) != 4
            or any(c not in COLORS for c in candidates)
        ):
            fail(f"invalid candidate list for design query {key}")
        result[key] = query
    if len(result) != 1920:
        fail(f"expected 1920 design queries for seed {seed}, found {len(result)}")
    return result


def winner(row: dict[str, Any]) -> tuple[str | None, bool]:
    """Return maximal label and finiteness; nonfinite logits are scientific invalidity."""
    logits = row.get("label_logits")
    if not isinstance(logits, dict) or set(logits) != set(LABELS):
        return None, False
    if any(
        type(logits[label]) not in (int, float) or not math.isfinite(logits[label])
        for label in LABELS
    ):
        return None, False
    return max(LABELS, key=lambda label: logits[label]), True


def target_label(query: dict[str, Any], pair_index: int, object_index: int) -> str:
    target_color = COLORS[PAIRS[pair_index][object_index]]
    try:
        return LABELS[query["candidates"].index(target_color)]
    except ValueError:
        fail("planned target color absent from query candidates")


def expected_stratum(fit: dict[str, Any], profile_id: int) -> str:
    _, _, noun, template, _ = profile_parts(profile_id)
    n, t = fit["n"], fit["t"]
    noun_held, template_held = noun == n, template == t
    if noun_held and template_held:
        return "both_new"
    if noun_held:
        return "noun_new"
    if template_held:
        return "template_new"
    return "familiar"


def analyze(design_path: Path, rows_path: Path) -> dict[str, Any]:
    design = parse_json(design_path.read_text(encoding="utf-8"), str(design_path))
    if not isinstance(design, dict):
        fail("design must be a JSON object")
    seeds = design.get("seeds")
    rows_by_seed: list[dict[str, Any]] = []
    with gzip.open(rows_path, "rt", encoding="utf-8", newline="") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                fail(f"blank row at line {line_number}")
            row = parse_json(line, f"rows line {line_number}")
            if not isinstance(row, dict):
                fail(f"rows line {line_number} is not an object")
            rows_by_seed.append(row)
    if not rows_by_seed:
        fail("rows file is empty")
    found_seeds = {row.get("seed") for row in rows_by_seed}
    if len(found_seeds) != 1 or any(type(seed) is not int for seed in found_seeds):
        fail("rows file must contain exactly one integer seed")
    seed = next(iter(found_seeds))
    if not isinstance(seeds, list) or seed not in seeds:
        fail(f"seed {seed} is absent from design")
    queries = query_index(design, seed)
    fits = design.get("fits")
    if not isinstance(fits, list) or len(fits) != 80:
        fail("design must contain 80 fits")
    fit_map = {}
    for fit in fits:
        key = (fit.get("fold"), fit.get("n"), fit.get("t"))
        if key in fit_map:
            fail(f"duplicate fit key {key}")
        fit_map[key] = fit

    issues: Counter[str] = Counter()
    condition_issues: defaultdict[str, Counter[str]] = defaultdict(Counter)
    direct_seen: Counter[tuple[str, int, int]] = Counter()
    recv_seen: Counter[tuple[int, int, int, int, int]] = Counter()
    direct_cells: defaultdict[tuple[str, str, int], dict[str, int]] = defaultdict(Counter)
    receiver_cells: defaultdict[tuple[str, int], dict[str, int]] = defaultdict(Counter)
    pred_dist: defaultdict[tuple[str, int, str], Counter[str]] = defaultdict(Counter)
    condition_counts: Counter[str] = Counter()
    bad_rows: Counter[str] = Counter()

    for row in rows_by_seed:
        condition = row.get("condition")
        if condition in DIRECT:
            condition_counts[condition] += 1
            profile_id = exact_int(row.get("profile_id"), "row profile_id")
            object_index = exact_int(row.get("object_index"), "row object_index")
            key = (condition, profile_id, object_index)
            direct_seen[key] += 1
            if key[1:] not in queries:
                issues["unplanned_direct_question"] += 1
                condition_issues[condition]["unplanned_question"] += 1
                query = None
            else:
                query = queries[key[1:]]
            _, _, _, _, expected_order = profile_parts(profile_id)
            order = row.get("sender_order")
            if order != expected_order:
                issues["order_mismatch"] += 1
                condition_issues[condition]["order_mismatch"] += 1
            target = target_label(query, profile_id // 32, object_index) if query else None
            label, finite = winner(row)
            if not finite:
                issues["nonfinite_or_malformed_logits"] += 1
                condition_issues[condition]["nonfinite_or_malformed_logits"] += 1
                bad_rows[condition] += 1
            else:
                if label != row.get("predicted_label"):
                    issues["predicted_label_mismatch"] += 1
                    condition_issues[condition]["predicted_label_mismatch"] += 1
                if target is not None and row.get("correct_label") != target:
                    issues["target_label_mismatch"] += 1
                    condition_issues[condition]["target_label_mismatch"] += 1
                computed_correct = label == target if target is not None else False
                if row.get("correct") is not computed_correct:
                    issues["correct_flag_mismatch"] += 1
                    condition_issues[condition]["correct_flag_mismatch"] += 1
                pred_dist[(condition, object_index, order)][label] += 1
                cell = direct_cells[(condition, order, object_index)]
                cell["total"] += 1
                cell["correct"] += int(computed_correct)
            if row.get("candidates") != (query.get("candidates") if query else None):
                issues["candidate_plan_mismatch"] += 1
                condition_issues[condition]["candidate_plan_mismatch"] += 1
        elif condition == "receiver_to_receiver":
            condition_counts[condition] += 1
            fold = exact_int(row.get("fold"), "row fold")
            n = exact_int(row.get("omit_noun"), "row omit_noun")
            t = exact_int(row.get("omit_template"), "row omit_template")
            profile_id = exact_int(row.get("profile_id"), "row profile_id")
            object_index = exact_int(row.get("object_index"), "row object_index")
            fit_key = (fold, n, t)
            fit = fit_map.get(fit_key)
            if fit is None:
                issues["unplanned_fit"] += 1
                continue
            pair_index, context_id, _, _, order = profile_parts(profile_id)
            if pair_index not in fit.get("test_pairs", []) or context_id not in fit.get(
                "test_contexts", []
            ):
                issues["question_outside_fit_test_set"] += 1
            recv_seen[(fold, n, t, profile_id, object_index)] += 1
            query = queries.get((profile_id, object_index))
            if query is None:
                issues["unplanned_receiver_question"] += 1
                continue
            stratum = expected_stratum(fit, profile_id)
            if row.get("stratum") is not None and row.get("stratum") != stratum:
                issues["stratum_mismatch"] += 1
            if row.get("sender_order") != order:
                issues["order_mismatch"] += 1
            target = target_label(query, pair_index, object_index)
            label, finite = winner(row)
            cell = receiver_cells[(stratum, object_index)]
            cell["total"] += 1
            if not finite:
                issues["nonfinite_or_malformed_logits"] += 1
                condition_issues[condition]["nonfinite_or_malformed_logits"] += 1
                bad_rows[condition] += 1
            else:
                if label != row.get("predicted_label"):
                    issues["predicted_label_mismatch"] += 1
                    condition_issues[condition]["predicted_label_mismatch"] += 1
                if row.get("correct_label") != target:
                    issues["target_label_mismatch"] += 1
                    condition_issues[condition]["target_label_mismatch"] += 1
                correct = label == target
                if row.get("correct") is not correct:
                    issues["correct_flag_mismatch"] += 1
                    condition_issues[condition]["correct_flag_mismatch"] += 1
                cell["correct"] += int(correct)
        elif "source" in row:
            # Experimental source × intervention rows are outside this control audit.
            continue
        else:
            issues["unknown_condition"] += 1

    # Expected Cartesian coverage catches omissions and duplicate rows without dropping counts.
    expected_direct = {
        (condition, profile, obj) for condition in DIRECT for profile, obj in queries
    }
    if sum(condition_counts[c] for c in DIRECT) != EXPECTED_DIRECT:
        issues["direct_row_count"] += 1
    if condition_counts["receiver_to_receiver"] != EXPECTED_RECEIVER:
        issues["receiver_row_count"] += 1
    for key in expected_direct:
        if direct_seen[key] != 1:
            issues["direct_missing_or_duplicate"] += 1
            condition_issues[key[0]]["missing_or_duplicate"] += 1
    for count in direct_seen.values():
        if count != 1:
            issues["direct_missing_or_duplicate"] += int(count > 1)
    expected_recv = set()
    for fit_key, fit in fit_map.items():
        fold, n, t = fit_key
        for pair in fit["test_pairs"]:
            for context in fit["test_contexts"]:
                for obj in (0, 1):
                    expected_recv.add((fold, n, t, pair * 32 + context, obj))
    for key in expected_recv:
        if recv_seen[key] != 1:
            issues["receiver_missing_or_duplicate"] += 1
            condition_issues["receiver_to_receiver"]["missing_or_duplicate"] += 1
    for count in recv_seen.values():
        if count != 1:
            issues["receiver_missing_or_duplicate"] += int(count > 1)

    direct_output = []
    for condition in DIRECT:
        for order in ("forward", "reversed"):
            for question in (0, 1):
                cell = direct_cells[(condition, order, question)]
                total, correct = cell.get("total", 0), cell.get("correct", 0)
                accuracy = correct / total if total else None
                required = condition in ("full_text", "full_text_sender_order", "native_R0")
                passed = (
                    (total == 480 and accuracy is not None and accuracy >= 0.95)
                    if required
                    else None
                )
                if required and not passed:
                    issues[f"control_threshold:{condition}"] += 1
                    condition_issues[condition]["threshold_failure"] += 1
                if condition == "no_message" and (
                    total != 480 or accuracy is None or not 0.20 <= accuracy <= 0.30
                ):
                    issues["control_threshold:no_message"] += 1
                    condition_issues[condition]["threshold_failure"] += 1
                dist = pred_dist[(condition, question, order)]
                direct_output.append(
                    dict(
                        condition=condition,
                        order=order,
                        question=question,
                        total=total,
                        correct=correct,
                        accuracy=accuracy,
                        threshold_required=(
                            "0.95"
                            if required
                            else "0.20-0.30"
                            if condition == "no_message"
                            else None
                        ),
                        threshold_pass=passed
                        if condition != "no_message"
                        else (total == 480 and accuracy is not None and 0.20 <= accuracy <= 0.30),
                        predictions={label: dist[label] for label in LABELS},
                    )
                )

    receiver_output = []
    for stratum in STRATA:
        for question in (0, 1):
            cell = receiver_cells[(stratum, question)]
            total, correct = cell.get("total", 0), cell.get("correct", 0)
            accuracy = correct / total if total else None
            passed = total == 960 and accuracy is not None and accuracy >= 0.95
            if not passed:
                issues["control_threshold:receiver_to_receiver"] += 1
                condition_issues["receiver_to_receiver"]["threshold_failure"] += 1
            receiver_output.append(
                dict(
                    stratum=stratum,
                    question=question,
                    total=total,
                    correct=correct,
                    accuracy=accuracy,
                    threshold_required="0.95",
                    threshold_pass=passed,
                )
            )

    valid = not issues
    condition_validity = {
        condition: {
            "valid": not condition_issues[condition],
            "issues": dict(sorted(condition_issues[condition].items())),
        }
        for condition in (*DIRECT, "receiver_to_receiver")
    }
    return dict(
        schema="hypneum.granite_double.cells_sanity.v1",
        seed=seed,
        design_sha256=digest(design_path),
        rows_sha256=digest(rows_path),
        input_rows=len(rows_by_seed),
        audited_rows=sum(condition_counts[c] for c in DIRECT)
        + condition_counts["receiver_to_receiver"],
        expected_audited_rows=EXPECTED_DIRECT + EXPECTED_RECEIVER,
        counts={
            "direct": sum(condition_counts[c] for c in DIRECT),
            "receiver_to_receiver": condition_counts["receiver_to_receiver"],
            "by_condition": {
                key: condition_counts[key] for key in (*DIRECT, "receiver_to_receiver")
            },
        },
        direct=direct_output,
        receiver_to_receiver=receiver_output,
        validity=dict(
            valid=valid,
            issue_count=sum(issues.values()),
            issues=dict(sorted(issues.items())),
            by_condition=condition_validity,
            notes=[
                "The audit counts rows even when scientific checks fail.",
                "Direct positive controls require >=95% per order and question.",
                "No-message requires 20-30% per order and question.",
                "Receiver-to-receiver requires >=95% per stratum and question.",
            ],
        ),
    )


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: python3 make_cells_sanity.py design.json rows.jsonl.gz", file=sys.stderr)
        return 2
    try:
        result = analyze(Path(args[0]), Path(args[1]))
    except (OSError, EOFError, ValueError, KeyError, TypeError, gzip.BadGzipFile) as error:
        print(f"make_cells_sanity: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
