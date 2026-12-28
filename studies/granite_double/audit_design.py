#!/usr/bin/env python3
"""Independent standard-library verifier for the Granite double-holdout design.

Usage:
    python audit_design.py --self-test
    python audit_design.py DESIGN.json

Input fields:
    colors: six color names
    seeds: two nonnegative integer run seeds
    alpha: exactly 0.001
    fits: 80 records with fold, n, t, train_pairs, test_pairs,
          train_contexts, test_contexts. Pair and context entries are integer IDs.
    queries: 1,920 records per seed, with seed, profile_id, object_index,
             candidates, question_template, deranged_id.

Pair IDs follow PAIRS: (i,(i+f)%6), f=1..5, i=0..5.
Profile ID is pair_index*32+context_id. Context IDs 0..15 are forward,
16..31 reversed. The base context is context_id % 16, noun pair is base % 4,
and template is (base // 4 + base % 4) % 4.

This checks the frozen partition and the candidate/question matching contract.
It does not inspect model logits or claim scientific success.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical_pair_id(i: int, j: int) -> int:
    """Find an oriented edge in the frozen 30-row PAIRS ordering."""
    for f in range(1, 6):
        for a in range(6):
            if (a, (a + f) % 6) == (i, j):
                return (f - 1) * 6 + a
    raise ValueError(f"unknown directed pair {(i, j)}")


def make_matchings() -> list[list[tuple[int, int]]]:
    """Deterministic one-factorization of K6, returned as color-index edges."""
    result = []
    for pivot in range(5):
        edges = [(5, pivot)]
        for step in (1, 2):
            edges.append(((pivot + step) % 5, (pivot - step) % 5))
        result.append(edges)
    return result


def all_expected_contexts(n: int, t: int, orders: tuple[int, ...]) -> tuple[set[int], set[int]]:
    train = set()
    test = set()
    for order in orders:
        for noun in range(4):
            for template in range(4):
                base_context = ((template - noun) % 4) * 4 + noun
                context = order * 16 + base_context
                if noun != n and template != t:
                    train.add(context)
                if noun in (n, (n + 1) % 4) and template in (t, (t + 1) % 4):
                    test.add(context)
    return train, test


def context_factors(context_id: int) -> tuple[int, int, int]:
    require(type(context_id) is int and context_id in range(32), "context id must be 0..31")
    order = context_id // 16
    base = context_id % 16
    noun = base % 4
    template = (base // 4 + base % 4) % 4
    return noun, template, order


def pair_id_edge(pair_id: int) -> tuple[int, int]:
    require(type(pair_id) is int and pair_id in range(30), "pair id must be 0..29")
    offset, first = divmod(pair_id, 6)
    return first, (first + offset + 1) % 6


def parse_int_ids(value: Any, allowed: set[int], label: str) -> set[int]:
    require(isinstance(value, list), f"{label} must be a JSON array")
    require(
        all(type(item) is int and item in allowed for item in value), f"{label} has an invalid ID"
    )
    require(len(value) == len(set(value)), f"{label} has duplicate IDs")
    return set(value)


def audit(design: Any) -> dict[str, Any]:
    require(isinstance(design, dict), "design root must be a JSON object")
    colors = design.get("colors")
    require(
        isinstance(colors, list)
        and len(colors) == 6
        and all(isinstance(c, str) and c for c in colors)
        and len(set(colors)) == 6,
        "colors must be six unique nonempty strings",
    )
    require(
        design.get("seeds") == [28101, 28102],
        "seeds must be the two new campaign seeds [28101, 28102]",
    )
    alpha = design.get("alpha")
    require(
        isinstance(alpha, (int, float))
        and not isinstance(alpha, bool)
        and math.isfinite(alpha)
        and alpha == 0.001,
        "alpha must be exactly 0.001",
    )

    colors = tuple(colors)
    all_directed = set(range(30))
    all_undirected = {tuple(sorted(pair_id_edge(index))) for index in all_directed}
    factorization = make_matchings()
    matching_to_fold: dict[frozenset[tuple[int, int]], int] = {}
    for fold, edges in enumerate(factorization):
        canonical = frozenset(tuple(sorted(edge)) for edge in edges)
        require(len(canonical) == 3, "internal factorization has repeated edge")
        matching_to_fold[canonical] = fold
    require(len(matching_to_fold) == 5, "internal K6 factorization is invalid")

    fits = design.get("fits")
    require(isinstance(fits, list) and len(fits) == 80, "fits must contain 80 rows")
    fit_by_id = {}
    fold_edges: dict[int, frozenset[tuple[int, int]]] = {}
    budget_rows = set()
    for fit in fits:
        require(isinstance(fit, dict), "fit row must be an object")
        fold, n, t = fit.get("fold"), fit.get("n"), fit.get("t")
        require(type(fold) is int and fold in range(5), "fit fold must be 0..4")
        require(type(n) is int and n in range(4), "fit n must be 0..3")
        require(type(t) is int and t in range(4), "fit t must be 0..3")
        fit_id = fold, n, t
        require(fit_id not in fit_by_id, f"duplicate fit {fit_id}")

        test_pair_ids = parse_int_ids(fit.get("test_pairs"), all_directed, f"{fit_id} test_pairs")
        train_pair_ids = parse_int_ids(
            fit.get("train_pairs"), all_directed, f"{fit_id} train_pairs"
        )
        require(
            len(test_pair_ids) == 6 and len(train_pair_ids) == 24,
            f"{fit_id}: expected six test and 24 train directed pairs",
        )
        require(
            not train_pair_ids & test_pair_ids and train_pair_ids | test_pair_ids == all_directed,
            f"{fit_id}: directed-pair split has leakage or omission",
        )
        undirected = frozenset(tuple(sorted(pair_id_edge(i))) for i in test_pair_ids)
        require(len(undirected) == 3, f"{fit_id}: test must contain three edges")
        require(
            all(
                canonical_pair_id(*reversed(pair_id_edge(i))) in test_pair_ids
                for i in test_pair_ids
            ),
            f"{fit_id}: a test edge is missing its reverse orientation",
        )
        require(undirected in matching_to_fold, f"{fit_id}: test edges are not a perfect matching")
        require(
            fold_edges.setdefault(fold, undirected) == undirected,
            f"fold {fold}: matchings vary across context fits",
        )
        require(
            train_pair_ids == all_directed - test_pair_ids,
            f"{fit_id}: train pairs are not the complement of the test matching",
        )

        train_context_ids = parse_int_ids(
            fit.get("train_contexts"), set(range(32)), f"{fit_id} train_contexts"
        )
        test_context_ids = parse_int_ids(
            fit.get("test_contexts"), set(range(32)), f"{fit_id} test_contexts"
        )
        expected_train, expected_test = all_expected_contexts(n, t, (0, 1))
        require(
            len(train_context_ids) == 18 and train_context_ids == expected_train,
            f"{fit_id}: contexts must exclude noun n OR template t (3×3×2 train)",
        )
        require(
            len(test_context_ids) == 8 and test_context_ids == expected_test,
            f"{fit_id}: test contexts must be four adjacent cells × two orders",
        )
        adjacent_n, adjacent_t = (n + 1) % 4, (t + 1) % 4
        expected_context_overlap = {
            order * 16 + ((adjacent_t - adjacent_n) % 4) * 4 + adjacent_n for order in (0, 1)
        }
        require(
            train_context_ids & test_context_ids == expected_context_overlap,
            f"{fit_id}: only the adjacent familiar context in both orders may overlap",
        )
        fit_by_id[fit_id] = (train_pair_ids, test_pair_ids, train_context_ids, test_context_ids)
        budget_rows.add(
            (
                len(train_pair_ids) * len(train_context_ids),
                len(test_pair_ids) * len(test_context_ids),
            )
        )
    require(
        set(fit_by_id) == {(fold, n, t) for fold in range(5) for n in range(4) for t in range(4)},
        "all 5×4×4 fit combinations are required",
    )
    require(
        len(fold_edges) == 5
        and set().union(*fold_edges.values()) == all_undirected
        and sum(len(edge_set) for edge_set in fold_edges.values()) == 15,
        "five perfect matchings must partition all 15 unordered edges",
    )
    require(budget_rows == {(432, 48)}, "training and test budgets must match across all 80 fits")

    # A test profile must use the exact pair and context memberships for its fit.
    queries = design.get("queries")
    require(
        isinstance(queries, list) and len(queries) == 2 * 30 * 32 * 2,
        "queries must contain 3,840 rows across two seeds",
    )
    expected_seeds = set(design["seeds"])
    query_by_key = {}
    for row in queries:
        require(isinstance(row, dict), "query must be a JSON object")
        seed = row.get("seed")
        require(seed in expected_seeds, "query seed is not in the campaign")
        profile_id, obj = row.get("profile_id"), row.get("object_index")
        require(type(profile_id) is int and profile_id in range(960), "profile_id must be 0..959")
        require(type(obj) is int and obj in (0, 1), "object_index must be 0 or 1")
        key = seed, profile_id, obj
        require(key not in query_by_key, f"duplicate query row {key}")
        query_by_key[key] = row
        candidate_list = row.get("candidates")
        require(
            isinstance(candidate_list, list)
            and len(candidate_list) == 4
            and all(isinstance(c, str) and c in colors for c in candidate_list)
            and len(set(candidate_list)) == 4,
            f"{key}: candidates must be four unique colors",
        )
        question = row.get("question_template")
        require(
            type(question) is int and question in (0, 1), f"{key}: question_template must be 0 or 1"
        )
        donor_id = row.get("deranged_id")
        require(
            type(donor_id) is int and donor_id in range(960),
            f"{key}: deranged_id must be a profile ID",
        )
        pair_idx, context_id = divmod(profile_id, 32)
        source_edge = tuple(sorted(pair_id_edge(pair_idx)))
        donor_pair_idx, donor_context = divmod(donor_id, 32)
        require(donor_context == context_id, f"{key}: deranged donor changes context")
        donor_edge = tuple(sorted(pair_id_edge(donor_pair_idx)))
        # Every edge belongs to exactly one one-factorization block.
        source_folds = [
            f
            for f, edges in enumerate(factorization)
            if source_edge in {tuple(sorted(edge)) for edge in edges}
        ]
        require(len(source_folds) == 1, "source edge lacks a unique matching")
        fold = source_folds[0]
        matching_edges = [tuple(sorted(edge)) for edge in factorization[fold]]
        position = matching_edges.index(source_edge)
        shift = (
            (matching_edges.index(donor_edge) - position) % 3 if donor_edge in matching_edges else 0
        )
        require(shift in (1, 2), f"{key}: donor must be a non-self cyclic matching rotation")
        source_colors = {colors[index] for index in source_edge}
        donor_colors = {colors[index] for index in donor_edge}
        require(
            set(candidate_list) == source_colors | donor_colors
            and len(source_colors | donor_colors) == 4,
            f"{key}: candidate menu must equal source and deranged donor colors",
        )

    require(
        set(query_by_key)
        == {
            (seed, profile_id, obj)
            for seed in expected_seeds
            for profile_id in range(960)
            for obj in (0, 1)
        },
        "query coverage must include both objects for all profiles and seeds",
    )

    # Query prompts and menus are kept fixed under pair orientation and mention-order flips.
    paired_by_condition = {}
    for seed in sorted(expected_seeds):
        for pair_idx in range(30):
            edge = tuple(sorted(pair_id_edge(pair_idx)))
            fold = next(
                f
                for f, edges in enumerate(factorization)
                if edge in {tuple(sorted(e)) for e in edges}
            )
            for base_context in range(16):
                menus = []
                for obj in (0, 1):
                    variants = []
                    donor_edges = set()
                    for orientation_id in range(30):
                        if tuple(sorted(pair_id_edge(orientation_id))) != edge:
                            continue
                        for order in (0, 1):
                            profile_id = orientation_id * 32 + order * 16 + base_context
                            row = query_by_key[seed, profile_id, obj]
                            variants.append((tuple(row["candidates"]), row["question_template"]))
                            donor_id = row["deranged_id"]
                            donor_edges.add(tuple(sorted(pair_id_edge(donor_id // 32))))
                    require(
                        len(variants) == 4 and len(set(variants)) == 1,
                        "candidate order and question template must be identical across "
                        "pair orientations and mention orders",
                    )
                    require(
                        len(donor_edges) == 1,
                        "deranged matching edge must be identical across orientation and order",
                    )
                    paired_by_condition[(seed, edge, base_context, obj)] = variants[0]
                    menus.extend(variant[0] for variant in variants)
                require(
                    len(set(menus)) == 1,
                    "candidate menu must be identical across objects, orientations, and orders",
                )

    for seed in expected_seeds:
        for fit_id, (_, test_pairs, _, test_contexts) in fit_by_id.items():
            fold, _, _ = fit_id
            for pair_id in test_pairs:
                for context_id in test_contexts:
                    profile_id = pair_id * 32 + context_id
                    for obj in (0, 1):
                        require(
                            (seed, profile_id, obj) in query_by_key,
                            "test query missing from design",
                        )
    return {
        "valid": True,
        "seeds": sorted(expected_seeds),
        "alpha": alpha,
        "matching_edge_counts": {str(f): len(edges) for f, edges in enumerate(factorization)},
        "directed_pairs_per_fit": {"train": 24, "test": 6},
        "context_cells_per_fit": {"train": 18, "test": 8},
        "fit_profile_rows": {"train": 432, "test": 48},
        "fit_question_rows": {"train": 864, "test": 96},
        "fit_count": len(fit_by_id),
        "fit_count_including_seeds": len(fit_by_id) * len(expected_seeds),
        "queries_per_seed": len(query_by_key) // len(expected_seeds),
        "candidate_question_pairings_checked": len(paired_by_condition),
        "result_scope": "design audit only; no model fit, logits or outcome checked",
    }


def synthetic_design() -> dict[str, Any]:
    colors = ["red", "blue", "green", "yellow", "black", "white"]
    factor = make_matchings()
    all_ids = set(range(30))
    fits = []
    for fold, edges in enumerate(factor):
        edge_set = {tuple(sorted(edge)) for edge in edges}
        test_ids = {index for index in all_ids if tuple(sorted(pair_id_edge(index))) in edge_set}
        for n in range(4):
            for t in range(4):
                train_contexts, test_contexts = all_expected_contexts(n, t, (0, 1))
                fits.append(
                    {
                        "fold": fold,
                        "n": n,
                        "t": t,
                        "train_pairs": sorted(all_ids - test_ids),
                        "test_pairs": sorted(test_ids),
                        "train_contexts": sorted(train_contexts),
                        "test_contexts": sorted(test_contexts),
                    }
                )

    def donor(pair_idx: int) -> int:
        edge = tuple(sorted(pair_id_edge(pair_idx)))
        fold = next(
            f for f, edges in enumerate(factor) if edge in {tuple(sorted(e)) for e in edges}
        )
        matching = [tuple(sorted(e)) for e in factor[fold]]
        pos = matching.index(edge)
        target = matching[(pos + 1) % 3]
        for index in all_ids:
            if tuple(sorted(pair_id_edge(index))) == target:
                candidate = pair_id_edge(index)
                break
        # Keep a deterministic orientation convention for paired source directions.
        return canonical_pair_id(*candidate)

    queries = []
    for seed in (28101, 28102):
        for pair_idx in range(30):
            pair = pair_id_edge(pair_idx)
            donor_idx = donor(pair_idx)
            donor_edge = pair_id_edge(donor_idx)
            menu = [colors[i] for i in (*pair, *donor_edge)]
            for order in (0, 1):
                for base in range(16):
                    context = order * 16 + base
                    for obj in (0, 1):
                        queries.append(
                            {
                                "seed": seed,
                                "profile_id": pair_idx * 32 + context,
                                "object_index": obj,
                                "candidates": sorted(menu),
                                "question_template": obj,
                                "deranged_id": donor_idx * 32 + context,
                            }
                        )
    return {
        "colors": colors,
        "seeds": [28101, 28102],
        "alpha": 0.001,
        "fits": fits,
        "queries": queries,
    }


def self_test() -> dict[str, Any]:
    design = synthetic_design()
    clean = audit(design)
    mutated = copy.deepcopy(design)
    target = next(
        fit for fit in mutated["fits"] if fit["fold"] == 0 and fit["n"] == 0 and fit["t"] == 0
    )
    target["train_contexts"][0] = target["test_contexts"][0]
    context_leak_rejected = pair_leak_rejected = False
    try:
        audit(mutated)
    except ValueError:
        context_leak_rejected = True
    require(context_leak_rejected, "synthetic context leakage was not detected")
    mutated = copy.deepcopy(design)
    target = next(
        fit for fit in mutated["fits"] if fit["fold"] == 0 and fit["n"] == 0 and fit["t"] == 0
    )
    target["train_pairs"][0] = target["test_pairs"][0]
    try:
        audit(mutated)
    except ValueError:
        pair_leak_rejected = True
    require(pair_leak_rejected, "synthetic pair leakage was not detected")
    return {
        "valid": True,
        "synthetic_clean_fit_count": clean["fit_count"],
        "synthetic_context_leak_rejected": context_leak_rejected,
        "synthetic_pair_leak_rejected": pair_leak_rejected,
    }


def main() -> int:
    if sys.argv[1:] == ["--self-test"]:
        try:
            result = self_test()
        except (ValueError, TypeError) as error:
            result = {"valid": False, "error": f"{type(error).__name__}: {error}"}
        print(json.dumps(result, sort_keys=True, separators=(",", ":")))
        return 0 if result.get("valid") else 1
    if len(sys.argv) != 2:
        print(
            json.dumps(
                {"valid": False, "error": "usage: audit_design.py DESIGN.json | --self-test"},
                separators=(",", ":"),
            )
        )
        return 2
    try:
        raw = Path(sys.argv[1]).read_bytes()
        result = audit(json.loads(raw))
        result["design_sha256"] = hashlib.sha256(raw).hexdigest()
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as error:
        result = {"valid": False, "error": f"{type(error).__name__}: {error}"}
    print(
        json.dumps(
            result, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )
    return 0 if result.get("valid") else 1


if __name__ == "__main__":
    raise SystemExit(main())
