"""Recount decisions and donor following at fixed candidate order (retrospective)."""

import gzip
import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = "ABCD"
ARMS = tuple(f"deranged/{i}" for i in range(4)) + ("deranged_in_candidates", "same_type_deranged")
SITES = {
    "desc21": ("described-words", "full8-described", "S21", "description_last_token", 21),
    "desc17": ("site9-desc-s17", "site9-desc-s17", "S17@description_last_token",
               "description_last_token", 17),
    "final21": ("site9-final-s21", "site9-final-s21", "S21@final_token", "final_token", 21),
}


def record(panel, donor, choice):
    if donor not in tuple(LABELS) or choice not in tuple(LABELS):
        raise ValueError("invalid donor or choice")
    if panel.setdefault(donor, choice) != choice:
        raise ValueError("inconsistent choices for a repeated donor")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def panel_summary(panels):
    """Bound unobserved cells without assuming missing-at-random donors."""
    observed = sum(map(len, panels))
    matching = sum(d == v for row in panels for d, v in row.items())
    complete = [p for p in panels if len(p) == 4]
    histogram = Counter(sum(k == v for k, v in p.items()) for p in complete)
    confusion = [[sum(p[k] == v for p in complete) for v in LABELS] for k in LABELS]
    assert sum(map(sum, confusion)) == 4 * len(complete)
    hits = sum(confusion[i][i] for i in range(4))
    assert hits == sum(k * n for k, n in histogram.items())
    return {
        "rows": len(panels), "observed": observed, "matching": matching,
        "lower": matching, "upper": matching + 4 * len(panels) - observed,
        "complete": len(complete), "complete_matches": hits,
        "constant_choice": sum(len(set(p.values())) == 1 for p in complete),
        "complete_match_histogram_0_to_4": [histogram[i] for i in range(5)],
        "complete_donor_by_choice_ABCD": confusion,
    }


def transitions(before, after):
    if before.keys() != after.keys():
        raise ValueError("unpaired items or options")
    counts = dict.fromkeys(["gain", "loss", "wrong_to_wrong", "changes"], 0)
    for key, (truth, first) in before.items():
        new_truth, second = after[key]
        if truth != new_truth:
            raise ValueError("unpaired labels")
        if first != second:
            counts["changes"] += 1
            result = "gain" if second == truth else "loss" if first == truth else "wrong_to_wrong"
            counts[result] += 1
    counts["before"] = sum(y == v for y, v in before.values())
    counts["after"] = sum(y == v for y, v in after.values())
    assert counts["after"] - counts["before"] == counts["gain"] - counts["loss"]
    return counts


def load_site(folder, site, inputs):
    suffix, prefix, label, position, layer = SITES[site]
    cell = json.loads((HERE / f"cells-concept-{suffix}.json").read_text())
    source = cell if site != "desc21" else json.loads(
        (HERE / "cells-concept-site9-desc-s17.json").read_text()
    )
    name, = [k for k in source["inputs"] if k.startswith(f"concept_bridge-{prefix}-rows-")]
    path = folder / name
    inputs[name] = sha256(path.read_bytes()).hexdigest()
    if inputs[name] != source["inputs"][name]:
        raise ValueError(f"unverified archive: {name}")
    complete = []
    results = {0: {}, "embed": {}}
    with gzip.open(path) as stream:
        for line in stream:
            row = json.loads(line)
            if "seed_complete" in row:
                complete.append(row["seed_complete"])
                continue
            if row["regime"] != "lexical_clean" or "site" not in row:
                continue
            require((row["site"], row["sender_layer"]) == (position, layer),
                    "row has an unexpected site or sender layer")
            rows = results[row["target_layer"]]
            raw_candidates = row["candidates"]
            require(isinstance(raw_candidates, list) and len(raw_candidates) == 4
                    and all(isinstance(candidate, str) for candidate in raw_candidates),
                    "invalid candidate list")
            candidates = tuple(raw_candidates)
            require(len(set(candidates)) == 4, "candidate labels must be unique")
            truth = row["correct_label"]
            require(isinstance(truth, str) and truth in tuple(LABELS), "invalid correct label")
            require(candidates[LABELS.index(truth)] == row["concept"] == row["target"],
                    "correct label, concept, target, and candidate order disagree")
            key = (row["seed"], row["fold"], row["concept"], row["variant"], row["frame"],
                   row["source"], candidates, truth)
            if key in rows:
                raise ValueError("duplicate key")
            panel = {}
            for arm in ("intact", *ARMS):
                target = row["target"] if arm == "intact" else row["donors"][arm]
                require((arm == "intact") == (target == row["target"]),
                        "intact arm and donor target disagree")
                if target not in candidates:
                    raise ValueError("donor outside candidates")
                donor = LABELS[candidates.index(target)]
                score = row["scores"][arm]
                require(isinstance(score, dict) and "predicted_label" in score
                        and type(score.get("correct")) is bool,
                        "invalid score record")
                choice = score["predicted_label"]
                require((choice == truth) == score["correct"],
                        "score correctness flag disagrees with predicted label")
                record(panel, donor, choice)
            rows[key] = panel
    if complete != list(range(5)):
        raise ValueError("incomplete seed markers")
    for target, rows in results.items():
        ref = cell["tables"]["lexical_clean"][f"{label}/{target}"]["intact"]
        require(len(rows) == ref["n"] == 656,
                f"unexpected row count for {label}/{target}: {len(rows)}")
        correct = sum(p[k[-1]] == k[-1] for k, p in rows.items())
        require(correct == ref["correct"],
                f"correct count mismatch for {label}/{target}: {correct}")
        predicted_a = sum(p[k[-1]] == "A" for k, p in rows.items())
        require(predicted_a == ref["predicted_A"],
                f"A prediction count mismatch for {label}/{target}: {predicted_a}")
    return results


def main(folder):
    inputs = {}
    sites = {s: load_site(folder, s, inputs) for s in SITES}
    baseline = sites["desc21"][0]
    assert set(Counter(k[2] for k in baseline).values()) == {4}
    keys = [k for k, p in baseline.items() if len(p) == 4]
    output = {"inputs": inputs, "complete_concepts": len({k[2] for k in keys}), "cells": {}}
    for site, layers in sites.items():
        for layer, rows in layers.items():
            assert rows.keys() == baseline.keys()
            assert all(p.keys() == baseline[k].keys() for k, p in rows.items())
            entry = panel_summary(list(rows.values()))
            entry["complete_intact"] = sum(rows[k][k[-1]] == k[-1] for k in keys)
            entry["complete_by_seed"] = {}
            for seed in range(5):
                group = [k for k in keys if k[0] == seed]
                total = sum(rows[k][d] == d for k in group for d in LABELS)
                entry["complete_by_seed"][seed] = [total, 4 * len(group)]
            ref = sites["desc21"][layer]
            entry["intact_vs_desc21"] = transitions(
                {k: (k[-1], p[k[-1]]) for k, p in ref.items()},
                {k: (k[-1], p[k[-1]]) for k, p in rows.items()},
            )
            entry["complete_vs_desc21"] = transitions(
                {(k, d): (d, ref[k][d]) for k in keys for d in LABELS},
                {(k, d): (d, rows[k][d]) for k in keys for d in LABELS},
            )
            output["cells"][f"{site}/{layer}"] = entry
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    main(Path(sys.argv[1]))
