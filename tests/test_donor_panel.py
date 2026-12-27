"""Small constructed examples for the post-hoc four-source analysis."""

import gzip
import json
import runpy
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs/superpowers/research/2026-12-20-latent-bridge-zo"
audit = runpy.run_path(str(FOLDER / "donor_panel.py"))


@pytest.mark.parametrize("outputs", ["AAAA", "BBBB", "CCCC", "DDDD"])
def test_constant_choice_matches_one_of_four_donors(outputs):
    scores = audit["panel_summary"]([dict(zip("ABCD", outputs, strict=True))])
    assert scores["matching"] == 1
    assert scores["constant_choice"] == 1
    assert scores["lower"] == scores["upper"] == 1


def test_changing_every_answer_can_still_follow_no_donor():
    scores = audit["panel_summary"]([dict(zip("ABCD", "BCDA", strict=True))])
    assert scores["constant_choice"] == 0
    assert scores["matching"] == 0
    assert scores["lower"] == scores["upper"] == 0


def test_missing_donors_do_not_count_as_repeats_or_failures():
    scores = audit["panel_summary"]([{"A": "A", "B": "C"}, {"A": "D"}])
    assert scores["observed"] == 3
    assert scores["lower"] == 1
    assert scores["upper"] == 6
    assert scores["constant_choice"] == 0


def test_same_donor_is_counted_once_and_conflicts_are_fatal():
    observed = {"B": "C"}
    audit["record"](observed, "B", "C")
    assert len(observed) == 1
    with pytest.raises(ValueError, match="inconsistent"):
        audit["record"](observed, "B", "A")


def test_changes_include_wrong_to_wrong_and_reordered_candidates_are_rejected():
    old = {("q1",): ("A", "B"), ("q2",): ("B", "A"), ("q3",): ("A", "A")}
    new = {("q1",): ("A", "C"), ("q2",): ("B", "B"), ("q3",): ("A", "D")}
    result = audit["transitions"](old, new)
    assert [result[k] for k in ("gain", "loss", "wrong_to_wrong", "changes")] == [1, 1, 1, 3]
    new[("other order",)] = new.pop(("q1",))
    with pytest.raises(ValueError, match="unpaired"):
        audit["transitions"](old, new)


@pytest.mark.parametrize("failure", [
    "digest", "duplicate", "completion", "completion_duplicate", "foreign", "arm",
    "site", "candidates", "candidate_type", "truth", "score", "count",
    "correct_count", "predicted_a_count",
])
def test_load_site_rejects_malformed_archive(tmp_path, monkeypatch, failure):
    load_site = audit["load_site"]
    monkeypatch.setitem(load_site.__globals__, "HERE", tmp_path)
    arms = audit["ARMS"]
    row = {
        "seed": 0, "fold": 0, "concept": "alpha", "variant": "v", "frame": "f",
        "source": "s", "site": "description_last_token", "sender_layer": 17,
        "regime": "lexical_clean", "target_layer": 0, "correct_label": "A",
        "target": "alpha", "candidates": ["alpha", "b", "c", "d"],
        "donors": dict.fromkeys(arms, "b"),
        "scores": {arm: {"predicted_label": "A", "correct": True} for arm in ("intact", *arms)},
    }
    if failure == "foreign":
        row["donors"][arms[0]] = "absent"
    elif failure == "arm":
        row["donors"][arms[0]] = "alpha"
    elif failure == "site":
        row["site"] = "unexpected"
    elif failure == "candidates":
        row["candidates"][-1] = "alpha"
    elif failure == "candidate_type":
        row["candidates"][-1] = []
    elif failure == "truth":
        row["correct_label"] = "AB"
    elif failure == "score":
        row["scores"][arms[0]] = {"predicted_label": "B", "correct": True}
    name = "concept_bridge-site9-desc-s17-rows-example.jsonl.gz"
    records = [row] * (2 if failure == "duplicate" else 1)
    if failure in ("correct_count", "predicted_a_count"):
        records = []
        for index in range(656):
            item = dict(row, variant=f"v{index}")
            records.append(item)
    markers = list(range(5)) if failure in (
        "count", "correct_count", "predicted_a_count", "completion_duplicate"
    ) else []
    if failure == "completion_duplicate":
        markers.append(4)
    records.extend({"seed_complete": seed} for seed in markers)
    data = gzip.compress(("\n".join(json.dumps(item) for item in records) + "\n").encode())
    (tmp_path / name).write_bytes(data)
    digest = "0" * 64 if failure == "digest" else sha256(data).hexdigest()
    cell = {"inputs": {name: digest}}
    if failure in ("count", "correct_count", "predicted_a_count"):
        expected_count = 1 if failure == "count" else 656
        expected_correct = expected_count - 1 if failure == "correct_count" else expected_count
        expected_a = expected_count - 1 if failure == "predicted_a_count" else expected_count
        cell["tables"] = {"lexical_clean": {
            "S17@description_last_token/0": {"intact": {
                "n": 656, "correct": expected_correct, "predicted_A": expected_a,
            }},
            "S17@description_last_token/embed": {
                "intact": {"n": 656, "correct": 0, "predicted_A": 0},
            },
        }}
    (tmp_path / "cells-concept-site9-desc-s17.json").write_text(
        json.dumps(cell)
    )
    messages = {
        "digest": "unverified archive", "duplicate": "duplicate key",
        "foreign": "donor outside candidates", "completion": "incomplete seed markers",
        "completion_duplicate": "incomplete seed markers",
        "arm": "intact arm and donor target disagree",
        "site": "unexpected site or sender layer", "candidates": "candidate labels must be unique",
        "candidate_type": "invalid candidate list", "truth": "invalid correct label",
        "score": "score correctness flag disagrees", "count": "unexpected row count",
        "correct_count": "correct count mismatch",
        "predicted_a_count": "A prediction count mismatch",
    }
    with pytest.raises(ValueError, match=messages[failure]):
        load_site(tmp_path, "desc17", {})


def test_load_site_rejects_score_mismatch_under_python_optimization(tmp_path):
    arms = audit["ARMS"]
    name = "concept_bridge-site9-desc-s17-rows-example.jsonl.gz"
    row = {
        "seed": 0, "fold": 0, "concept": "alpha", "variant": "v", "frame": "f",
        "source": "s", "site": "description_last_token", "sender_layer": 17,
        "regime": "lexical_clean", "target_layer": 0, "correct_label": "A",
        "target": "alpha", "candidates": ["alpha", "b", "c", "d"],
        "donors": dict.fromkeys(arms, "b"),
        "scores": {arm: {"predicted_label": "A", "correct": True} for arm in ("intact", *arms)},
    }
    row["scores"][arms[0]] = {"predicted_label": "B", "correct": True}
    data = gzip.compress((json.dumps(row) + "\n").encode())
    (tmp_path / name).write_bytes(data)
    (tmp_path / "cells-concept-site9-desc-s17.json").write_text(
        json.dumps({"inputs": {name: sha256(data).hexdigest()}})
    )
    script = (
        "import runpy, sys; from pathlib import Path; "
        "module=runpy.run_path(sys.argv[1]); "
        "module['load_site'].__globals__['HERE']=Path(sys.argv[2]); "
        "module['load_site'](Path(sys.argv[2]), 'desc17', {})"
    )
    result = subprocess.run(
        [sys.executable, "-O", "-c", script, str(FOLDER / "donor_panel.py"), str(tmp_path)],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "score correctness flag disagrees" in result.stderr
