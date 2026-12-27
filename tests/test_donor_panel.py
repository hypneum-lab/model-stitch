"""Small constructed examples for the post-hoc four-source analysis."""

import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs/superpowers/research/2026-12-20-latent-bridge-zo"
audit = runpy.run_path(str(FOLDER / "make_cells21.py"))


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
