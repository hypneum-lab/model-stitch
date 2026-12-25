"""Two-object controls on a receiver without published End accuracies."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.latent_bridge_zo import twoobj
from experiments.latent_bridge_zo import twoobj_controls as ctl
from tests.test_latent_bridge_zo_twoobj_controls import (
    config,
    receiver_for_controls,
    single_thread,  # noqa: F401  (autouse fixture)
)

REASON = "no published reference for this model"
NOTE = "Published End values come from the Qwen2.5-1.5B pilot"


@pytest.fixture
def far_reference(monkeypatch):
    # The toy decodes End perfectly at block 0, so this reference is far off.
    monkeypatch.setattr(ctl, "PUBLISHED_END", {0: dict.fromkeys(("first", "second", "pair"), 0.5)})


def test_far_reference_blocks_without_option(tmp_path, far_reference):
    cfg = config(tmp_path, n_profiles=256)
    with pytest.raises(RuntimeError, match="Known-good End probe failed: delimiter/0/first"):
        ctl.run_controls(cfg, receiver_for_controls())


def test_far_reference_is_recorded_with_option(tmp_path, far_reference):
    cfg = config(tmp_path, n_profiles=256, no_reference=True)
    result = ctl.run_controls(cfg, receiver_for_controls())
    assert result["complete"] and result["config"]["no_reference"] is True
    for name in ("first", "second", "pair"):
        check = result["position_probes"]["checks"][f"delimiter/0/{name}"]
        # The configuration is otherwise the reference one: a single reason.
        assert check["non_blocking_reasons"] == [REASON]
        assert not check["blocking"] and not check["passed"]
        assert check["published_accuracy"] == 0.5 and check["absolute_error"] == 0.5
    tokens = result["before_end_tokens"]
    assert len(tokens) == 256 // 16
    assert {item["decoded_token"] for item in tokens.values()} == {"."}
    partial = json.loads(Path(cfg.out + ".partial").read_text())
    assert len(partial["before_end_tokens"]) == len(tokens)


def test_reading_note_only_with_option(tmp_path):
    result = ctl.run_controls(config(tmp_path, no_reference=True), receiver_for_controls())
    assert result["reading_notes"].startswith(ctl.READING_NOTES + " " + NOTE)
    assert "before_end_tokens, which depends on the tokenizer." in result["reading_notes"]
    assert NOTE not in ctl.READING_NOTES


def test_default_run_has_no_new_keys(tmp_path):
    result = ctl.run_controls(config(tmp_path), receiver_for_controls())
    assert "no_reference" not in result["config"]
    assert result["reading_notes"] == ctl.READING_NOTES
    assert "before_end_tokens" not in result
    assert not any(
        REASON in check.get("non_blocking_reasons", ())
        for check in result["position_probes"]["checks"].values()
    )


def test_pre_colour_check_still_blocks_with_option(tmp_path):
    cfg = config(tmp_path, no_reference=True)
    with pytest.raises(RuntimeError, match="Known-bad probe failed: before_colour"):
        ctl.run_controls(cfg, receiver_for_controls(leak=True))


def test_colour_necessity_still_blocks_with_option(tmp_path, monkeypatch):
    monkeypatch.setattr(twoobj, "graft_embedding", lambda block, carrier, *args: carrier.run())
    cfg = config(tmp_path, no_reference=True)
    with pytest.raises(RuntimeError, match="Known-good embedding colour ablation"):
        ctl.run_controls(cfg, receiver_for_controls())


def test_block_outside_model_is_refused_before_any_forward(tmp_path):
    receiver = receiver_for_controls()
    n_layers = len(receiver.blocks)
    cfg = config(tmp_path, layers=(0, n_layers), no_reference=True)
    message = rf"blocks \[{n_layers}\], receiver has {n_layers} blocks"
    with pytest.raises(ValueError, match=message):
        ctl.run_controls(cfg, receiver)
    assert receiver.model.forward_calls == 0
    assert not Path(cfg.out + ".partial").exists()


def test_parse_no_reference():
    argv = ["--receiver", "toy", "--receiver-rev", "a" * 40, "--out", "out.json"]
    assert ctl.parse_args(argv).no_reference is False
    layers = ["0", "3", "7", "10", "14", "17", "20"]
    cfg = ctl.parse_args([*argv, "--no-reference", "--layers", *layers])
    assert cfg.no_reference is True and cfg.layers == tuple(map(int, layers))
