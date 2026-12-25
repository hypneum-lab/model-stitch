"""ridge_bridge on a 32-block sender and a 24-block receiver (toy models)."""

from __future__ import annotations

import gzip
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from experiments.latent_bridge_zo import ridge_bridge as ridge
from experiments.latent_bridge_zo import vocab_bridge as vocab
from tests import test_latent_bridge_zo_ridge as toy


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def backend(sender: bool) -> toy.ToyBackend:
    """The toy pair, resized to 32 sender and 24 receiver blocks."""
    result = toy.ToyBackend(sender)
    blocks = [nn.Identity() for _ in range(32 if sender else 24)]
    if sender:
        blocks[0] = toy.Accumulate()
    else:
        blocks[5] = toy.ReadSlot()
    result.model.blocks = nn.ModuleList(blocks)
    result.blocks = blocks
    return result


def cli(c: ridge.Config, *extra: str) -> list[str]:
    return [
        "--receiver", c.receiver, "--sender", c.sender,
        "--receiver-rev", c.receiver_rev, "--sender-rev", c.sender_rev,
        "--out", c.out, "--smoke", "--device", "cpu", *extra,
    ]


def smoke_run(config: ridge.Config):
    receiver, sender = backend(False), backend(True)
    result = ridge.run_ridge_bridge(config, receiver, sender)
    assert result["complete"]
    assert result["batched_forwards"] == receiver.model.calls + sender.model.calls
    assert result["batched_forwards"] == result["planned_batched_forwards"]["total"]
    return json.loads(json.dumps(result))


def cell_axes(result, key):
    return {
        cell[key]
        for report in result["per_seed"][0]["regimes"].values()
        for cell in report["cells"]
    }


def test_open_blocks_run_records_the_blocks_used(tmp_path):
    config = ridge.parse_args(cli(
        toy.config(tmp_path), "--open-blocks",
        "--sender-layers", "15,28", "--target-layers", "0,3,embed",
    ))
    result = smoke_run(config)
    assert result["config"]["open_blocks"] is True
    assert result["sender_layers"] == [15, 28]
    assert result["target_layers"] == [0, 3, "embed"]
    assert cell_axes(result, "sender_layer") == {15, 28}
    assert cell_axes(result, "target_layer") == {0, 3, "embed"}
    assert set(result["x_positive_control_by_sender_block"]) == {"15", "28"}


def test_absolute_blocks_run_without_the_option(tmp_path):
    config = ridge.parse_args(cli(
        toy.config(tmp_path),
        "--sender-layers", "11,17,21,23", "--target-layers", "0,embed",
    ))
    result = smoke_run(config)
    assert "open_blocks" not in result["config"]
    assert cell_axes(result, "sender_layer") == {11, 17, 21, 23}
    assert [result["models"][k]["n_layers"] for k in ("sender", "receiver")] == [32, 24]


def test_extra_blocks_keep_the_draws_of_listed_blocks(tmp_path, monkeypatch):
    base = replace(
        toy.config(tmp_path, rows=True), smoke=False, target_layer_filter=("embed",),
        game_ranks=("full",), seeds=(1,),
    )
    eligible = dict(list(ridge.filter_names(toy.ToyTokenizer()).items())[:24])
    monkeypatch.setattr(ridge, "filter_names", lambda tokenizer: eligible)
    monkeypatch.setattr(ridge, "TEMPLATES", ridge.TEMPLATES[:8])
    score, derange = ridge.score_cell, ridge.training_derangements
    fit = ridge.fit_source
    shuffled_vectors, permutations = {}, []
    fitted, used = [], {}

    def record_shuffled(receiver, game, layer, vectors, shuffled, context, output):
        shuffled_vectors[tuple(context.items())] = shuffled.clone()
        # The permutation of the last fit is the one behind the scored cell.
        cell = (context["regime"], context["site"], context["sender_layer"])
        used[cell] = fitted[-1]
        return score(receiver, game, layer, vectors, shuffled, context, output)

    def record_fit(*args, **kwargs):
        fitted.append(args[5])
        return fit(*args, **kwargs)

    def record_derangements(splits, rng):
        permutations.append((splits, derange(splits, rng)))
        return permutations[-1][1]

    monkeypatch.setattr(ridge, "score_cell", record_shuffled)
    monkeypatch.setattr(ridge, "training_derangements", record_derangements)
    monkeypatch.setattr(ridge, "fit_source", record_fit)

    def run(config):
        shuffled_vectors.clear()
        permutations.clear()
        used.clear()
        ridge.run_ridge_bridge(config, backend(False), backend(True))
        with gzip.open(config.rows_out, "rt") as stream:
            rows = [json.loads(line) for line in stream][:-1]
        return rows, shuffled_vectors.copy(), permutations.copy()

    rows, vectors, drawn = run(base)
    extended = replace(
        base, open_blocks=True, sender_layer_filter=(11, 15, 17, 21, 23, 28),
        out=str(tmp_path / "open.json"), rows_out=str(tmp_path / "open.jsonl.gz"),
    )
    more_rows, more_vectors, more_drawn = run(extended)

    assert [r for r in more_rows if r.get("sender_layer") not in (15, 28)] == rows
    assert {r.get("sender_layer") for r in more_rows} >= {15, 28}
    for key, value in vectors.items():
        torch.testing.assert_close(more_vectors[key], value, rtol=0, atol=0)

    # Per regime: the listed blocks first, then 2 extra blocks x 2 sites.
    assert len(drawn) == 2 * 8 and len(more_drawn) == 2 * 12
    for regime in range(2):
        chunk = more_drawn[12 * regime : 12 * (regime + 1)]
        assert [p for _, p in chunk[:8]] == [p for _, p in drawn[8 * regime : 8 * regime + 8]]
        extras = [
            (layer, site) for layer in (15, 28) for site in ("name_last_token", "final_token")
        ]
        for (layer, site), (splits, permutation) in zip(extras, chunk[8:], strict=True):
            stream = [base.seeds[0], 3, regime, layer, vocab.SITES.index(site)]
            expected = derange(splits, np.random.default_rng(stream))
            assert permutation == expected
            assert used[ridge.REGIMES[regime], site, layer] == expected


@pytest.mark.parametrize(
    ("senders", "targets", "message"),
    [
        ((15, 32), ("embed",), "sender block 32, sender has 32 blocks"),
        ((15,), (0, 24), "receiver block 24, receiver has 24 blocks"),
    ],
)
def test_block_outside_model_is_refused_before_any_forward(tmp_path, senders, targets, message):
    config = replace(
        toy.config(tmp_path), open_blocks=True,
        sender_layer_filter=senders, target_layer_filter=targets,
    )
    receiver, sender = backend(False), backend(True)
    with pytest.raises(ValueError, match=message):
        ridge.run_ridge_bridge(config, receiver, sender)
    assert receiver.model.calls == sender.model.calls == 0
    assert not Path(config.out).exists() and not Path(config.out + ".partial").exists()


@pytest.mark.parametrize(
    "extra",
    [("--sender-layers", "15"), ("--sender-layers", "11", "--target-layers", "3")],
)
def test_unlisted_block_is_refused_without_the_option(tmp_path, extra):
    with pytest.raises(ValueError, match="Expected distinct choices from"):
        ridge.parse_args(cli(toy.config(tmp_path), *extra))


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ((), "require explicit sender and target"),
        (("--sender-layers", "15"), "require explicit sender and target"),
        (("--target-layers", "0"), "require explicit sender and target"),
        (("--sender-layers", "15,15", "--target-layers", "0"), "block indices"),
        (("--sender-layers", "embed", "--target-layers", "0"), "block indices"),
        (("--sender-layers", "15", "--target-layers", "bad"), "block indices"),
        (("--sender-layers=-1", "--target-layers", "0"), "block indices"),
    ],
)
def test_open_blocks_requires_valid_explicit_filters(tmp_path, extra, message):
    with pytest.raises(ValueError, match=message):
        ridge.parse_args(cli(toy.config(tmp_path), "--open-blocks", *extra))
