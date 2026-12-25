"""Compose bridge on a second model pair: open sender blocks and model records."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.latent_bridge_zo import compose_bridge as cb
from tests import test_latent_bridge_zo_compose as toy

# The launch smoke keeps one seed and one sender block.
SENDER_DEPTH, RECEIVER_DEPTH = 32, 24


def backend(sender, depth=None, width=12, fingerprint="fake-sha256"):
    result = toy.backend(sender)
    depth = depth or (SENDER_DEPTH if sender else RECEIVER_DEPTH)
    result.model.layers = nn.ModuleList(nn.Identity() for _ in range(depth))
    result.blocks = list(result.model.layers)
    embedding = SimpleNamespace(weight=torch.empty(1, width))
    result.model.get_input_embeddings = lambda: embedding
    result.tokenizer_fingerprint = fingerprint
    return result


def run(tmp_path, **options):
    config = toy.config(tmp_path, **options)
    sender, receiver = backend(True), backend(False)
    return config, cb.run_compose_bridge(config, receiver, sender)


def test_open_sender_blocks_run_on_a_32_block_sender(tmp_path):
    config, result = run(tmp_path, sender_blocks=(15, 28), open_blocks=True)
    assert result["complete"]
    assert result["sender_blocks"] == (15, 28)
    assert result["config"]["open_blocks"] is True
    assert {c["sender_block"] for c in result["per_seed"][0]["cells"]} == {15, 28}
    # --open-blocks alone records which models ran, without --record-models.
    assert "record_models" not in result["config"]
    assert result["models"]["sender"]["n_layers"] == SENDER_DEPTH
    assert result["models"]["receiver"]["n_layers"] == RECEIVER_DEPTH
    assert result["tokenizer_sha256"] == dict.fromkeys(("sender", "receiver"), "fake-sha256")
    assert set(result["no_message_modal_labels"]) == {"0"}
    assert "modal label was B" not in result["reading_notes"][0]


def test_open_blocks_need_explicit_sender_blocks(tmp_path):
    values = toy.config(tmp_path)
    args = [
        arg
        for name in ("sender", "sender_rev", "receiver", "receiver_rev", "out", "rows_out")
        for arg in ("--" + name.replace("_", "-"), getattr(values, name))
    ]
    # parse_args runs before any model is loaded.
    with pytest.raises(ValueError, match="explicit sender blocks"):
        cb.parse_args(args + ["--open-blocks"])


@pytest.mark.parametrize("blocks", [(12,), (15, 28)])
def test_closed_sender_list_without_the_option(tmp_path, blocks):
    with pytest.raises(ValueError, match="from 11, 17, 21"):
        toy.config(tmp_path, sender_blocks=blocks).validate()


@pytest.mark.parametrize("blocks", [(-1,), (15, 15), ()])
def test_open_blocks_still_need_distinct_nonnegative_indices(tmp_path, blocks):
    with pytest.raises(ValueError, match="distinct sender blocks nonnegative"):
        toy.config(tmp_path, sender_blocks=blocks, open_blocks=True).validate()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            dict(sender_blocks=(32,), open_blocks=True),
            "Sender block 32 out of range: the model has 32 blocks",
        ),
        (dict(receiver_blocks=(0, 24)), "Receiver block 24 out of range: the model has 24 blocks"),
    ],
)
def test_block_outside_the_model_is_refused_before_any_forward(tmp_path, options, message):
    config = toy.config(tmp_path, **options)
    sender, receiver = backend(True), backend(False)
    with pytest.raises(ValueError, match=message):
        cb.run_compose_bridge(config, receiver, sender)
    assert sender.model.calls == receiver.model.calls == 0
    assert not any(path.exists() for path in cb.output_paths(config))


def test_published_absolute_blocks_pass_on_a_32_block_sender_without_options(tmp_path):
    _, result = run(tmp_path, sender_blocks=(11, 21))
    assert result["complete"]
    assert "open_blocks" not in result["config"]


def test_no_model_record_by_default(tmp_path):
    _, result = run(tmp_path)
    assert not {"models", "no_message_modal_labels", "tokenizer_sha256"} & set(result)
    assert not {"open_blocks", "record_models"} & set(result["config"])
    assert "in compose_bridge_full the modal label was B." in result["reading_notes"][0]


def test_model_record(tmp_path):
    config = toy.config(
        tmp_path,
        record_models=True,
        sender="/models/snapshots/toy-sender/",
        receiver="toy-receiver",
    )
    sender = backend(True, width=960, fingerprint="1" * 64)
    receiver = backend(False, width=2048, fingerprint="2" * 64)
    result = cb.run_compose_bridge(config, receiver, sender)
    saved = json.loads(cb.Path(config.out).read_text())
    assert saved["models"] == result["models"] == {
        "sender": dict(id="toy-sender", revision="b" * 40, n_layers=SENDER_DEPTH, width=960),
        "receiver": dict(
            id="toy-receiver", revision="a" * 40, n_layers=RECEIVER_DEPTH, width=2048
        ),
    }
    assert saved["tokenizer_sha256"] == {"sender": "1" * 64, "receiver": "2" * 64}
    assert saved["config"]["sender"] == "/models/snapshots/toy-sender/"
    assert saved["config"]["record_models"] is True
    assert "modal label was B" not in saved["reading_notes"][0]
    assert "no_message_modal_labels" in saved["reading_notes"][0]
    measured = saved["per_seed"][0]["controls"]["no_message"]["per_query"]
    keys = ("object_index", "modal_label", "modal_label_share", "modal_label_tied")
    assert saved["no_message_modal_labels"] == {"0": [{k: q[k] for k in keys} for q in measured]}


@pytest.mark.parametrize("smoke", [False, True])
def test_draws_and_plan_ignore_the_new_options(tmp_path, smoke):
    plain = toy.config(tmp_path, smoke=smoke, sender_blocks=(11, 21))
    opened = toy.config(
        tmp_path, smoke=smoke, sender_blocks=(15, 28), open_blocks=True, record_models=True
    )

    def draws(config):
        items = cb.profiles(config.contexts, base_contexts=config.base_contexts)
        return [
            [asdict(p) for p in items],
            [(q.profile.id, q.candidates, q.question_template) for q in cb.queries(items, 0)],
            cb.donor_maps(config, 0),
            {str(k): asdict(v) for k, v in cb.splits(config, 0).items()},
        ]

    assert draws(plain) == draws(opened)
    assert cb.planned_forwards(plain) == cb.planned_forwards(opened)


def test_cli_flags(tmp_path):
    values = toy.config(tmp_path)
    args = [
        arg
        for name in ("sender", "sender_rev", "receiver", "receiver_rev", "out", "rows_out")
        for arg in ("--" + name.replace("_", "-"), getattr(values, name))
    ]
    default = cb.parse_args(args)
    assert not default.open_blocks and not default.record_models
    parsed = cb.parse_args(
        args + ["--open-blocks", "--record-models", "--sender-blocks", "15", "28"]
    )
    assert parsed.open_blocks and parsed.record_models and parsed.sender_layers == (15, 28)
