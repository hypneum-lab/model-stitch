"""Concept bridge on a second model pair: open sender blocks and a movable control block."""

import gzip
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from experiments.latent_bridge_zo import concept_bridge as cb
from tests import test_latent_bridge_zo_concept as concept_toy

NEW_FIELDS = {"open_blocks", "control_sender_layer"}
NEW_KEYS = {"pair_blocks", "pair_item_counts"}


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def resize(backend, count):
    blocks = list(backend.model.blocks)[:count]
    blocks += [torch.nn.Identity() for _ in range(count - len(blocks))]
    backend.model.blocks = torch.nn.ModuleList(blocks)
    backend.blocks = blocks


def pair(tmp_path, task, *, new_regimes=False, **options):
    """The toy fixture reshaped to a 32-block sender and a 24-block receiver."""
    tmp_path.mkdir(exist_ok=True)
    c, ds, receiver, sender = concept_toy.fixture(tmp_path, task, new_regimes=new_regimes)
    resize(receiver, 24)
    resize(sender, 32)
    return replace(c, **options), ds, receiver, sender


def run(monkeypatch, c, ds, receiver, sender):
    captured = []
    capture = cb.ridge.capture

    def record(backend, batch, layers, *, both):
        if backend is sender:
            captured.append(tuple(layers))
        return capture(backend, batch, layers, both=both)

    with monkeypatch.context() as patch:
        patch.setattr(cb.ridge, "capture", record)
        result = cb.run_concept_bridge(c, receiver, sender, ds)
    assert result["complete"]
    total = result["planned_batched_forwards"]["total"]
    assert result["batched_forwards"] == total == receiver.model.calls + sender.model.calls
    return result, set(captured)


def cell_blocks(result):
    return {
        name: {cell["sender_layer"] for cell in section["cells"]}
        for name, section in result["per_seed"][0]["regimes"].items()
    }


def rows(c):
    with gzip.open(c.rows_out, "rt") as stream:
        return [json.loads(line) for line in stream]


def draws(records):
    """Every row field that comes from a random stream, with the cell it belongs to left out."""
    keys = ("seed", "regime", "fold", "source", "candidates", "correct_label", "donors")
    return [[r.get(k) for k in keys] for r in records if "sender_layer" not in r]


@pytest.mark.parametrize("task", ["described", "category"])
def test_control_block_replaces_block_11(tmp_path, monkeypatch, task):
    c, ds, r, s = pair(
        tmp_path, task, open_blocks=True, sender_layers=(23,), control_sender_layer=15
    )
    result, captured = run(monkeypatch, c, ds, r, s)
    assert captured == {(23, 15)}
    blocks = cell_blocks(result)
    if task == "described":
        assert blocks.pop("seen_descriptions") == {15}
    else:
        assert blocks.pop("seen_exemplars") == {23, 15}
    assert blocks and all(used == {23} for used in blocks.values())
    assert result["config"]["control_sender_layer"] == 15
    assert result["config"]["open_blocks"] is True
    assert result["pair_blocks"] == {
        "sender": [23],
        "control_sender": 15,
        "captured_sender": [23, 15],
        "target": [0, "embed"],
        "control_regimes": [
            "seen_descriptions" if task == "described" else "seen_exemplars"
        ],
    }
    counts = result["pair_item_counts"]
    assert counts["eligible_by_type"] == result["checks"]["eligible_by_type"]
    assert counts["selected_before_screen"]["total"] == result["checks"]["before_screen"]
    assert counts["used"] == {
        "total": len(result["items"]),
        "by_type": dict(Counter(item["kind"] for item in result["items"])),
    }
    assert result["reading_notes"].startswith(cb.NOTES)
    assert result["reading_notes"].endswith(cb.PAIR_NOTE)
    records = [x for x in rows(c) if "regime" in x and "sender_layer" not in x]
    for name, section in result["per_seed"][0]["regimes"].items():
        predicted = Counter(
            x["scores"]["no_message"]["predicted_label"] for x in records if x["regime"] == name
        )
        modal = section["no_message_modal_label"]
        assert modal["counts"] == {label: predicted[label] for label in "ABCD"}
        assert predicted[modal["label"]] == max(predicted.values())
    final = json.loads(Path(c.out).read_text())
    assert NEW_KEYS <= set(final)


def test_item_counts_follow_the_prescreen(tmp_path, monkeypatch):
    c, ds, r, s = pair(tmp_path, "described", open_blocks=True, sender_layers=(23,))
    screen = cb.prescreen

    def drop_last(*args):
        kept = screen(*args)
        return replace(kept, items=kept.items[:-1])

    def stop(*args):
        raise RuntimeError("stop after the screen")

    monkeypatch.setattr(cb, "prescreen", drop_last)
    monkeypatch.setattr(cb, "capture_states", stop)
    with pytest.raises(RuntimeError, match="stop after the screen"):
        cb.run_concept_bridge(c, r, s, ds)
    counts = json.loads(Path(c.out + ".partial").read_text())["pair_item_counts"]
    assert counts["eligible_by_type"] == {"type0": 16, "type1": 16}
    assert counts["selected_before_screen"] == {
        "total": 32,
        "by_type": {"type0": 16, "type1": 16},
    }
    assert counts["used"] == {"total": 31, "by_type": {"type0": 16, "type1": 15}}


def test_eligible_counts_are_not_capped(tmp_path, monkeypatch):
    c, ds, r, s = pair(tmp_path, "category", open_blocks=True, sender_layers=(23,))
    # Smoke keeps 4 types of 8 exemplars: one more exemplar is eligible but not selected.
    spare = cb.ridge.filter_names(r.tokenizer)
    extra = next(w for w in spare if w not in {i.key for i in ds.items} | {
        i.target for i in ds.items
    })
    first = ds.items[0]
    for backend in (r, s):
        assert " " + extra in backend.tokenizer.vocab
    ds = replace(ds, items=(*ds.items, cb.Item(extra, first.kind, first.target, (extra,))))
    result, _ = run(monkeypatch, c, ds, r, s)
    counts = result["pair_item_counts"]
    assert counts["eligible_by_type"][first.kind] == 9
    assert counts["selected_before_screen"]["by_type"][first.kind] == 8


def test_lexicon_on_opened_blocks(tmp_path, monkeypatch):
    c, ds, r, s = pair(
        tmp_path, "category", new_regimes=True, open_blocks=True, sender_layers=(23, 28),
        control_sender_layer=15, category_holdout=True, category_folds="covering",
        lexicon_size=4, regimes=("held_out_categories",), game_alphas=(0.01, 1.0),
    )  # fmt: skip
    for i, (_, token) in enumerate(cb.select_lexicon(r.tokenizer, 4, ds)["entries"]):
        for backend in (s, r):
            backend.model.embedding.weight[token, i] = 1.0
    result, _ = run(monkeypatch, c, ds, r, s)
    assert cell_blocks(result) == {"held_out_categories": {23, 28}}
    # Block 15 is captured, but the only regime that would read it is not run.
    assert result["pair_blocks"]["captured_sender"] == [23, 28, 15]
    assert result["pair_blocks"]["control_regimes"] == []
    for cell in result["per_seed"][0]["regimes"]["held_out_categories"]["cells"]:
        assert "lexicon_bridge_deranged" in cell["conditions"]


def test_keywords_on_opened_blocks(tmp_path, monkeypatch):
    c, ds, r, s = pair(
        tmp_path, "described", new_regimes=True, open_blocks=True, sender_layers=(23, 28),
        control_sender_layer=15, lexical_folds=1, lexical_paraphrase=True,
        keyword_baseline=True, keyword_words=cb.WORDS,
        regimes=("seen_descriptions", "lexical_clean", "lexical_paraphrase"),
        sites=("description_last_token",), game_alphas=(1.0,), keyword_alphas=(0.01, 1.0),
    )  # fmt: skip
    # Repeated cues give three content tokens without changing the root exclusion.
    items = [
        replace(item, sources=tuple(" ".join([src.split()[-1]] * 3) for src in item.sources))
        for item in ds.items
    ]
    ds = replace(ds, items=tuple(items))
    result, _ = run(monkeypatch, c, ds, r, s)
    assert cell_blocks(result) == {
        "seen_descriptions": {15},
        "lexical_clean": {23, 28},
        "lexical_paraphrase": {23, 28},
    }
    assert result["pair_blocks"]["control_regimes"] == ["seen_descriptions"]
    for cell in result["per_seed"][0]["regimes"]["lexical_clean"]["cells"]:
        assert "keyword_test_max" in cell["conditions"]


def test_control_block_alone_keeps_the_closed_sender_list(tmp_path, monkeypatch):
    c, ds, r, s = pair(tmp_path, "category", sender_layers=(17,), control_sender_layer=15)
    result, captured = run(monkeypatch, c, ds, r, s)
    assert captured == {(17, 15)}
    assert "open_blocks" not in result["config"]
    assert result["config"]["control_sender_layer"] == 15
    assert result["pair_blocks"]["control_sender"] == 15


@pytest.mark.parametrize("task", ["described", "category"])
def test_relative_depth_blocks(tmp_path, monkeypatch, task):
    c, ds, r, s = pair(
        tmp_path, task, open_blocks=True, sender_layers=(15, 23, 28), control_sender_layer=15
    )
    result, captured = run(monkeypatch, c, ds, r, s)
    assert captured == {(15, 23, 28)}
    blocks = cell_blocks(result)
    if task == "described":
        assert blocks.pop("seen_descriptions") == {15}
    assert all(used == {15, 23, 28} for used in blocks.values())


def test_absolute_blocks_need_no_option_on_a_deeper_sender(tmp_path, monkeypatch):
    c, ds, r, s = pair(tmp_path, "category", sender_layers=(11, 17, 21))
    result, captured = run(monkeypatch, c, ds, r, s)
    assert captured == {(11, 17, 21)}
    assert not NEW_FIELDS & set(result["config"])


def test_default_output_has_no_new_key(tmp_path, monkeypatch):
    c, ds, r, s = pair(tmp_path, "category", sender_layers=(17,))
    result, captured = run(monkeypatch, c, ds, r, s)
    assert captured == {(17, 11)}
    final = json.loads(Path(c.out).read_text())
    seed = json.loads(Path(c.out + ".seed-0.partial").read_text())
    for output in (result, final):
        assert not NEW_KEYS & set(output)
        assert not NEW_FIELDS & set(output["config"])
        assert output["reading_notes"] == cb.NOTES
    for report in (seed, final["per_seed"][0]):
        for section in report["regimes"].values():
            assert "no_message_modal_label" not in section


def test_options_leave_draws_and_plan_unchanged(tmp_path, monkeypatch):
    runs = {}
    for name, options in (
        ("default", {}),
        ("opened", dict(open_blocks=True)),
        ("moved", dict(open_blocks=True, control_sender_layer=15)),
    ):
        c, ds, r, s = pair(tmp_path / name, "category", sender_layers=(17,), **options)
        result, _ = run(monkeypatch, c, ds, r, s)
        runs[name] = result["planned_batched_forwards"], rows(c)
    assert runs["opened"] == runs["default"]
    assert runs["moved"][0] == runs["default"][0]
    assert draws(runs["moved"][1]) == draws(runs["default"][1])


def arguments(*extra):
    return [
        "--task", "category", "--receiver", "r", "--sender", "s",
        "--out", "result", "--rows-out", "rows",
        "--receiver-rev", "0" * 40, "--sender-rev", "1" * 40, *extra,
    ]  # fmt: skip


def test_parse_options():
    c = cb.parse_args(arguments())
    assert (c.open_blocks, c.control_sender_layer, c.pair_options) == (False, 11, False)
    c = cb.parse_args(
        arguments("--open-blocks", "--sender-layers", "15,23,28", "--control-sender-layer", "15")
    )
    assert (c.sender_layers, c.control_sender_layer, c.pair_options) == ((15, 23, 28), 15, True)


@pytest.mark.parametrize("block", ["15", "23", "28", "31"])
def test_block_outside_the_list_needs_the_option(block):
    with pytest.raises(ValueError, match="Invalid layers"):
        cb.parse_args(arguments("--sender-layers", block))


@pytest.mark.parametrize(
    "extra",
    [
        ("--open-blocks", "--sender-layers", "-1"),
        ("--open-blocks", "--sender-layers", "embed"),
        ("--open-blocks", "--sender-layers", "15", "15"),
        ("--open-blocks", "--target-layers", "3"),
        ("--control-sender-layer", "-1"),
    ],
)
def test_invalid_blocks(extra):
    with pytest.raises(ValueError, match="Invalid"):
        cb.parse_args(arguments(*extra))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (dict(sender_layers=(32,)), "sender block 32 does not exist: the model has 32 blocks"),
        (dict(control_sender_layer=40), "control sender block 40 does not exist"),
    ],
)
def test_block_outside_the_model_fails_before_any_forward(tmp_path, options, message):
    c, ds, r, s = pair(tmp_path, "category", **{"open_blocks": True, "sender_layers": (15,)})
    with pytest.raises(ValueError, match=message):
        cb.run_concept_bridge(replace(c, **options), r, s, ds)
    assert r.model.calls == s.model.calls == 0
    assert not any(path.exists() for path in cb.output_paths(c))


@pytest.mark.parametrize(
    ("side", "message"),
    [
        ("sender", "control sender block 11 does not exist: the model has 8 blocks"),
        ("receiver", "target block 0 does not exist: the model has 0 blocks"),
    ],
)
def test_shallow_model_fails_before_any_forward(tmp_path, side, message):
    c, ds, r, s = pair(tmp_path, "category", open_blocks=True, sender_layers=(3,))
    if side == "sender":
        resize(s, 8)
    else:
        r.blocks = []
    with pytest.raises(ValueError, match=message):
        cb.run_concept_bridge(c, r, s, ds)
    assert r.model.calls == s.model.calls == 0
