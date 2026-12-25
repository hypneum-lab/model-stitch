"""Tokenizer audit: known-bad items on a fake tokenizer, known-good published counts."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
import torch
import transformers

from experiments.pair_audit import tokenizer_audit as ta

RESEARCH = Path(__file__).parents[1] / "docs/superpowers/research"
CELLS = RESEARCH / "2026-12-20-latent-bridge-zo"
AUDITS = RESEARCH / "2026-12-25-second-pair"
REVISION = "0" * 40


class FakeTokenizer:
    """One token per word (with its leading space), except the words in `broken`."""

    pad_token_id = 0
    pad_token = "<pad>"
    chat_template = "fake"

    def __init__(self, broken=(), alias=()):
        self.broken = set(broken)
        self.alias = dict(alias)
        self.vocab = {"<pad>": 0}

    def pieces(self, text):
        for match in re.finditer(r" ?[A-Za-z]+|.", text, flags=re.DOTALL):
            piece, start = match.group(), match.start()
            if piece.strip() in self.broken:
                middle = len(piece) - 2
                yield piece[:middle], start, start + middle
                yield piece[middle:], start + middle, match.end()
            else:
                yield piece, start, match.end()

    def encode(self, text, add_special_tokens=False):
        return [
            self.vocab.setdefault(self.alias.get(p, p), len(self.vocab))
            for p, _, _ in self.pieces(text)
        ]

    def decode(self, ids, **_):
        inverse = {i: p for p, i in self.vocab.items()}
        return "".join(inverse[i] for i in ids)

    def get_vocab(self):
        return dict(self.vocab)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return f"<user>\n{messages[0]['content']}\n<assistant>\n"

    def __call__(self, text, add_special_tokens, return_offsets_mapping=False, **_):
        def offsets(t):
            return [(a, b) for _, a, b in self.pieces(t)]

        if isinstance(text, str):
            return {"input_ids": self.encode(text), "offset_mapping": offsets(text)}
        rows = [(self.encode(t), offsets(t)) for t in text]
        width = max(len(ids) for ids, _ in rows)
        pad = [(width - len(ids), ids, spans) for ids, spans in rows]
        return {
            "input_ids": torch.tensor([[0] * n + ids for n, ids, _ in pad]),
            "attention_mask": torch.tensor([[0] * n + [1] * len(ids) for n, ids, _ in pad]),
            "offset_mapping": torch.tensor([[(0, 0)] * n + spans for n, _, spans in pad]),
        }


def run_audit(tmp_path, monkeypatch, sender_broken=(), receiver_broken=(), alias=(), size=4):
    tokenizers = {}
    shared = FakeTokenizer(sender_broken, alias) if sender_broken == receiver_broken else None
    for side, broken in (("sender", sender_broken), ("receiver", receiver_broken)):
        directory = tmp_path / side
        directory.mkdir(parents=True)
        (directory / "tokenizer.json").write_text(json.dumps(sorted(broken)))
        tokenizers[str(directory)] = shared or FakeTokenizer(broken, alias)
        if shared is None:
            tokenizers[str(directory)].vocab[f"<{side}>"] = 1  # the vocabularies differ
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda path, **_: tokenizers[path],
    )
    monkeypatch.setattr(ta, "SEEDS", (0,))
    return ta.audit(
        {s: str(tmp_path / s) for s in ta.SIDES},
        {s: f"fake/{s}" for s in ta.SIDES},
        {s: REVISION for s in ta.SIDES},
        lexicon_size=size,
    )


def test_multi_token_words_are_rejected(tmp_path, monkeypatch):
    result = run_audit(tmp_path, monkeypatch, sender_broken={"Alice", "cube", "duck"})
    names = result["lists"]["names16"]
    assert names["sender"]["admissible"] == 15
    assert names["sender"]["rejected"][0]["item"] == "Alice"
    assert len(names["sender"]["rejected"][0]["ids"]) == 2
    assert not names["sender"]["passes"] and names["receiver"]["passes"]
    assert names["both"]["rejected"] == ["Alice"]
    candidates = result["lists"]["candidate_names"]
    assert [r["item"] for r in candidates["sender"]["rejected"] if r["item"] == "Alice"]
    assert "Alice" not in candidates["both"]["names"]
    assert result["lists"]["objects"]["both"]["rejected"] == ["cube"]
    birds = result["lists"]["categories_holdout"]
    reasons = {r["item"]: r["reason"] for r in birds["sender"]["rejected"]}
    assert reasons["duck"] == "several tokens"
    # "ten" is a prefix of "tennis": the pilot's own conflict rule.
    assert reasons["ten"] == "prefix, decode or id conflict"
    shared = {r["item"] for r in birds["receiver"]["rejected"]}
    assert set(reasons) == shared | {"duck", "cube"}  # "cube" is a shape exemplar
    assert birds["sender"]["eligible_by_type"]["bird"] == birds["receiver"]["eligible_by_type"][
        "bird"
    ] - 1
    assert "duck" in birds["both"]["rejected"]
    modules = result["modules"]
    assert modules["vocab_bridge"]["failed_lists"] == [
        "names16@both", "vocab_bridge.name_tokens@sender"
    ]
    assert modules["compose_bridge"]["failed_lists"] == [
        "objects@both", "compose_bridge.token_ids@sender"
    ]
    assert modules["compose_bridge"]["failed_in_context"] == ["compose_slots@sender"]
    assert modules["twoobj"]["executed_checks_pass"]
    assert not result["module_function_calls"]["twoobj.verify_tokens"]["sender"]["passes"]
    assert len(modules["ridge_bridge"]["blocking_identity_guards"]) == 3
    assert result["base_names_read_as_fragments"]["sender"]["dims"]["Alice"]["read_at_site"] == [
        "ce"
    ]
    assert result["base_names_read_as_fragments"]["receiver"]["namepos"] == {}


def test_clean_pair_passes_and_minima_fail_when_names_are_short(tmp_path, monkeypatch):
    clean = run_audit(tmp_path / "clean", monkeypatch)
    for name in ("compose_bridge", "twoobj", "twoobj_controls", "concept_bridge described",
                 "concept_bridge category holdout + lexicon", "namepos", "dims"):
        assert clean["modules"][name]["executed_checks_pass"], name
    assert clean["lists"]["categories"]["both"]["matches_two_backend_token_filter"]
    assert clean["lists"]["categories_holdout"]["both"]["used_by_module"]["before_screen"] == 144
    assert clean["description_last_word"]["sender"]["last_word_one_token"] == 400
    assert clean["lists"]["candidate_names"]["both"]["passes"]
    assert clean["context_checks"]["name_slots_in_context"]["sender"]["passes"]
    tail = clean["composition_tail_to_end"]["sender"]
    assert all(row["found"] and row["pieces"][-1] == "End" for row in tail)

    short = tmp_path / "short"
    short.mkdir()
    many = ta.ridge.CANDIDATE_NAMES[: len(ta.ridge.CANDIDATE_NAMES) - ta.ridge.MIN_NAMES + 1]
    result = run_audit(short, monkeypatch, receiver_broken=set(many))
    names = result["lists"]["candidate_names"]
    assert names["sender"]["passes"] and not names["receiver"]["passes"]
    assert "require 64" in names["both"]["error"]
    assert "candidate_names@both" in result["modules"]["ridge_bridge"]["failed_lists"]


def test_concepts_and_categories_below_their_minima(tmp_path, monkeypatch):
    data = ta.concept_data
    occupations = {w for kind, w, *_ in data.CONCEPTS if kind == "occupation"}
    birds = {w for words in list(data.CATEGORIES.values())[:4] for w in words}
    result = run_audit(
        tmp_path, monkeypatch, sender_broken=occupations | birds, receiver_broken=set()
    )
    described = result["lists"]["concepts_described"]
    assert described["receiver"]["passes"] and not described["sender"]["passes"]
    # The intersection empties one type: the full set of types must still be checked.
    assert not described["both"]["passes"]
    assert not result["lists"]["categories_holdout"]["both"]["passes"]
    modules = result["modules"]
    assert "concepts_described@both" in modules["concept_bridge described"]["failed_lists"]
    holdout = modules["concept_bridge category holdout + lexicon"]
    assert "categories_holdout@both" in holdout["failed_lists"]
    assert not holdout["executed_checks_pass"]


def test_lexicon_below_its_size_and_multi_token_words_in_slots(tmp_path, monkeypatch):
    short = run_audit(tmp_path / "short", monkeypatch, size=100_000)
    holdout = short["modules"]["concept_bridge category holdout + lexicon"]
    assert "lexicon@both" in holdout["failed_lists"]
    assert "lexicon_slots@sender" in holdout["failed_in_context"]
    # The module samples from the receiver tokenizer; the sender cuts these words.
    cut = run_audit(
        tmp_path / "cut", monkeypatch, sender_broken={"target", "person"},
        receiver_broken=set(),
    )
    context = cut["context_checks"]["lexicon_slots"]
    assert context["receiver"]["passes"]


def test_labels_end_and_tail_failures_reach_the_verdict(tmp_path, monkeypatch):
    labels = run_audit(tmp_path / "labels", monkeypatch, alias={"B": "A"})
    assert not labels["lists"]["labels"]["sender"]["passes"]
    assert "labels@sender" in labels["modules"]["compose_bridge"]["failed_lists"]
    end = run_audit(tmp_path / "end", monkeypatch, sender_broken={"End"},
                    receiver_broken={"End"})
    assert not end["lists"]["end"]["both"]["passes"]
    assert not any(row["found"] for row in end["composition_tail_to_end"]["receiver"])
    assert "composition_tail@receiver" in end["modules"]["twoobj"]["failed_in_context"]
    assert "twoobj_slots@receiver" in end["modules"]["twoobj"]["failed_in_context"]


def load(name):
    return json.loads((CELLS / name).read_text())


def test_qwen_audit_matches_published_cells():
    result = json.loads((AUDITS / "tokenizer-audit-qwen-qwen.json").read_text())
    config = load("cells-concept-category-lexicon.json")["config"]
    assert result["models"]["sender"]["revision"] == config["sender_rev"]
    assert result["models"]["receiver"]["revision"] == config["receiver_rev"]
    lists = result["lists"]
    published = load("cells.json")["ridge_bridge_full"]["n_names"]
    assert lists["candidate_names"]["both"]["admissible"] == published == 143
    words = load("cells-concept-category-lexicon.json")["lexicon"]
    assert lists["lexicon"]["both"]["admissible"] == words["eligible"] == 20954
    assert lists["lexicon"]["receiver"]["sample_sha256"] == words["sha256"]
    holdout = load("cells-concept-category-holdout.json")["items"]
    for side in ta.SIDES:
        audited = lists["categories_holdout"][side]
        assert audited["eligible_by_type"] == holdout["eligible_by_type"]
        assert [r["item"] for r in audited["rejected"]] == holdout["token_rejected"]
    described = load("cells-concept-described.json")["items"]
    assert lists["concepts_described"]["both"]["eligible_by_type"] == described["eligible_by_type"]
    assert described["token_rejected"] == []
    used = lists["categories_holdout"]["both"]["used_by_module"]
    assert used["before_screen"] == 144 and len(used["by_type"]) == 12
    assert lists["concepts_described"]["both"]["rejected"] == []


@pytest.mark.parametrize("couple", ["qwen-qwen", "smollm2-smollm2", "smollm2-qwen"])
def test_committed_audits_come_from_this_tool_without_local_paths(couple):
    text = (AUDITS / f"tokenizer-audit-{couple}.json").read_text()
    assert "/Users/" not in text and "model-stitch-audit" not in text
    result = json.loads(text)
    assert result["tool"] == "experiments/pair_audit/tokenizer_audit.py"
    assert result["tool_sha256"] == hashlib.sha256(Path(ta.__file__).read_bytes()).hexdigest()
