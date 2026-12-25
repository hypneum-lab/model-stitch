"""Substituted identities for the vocabulary bridge, on the CPU doubles."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256

import pytest

from experiments.latent_bridge_zo import vocab_bridge as bridge
from experiments.latent_bridge_zo.episodes import NAMES, generate_episodes, stage_rng
from tests import test_latent_bridge_zo_vocab as toy

# Chosen to change the alphabetical order, which derange_targets depends on.
SUBSTITUTES = {"Irene": "Zoe", "Liam": "Abel"}
IDENTITIES = tuple(SUBSTITUTES.get(name, name) for name in NAMES)


class SubstitutedTokenizer(toy.ToyTokenizer):
    """The toy vocabulary with the substituted names on the same token IDs."""

    def __init__(self) -> None:
        super().__init__()
        rename = {
            prefix + spell(old): prefix + spell(new)
            for old, new in SUBSTITUTES.items()
            for spell in (str, str.lower, str.upper)
            for prefix in ("", " ")
        }
        self.tokens = [rename.get(token, token) for token in self.tokens]
        self.vocab = {token: i for i, token in enumerate(self.tokens)}


class NeighbourTokenizer(SubstitutedTokenizer):
    """Adds a token that shares a substituted name's prefix but spells no name."""

    def __init__(self) -> None:
        super().__init__()
        self.vocab[" Zoeland"] = len(self.tokens)
        self.tokens.append(" Zoeland")


def backends(monkeypatch: pytest.MonkeyPatch, names, tokenizer):
    # The toy models look their name rows up through these two module globals.
    with monkeypatch.context() as patch:
        patch.setattr(toy, "NAMES", names)
        patch.setattr(toy, "ToyTokenizer", tokenizer)
        return toy.ToyBackend(False), toy.ToyBackend(True)


def config(tmp_path, **options) -> bridge.Config:
    for role in ("receiver", "sender"):
        (tmp_path / role).mkdir(exist_ok=True)
        (tmp_path / role / "tokenizer.json").write_text(f"{role} tokenizer")
    options = {"seeds": (0,), "n_episodes": 16, "sender_layers": (1,), **options}
    return bridge.Config(
        str(tmp_path / "receiver"),
        str(tmp_path / "sender"),
        "rev-r",
        "rev-s",
        str(tmp_path / "result.json"),
        device="cpu",
        **options,
    )


def run(monkeypatch, tmp_path, names, tokenizer, **options):
    """Run with the toy receiver reading `names`; also return every derangement used."""
    receiver, sender = backends(monkeypatch, names, tokenizer)
    permutations = []
    original = bridge.score_vectors

    def observe(backend, prepared, vectors, rows, permutation=None, *, rescale=True):
        if permutation is not None:
            permutations.append(list(permutation))
        return original(backend, prepared, vectors, rows, permutation, rescale=rescale)

    monkeypatch.setattr(bridge, "score_vectors", observe)
    # The toy receiver builds its slot list from the module global at call time.
    monkeypatch.setattr(toy, "NAMES", names)
    result = bridge.run_vocab_bridge(config(tmp_path, **options), receiver, sender)
    monkeypatch.undo()
    return result, permutations


def test_explicit_default_names_give_the_same_episodes():
    for seed in range(5):
        first, second = stage_rng(seed, "b"), stage_rng(seed, "b")
        assert generate_episodes(300, first) == generate_episodes(300, second, NAMES)
        assert first.integers(2**62) == second.integers(2**62)


def test_substituted_names_keep_the_drawn_positions():
    rename = dict(zip(NAMES, IDENTITIES, strict=True))
    first, second = stage_rng(3, "b"), stage_rng(3, "b")
    expected = [
        replace(e, target=rename[e.target], candidates=tuple(rename[n] for n in e.candidates))
        for e in generate_episodes(300, first)
    ]
    assert generate_episodes(300, second, IDENTITIES) == expected
    assert first.integers(2**62) == second.integers(2**62)


def test_default_run_adds_no_output_key_and_option_records_names(monkeypatch, tmp_path):
    default, default_pairs = run(monkeypatch, tmp_path, NAMES, toy.ToyTokenizer)
    assert "identities" not in default["config"]
    added = {
        "substituted_identities",
        "tokenizer_vocab_sha256",
        "tokenizer_sha256",
        "identity_comparison_note",
    }
    assert not added & set(default)
    assert default["identities"] == NAMES

    result, pairs = run(
        monkeypatch, tmp_path, IDENTITIES, SubstitutedTokenizer, identities=IDENTITIES
    )
    assert set(result) - set(default) == added
    assert result["tokenizer_sha256"] == {
        role: sha256(f"{role} tokenizer".encode()).hexdigest() for role in ("sender", "receiver")
    }
    assert "cannot be restricted" in result["identity_comparison_note"]
    assert result["config"]["identities"] == result["identities"] == IDENTITIES
    assert result["substituted_identities"] == [
        {"position": 8, "default": "Irene", "used": "Zoe"},
        {"position": 11, "default": "Liam", "used": "Abel"},
    ]
    for key in ("name_tokens", "taboo_ids", "taboo_strict_ids", "taboo_strict_counts"):
        assert tuple(result[key]) == IDENTITIES
    for diagnostic in result["taboo_diagnostics"]:
        for summary in diagnostic["variants"].values():
            seen = set(summary["by_identity"])
            assert set(summary["unobserved_identities"]) == set(IDENTITIES) - seen
            assert seen <= set(IDENTITIES)
    # Same drawn episodes and derangement, so the same counts on the renamed toy.
    assert pairs == default_pairs
    assert result["cells"] == default["cells"]


def test_strict_mask_uses_the_substituted_prefix(monkeypatch, tmp_path):
    result, _ = run(
        monkeypatch, tmp_path, IDENTITIES, NeighbourTokenizer, identities=IDENTITIES
    )
    neighbour = NeighbourTokenizer().vocab[" Zoeland"]
    assert neighbour in result["taboo_strict_ids"]["Zoe"]
    assert neighbour not in result["taboo_ids"]["Zoe"]


def test_parse_args_identities():
    args = [
        arg
        for name in ("receiver", "sender", "receiver-rev", "sender-rev", "out")
        for arg in ("--" + name, "x")
    ]
    assert bridge.parse_args(args).identities is None
    assert bridge.parse_args([*args, "--identities", *IDENTITIES]).identities == IDENTITIES


def test_multi_token_identity_is_refused_before_any_forward(monkeypatch, tmp_path):
    receiver, sender = backends(monkeypatch, NAMES, toy.ToyTokenizer)
    calls = []
    for backend in (receiver, sender):
        backend.model.register_forward_pre_hook(lambda *_: calls.append(1))
    encode = sender.tokenizer.encode

    def split(text: str, *, add_special_tokens: bool) -> list[int]:
        if text == " Irene":
            return [sender.tokenizer.vocab["Bob"], sender.tokenizer.vocab[" Jack"]]
        return encode(text, add_special_tokens=add_special_tokens)

    monkeypatch.setattr(sender.tokenizer, "encode", split)
    with pytest.raises(ValueError, match=r"for 'Irene': .* decoding to \['Bob', ' Jack'\]"):
        bridge.run_vocab_bridge(config(tmp_path, identities=NAMES), receiver, sender)
    assert not calls


@pytest.mark.parametrize(
    ("identities", "match"),
    [
        ((*NAMES[:-1], "Alina"), "'Alice' and 'Alina' share"),
        ((*NAMES[:-1], "Al"), "'Alice' and 'Al' share"),
        ((*NAMES[:-1], "ALI"), "'Alice' and 'ALI' share"),
        (NAMES[:-1], "exactly 16 distinct"),
        ((*NAMES, "Zoe"), "exactly 16 distinct"),
        ((*NAMES[:-1], "Alice"), "exactly 16 distinct"),
        ((*NAMES[:-1], ""), "alphabetic"),
    ],
)
def test_invalid_identity_lists_are_refused(tmp_path, identities, match):
    with pytest.raises(ValueError, match=match):
        config(tmp_path, identities=identities).validate()


def test_default_names_pass_the_prefix_check():
    bridge.check_identities(NAMES)
    bridge.check_identities(IDENTITIES)


def test_block_outside_the_sender_is_refused(monkeypatch, tmp_path):
    receiver, sender = backends(monkeypatch, NAMES, toy.ToyTokenizer)
    calls = []
    sender.model.register_forward_pre_hook(lambda *_: calls.append(1))
    with pytest.raises(ValueError, match="block 2, sender has 2 blocks"):
        bridge.run_vocab_bridge(config(tmp_path, sender_layers=(1, 2)), receiver, sender)
    assert not calls
