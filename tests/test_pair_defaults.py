"""Reference behaviour of the pilot modules under default options.

Frozen on 85c64af, before any option is added for other model pairs. Every
digest covers discrete values only (integers, strings, booleans, ordered
lists); floats are rejected. Models and tokenizers are the doubles of the
neighbouring test files, so nothing here depends on a real model.

Not repeated here because already pinned elsewhere:
- concept dataset, folds and default plans: test_default_planning_golden
- compose fixed-order items, queries, donors and folds:
  test_default_draws_unchanged (test_latent_bridge_zo_compose.py)
- compose key sets of the launch smoke: test_output_keys_without_new_options
- published totals 98539, 52525, 112764, 59166 and 3444: the module tests
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from experiments.latent_bridge_zo import compose_bridge as compose
from experiments.latent_bridge_zo import concept_bridge as concept
from experiments.latent_bridge_zo import episodes, twoobj
from experiments.latent_bridge_zo import ridge_bridge as ridge
from experiments.latent_bridge_zo import twoobj_controls as ctl
from experiments.latent_bridge_zo import vocab_bridge as vocab
from tests import test_latent_bridge_zo_compose as compose_toy
from tests import test_latent_bridge_zo_concept as concept_toy
from tests import test_latent_bridge_zo_ridge as ridge_toy
from tests import test_latent_bridge_zo_twoobj_controls as ctl_toy
from tests import test_latent_bridge_zo_vocab as vocab_toy

SEEDS = (0, 1, 2, 3, 4)

# Each entry is named after what it covers; the comment at its use site says more.
EXPECTED: dict[str, str] = {
    "compose/default/plan":
        "472ba6e35c63b462821f11ed56d859ba3a03db3c4ee3137cd1f509f25e1bd56d",
    "compose/full3/draws":
        "f86b83c01cc1d6d3e14ae6734a818c7583741e8118da06345037db40d3b221c8",
    "compose/full4/draws":
        "47bf0f53b5845686e823d40079b8715e4aad9f5826b33926d2f46e41d7582430",
    "compose/full4/plan":
        "c624bc448249033fc030d945f290663f16fc790a0831dd397731524297efb217",
    "compose/schema/rows":
        "5bad0749bd8d981aa3df5a124bb76dd7a24e1b0c54427b5637b6cb39a3351c37",
    "compose/schema/seed":
        "13873ffab40c1ad2309536ad0e052452c8a213c2ceaa61490f4f600de02324b1",
    "compose/schema/summary":
        "903027ed7570fd8561ffe0c0f92f9e09d3f9aacf4d899631b0b6e6fd91ba18ca",
    "concept/category/games":
        "700d2212d1e7c26406c109b3c15c255d288abf661eb5f375e5f782c4009f0ba6",
    "concept/category/plan":
        "e6caf1e2822af0e58e5fedc7a160c657dc06f837206c1425a16fb2f19523d76f",
    "concept/category/rows":
        "b54edc0fcd8ba2080c280fe54a0dc6e69d9c85ed96594d703431a4168bfa84bc",
    "concept/category/schema/rows":
        "4f82a88bc89e1cd29ef549e3faee5bc6b66bdf8eb34120223119a0d4f3258500",
    "concept/category/schema/seed":
        "c241bb2b70da4e46daf5be5687f8ab03cbe3f9ae826b2d1c6bd69e1b89e7c48f",
    "concept/category/schema/summary":
        "2de23dc4ce8b711eeb9bfbbfde40048ace8ea6a56918dfda2ecc10bcf4616a4f",
    "concept/described/games":
        "f446e730e21e2440af98fc5ef5d555e85e9be01e1a2f69d4f291a9cda5d80944",
    "concept/described/plan":
        "def346678d2e8d3548fa084f77c907c5897634cf4304e785fdf80b0dabce85a4",
    "concept/described/rows":
        "283bee2cb09ad097a72adf48f84aa20a0a5605cca27e10ce12d7fe6585f53381",
    "concept/described/schema/rows":
        "1b1aa4fa09f816250be7f76cfe63f1e4961a15154a5d7cb5e15ceed1b16c4667",
    "concept/described/schema/seed":
        "8031077270d8f76abe6a11166c3ccb17c1cc21b2b6c0aa32fe7def2b19c81860",
    "concept/described/schema/summary":
        "4b1d1224e77856cbe3bc6b8a1241074bd7f2056e99530b5407ef52786d92338e",
    "concept/lexicon":
        "f332598732ed9378285841f0aa5b0770cf9dacfae468b8039619f01894f9d278",
    "controls/cross_order_permutations":
        "60ad5e6fa7ddf8e5f3b3f1e8499f2736a3057e6e4829ffef34dc6dc76027cf71",
    "controls/donors":
        "3bc14db024f11b431cc31c02c7c7ad59c4c6340e3a7de596cb2028a161087661",
    "controls/profiles":
        "7071342eae22716c1c1be7d31ee43fec9ab3568a4aa529ea3b90294495f0ff7a",
    "controls/queries":
        "24226c40c51642e37479c022b6aede79fbdc1a09d9dc23e82089fb8ab715eb16",
    "controls/run/captured_rows":
        "12fff09317369bcc123ff05fef20c86c66e1436673a1706305f10082e5efc92b",
    "controls/run/donors":
        "2832b8782e5c8fbc0706bd3cba93722bff507b55b0c82c79e8c865c325e17cf5",
    "controls/schema":
        "8160b2682c306a5a59f0941ee9c7404447a53fc59e5c9b4674012b4e57b3f3ca",
    "controls/sensitivity":
        "ac4321546d39ee75091a090965f2a807faa8bfae12831c504f078ab879d31bec",
    "episodes/draws/a":
        "71cf188105326c82e276ee9d0e8b32eeca1597deeeddcb2550b1b8937c5b9dff",
    "episodes/draws/b":
        "5ce13318b09e42946f5bc5541360f0f9436254c9f6b3bb260c00ac151ba62e40",
    "episodes/draws/c":
        "793647c524c3ad1e0d60c5fc9b57f015536d7971ab07f865432b00bf54fa512a",
    "episodes/probe_split":
        "0dc2e2fdca32dc589eee85c446f8cf21d27db2e439bfd608f5e35c36e45e6703",
    "episodes/vocabulary":
        "c0a7953748dd79891036d071091a4fdce08f2bdc31e8d34636dde3ef4ea8249f",
    "ridge/folds/143x24":
        "f2d651bad8f001d946450021c44395023478bed7985027e065f144b4549c18c0",
    "ridge/folds/64x8":
        "74dae55843bbd7044375e738bc80ceb89243c515f61a26020e9d5eb50433b555",
    "ridge/full/capture_rows":
        "a270f41d50d47c181ed17976b7264e74b0896cf2f67077b4307368df61c1bf4b",
    "ridge/full/game_rows":
        "006f166a6409538feb2e16c4aee289d386b0377f099f64959eb90fa6f52b64d6",
    "ridge/full/inner_games":
        "a23d791776f9848f4fcae2ad97e1a56da37444a414b78aa6ad3fba511f3bcfb5",
    "ridge/full/permutations":
        "ce76e594bb40c390414b0fbaf31a42233cfa946ed836a2a1374b5d3d754cc46c",
    "ridge/full/sender_keys":
        "c44a86d3984a082df646501322c813b0ad3ee33a37421e33c4ccd539111b11ea",
    "ridge/full/splits":
        "f8556cc430ac778d8ba567ce8ca40022e78fe6c0746d4afd0b341b5dec92e669",
    "ridge/lists":
        "d3e97d9e14c4818ac39441f8ca0a661a385827b4e7e2cf0168a16cb7063de186",
    "ridge/schema/rows":
        "5ca8641649d6634838f53ed571b5b34774bd54777cba2b3229daa98d5be52932",
    "ridge/schema/summary":
        "c2b416566fa1f469fadf89b7155c2c7a83aec1885db6cac4392b16371336aa1c",
    "ridge/smoke/capture_rows":
        "1ebacb3e515de65e21f36c256ec97fa035e20c97db17da87a8c5d45955172c4a",
    "ridge/smoke/game_rows":
        "49162d15e73646a3c727ec212cc23dce917aac73e0c720cc28c6a91a267f7d0e",
    "ridge/smoke/inner_games":
        "ff0cede09dacf3778597f15b6365fa4c576f743363db254fc33a40f90adbe321",
    "ridge/smoke/permutations":
        "74a384c6c4e10bf50003327bdaa096992d6c8c40b7db33fab86b27a2b1960264",
    "ridge/smoke/sender_keys":
        "fffeb3d99e167828203c397bb562a401b8753b83a3f63ee8aab3b12d32286b8e",
    "ridge/smoke/splits":
        "53c533e4653ac441a847a42ca4d6e3d14e3acb98797339dd6416f9cdd1e415ab",
    "vocab/draws":
        "489fc3f1b125a2de2996083c651fb68728a5d0fc597485cfb7ea224622ed423f",
    "vocab/schema":
        "43ed6be73866134723267a0623bbf7f6210c9a92e4be2d638ae6508f6487b081",
}


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def reject_floats(value):
    if isinstance(value, float):
        raise TypeError(f"Floats must not enter a digest: {value}")
    if isinstance(value, dict):
        value = [*value.keys(), *value.values()]
    if isinstance(value, (list, tuple)):
        for item in value:
            reject_floats(item)


def digest(value) -> str:
    reject_floats(value)
    encoded = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def check(name: str, value) -> None:
    assert digest(value) == EXPECTED[name], name


def key_paths(value, prefix="") -> set[str]:
    """Every dictionary key path of an output; list positions are merged."""
    paths = set()
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}/{key}"
            paths.add(path)
            # One key per package source file: adding a module is not a change
            # of the output layout.
            if key != "code_sha256":
                paths |= key_paths(child, path)
    elif isinstance(value, list):
        for child in value:
            paths |= key_paths(child, prefix + "/[]")
    return paths


def schema(value) -> list[str]:
    return sorted(key_paths(json.loads(json.dumps(value))))


def read_rows(path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def row_schema(records) -> list[str]:
    return sorted(set().union(*(key_paths(record) for record in records)))


def episode_row(row):
    return [row.target, list(row.candidates), row.template]


def pairs(mapping):
    return sorted([int(k), int(v)] for k, v in mapping.items())


# --- episodes ---------------------------------------------------------------


def test_episode_vocabulary_is_unchanged():
    # The sixteen identities, four labels and eight source templates, in order.
    check("episodes/vocabulary", [episodes.NAMES, episodes.LABELS, episodes.TEMPLATES])


@pytest.mark.parametrize("stage", "abc")
def test_episode_draws_are_unchanged(stage):
    # Per seed 0..4: 300 episodes, then the derangement drawn from the same
    # generator, then the next integer of that generator (its final state).
    draws = []
    for seed in SEEDS:
        rng = episodes.stage_rng(seed, stage)
        batch = episodes.generate_episodes(300, rng)
        permutation = episodes.derange_targets(batch, rng).tolist()
        draws.append([[episode_row(e) for e in batch], permutation, int(rng.integers(2**62))])
    check(f"episodes/draws/{stage}", draws)


def test_probe_split_is_unchanged():
    # Per seed 0..4: template-disjoint train and test probe examples, in order.
    draws = [
        [
            [[e.target, e.template] for e in part]
            for part in episodes.probe_split(episodes.stage_rng(seed, "c"))
        ]
        for seed in SEEDS
    ]
    check("episodes/probe_split", draws)


# --- ridge_bridge -----------------------------------------------------------

PUBLISHED_NAME_COUNT = 143


def ridge_config(tmp_path, *, smoke, rows=False):
    base = ridge_toy.config(tmp_path, rows=rows)
    return base if smoke else replace(base, smoke=False, seeds=SEEDS)


def test_ridge_name_and_template_lists_are_unchanged():
    # Candidate names, the 24 templates and the names kept by the prefix filter.
    check(
        "ridge/lists",
        [
            ridge.CANDIDATE_NAMES,
            ridge.TEMPLATES,
            list(ridge.filter_names(ridge_toy.ToyTokenizer())),
        ],
    )


@pytest.mark.parametrize(("n_names", "n_templates"), [(143, 24), (64, 8)])
def test_ridge_folds_are_unchanged(n_names, n_templates):
    # Per seed 0..4 and regime: outer names and templates, inner folds.
    draws = []
    for seed in SEEDS:
        splits = ridge.make_splits(n_names, n_templates, ridge.np.random.default_rng(seed))
        draws.append([[regime, [asdict(s) for s in folds]] for regime, folds in splits.items()])
    check(f"ridge/folds/{n_names}x{n_templates}", draws)


class Draws:
    """Run the real driver without fits and record everything it draws.

    The sender states are dropped after capture, so no cell is fitted or scored.
    Every draw of the driver still happens, in the driver's own order, and the
    planned per-seed count is reduced to the shared controls that do run.
    """

    def __init__(self, monkeypatch, config):
        self.capture, self.rows, self.permutations, self.inner = [], [], [], []
        self.capturing = False
        eligible = ridge.filter_names(ridge_toy.ToyTokenizer())
        kept = dict(list(eligible.items())[:PUBLISHED_NAME_COUNT])
        assert len(kept) == PUBLISHED_NAME_COUNT
        monkeypatch.setattr(ridge, "filter_names", lambda tokenizer: kept)
        originals = {
            name: getattr(ridge, name)
            for name in (
                "make_episode",
                "capture_pairs",
                "game_rows",
                "training_derangements",
                "prepare_inner_games",
                "planned_forwards",
            )
        }

        def make_episode(*args):
            episode = originals["make_episode"](*args)
            if self.capturing:
                self.capture.append(episode_row(episode))
            return episode

        def capture_pairs(*args):
            self.capturing = True
            x, y = originals["capture_pairs"](*args)
            self.capturing = False
            self.sender_keys = [list(key) for key in x]
            return {}, y

        def game_rows(*args):
            rows, donors, candidate_donors = originals["game_rows"](*args)
            self.rows.append([[episode_row(e) for e in rows], donors, candidate_donors])
            return rows, donors, candidate_donors

        def training_derangements(*args):
            permutations = originals["training_derangements"](*args)
            self.permutations.append([pairs(p) for p in permutations])
            return permutations

        def prepare_inner_games(*args):
            games = originals["prepare_inner_games"](*args)
            self.inner.append(
                [
                    [g.train.tolist(), g.valid.tolist(), [episode_row(e) for e in g.rows]]
                    for g in games
                ]
            )
            return games

        def planned_forwards(config, n_names, n_layers):
            plan = originals["planned_forwards"](config, n_names, n_layers)
            games = math.ceil(n_names * ridge.N_LABELS / config.batch_size)
            per_seed = len(ridge.REGIMES) * games * (5 + 2 * len(config.control_layers))
            total = plan["shared_capture"] + plan["shared_graft_checks"]
            return {**plan, "per_seed": per_seed, "total": total + len(config.seeds) * per_seed}

        for name, wrapper in (
            ("make_episode", make_episode),
            ("capture_pairs", capture_pairs),
            ("game_rows", game_rows),
            ("training_derangements", training_derangements),
            ("prepare_inner_games", prepare_inner_games),
            ("planned_forwards", planned_forwards),
        ):
            monkeypatch.setattr(ridge, name, wrapper)
        self.result = ridge.run_ridge_bridge(
            config, ridge_toy.ToyBackend(False), ridge_toy.ToyBackend(True)
        )


@pytest.mark.parametrize("mode", ["full", "smoke"])
def test_ridge_run_draws_are_unchanged(tmp_path, monkeypatch, mode):
    smoke = mode == "smoke"
    draws = Draws(monkeypatch, ridge_config(tmp_path, smoke=smoke))
    result = draws.result
    seeds = 1 if smoke else len(SEEDS)
    assert result["complete"]
    assert len(draws.rows) == 2 * seeds
    assert len(draws.permutations) == 2 * seeds * len(ridge.SENDER_LAYERS) * 2
    assert len(draws.inner) == seeds * (4 + 1)
    # Order of the sender states, which fixes the order of the cells.
    check(f"ridge/{mode}/sender_keys", draws.sender_keys)
    # Sender/receiver capture rows and the second, changed question of each row.
    check(f"ridge/{mode}/capture_rows", draws.capture)
    # Folds as reported by the driver, by name, per seed and regime.
    check(
        f"ridge/{mode}/splits",
        [
            [[regime, part["splits"]] for regime, part in report["regimes"].items()]
            for report in result["per_seed"]
        ],
    )
    # Game rows, four donor maps and candidate donors: held-out then seen
    # regime for each seed, both drawn from the seed generator.
    check(f"ridge/{mode}/game_rows", draws.rows)
    # Shuffled-fit permutations, one call per (sender layer, site): the seen
    # regime reuses the generator that served the held-out regime.
    check(f"ridge/{mode}/permutations", draws.permutations)
    # Inner game indices and rows of every outer split.
    check(f"ridge/{mode}/inner_games", draws.inner)


def test_ridge_plans_are_unchanged(tmp_path):
    default = ridge_config(tmp_path, smoke=False)
    # Last published run (cells-ridge-full3): 143 names, total 98539.
    published = replace(
        default,
        sender_layer_filter=(11, 21, 23),
        target_layer_filter=(0, "embed"),
        game_alphas=ridge_toy.EXTENDED_GAME_ALPHAS,
    )
    assert ridge.planned_forwards(published, 143) == {
        "shared_capture": 162,
        "shared_graft_checks": 7,
        "inner_game_per_seed": 13464,
        "per_seed": 19674,
        "total": 98539,
    }
    smoke = replace(default, smoke=True, seeds=(0,))
    assert ridge.planned_forwards(smoke, ridge.MIN_NAMES) == {
        "shared_capture": 24,
        "shared_graft_checks": 7,
        "inner_game_per_seed": 256,
        "per_seed": 1224,
        "total": 1255,
    }


def test_ridge_output_keys_are_unchanged(tmp_path):
    config = ridge_config(tmp_path, smoke=True, rows=True)
    result = ridge.run_ridge_bridge(
        config, ridge_toy.ToyBackend(False), ridge_toy.ToyBackend(True)
    )
    assert set(result) == set(
        "schema_version complete config code_sha256 checks tokenization_audit "
        "native_accuracy_by_seed completed_seeds per_seed rows_partial x_positive_control "
        "x_positive_control_by_sender_block x_positive_control_threshold reading_notes labels "
        "templates sites site_definitions sender_layers target_layers reconstruction_ranks "
        "game_ranks selection_modes game_alpha_grid alpha_grid game_templates_per_name "
        "derangements deranged_in_candidates_k expected_control_floor native_accuracy_threshold "
        "native_accuracy_threshold_layers text_accuracy_threshold layer_convention "
        "tokenizer_sha256 eligible_name_tokens names models map_weight_parameters "
        "planned_batched_forwards shared_batched_forwards shared_forward_wall_time_seconds "
        "shared_wall_time_seconds batched_forwards wall_time_seconds".split()
    )
    assert set(result["config"]) == set(
        "receiver sender receiver_rev sender_rev out seeds batch_size device smoke rows_out "
        "sender_layer_filter target_layer_filter sites game_ranks game_alphas".split()
    )
    # Every nested key path of the summary and of the per-row file.
    check("ridge/schema/summary", schema(result))
    check("ridge/schema/rows", row_schema(read_rows(config.rows_out)))


# --- vocab_bridge -----------------------------------------------------------


def vocab_config(tmp_path, **options):
    return vocab.Config("r", "s", "rev-r", "rev-s", str(tmp_path / "result.json"), **options)


def test_vocab_default_options_are_unchanged(tmp_path):
    recorded = asdict(vocab_config(tmp_path))
    del recorded["out"]
    # A new opt-in field is allowed here; the recorded output keys are pinned
    # exactly by the output test below.
    expected = {
        "receiver": "r",
        "sender": "s",
        "receiver_rev": "rev-r",
        "sender_rev": "rev-s",
        "seeds": SEEDS,
        "n_episodes": 300,
        "batch_size": 64,
        "device": "cuda",
        "sender_layers": (11, 17, 21, 23),
        "smoke": False,
    }
    assert {key: recorded[key] for key in expected} == expected
    args = [
        arg
        for name in ("receiver", "sender", "receiver-rev", "sender-rev", "out")
        for arg in ("--" + name, "x")
    ]
    smoke = vocab.parse_args([*args, "--smoke"])
    assert (smoke.seeds, smoke.n_episodes, smoke.sender_layers) == ((0,), 16, (23,))


def test_vocab_run_draws_are_unchanged(tmp_path, monkeypatch):
    # Default seeds and 300 episodes. Scoring is stubbed; the driver draws the
    # episodes and the derangement from one generator per seed. The toy sender
    # has two blocks, and the block list does not enter any draw.
    batches, permutations = [], []

    def prepare_receiver(backend, rows, first_ids, filler_id, batch_size):
        batches.append([episode_row(e) for e in rows])
        example = {"receiver": {}, "text": {}}
        return [], {}, {"filler_max_abs_error": 0.0}, example

    def source_projections(sender, norm, head, states, weight, first_ids, names, *args):
        zero = torch.zeros(len(names))
        projection = vocab.Projection(zero, zero, zero, zero, zero, zero)
        return {(v, tau): projection for v in vocab.VARIANTS for tau in vocab.TEMPERATURES}

    def score_vectors(backend, prepared, vectors, rows, permutation=None, *, rescale=True):
        if permutation is not None:
            permutations.append(list(permutation))
        return {"mean_norm_ratio": 1.0}

    monkeypatch.setattr(vocab, "prepare_receiver", prepare_receiver)
    monkeypatch.setattr(vocab, "source_projections", source_projections)
    monkeypatch.setattr(vocab, "score_vectors", score_vectors)
    monkeypatch.setattr(vocab.TabooDiagnostics, "report", lambda *args: {})
    result = vocab.run_vocab_bridge(
        vocab_config(tmp_path, device="cpu", sender_layers=(0, 1)),
        vocab_toy.ToyBackend(False),
        vocab_toy.ToyBackend(True),
    )
    assert result["completed_seeds"] == list(SEEDS)
    assert len(batches) == len(SEEDS)
    # One distinct derangement per seed, reused by every cell of that seed.
    distinct = [list(p) for p in dict.fromkeys(tuple(p) for p in permutations)]
    assert len(distinct) == len(SEEDS)
    check("vocab/draws", [batches, distinct])


def test_vocab_output_keys_and_pass_counts_are_unchanged(tmp_path):
    receiver, sender = vocab_toy.ToyBackend(False), vocab_toy.ToyBackend(True)
    calls = {"receiver": 0, "sender": 0}
    for name, backend in (("receiver", receiver), ("sender", sender)):

        def count(_module, _args, name=name):
            calls[name] += 1

        backend.model.register_forward_pre_hook(count)
    config = vocab_config(
        tmp_path, seeds=(0,), n_episodes=16, device="cpu", sender_layers=(0, 1)
    )
    result = vocab.run_vocab_bridge(config, receiver, sender)
    # One batch of episodes, one batch of rotations: six control passes, then
    # per (site, layer, variant) two hard-token and two passes per temperature.
    assert calls == {"receiver": 6 + 2 * 2 * 3 * (2 + 2 * 7), "sender": 1}
    assert set(result["config"]) == set(
        "receiver sender receiver_rev sender_rev out seeds n_episodes batch_size device "
        "sender_layers smoke".split()
    )
    assert set(result) == set(
        "schema_version complete config models labels identities templates sites temperatures "
        "variants layer_convention filler rotations taboo_ids taboo_decoded taboo_strict_ids "
        "taboo_strict_decoded taboo_strict_counts name_tokens filler_token_id "
        "name_token_convention literal_name normalization norm_ratio_convention "
        "taboo_diagnostic_tau taboo_top_tokens_scope rank_convention entropy_units identity_atol "
        "vocab_rows tokenizer_entries vocabulary_convention completed_seeds checks "
        "logit_lens_relative_error rendered_examples cells control_reuse "
        "taboo_diagnostics".split()
    )
    check("vocab/schema", schema(result))


# --- twoobj_controls --------------------------------------------------------


def test_twoobj_controls_default_options_are_unchanged():
    # A new opt-in field is allowed here; the recorded output keys are pinned
    # exactly by the run test below.
    recorded = asdict(ctl.Config("toy", "a" * 40, "out.json"))
    expected = {
        "receiver": "toy",
        "receiver_rev": "a" * 40,
        "out": "out.json",
        "seeds": SEEDS,
        "n_profiles": 256,
        "layers": (0, 4, 8, 12, 16, 20, 24),
        "batch_size": 64,
        "device": "cuda",
        "smoke": False,
    }
    assert {key: recorded[key] for key in expected} == expected


def query_row(query):
    return [query.profile.id, query.object_index, asdict(query)]


def test_twoobj_controls_default_draws_are_unchanged():
    # 256 profiles and seeds 0..4: probe folds, both query roles, donor maps.
    profiles = twoobj.generate_profiles(256)
    _, _, split = ctl.probe_targets(profiles)
    assert split == ctl.REFERENCE_SPLIT
    check("controls/profiles", [asdict(p) for p in profiles])
    check(
        "controls/queries",
        [
            [[query_row(q) for q in rows] for rows in twoobj.seed_queries(profiles, seed)]
            for seed in SEEDS
        ],
    )
    check(
        "controls/donors",
        [pairs(twoobj.derangements(profiles, seed, 1)[0]) for seed in SEEDS],
    )


def test_twoobj_controls_sensitivity_draws_are_unchanged(tmp_path, monkeypatch):
    # Per seed 0..4: five label seeds, direction seeds and planted label tables.
    profiles = twoobj.generate_profiles(256)
    probe = {"wilson_95": [0.4, 0.6], "chance": 0.5, "test_accuracy": 0.5,
             "permutation_null": {"p_value": 1.0}}
    monkeypatch.setattr(twoobj, "ridge_probe", lambda *args: dict(probe))
    features = torch.arange(512, dtype=torch.float64).reshape(256, 2)
    draws = []
    for seed in SEEDS:
        config = ctl.Config("toy", "a" * 40, str(tmp_path / "out"), seeds=(seed,), device="cpu")
        output = {}
        ctl.sensitivity_probe({("delimiter", 12): features}, profiles, config, "cpu", output)
        assert output["layer"] == 12
        draws.append(
            [[d["label_seed"], d["direction_seed"], d["labels"]] for d in output["draws"]]
        )
    check("controls/sensitivity", draws)


def test_twoobj_controls_cross_order_permutations_are_unchanged(monkeypatch):
    # The label permutations of the binding probe (torch generator, seed 0).
    profiles = twoobj.generate_profiles(64)
    groups, (first, second), split = ctl.probe_targets(profiles)
    states = torch.cat(
        [torch.nn.functional.one_hot(y, 4) for y in (first, second)], dim=1
    ).double()
    seen = []
    one_hot = torch.nn.functional.one_hot

    def record(labels, *args):
        seen.append(labels.tolist())
        return one_hot(labels, *args)

    with monkeypatch.context() as patch:
        patch.setattr(torch.nn.functional, "one_hot", record)
        ctl.cross_order_probe(states, states, first, second, groups, split)
    assert len(seen) == 1
    check("controls/cross_order_permutations", seen[0])


def test_twoobj_controls_run_rows_and_keys_are_unchanged(tmp_path, monkeypatch):
    # Reduced toy run: rows actually captured (original and reversed order),
    # donor maps, forward plan and every output key path.
    captured = []
    capture_rows = ctl.capture_rows

    def record(receiver, rows, *args):
        captured.append([query_row(q) for q in rows])
        return capture_rows(receiver, rows, *args)

    monkeypatch.setattr(ctl, "capture_rows", record)
    config = ctl_toy.config(tmp_path, seeds=(0, 3), layers=(0, 1), batch_size=48)
    result = ctl.run_controls(config, ctl_toy.receiver_for_controls())
    assert (result["planned_forward_passes"], result["planned_row_forwards"]) == (210, 6720)
    check("controls/run/captured_rows", captured)
    check("controls/run/donors", [pairs(s["donor_profiles"]) for s in result["per_seed"]])
    assert set(result) == set(
        "schema_version complete config receiver_revision receiver code_sha256 profiles "
        "reversed_profiles labels layer_convention probe_seed planned_forward_passes "
        "planned_row_forwards tokenization_audit position_probes binding sensitivity per_seed "
        "attention_mask_control reading_notes token_ids actual_forward_passes "
        "actual_row_forwards".split()
    )
    assert set(result["config"]) == set(
        "receiver receiver_rev out seeds n_profiles layers batch_size device smoke".split()
    )
    check("controls/schema", schema(result))


# --- concept_bridge ---------------------------------------------------------


def concept_run(tmp_path, monkeypatch, task):
    """Smoke toy run over two seeds, recording rows, donors and captured blocks."""
    config, ds, receiver, sender = concept_toy.fixture(tmp_path, task)
    config = replace(config, seeds=(0, 1), sender_layers=(17, 21))
    record = {"rows": [], "games": [], "blocks": []}
    game_rows, prepare, capture = concept.game_rows, concept.prepare, concept.ridge.capture

    def record_rows(*args, **kwargs):
        rows = game_rows(*args, **kwargs)
        record["rows"].append(
            [[*episode_row(r), r.item, r.category_game, r.source_text] for r in rows]
        )
        return rows

    def record_game(*args):
        game = prepare(*args)
        record["games"].append(
            [
                {k: [int(i) for i in v] for k, v in game.donors.items()},
                pairs(game.shuffle),
                {k: [int(i) for i in v] for k, v in game.source_donors.items()},
            ]
        )
        return game

    def record_capture(backend, batch, layers, *, both):
        record["blocks"].append(list(layers))
        return capture(backend, batch, layers, both=both)

    monkeypatch.setattr(concept, "game_rows", record_rows)
    monkeypatch.setattr(concept, "prepare", record_game)
    monkeypatch.setattr(concept.ridge, "capture", record_capture)
    result = concept.run_concept_bridge(config, receiver, sender, ds)
    return config, result, record


@pytest.mark.parametrize("task", ["described", "category"])
def test_concept_run_draws_passes_and_keys_are_unchanged(tmp_path, monkeypatch, task):
    config, result, record = concept_run(tmp_path, monkeypatch, task)
    # Prescreen, capture, game and inner-game rows, in the order they are drawn.
    check(f"concept/{task}/rows", record["rows"])
    # Donor maps, shuffled-fit permutation and source donors of every fold.
    check(f"concept/{task}/games", record["games"])
    # Sender blocks captured (block 11 is added for the control) and receiver block.
    assert sorted({tuple(b) for b in record["blocks"]}) == [(0,), (17, 21, 11)]
    # Pass plan of this toy run, by phase and seed.
    check(f"concept/{task}/plan", result["planned_batched_forwards"])
    assert set(result["config"]) == set(
        "task receiver receiver_rev sender sender_rev out rows_out seeds smoke batch_size device "
        "sender_layers target_layers prescreen game_alphas category_holdout lexical_folds "
        "keyword_baseline lexical_seed_count keyword_alphas keyword_words lexical_paraphrase "
        "regimes sites category_folds lexicon_size".split()
    )
    top = set(
        "complete config game_alpha_grid reading_notes outcome_guide code_sha256 "
        "seed_dependence checks per_seed tokenizer_sha256 models planned_batched_forwards "
        "cluster_unit site_definitions frames items batched_forwards".split()
    )
    assert set(result) == top
    final = json.loads(Path(config.out).read_text())
    assert set(final) == top
    check(f"concept/{task}/schema/summary", schema(final))
    check(f"concept/{task}/schema/rows", row_schema(read_rows(config.rows_out)))
    partial = json.loads(Path(config.out + ".seed-0.partial").read_text())
    check(f"concept/{task}/schema/seed", schema(partial))


class WordTokenizer:
    """One token per leading-space lowercase word, plus spellings the lexicon skips."""

    words = tuple(
        f"{a}{b}{c}{a}" for a in "bdfgk" for b in "aeiou" for c in "lmnrt"
    )

    def __init__(self):
        self.tokens = [*(" " + w for w in self.words), " Upper", "bare", " ab"]

    def get_vocab(self):
        return {token: i for i, token in enumerate(self.tokens)}

    def decode(self, ids):
        return "".join(self.tokens[i] for i in ids)

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [self.tokens.index(text)]


def test_concept_lexicon_selection_is_unchanged():
    ds = concept.Dataset("category", (), concept.data.TEMPLATES)
    assert all(re.fullmatch("[a-z]{4}", w) for w in WordTokenizer.words)
    lexicon = concept.select_lexicon(WordTokenizer(), 32, ds)
    assert set(lexicon) == {"entries", "eligible", "sha256"}
    # Chosen (word, token id) entries in order, eligible count and recorded sha.
    check("concept/lexicon", lexicon)


# --- compose_bridge ---------------------------------------------------------


def published_compose_config(tmp_path, name):
    full3 = compose_toy.launch_config(tmp_path)
    if name == "full3":
        return full3
    # cells-compose-full4: matched fit size, accuracy criterion, regime subset.
    return replace(
        full3,
        matched_fit_size=True,
        selection_criterion="accuracy",
        regimes=(
            "seen_pairs",
            "seen_pairs_fit_forward",
            "seen_pairs_fit_reversed",
            "held_out_templates",
            "held_out_noun_pairs",
            "seen_pairs_matched_a",
            "seen_pairs_fit_forward_half_a",
            "seen_pairs_fit_reversed_half_a",
            "seen_pairs_matched_b",
            "seen_pairs_fit_forward_half_b",
            "seen_pairs_fit_reversed_half_b",
        ),
    )


@pytest.mark.parametrize("name", ["full3", "full4"])
def test_compose_published_draws_are_unchanged(tmp_path, name):
    # Both noun orders, seeds 0..2: items, queries, donor maps, measured folds.
    config = published_compose_config(tmp_path, name)
    items = compose.profiles(config.contexts, base_contexts=config.base_contexts)
    draws = [[asdict(p) for p in items]]
    for seed in config.seeds:
        draws.append(
            [
                [
                    [q.profile.id, q.object_index, q.candidates, q.question_template]
                    for q in compose.queries(items, seed)
                ],
                {k: list(v) if isinstance(v, list) else pairs(v)
                 for k, v in compose.donor_maps(config, seed).items()},
                [[list(k), asdict(s)] for k, s in compose.measured_splits(config, seed).items()],
            ]
        )
    check(f"compose/{name}/draws", draws)


def test_compose_plans_are_unchanged(tmp_path):
    # Last published run: 63141 passes (full3, 112764, is pinned elsewhere).
    plan = compose.planned_forwards(published_compose_config(tmp_path, "full4"))
    assert plan["total"] == 63141
    check("compose/full4/plan", plan)
    check(
        "compose/default/plan",
        compose.planned_forwards(compose_toy.config(tmp_path, smoke=False, seeds=SEEDS)),
    )


def test_compose_output_keys_are_unchanged(tmp_path):
    # Fixed noun order, default options: summary, row file and seed partial.
    config = compose_toy.config(tmp_path)
    result = compose.run_compose_bridge(
        config, compose_toy.backend(False), compose_toy.backend(True)
    )
    final = json.loads(Path(config.out).read_text())
    assert set(final) == set(result)
    check("compose/schema/summary", schema(final))
    check("compose/schema/rows", row_schema(read_rows(config.rows_out)))
    partial = json.loads(compose.output_paths(config)[2].read_text())
    check("compose/schema/seed", schema(partial))
