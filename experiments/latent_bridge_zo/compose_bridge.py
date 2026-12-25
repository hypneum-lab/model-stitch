"""Cross-model transmission of two object-colour bindings under pair holdout."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from itertools import product
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from . import ridge_bridge as ridge
from . import twoobj
from .episodes import LABELS
from .namepos import PositionBatch
from .stage0 import batches, write_partial

COLOURS = (*twoobj.COLOURS, "black", "white")
PAIRS = tuple((i, (i + f) % 6) for f in range(1, 6) for i in range(6))
FIRST, SECOND, END = "first_colour_token", "second_colour_token", "delimiter_token"
SITES = (FIRST, SECOND, END)
SOURCES = ("two_slot", END, SECOND)
CONDITIONS = ("intact", "deranged", "swapped", "single_change_first", "single_change_second")
SEEN_MIN = 0.80
SELF_MIN = 0.95
SITE_DEFINITIONS = {
    FIRST: "Post-block residual at the first colour token before the profile delimiter.",
    SECOND: "Post-block residual at the second colour token before the profile delimiter.",
    END: "Post-block residual at the single End token on the delimiter line.",
    "first_filler_token": "First unknown token in the receiver carrier before End.",
    "second_filler_token": "Second unknown token in the receiver carrier before End.",
    "receiver_slots": "Targets use the two colour tokens. Replacement indexes the two "
    "corresponding unknown tokens in the filler carrier.",
}
NOUN_PAIR_READING_NOTE = (
    "The held_out_noun_pairs inner folds withhold both orders of the validation noun pair "
    "from the inner fit and score forward contexts only."
)
READING_NOTES = [
    "0.25 is the floor set by label rotation for a receiver that prefers any single label; "
    "do not assume that label is A. The no-message label counts, modal label and its share "
    "are recorded per seed and query; in compose_bridge_full the modal label was B.",
    "Compare intact with deranged and no_message (carrier) in accuracy and correct-label "
    "mean log probability conditional on A-D. Resample ordered pairs, keeping both queries "
    "and all contexts together. Seeds share source states and are not replications.",
    "One-slot and two-slot use identical sender blocks, receiver blocks, game rows and "
    "inner-game penalty rule. Two-slot uses independent matching-slot maps with a common "
    "relative alpha. One-slot predicts the concatenated target. Reconstruction is diagnostic.",
    "Swapping sends offset f to 6-f. The donor pair was seen in held-out training except "
    "at f=3. Single-change always leaves the held-out fold. Interpret these as binding "
    "interventions. Only deranged preserves the held-out conjunction regime in every fold.",
    "With a single preferred label, 0.5 is also the nominal carrier floor for presence "
    "and conditional binding. Use the measured per-query carrier and paired differences.",
    "The seen-pairs two-slot S11 to R0 threshold of 0.80 is provisional, not validated "
    "by the PI. Record it per query. The fitted receiver-to-receiver R0 control requires "
    "0.95 per query. Donor-follow uses all rows, including unavailable donor colours.",
    "A grid-edge selection with edge_saturated true is treated as bracketed: "
    "the neighbouring criterion differs by less than 0.01 nat per row for game "
    "selection, or 0.01 in normalised error for reconstruction selection.",
    NOUN_PAIR_READING_NOTE,
]
OUTCOME_GUIDE = {
    "two_slot_high": "Expected positional binding plus lexical colour.",
    "one_slot": "Require intact held-out binding well above 0.5 for EACH query, with "
    "presence and binding gains over both carrier and deranged. Check that swapped "
    "answers follow the donor for EACH query on the six out-of-sample offset-3 pairs. "
    "Read other swapped folds and single-change donors as in-sample interventions.",
    "presence_high_binding_near_half": "Consistent with a bag of colours.",
    "seen_high_held_out_low": "Consistent with a conjunctive, non-factorised code.",
    "both_low": "Bindings are not transmitted by this ridge map at this block with this graft.",
    "object_indexed": "End or second-colour intact high on reversed rows of held-out pairs, "
    "with two_slot_positional low on query 0 of reversed rows: an object-indexed colour "
    "code is linearly decodable from that sender state.",
    "positional_only": "High on forward rows, low on query 0 of reversed rows with high "
    "other_present_rate: a positional (order) code.",
    "cross_order_object": "With one fitted order, high intact accuracy at both queries of "
    "the other order supports an object-indexed code. Aligned two_slot should pass.",
    "cross_order_positional": "With one fitted order, two_slot_positional is aligned "
    "with the fitted order and is the known-bad control on the other order. "
    "Swapped answers at both queries of the other order support a positional code. "
    "Intermediate swap rates suggest a mixture. Floor accuracy without swaps leaves "
    "the question open because the code may be order-specific.",
    "template_transfer": "High intact accuracy in held_out_templates supports transfer "
    "across sentence templates. Floor accuracy suggests a template-specific or "
    "template-by-order code. Compare with seen_pairs.",
    "held_out_noun_pairs": "Only forward rows are readable: on reversed rows nothing "
    "in the sender sentence identifies which noun occupies receiver slot 0 for an unseen "
    "noun pair. Read forward and reversed rows separately.",
}
SEED_DEPENDENCE = (
    "The outer folds of held_out_pairs*, held_out_templates, held_out_noun_pairs "
    "and seen_pairs* are fixed. Seeds change queries, candidates and donors, "
    "and the inner context folds of seen_pairs* (shared across fitted orders). "
    "For a given cell and fold, when fits select the same alpha, the fitted map "
    "is the same across seeds. Seeds share source states and are not replications."
)
ALPHA_CURVE_NOTE = "Outer-set diagnostic, not used for selection."
SATURATION_MARGIN_PERCENT = 1
ACCURACY_SELECTION_NOTE = (
    "selection_criterion accuracy: the game penalty maximises inner accuracy pooled over "
    "inner validation rows; ties go to the highest inner correct-label log probability. "
    "For game selection this replaces the 0.01 nat rule: a grid-edge selection has "
    "edge_saturated true when the neighbouring penalty's inner accuracy differs by less "
    "than 0.01. inner_criterion_by_alpha and inner_best_second_gap still describe log "
    "probability. Reconstruction selection is unchanged."
)
MATCHED_ASSIGNMENTS = ("a", "b")
MATCHED_FIT_NOTE = (
    "*_matched_a and *_matched_b keep one sender order per base context (noun pair by "
    "template); b takes the other order for every base context. They have half as many "
    "fit rows per order as a one-order fit of the same size. No base context is seen in "
    "both orders by the fit. In seen_pairs_matched the inner validation often scores a "
    "noun pair and order absent from the inner fit. This can push the selection toward "
    "stronger penalties than in one-order fits. Compare regimes at the selected penalty "
    "and at equal penalty. Each assignment is fixed and independent of the seed. Seeds do "
    "not replicate it, and fits that select the same penalty give the same map. In "
    "held_out_pairs_matched half of the scored rows have a context and order absent from "
    "the fit. Compare with held_out_pairs on in-fit contexts only. Its "
    "by_donor_fit_status splits the out-of-sample swaps into offset_3 (donor pair outside "
    "the fit, any context) and context_not_in_fit (the other folds)."
)
MATCHED_COUNTS_NOTE = (
    "In full mode, for seeds 0, 1 and 2, the seen_pairs_matched inner validation scores a "
    "noun pair and order absent from the inner fit in 4, 8 and 4 of 12 validation "
    "contexts, in both assignments."
)
HALF_FIT_NOTE = (
    "seen_pairs_fit_*_half_* fit 6 contexts of one order. Their inner folds are the "
    "seen_pairs folds restricted to those contexts, so their sizes depend on the seed (3, "
    "2 and 1 contexts for seeds 0 and 2; 2, 2 and 2 for seed 1) and an empty fold is "
    "dropped. 2, 4 and 2 of 6 validation contexts have a noun pair absent from the inner "
    "fit for seeds 0, 1 and 2."
)
PLAN_BY_SEED_NOTE = (
    "The forward plan depends on the seed. planned_forwards.total sums the seeds, and "
    "per_seed_by_seed holds each seed's plan. The other planned_forwards entries, "
    "per_seed included, are those of the first seed."
)
HALF_FIT_SMOKE_NOTE = (
    "Smoke mode leaves one seen_pairs fit context per order, so the seen_pairs_fit_*_half "
    "regimes are not run."
)


@dataclass(frozen=True)
class Config:
    receiver: str
    receiver_rev: str
    sender: str
    sender_rev: str
    out: str
    rows_out: str
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    batch_size: int = 88
    device: str = "cuda"
    smoke: bool = False
    game_alphas: tuple[float, ...] = ridge.GAME_ALPHAS
    noun_orders: str = "fixed"
    receiver_blocks: tuple[int, ...] | None = None
    sender_blocks: tuple[int, ...] | None = None
    fit_orders: tuple[str, ...] = ()
    context_holdout: tuple[str, ...] = ()
    mean_only_control: bool = False
    test_alpha_curve: bool = False
    selection_criterion: str = "logp"
    matched_fit_size: bool = False
    regimes: tuple[str, ...] | None = None
    open_blocks: bool = False
    record_models: bool = False

    @property
    def model_provenance(self):
        """Either option for another model pair records which models ran."""
        return self.open_blocks or self.record_models

    @property
    def base_contexts(self):
        return 4 if self.smoke else 16

    @property
    def contexts(self):
        return self.base_contexts * (2 if self.noun_orders == "both" else 1)

    @property
    def sources(self):
        return (*SOURCES, "two_slot_positional") if self.noun_orders == "both" else SOURCES

    @property
    def sender_layers(self):
        if self.sender_blocks is not None:
            return self.sender_blocks
        return (11,) if self.smoke else (11, 17, 21)

    @property
    def target_layers(self):
        if self.receiver_blocks is not None:
            return self.receiver_blocks
        return (0,) if self.smoke else (0, 2)

    def validate(self):
        ridge.validate_game_alphas(self.game_alphas)
        if self.noun_orders not in ("fixed", "both"):
            raise ValueError("Expected noun_orders fixed or both")
        if self.open_blocks and self.sender_blocks is None:
            raise ValueError("Open blocks require explicit sender blocks")
        if self.sender_blocks is not None and (
            not self.sender_blocks
            or (not self.open_blocks and not set(self.sender_blocks) <= {11, 17, 21})
            or min(self.sender_blocks) < 0
            or len(set(self.sender_blocks)) != len(self.sender_blocks)
        ):
            allowed = "nonnegative" if self.open_blocks else "from 11, 17, 21"
            raise ValueError(f"Expected distinct sender blocks {allowed}")
        if not set(self.fit_orders) <= {"forward", "reversed"} or len(set(self.fit_orders)) != len(
            self.fit_orders
        ):
            raise ValueError("Expected distinct fit orders forward or reversed")
        if self.fit_orders and self.noun_orders != "both":
            raise ValueError("Fit orders require noun_orders both")
        if not set(self.context_holdout) <= {"template", "noun_pair"} or len(
            set(self.context_holdout)
        ) != len(self.context_holdout):
            raise ValueError("Expected distinct context holdouts template or noun_pair")
        if self.receiver_blocks is not None and (
            0 not in self.receiver_blocks
            or min(self.receiver_blocks) < 0
            or len(set(self.receiver_blocks)) != len(self.receiver_blocks)
        ):
            raise ValueError("Expected distinct nonnegative receiver blocks including block 0")
        if not self.seeds or min(self.seeds) < 0 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Expected distinct nonnegative seeds")
        if self.batch_size < 1:
            raise ValueError("Expected positive batch size")
        if not all(
            re.fullmatch("[a-fA-F0-9]{40}", r) for r in (self.sender_rev, self.receiver_rev)
        ):
            raise ValueError("Expected pinned 40-hex sender and receiver revisions")
        if self.selection_criterion not in ("logp", "accuracy"):
            raise ValueError("Expected selection_criterion logp or accuracy")
        if self.matched_fit_size and self.noun_orders != "both":
            raise ValueError("Matched fit size requires noun_orders both")
        if self.regimes is not None:
            enabled = dict.fromkeys(key[0] for key in splits(self, 0))
            if (
                not self.regimes
                or not set(self.regimes) <= set(enabled)
                or len(set(self.regimes)) != len(self.regimes)
            ):
                raise ValueError(f"Expected distinct regimes from {', '.join(enabled)}")


def profiles(n_contexts, *, base_contexts=None):
    result = []
    base_contexts = n_contexts if base_contexts is None else base_contexts
    for a, b in PAIRS:
        for ctx in range(n_contexts):
            base = ctx % base_contexts
            nouns = twoobj.OBJECT_PAIRS[base % 4]
            template = (base // 4 + base % 4) % 4
            result.append(
                twoobj.Profile(len(result), ctx, nouns, template, (COLOURS[a], COLOURS[b]))
            )
    return result


def sender_order(profile, config):
    if config.noun_orders == "both" and profile.group >= config.base_contexts:
        return "reversed"
    return "forward"


def sender_view(profile, config):
    if sender_order(profile, config) == "reversed":
        return replace(profile, nouns=profile.nouns[::-1], colours=profile.colours[::-1])
    return profile


def sender_query(row, config):
    profile = sender_view(row.profile, config)
    if profile is row.profile:
        return row
    return replace(row, profile=profile, object_index=1 - row.object_index)


def queries(items, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for p in items:
        pair = PAIRS.index(tuple(map(COLOURS.index, p.colours)))
        for obj in range(2):
            colour = p.colours[obj]
            absent = [c for c in COLOURS if c not in p.colours]
            others = [p.colours[1 - obj], *rng.choice(absent, 2, replace=False).tolist()]
            rng.shuffle(others)
            others.insert((pair + p.group + 2 * obj + seed) % 4, colour)
            rows.append(twoobj.Query(p, obj, tuple(others), int(rng.integers(2))))
    return rows


def matched_contexts(config, assignment):
    """One context per base context: its forward or its reversed sender order.

    Assignment a is forward when base % 4 + base // 8 is even; b is the complement. Over
    16 base contexts each noun pair and template is split 2/2; over the 12 seen-pairs
    training contexts 2/1 or 1/2.
    """
    base_contexts = config.base_contexts
    flip = MATCHED_ASSIGNMENTS.index(assignment)
    return tuple(
        base + base_contexts * ((base % 4 + base // 8 + flip) % 2)
        for base in range(base_contexts)
    )


def restrict_contexts(split, kept):
    """Keep only some fit contexts; an inner fold left empty is dropped."""
    parts = (tuple(c for c in part if c in kept) for part in split.inner_validation_templates)
    return replace(
        split,
        train_templates=tuple(c for c in split.train_templates if c in kept),
        inner_validation_templates=tuple(part for part in parts if part),
    )


def splits(config, seed):
    rng = np.random.default_rng(seed)
    pairs = tuple(range(30))
    contexts = tuple(range(config.contexts))

    offsets = tuple(tuple(range(i, i + 6)) for i in range(0, 30, 6))
    result = {}
    for f, test in enumerate(offsets, start=1):
        train = tuple(i for i in pairs if i not in test)
        result["held_out_pairs", f] = ridge.Split(
            train, test, contexts, contexts, tuple(part for part in offsets if part != test)
        )
    n = 2 if config.smoke else 4
    base_contexts = tuple(range(config.base_contexts))
    train_base = base_contexts[:-n]

    def expand(base):
        return tuple(
            order * config.base_contexts + ctx
            for order in range(config.contexts // config.base_contexts)
            for ctx in base
        )

    result["seen_pairs", 0] = ridge.Split(
        pairs,
        pairs,
        expand(train_base),
        expand(base_contexts[-n:]),
        (),
        tuple(
            expand(part)
            for part in ridge.name_folds(train_base, rng, min(len(train_base), ridge.INNER_FOLDS))
        ),
    )
    for order in config.fit_orders:
        fitted = (
            contexts[: config.base_contexts]
            if order == "forward"
            else contexts[config.base_contexts :]
        )
        for f in range(1, 6):
            result[f"held_out_pairs_fit_{order}", f] = replace(
                result["held_out_pairs", f], train_templates=fitted
            )
        seen = result["seen_pairs", 0]
        result[f"seen_pairs_fit_{order}", 0] = replace(
            seen,
            train_templates=tuple(c for c in seen.train_templates if c in fitted),
            inner_validation_templates=tuple(
                tuple(c for c in part if c in fitted) for part in seen.inner_validation_templates
            ),
        )
    for holdout in config.context_holdout:
        regime = {"template": "held_out_templates", "noun_pair": "held_out_noun_pairs"}[holdout]
        factors = tuple(
            (base // 4 + base % 4) % 4 if holdout == "template" else base % 4
            for base in base_contexts
        )
        groups = tuple(
            expand(tuple(base for base in base_contexts if factors[base] == f))
            for f in range(4)
        )
        for f, test in enumerate(groups):
            result[regime, f] = ridge.Split(
                pairs,
                pairs,
                tuple(c for c in contexts if c not in test),
                test,
                (),
                tuple(
                    tuple(c for c in part if holdout == "template" or c < config.base_contexts)
                    for part in groups
                    if part != test
                ),
            )
    if config.matched_fit_size:
        for tag in MATCHED_ASSIGNMENTS:
            fitted = matched_contexts(config, tag)
            for f in range(1, 6):
                result[f"held_out_pairs_matched_{tag}", f] = replace(
                    result["held_out_pairs", f], train_templates=fitted
                )
            seen = result["seen_pairs", 0]
            result[f"seen_pairs_matched_{tag}", 0] = restrict_contexts(seen, fitted)
            # A single fit context (smoke) leaves no inner cross-validation.
            if config.smoke:
                continue
            for order in config.fit_orders:
                half = tuple(
                    c for c in fitted if (c >= config.base_contexts) == (order == "reversed")
                )
                result[f"seen_pairs_fit_{order}_half_{tag}", 0] = restrict_contexts(seen, half)
    return result


def measured_splits(config, seed):
    return {
        key: split
        for key, split in splits(config, seed).items()
        if config.regimes is None or key[0] in config.regimes
    }


def fit_order(config, regime):
    if regime is None:
        return None
    if "_fit_" in regime:
        return regime.rsplit("_fit_", 1)[1].split("_")[0]
    if "_matched_" in regime:
        return "both_matched"
    return "both" if config.noun_orders == "both" else "forward"


def axes(config, key, split):
    """Validate the outer product before partitioning its training axis."""
    regime, fold = key
    expected = splits(config, 0)[key]
    if (split.train_names, split.test_names, split.train_templates, split.test_templates) != (
        expected.train_names,
        expected.test_names,
        expected.train_templates,
        expected.test_templates,
    ):
        raise RuntimeError(f"Outer {regime} split escaped declared fold {fold}")
    # ridge.inner_partitions requires disjoint names AND templates; the outer
    # test product is never an argument to inner CV.
    inner = replace(split, test_names=(), test_templates=())
    if sum(map(bool, inner.inner_validation_templates or inner.inner_validation_names)) < 2:
        raise RuntimeError(f"Fewer than two non-empty inner folds in {regime} fold {fold}")
    if regime.startswith("held_out_pairs"):
        if (
            inner.inner_validation_templates
            or inner.inner_validation_names != expected.inner_validation_names
        ):
            raise RuntimeError("Inner folds must partition training pairs by offset")
    elif inner.inner_validation_names or not all(inner.inner_validation_templates):
        raise RuntimeError("Inner folds must partition training contexts")
    elif (
        config.noun_orders == "both"
        and fit_order(config, regime) == "both"
        and regime != "held_out_noun_pairs"
        and any(
            {c for c in part if c < config.base_contexts}
            != {c - config.base_contexts for c in part if c >= config.base_contexts}
            for part in inner.inner_validation_templates
        )
    ):
        raise RuntimeError("Inner folds must keep both orders of each base context together")
    if regime in ("held_out_templates", "held_out_noun_pairs") and (
        inner.inner_validation_templates != expected.inner_validation_templates
    ):
        raise RuntimeError("Inner folds must partition contexts by the held-out factor")
    if regime == "held_out_noun_pairs" and config.noun_orders == "both":
        # Withhold the entire noun pair from the inner fit,
        # but score only readable forward contexts.
        inner = replace(
            inner,
            inner_validation_templates=tuple(
                part + tuple(c + config.base_contexts for c in part)
                for part in inner.inner_validation_templates
            ),
        )
        return [
            (train, tc, valid, tuple(c for c in vc if c < config.base_contexts))
            for train, tc, valid, vc in ridge.inner_partitions(inner)
        ]
    return list(ridge.inner_partitions(inner))


def donor_maps(config, seed):
    rng = np.random.default_rng(seed)
    maps = {name: [0] * (30 * config.contexts) for name in CONDITIONS}
    for ctx, offset in product(range(config.contexts), range(1, 6)):
        shift = int(rng.integers(1, 6))
        for a in range(6):
            b = (a + offset) % 6
            absent = sorted(set(range(6)) - {a, b})
            donors = (
                (a, b),
                ((a + shift) % 6, (b + shift) % 6),
                (b, a),
                (int(rng.choice(absent)), b),
                (a, int(rng.choice(absent))),
            )
            idx = PAIRS.index((a, b)) * config.contexts + ctx
            for name, pair in zip(CONDITIONS, donors, strict=True):
                maps[name][idx] = PAIRS.index(pair) * config.contexts + ctx
    return maps


def seed_plan(config, seed):
    """Forward counts of one seed, whose inner folds can change the batch counts."""
    b = config.batch_size
    n = config.contexts
    # Sender prefix capture, four receiver text variants (full also captures
    # native states), one two-position native graft per receiver block, and
    # one sender-order text control when testing both orders.
    controls = ceil(30 * n / b) + (
        4 + len(config.target_layers) + int(config.noun_orders == "both")
    ) * ceil(60 * n / b)
    per_fold = {}
    outer_batches = 0
    for key, split in measured_splits(config, seed).items():
        inner = sum(ceil(2 * len(v) * len(c) / b) for _, _, v, c in axes(config, key, split))
        outer = ceil(2 * len(split.test_names) * len(split.test_templates) / b)
        per_fold[key] = len(config.game_alphas) * inner + len(CONDITIONS) * outer
        outer_batches += outer
    cells = len(config.sources) * len(config.sender_layers) * len(config.target_layers)
    per_cell = sum(per_fold.values())
    self_control = ceil(2 * 30 * len(splits(config, 0)["seen_pairs", 0].test_templates) / b)
    mean_only = outer_batches * len(config.target_layers) if config.mean_only_control else 0
    alpha_curve = (
        outer_batches
        * (len(config.game_alphas) - 1)
        * len(config.sender_layers)
        * len(config.target_layers)
        if config.test_alpha_curve
        else 0
    )
    seen_fold = per_fold.get(("seen_pairs", 0), 0)
    matrix = cells * per_cell - seen_fold + mean_only + alpha_curve
    per_seed = controls + self_control + seen_fold + matrix
    return dict(
        preflight=controls,
        receiver_to_receiver=self_control,
        per_cell=per_cell,
        seen_fold=seen_fold,
        held_out_fold=per_fold.get(("held_out_pairs", 1), 0),
        matrix=matrix,
        mean_only=mean_only,
        test_alpha_curve=alpha_curve,
        cells=cells,
        per_seed=per_seed,
    )


def planned_forwards(config):
    """Plan of every seed, checked before any forward.

    The entries are those of the first seed; per_seed_by_seed is added only when the
    seeds' plans differ.
    """
    plans = {seed: seed_plan(config, seed) for seed in config.seeds}
    first = plans[config.seeds[0]]
    result = dict(first, total=sum(plan["per_seed"] for plan in plans.values()))
    if any(plan != first for plan in plans.values()):
        result["per_seed_by_seed"] = {str(seed): plan for seed, plan in plans.items()}
    return result


def plan_for_seed(plan, seed):
    return plan.get("per_seed_by_seed", {}).get(str(seed), plan)


def token_ids(backend):
    ids = twoobj.verify_tokens(backend)
    for word in COLOURS[4:]:
        key = " " + word
        encoded = backend.tokenizer.encode(key, add_special_tokens=False)
        if len(encoded) != 1 or encoded[0] in ids.values():
            raise ValueError(f"Expected distinct single token for {key!r}, got {encoded}")
        ids[key] = encoded[0]
    return ids


def prepared(backend, rows, visible, tokens, *, prefix=False):
    prompts = [row.prompt(visible) for row in rows]
    if prefix:
        contents = [p.content[: p.start + len(twoobj.DELIMITER)] for p in prompts]
        rendered = [backend.render(content) for content in contents]
        encoded = backend.tokenizer(
            rendered,
            padding=True,
            add_special_tokens=False,
            return_attention_mask=True,
            return_tensors="pt",
        )
        ids, mask = encoded["input_ids"], encoded["attention_mask"]
        ends = []
        for sequence in ids.tolist():
            if sequence.count(tokens[twoobj.DELIMITER]) != 1:
                raise RuntimeError("Expected unique End in rendered sender prefix")
            ends.append(sequence.index(tokens[twoobj.DELIMITER]))
        run = backend.prepare(contents)
        pos = torch.tensor(ends, device=backend.device)
        batch = PositionBatch(run.run, run.hidden_states, pos, [], ids, mask)
    else:
        batch = backend.prepare_positioned(prompts)
        if any(length != 1 for length in batch.span_lengths):
            raise RuntimeError("Expected single-token delimiter")
    colour_ids = {tokens[" " + word] for word in (*COLOURS, twoobj.FILLER)}
    slots = []
    for row, ids, end in zip(rows, batch.input_ids.tolist(), batch.positions.tolist(), strict=True):
        expected = [
            tokens[" " + (c if show else twoobj.FILLER)]
            for c, show in zip(row.profile.colours, visible, strict=True)
        ]
        positions = [j for j, t in enumerate(ids[:end]) if t in colour_ids]
        if (
            ids[end] != tokens[twoobj.DELIMITER]
            or [ids[j] for j in positions] != expected
            or any(ids[:end].count(tokens[" " + noun]) != 1 for noun in row.profile.nouns)
        ):
            raise RuntimeError("Unexpected object, colour or delimiter tokens in profile")
        slots.append(positions)
    first, second = torch.tensor(slots, device=backend.device).T
    # twoobj.verify_variant expects its internal site keys.
    return twoobj.PreparedProfile(
        batch, dict(first=first, second=second, delimiter=batch.positions)
    )


def audit(backend, batch, index, *, filler=False):
    sites = {}
    names = ("first_filler_token", "second_filler_token", END) if filler else SITES
    for name, key in zip(names, ("first", "second", "delimiter"), strict=True):
        pos = int(batch.sites[key][index])
        token = int(batch.batch.input_ids[index, pos])
        sites[name] = dict(
            position=pos,
            token_id=token,
            decoded_token=backend.tokenizer.decode([token], clean_up_tokenization_spaces=False),
        )
    return sites


def graft(receiver, carrier, layer, vector):
    first, second = vector.chunk(2, dim=-1)
    return twoobj.graft_profile(
        receiver, carrier, layer, dict(first=first, second=second), "replace"
    ).label_logits


def metrics(logits, rows, baseline=None):
    """Four-label game metrics plus the binding-specific conditional rates."""
    shared = ridge.summarize(logits, logits if baseline is None else baseline, rows)
    pred = logits.argmax(-1)
    other = torch.tensor([r.candidates.index(r.profile.colours[1 - r.object_index]) for r in rows])
    labels = torch.tensor([r.correct_label for r in rows])
    correct = (pred == labels).double()
    present = correct.bool() | (pred == other)
    counts = dict(zip(LABELS, shared["predicted_labels"], strict=True))
    result = dict(
        total=len(rows),
        accuracy=shared["accuracy"],
        correct=int(correct.sum()),
        mean_logp_correct=shared["logp_correct"],
        predicted_labels=counts,
        predicted_label_distribution={label: n / len(rows) for label, n in counts.items()},
        accuracy_by_correct_label={
            label: float(correct[labels == i].mean()) if (labels == i).any() else None
            for i, label in enumerate(LABELS)
        },
        presence=float(present.double().mean()),
        binding=float(correct.sum() / present.sum()) if present.any() else None,
        other_present_rate=float((pred == other).double().mean()),
        donor_follow_rate=None,
    )
    if baseline is not None:
        for key in ("delta_accuracy_vs_no_message", "delta_logp_vs_no_message"):
            result[key] = shared[key]
    return result


def order_indices(config, rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[sender_order(row.profile, config)].append(i)
    return groups


def summary(logits, rows, baseline, *, config=None):
    result = metrics(logits, rows, baseline)
    result["per_query"] = []
    for obj in range(2):
        indices = [i for i, row in enumerate(rows) if row.object_index == obj]
        query_report = metrics(logits[indices], [rows[i] for i in indices], baseline[indices])
        query_report["object_index"] = obj
        result["per_query"].append(query_report)
    if config is not None:
        result["by_sender_order"] = {
            order: summary(logits[idx], [rows[i] for i in idx], baseline[idx])
            for order, idx in order_indices(config, rows).items()
        }
    return result


def paired(intact, control, rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row.profile.colours].append(i)
    _, hit, lp = ridge.row_metrics(intact, rows)
    _, base_hit, base_lp = ridge.row_metrics(control, rows)
    delta = torch.stack((hit - base_hit, lp - base_lp), dim=1)
    means = np.array([delta[idx].mean(0).tolist() for idx in groups.values()])
    draws = np.random.default_rng(0).integers(len(groups), size=(2000, len(groups)))
    bounds = np.quantile(means[draws].mean(1), [0.025, 0.975], axis=0)
    return dict(
        unit="ordered_colour_pair",
        n_clusters=len(groups),
        per_pair=[
            dict(pair=p, accuracy=a, mean_logp_correct=logp_delta)
            for p, (a, logp_delta) in zip(groups, means.tolist(), strict=True)
        ],
        **{
            name: dict(mean=float(means[:, j].mean()), bootstrap_ci95=bounds[:, j].tolist())
            for j, name in enumerate(("accuracy", "mean_logp_correct"))
        },
    )


def paired_summary(intact, control, rows):
    result = paired(intact, control, rows)
    result["per_query"] = []
    for obj in range(2):
        indices = [i for i, row in enumerate(rows) if row.object_index == obj]
        subset = [rows[i] for i in indices]
        left, right = intact[indices], control[indices]
        report = paired(left, right, subset)
        # Recompute each conditional rate after resampling whole pairs. A
        # cluster with zero present predictions still contributes its rows.
        counts = defaultdict(lambda: np.zeros((2, 3), dtype=int))
        predictions = zip(left.argmax(-1).tolist(), right.argmax(-1).tolist(), strict=True)
        for row, choices in zip(subset, predictions, strict=True):
            for side, choice in enumerate(choices):
                present = row.candidates[choice] in row.profile.colours
                counts[row.profile.colours][side] += (choice == row.correct_label, present, 1)
        clusters = np.stack(list(counts.values()))
        draws = np.random.default_rng(0).integers(len(clusters), size=(2000, len(clusters)))
        totals = np.concatenate((clusters.sum(0)[None], clusters[draws].sum(1)))
        for key, numerator, denominator in (("binding", 0, 1), ("presence", 1, 2)):
            valid = (totals[:, :, denominator] > 0).all(axis=1)
            ratios = totals[valid, :, numerator] / totals[valid, :, denominator]
            differences = ratios[:, 0] - ratios[:, 1]
            point = float(differences[0]) if valid[0] else None
            samples = differences[int(valid[0]) :]
            report[key] = dict(
                mean=point,
                bootstrap_ci95=(
                    np.quantile(samples, [0.025, 0.975]).tolist() if len(samples) else None
                ),
                defined_bootstrap_draws=len(samples),
            )
        report["object_index"] = obj
        result["per_query"].append(report)
    return result


def donor_follow(report, logits, rows, mapping, items, *, swapped=False, config=None):
    choices = logits.argmax(-1).tolist()
    hits = [
        row.candidates[pred] == items[mapping[row.profile.id]].colours[row.object_index]
        for row, pred in zip(rows, choices, strict=True)
    ]
    for obj, summary_row in [(None, report), *enumerate(report["per_query"])]:
        selected = [
            hit
            for row, hit in zip(rows, hits, strict=True)
            if obj is None or row.object_index == obj
        ]
        rate = sum(selected) / len(selected)
        summary_row["donor_follow_rate"] = rate
        if swapped:
            summary_row["swapped_follow_rate"] = rate
    if config is not None:
        for order, idx in order_indices(config, rows).items():
            donor_follow(
                report["by_sender_order"][order],
                logits[idx],
                [rows[i] for i in idx],
                mapping,
                items,
                swapped=swapped,
            )


def write_rows(output, metadata, condition, logits, rows, donor_ids=None, items=None, *, config):
    predicted, hits, lp = ridge.row_metrics(logits, rows)
    for i, (row, pred, hit, prob) in enumerate(
        zip(rows, predicted.tolist(), hits.tolist(), lp.tolist(), strict=True)
    ):
        p = row.profile
        sender_nouns = sender_view(p, config).nouns
        record = dict(
            **metadata,
            condition=condition,
            profile_id=p.id,
            context=p.group,
            nouns=p.nouns,
            sender_order=sender_order(p, config),
            fit_order=fit_order(config, metadata.get("regime")),
            sender_nouns=sender_nouns,
            receiver_nouns=sender_nouns if condition == "full_text_sender_order" else p.nouns,
            template=p.template,
            ordered_pair=p.colours,
            object_index=row.object_index,
            question_template=row.question_template,
            candidates=row.candidates,
            correct_label=LABELS[row.correct_label],
            predicted_label=LABELS[pred],
            correct=bool(hit),
            logp_correct=prob,
            label_logits=dict(zip(LABELS, logits[i].tolist(), strict=True)),
        )
        if donor_ids is not None:
            donor = items[donor_ids[i]]
            a, b = map(COLOURS.index, donor.colours)
            record.update(
                donor_profile_id=donor.id, donor_pair=donor.colours, donor_offset=(b - a) % 6
            )
        regime = metadata.get("regime", "")
        if regime.startswith("held_out_pairs_matched_"):
            record["context_in_fit"] = p.group in matched_contexts(config, regime[-1])
        output.write(json.dumps(record, allow_nan=False) + "\n")


def context_in_fit_strata(
    config, regime, logits, rows, baseline, *, mapping=None, items=None, swapped=False
):
    """Scored rows whose context and order are in the fit, and the others."""
    fitted = set(matched_contexts(config, regime[-1]))
    strata = {}
    for name, wanted in (("in_fit", True), ("other_order_only", False)):
        idx = [i for i, row in enumerate(rows) if (row.profile.group in fitted) is wanted]
        subset = [rows[i] for i in idx]
        stats = summary(logits[idx], subset, baseline[idx], config=config)
        if mapping is not None:
            donor_follow(
                stats, logits[idx], subset, mapping, items, swapped=swapped, config=config
            )
        stats["contexts"] = sorted({row.profile.group for row in subset})
        strata[name] = stats
    return strata


def block_preflight(checks):
    for name, report in checks.items():
        if name == "no_message":
            for stats in (report, *report.get("by_sender_order", {}).values()):
                for q in (stats, *stats["per_query"]):
                    if "predicted_labels" not in q:
                        continue
                    counts = q["predicted_labels"]
                    modal = max(LABELS, key=lambda label: counts.get(label, 0))
                    q["label_A_share_at_least_0_75"] = counts.get("A", 0) / q["total"] >= 0.75
                    q["modal_label"] = modal
                    q["modal_label_tied"] = sum(
                        counts.get(label, 0) == counts.get(modal, 0) for label in LABELS
                    ) > 1
                    q["modal_label_share"] = counts.get(modal, 0) / q["total"]
        control = (
            report["by_sender_order"]["reversed"] if name == "full_text_sender_order" else report
        )
        for q in control["per_query"]:
            if name == "no_message":
                if not 0.20 <= q["accuracy"] <= 0.30:
                    raise RuntimeError("Blocking carrier known-bad failed")
            elif name.startswith("native") or name in ("full_text", "full_text_sender_order"):
                if q["accuracy"] < twoobj.CONTROL_THRESHOLD:
                    raise RuntimeError(f"Blocking {name} known-good failed")


def preflight(config, receiver, sender, rows, tokens, output, report):
    x, y, scores = defaultdict(list), defaultdict(list), defaultdict(list)
    samples = rows[:6:2]
    if config.noun_orders == "both":
        start = 2 * config.base_contexts
        samples += rows[start : start + 6 : 2]
    audit_rows = [
        dict(
            profile_id=r.profile.id,
            object_index=r.object_index,
            sender_order=sender_order(r.profile, config),
        )
        for r in samples
    ]
    for start in range(0, len(rows) // 2, config.batch_size):
        group = rows[2 * start : 2 * (start + config.batch_size) : 2]
        views = [sender_query(row, config) for row in group]
        source = prepared(sender, views, (True, True), tokens[0], prefix=True)
        for i, row in enumerate(samples):
            offset = row.profile.id - start
            if 0 <= offset < len(group):
                audit_rows[i]["sender"] = audit(sender, source, offset)
        _, captured = twoobj.capture_profile(
            sender, source, dict.fromkeys(source.sites, config.sender_layers)
        )
        for (site, layer), value in captured.items():
            x[site, layer].append(value)
    names = ("full_text", "no_message", "text_first_only", "text_second_only")
    for start in range(0, len(rows), config.batch_size):
        group = rows[start : start + config.batch_size]
        source = prepared(receiver, group, (True, True), tokens[1])
        result, states = twoobj.capture_profile(
            receiver, source, dict.fromkeys(twoobj.SLOTS, config.target_layers)
        )
        scores["full_text"].append(result.label_logits.cpu())
        if config.noun_orders == "both":
            views = [sender_query(row, config) for row in group]
            ordered = prepared(receiver, views, (True, True), tokens[1])
            scores["full_text_sender_order"].append(ordered.batch.run().label_logits.cpu())
        for layer in config.target_layers:
            y[layer].append(torch.cat([states[s, layer] for s in twoobj.SLOTS], dim=1))
        for name, visible in zip(names[1:], twoobj.TEXT_SLOTS[1:], strict=True):
            variant = prepared(receiver, group, visible, tokens[1])
            twoobj.verify_variant(source, variant, visible)
            scores[name].append(variant.batch.run().label_logits.cpu())
            if name == "no_message":
                for entry in audit_rows:
                    i = 2 * entry["profile_id"] - start
                    if not 0 <= i < len(group):
                        continue
                    entry.update(
                        receiver_target=audit(receiver, source, i),
                        receiver_carrier=audit(receiver, variant, i, filler=True),
                    )
                for layer in config.target_layers:
                    scores[f"native_R{layer}"].append(
                        graft(receiver, variant, layer, y[layer][-1]).cpu()
                    )
    targets = {}
    for layer, chunks in y.items():
        both = torch.cat(chunks)
        if not torch.allclose(both[::2], both[1::2], atol=1e-4, rtol=1e-5):
            raise RuntimeError("Receiver target states differ across queries")
        targets[layer] = both[::2].contiguous()
    scores = {name: torch.cat(parts) for name, parts in scores.items()}
    report.update(
        site_audit=audit_rows,
        controls={
            k: summary(v, rows, scores["no_message"], config=config) for k, v in scores.items()
        },
    )
    for name, logits in scores.items():
        write_rows(output, dict(seed=report["seed"]), name, logits, rows, config=config)
    block_preflight(report["controls"])
    return {k: torch.cat(v) for k, v in x.items()}, targets, scores["no_message"]


@dataclass
class Game:
    ids: torch.Tensor
    rows: list
    carriers: list


def game(config, receiver, rows, names, contexts, tokens):
    ids = ridge.pair_indices(names, contexts, config.contexts, receiver.device)
    selected = [rows[2 * i + obj] for i in ids.tolist() for obj in range(2)]
    carriers = [
        prepared(receiver, group, (False, False), tokens)
        for group in batches(selected, config.batch_size)
    ]
    return Game(ids, selected, carriers)


def score(receiver, game, layer, vectors):
    # Both queries receive the same pair of predicted states.
    repeated = vectors.repeat_interleave(2, dim=0)
    parts = []
    offset = 0
    for carrier in game.carriers:
        end = offset + len(carrier.batch.positions)
        parts.append(graft(receiver, carrier, layer, repeated[offset:end]).cpu())
        offset = end
    if offset != len(repeated):
        raise RuntimeError("Prediction and carrier counts differ")
    return torch.cat(parts)


def components(source, layer, bank, y, config=None):
    if source in ("two_slot", "two_slot_positional"):
        first, second = (bank[s, layer] for s in twoobj.SLOTS)
        if source == "two_slot" and config is not None and config.noun_orders == "both":
            reversed_rows = (
                torch.arange(len(first), device=first.device) % config.contexts
                >= config.base_contexts
            )[:, None]
            first, second = (
                torch.where(reversed_rows, second, first),
                torch.where(reversed_rows, first, second),
            )
        return list(zip((first, second), y.chunk(2, dim=1), strict=True))
    key = {END: "delimiter", SECOND: "second"}[source]
    return [(bank[key, layer], y)]


def ridge_path(x, y, train, valid, game_alphas=ridge.GAME_ALPHAS):
    """Dual ridge path in prediction space, avoiding one dense map per alpha."""
    a, b = x[train].double(), y[train].double()
    scale = ridge.lambda_scale(a)
    xm, ym = a.mean(0), b.mean(0)
    a = a - xm
    eigen, basis = torch.linalg.eigh(a @ a.T)
    left = ((x[valid].double() - xm) @ a.T) @ basis
    right = basis.T @ (b - ym)
    return [
        ((left / (eigen.clamp_min(0) + alpha * scale)) @ right + ym).to(y.dtype)
        for alpha in game_alphas
    ]


def select_game_lambda(
    receiver, parts, layer, inner_games, game_alphas=ridge.GAME_ALPHAS, *, config=None
):
    """T3 adapter of ridge.select_game_lambda with a two-position inner game."""
    logp = np.zeros(len(game_alphas))
    error = np.zeros_like(logp)
    by_accuracy = config is not None and config.selection_criterion == "accuracy"
    correct = np.zeros(len(game_alphas), dtype=np.int64)
    order_correct = defaultdict(lambda: np.zeros_like(correct))
    count = 0
    by_order = (
        config is not None
        and config.noun_orders == "both"
        and len({
            sender_order(row.profile, config)
            for _, validation in inner_games
            for row in validation.rows
        }) == 2
    )
    order_logp = defaultdict(lambda: np.zeros_like(logp))
    order_error = defaultdict(lambda: np.zeros_like(error))
    order_count = defaultdict(int)
    order_folds = defaultdict(int)
    for train, validation in inner_games:
        paths = [ridge_path(x, y, train, validation.ids, game_alphas) for x, y in parts]
        truth = torch.cat([y[validation.ids] for _, y in parts], dim=1).double()
        centre = torch.cat([y[train].double().mean(0) for _, y in parts])
        denominator = float((truth - centre).square().sum())
        if denominator <= 0:
            raise RuntimeError("Undefined centred validation target error")
        groups = order_indices(config, validation.rows) if by_order else {}
        profile_groups = order_indices(config, validation.rows[::2]) if by_order else {}
        order_denominators = {
            order: float((truth[idx] - centre).square().sum())
            for order, idx in profile_groups.items()
        }
        for i, pieces in enumerate(zip(*paths, strict=True)):
            vector = torch.cat(pieces, dim=1)
            logits = score(receiver, validation, layer, vector)
            _, row_hit, row_logp = ridge.row_metrics(logits, validation.rows)
            logp[i] += float(row_logp.sum())
            correct[i] += int(row_hit.sum())
            error[i] += float((truth - vector).square().sum()) / denominator
            for order, idx in groups.items():
                order_logp[order][i] += float(row_logp[idx].sum())
                order_correct[order][i] += int(row_hit[idx].sum())
                if order_denominators[order] > 0:
                    profile_idx = profile_groups[order]
                    order_error[order][i] += (
                        float((truth[profile_idx] - vector[profile_idx]).square().sum())
                        / order_denominators[order]
                    )
        for order, idx in groups.items():
            order_count[order] += len(idx)
            order_folds[order] += int(order_denominators[order] > 0)
        count += len(validation.rows)

    def selection(values, maximize):
        i = int(values.argmax() if maximize else values.argmin())
        edge = i in (0, len(values) - 1)
        # Compare neighbouring values in the criterion's own units:
        # mean log probability (nat per row) or normalised reconstruction error.
        saturated = (
            edge and len(values) > 1 and abs(values[i] - values[1 if i == 0 else i - 1]) < 0.01
        )
        return dict(
            alpha=game_alphas[i],
            grid_edge=edge,
            edge_saturated=bool(saturated),
            **ridge.criterion_report(game_alphas, values.tolist(), maximize=maximize),
        )

    result = dict(
        game=selection(logp / count, True),
        reconstruction=selection(np.sqrt(error / len(inner_games)), False),
    )
    if by_accuracy:
        tied = np.flatnonzero(correct == correct.max())
        i = int(tied[logp[tied].argmax()])
        edge = i in (0, len(correct) - 1)
        saturated = False
        if edge and len(correct) > 1:
            # Integer form of |accuracy difference| < 0.01.
            gap = abs(int(correct[i] - correct[1 if i == 0 else i - 1]))
            saturated = 100 * gap < SATURATION_MARGIN_PERCENT * count
        result["game"].update(
            alpha=game_alphas[i],
            grid_edge=edge,
            edge_saturated=saturated,
            selection_criterion="accuracy",
            inner_accuracy_by_alpha=dict(
                zip(map(str, game_alphas), (correct / count).tolist(), strict=True)
            ),
            n_tied_at_max_accuracy=len(tied),
        )
    if by_order:
        result["game"]["inner_criterion_by_alpha_by_sender_order"] = {
            order: dict(
                zip(map(str, game_alphas), (values / order_count[order]).tolist(), strict=True)
            )
            for order, values in order_logp.items()
        }
        if by_accuracy:
            result["game"]["inner_accuracy_by_alpha_by_sender_order"] = {
                order: dict(
                    zip(map(str, game_alphas), (values / order_count[order]).tolist(), strict=True)
                )
                for order, values in order_correct.items()
            }
        result["reconstruction"]["inner_criterion_by_alpha_by_sender_order"] = {
            order: dict(
                zip(
                    map(str, game_alphas),
                    np.sqrt(order_error[order] / order_folds[order]).tolist()
                    if order_folds[order]
                    else [None] * len(game_alphas),
                    strict=True,
                )
            )
            for order in order_logp
        }
    return result


def fit_predict(parts, train, alpha):
    predictions, penalties = [], []
    for x, y in parts:
        penalty = alpha * ridge.lambda_scale(x[train])
        model = ridge.ridge_fit(x[train], y[train], penalty)
        predictions.append(model.predict(x).to(y.dtype))
        penalties.append(penalty)
    return torch.cat(predictions, dim=1), penalties


def prepare_games(config, receiver, rows, seed, tokens, regimes=None):
    games = {}
    # An explicit regimes argument overrides config.regimes: the receiver control
    # needs the seen_pairs split even when that regime is not measured.
    selected = splits(config, seed) if regimes is not None else measured_splits(config, seed)
    for key, split in selected.items():
        if regimes is not None and key[0] not in regimes:
            continue
        partitions = axes(config, key, split)
        inner = []
        for train, tc, valid, vc in partitions:
            inner.append(
                (
                    ridge.pair_indices(train, tc, config.contexts, receiver.device),
                    game(config, receiver, rows, valid, vc, tokens),
                )
            )
        train = ridge.pair_indices(
            split.train_names, split.train_templates, config.contexts, receiver.device
        )
        games[key] = (
            train,
            inner,
            game(config, receiver, rows, split.test_names, split.test_templates, tokens),
        )
    return games


def measure_mean_only(receiver, targets, baseline, games, seed, output, config):
    results = {}
    for rl, y in targets.items():
        pools = defaultdict(list)
        rows = defaultdict(list)
        for (regime, fold), (train, _, outer) in games.items():
            mean = y[train].double().mean(0).to(y.dtype)
            logits = score(receiver, outer, rl, mean.expand(len(outer.ids), -1))
            pools[regime].append(logits)
            rows[regime].extend(outer.rows)
            write_rows(
                output,
                dict(seed=seed, receiver_block=rl, regime=regime, fold=fold),
                "mean_only",
                logits,
                outer.rows,
                config=config,
            )
        results[rl] = {}
        for regime, pool in pools.items():
            logits = torch.cat(pool)
            base = baseline[[2 * q.profile.id + q.object_index for q in rows[regime]]]
            stats = summary(logits, rows[regime], base, config=config)
            if regime.startswith("held_out_pairs_matched_"):
                stats["by_context_in_fit"] = context_in_fit_strata(
                    config, regime, logits, rows[regime], base
                )
            results[rl][regime] = stats
    return results


def measure_cell(
    receiver,
    items,
    bank,
    targets,
    baseline,
    games,
    donors,
    source,
    sl,
    rl,
    report,
    output,
    config,
):
    parts = components(source, sl, bank, targets[rl], config)
    results = {}
    metadata = dict(seed=report["seed"], source=source, sender_block=sl, receiver_block=rl)
    regimes = dict.fromkeys(key[0] for key in games)
    for regime in sorted(regimes, key=lambda r: {"seen_pairs": 0, "held_out_pairs": 1}.get(r, 2)):
        fitted_order = fit_order(config, regime)
        held_out_pairs = regime.startswith("held_out_pairs")
        single_order_fit = regime.startswith("held_out_pairs_fit_")
        matched_pairs = regime.startswith("held_out_pairs_matched_")
        context_holdout = regime in ("held_out_templates", "held_out_noun_pairs")
        seen_context_holdout = regime.startswith(("seen_pairs_fit_", "seen_pairs_matched_")) or (
            regime == "seen_pairs"
            and (
                config.noun_orders == "both"
                or config.sender_blocks is not None
                or config.fit_orders
                or config.context_holdout
                or config.mean_only_control
                or config.test_alpha_curve
            )
        )
        regime_parts = parts
        if source == "two_slot_positional" and fitted_order == "reversed":
            # Match receiver slots to the mention order used for fitting.
            regime_parts = [(parts[1][0], parts[0][1]), (parts[0][0], parts[1][1])]
        pool = defaultdict(list)
        curve = defaultdict(list)
        all_rows, selections = [], []
        swap_strata = defaultdict(list)
        for (name, f), (train, inner, outer) in games.items():
            if name != regime:
                continue
            selection = select_game_lambda(
                receiver, regime_parts, rl, inner, config.game_alphas, config=config
            )
            selected_alpha = selection["game"]["alpha"]
            vectors, penalties = fit_predict(regime_parts, train, selected_alpha)
            selections.append(dict(fold=f, penalties=penalties, **selection))
            ids = outer.ids.tolist()
            for condition, mapping in donors.items():
                donor_ids = [mapping[i] for i in ids]
                logits = score(receiver, outer, rl, vectors[donor_ids])
                pool[condition].append(logits)
                write_rows(
                    output,
                    dict(**metadata, regime=regime, fold=f),
                    condition,
                    logits,
                    outer.rows,
                    [i for i in donor_ids for _ in range(2)],
                    items,
                    config=config,
                )
            if config.test_alpha_curve and source == END:
                for alpha in config.game_alphas:
                    if alpha == selected_alpha:
                        logits = pool["intact"][-1]
                    else:
                        prediction, _ = fit_predict(regime_parts, train, alpha)
                        logits = score(receiver, outer, rl, prediction[outer.ids])
                    curve[alpha].append(logits)
            pool["no_message"].append(baseline[[2 * i + o for i in ids for o in range(2)]])
            if seen_context_holdout:
                swap_strata["out_of_sample"].extend(
                    range(len(all_rows), len(all_rows) + len(outer.rows))
                )
            elif held_out_pairs:
                for i, row in enumerate(outer.rows, start=len(all_rows)):
                    outside_fit = f == 3 or (
                        single_order_fit and sender_order(row.profile, config) != fitted_order
                    )
                    status = "out_of_sample" if outside_fit else "in_sample"
                    if matched_pairs:
                        if f == 3:
                            status = "offset_3"
                        elif row.profile.group not in matched_contexts(config, regime[-1]):
                            status = "context_not_in_fit"
                    swap_strata[status].append(i)
            all_rows.extend(outer.rows)
        pool = {k: torch.cat(v) for k, v in pool.items()}
        conditions = {
            k: summary(v, all_rows, pool["no_message"], config=config) for k, v in pool.items()
        }
        for condition in CONDITIONS:
            donor_follow(
                conditions[condition],
                pool[condition],
                all_rows,
                donors[condition],
                items,
                swapped=condition == "swapped",
                config=config,
            )
            if context_holdout and (
                condition == "swapped" or condition.startswith("single_change")
            ):
                conditions[condition]["donor_fit_status"] = "out_of_sample"
            elif condition.startswith("single_change"):
                if seen_context_holdout:
                    conditions[condition]["donor_fit_status"] = "out_of_sample"
                elif single_order_fit:
                    for order, stats in conditions[condition]["by_sender_order"].items():
                        stats["donor_fit_status"] = (
                            "in_sample" if order == fitted_order else "out_of_sample_other_order"
                        )
                elif matched_pairs:
                    conditions[condition]["donor_fit_status"] = "mixed_by_context"
                elif held_out_pairs:
                    conditions[condition]["donor_fit_status"] = "in_sample"
        if swap_strata:
            strata = {}
            for status, idx in swap_strata.items():
                rows = [all_rows[i] for i in idx]
                report_swaps = summary(
                    pool["swapped"][idx], rows, pool["no_message"][idx], config=config
                )
                donor_follow(
                    report_swaps,
                    pool["swapped"][idx],
                    rows,
                    donors["swapped"],
                    items,
                    swapped=True,
                    config=config,
                )
                report_swaps["n_pairs"] = len({r.profile.colours for r in rows})
                if matched_pairs:
                    report_swaps["contexts"] = sorted({r.profile.group for r in rows})
                strata[status] = report_swaps
            conditions["swapped"]["by_donor_fit_status"] = strata
        if matched_pairs:
            for condition, stats in conditions.items():
                stats["by_context_in_fit"] = context_in_fit_strata(
                    config,
                    regime,
                    pool[condition],
                    all_rows,
                    pool["no_message"],
                    mapping=donors.get(condition),
                    items=items,
                    swapped=condition == "swapped",
                )
        comparisons = {
            "intact_minus_" + k: paired_summary(pool["intact"], pool[k], all_rows)
            for k in ("deranged", "no_message")
        }
        comparisons["by_sender_order"] = {
            order: {
                "intact_minus_" + k: paired_summary(
                    pool["intact"][idx], pool[k][idx], [all_rows[i] for i in idx]
                )
                for k in ("deranged", "no_message")
            }
            for order, idx in order_indices(config, all_rows).items()
        }
        results[regime] = dict(
            fit_order=fitted_order,
            conditions=conditions,
            selections=selections,
            paired=comparisons,
        )
        if curve:
            summaries = {}
            for alpha, chunks in curve.items():
                logits = torch.cat(chunks)
                stats = summary(logits, all_rows, pool["no_message"], config=config)
                donor_follow(stats, logits, all_rows, donors["intact"], items, config=config)
                if matched_pairs:
                    stats["by_context_in_fit"] = context_in_fit_strata(
                        config,
                        regime,
                        logits,
                        all_rows,
                        pool["no_message"],
                        mapping=donors["intact"],
                        items=items,
                    )
                summaries[str(alpha)] = stats
            results[regime].update(intact_by_alpha=summaries, intact_by_alpha_note=ALPHA_CURVE_NOTE)
    return dict(**metadata, regimes=results)


def output_paths(config):
    return [
        Path(config.out),
        Path(config.rows_out),
        *(Path(f"{config.out}.seed-{s}.partial") for s in config.seeds),
    ]


def require_new_outputs(config):
    paths = output_paths(config)
    if len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError("Result, row and per-seed partial paths must be distinct")
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)


def receiver_control(receiver, targets, train, outer, baseline, output, seed, config):
    slots = targets.chunk(2, dim=1)
    vectors, _ = fit_predict([(slot, slot) for slot in slots], train, min(ridge.GAME_ALPHAS))
    logits = score(receiver, outer, 0, vectors[outer.ids])
    write_rows(
        output,
        dict(seed=seed, receiver_block=0, regime="seen_pairs"),
        "receiver_to_receiver",
        logits,
        outer.rows,
        config=config,
    )
    idx = [2 * row.profile.id + row.object_index for row in outer.rows]
    report = summary(logits, outer.rows, baseline[idx], config=config)
    report["alpha"] = min(ridge.GAME_ALPHAS)
    return report


def require_blocks_in_models(config, receiver, sender):
    for side, backend, blocks in (
        ("Sender", sender, config.sender_layers),
        ("Receiver", receiver, config.target_layers),
    ):
        count = len(backend.blocks)
        for block in blocks:
            if block >= count:
                raise ValueError(f"{side} block {block} out of range: the model has {count} blocks")


def model_record(path, revision, backend):
    # Same names and definitions as ridge_bridge. The id is the directory name
    # only: the record adds no local path.
    return dict(
        id=Path(os.path.abspath(path)).name,
        revision=revision,
        n_layers=len(backend.blocks),
        width=backend.model.get_input_embeddings().weight.shape[1],
    )


def checkpoint(config, report):
    write_partial(f"{config.out}.seed-{report['seed']}", report)


@torch.no_grad()
def run_compose_bridge(config, receiver, sender):
    config.validate()
    require_blocks_in_models(config, receiver, sender)
    require_new_outputs(config)
    plan = planned_forwards(config)
    recorded = asdict(config)
    # Options left at their default, and the keys they add, stay out of the output.
    new_options = False
    for name in ("selection_criterion", "matched_fit_size", "regimes"):
        if recorded[name] == getattr(Config, name):
            del recorded[name]
        else:
            new_options = True
    for name in ("open_blocks", "record_models"):
        if not recorded[name]:
            del recorded[name]
    measured = dict.fromkeys(key[0] for key in measured_splits(config, 0))
    result = dict(
        complete=False,
        **(dict(measured_regimes=list(measured)) if new_options else {}),
        config=recorded,
        game_alpha_grid=config.game_alphas,
        noun_orders=config.noun_orders,
        seed_dependence=SEED_DEPENDENCE,
        planned_forwards=plan,
        site_definitions=SITE_DEFINITIONS,
        reading_notes=[
            note.replace("S11 to R0", "first sender block to R0")
            if config.sender_blocks is not None
            else note
            for note in READING_NOTES
            if note != NOUN_PAIR_READING_NOTE or "noun_pair" in config.context_holdout
        ],
        outcome_guide=OUTCOME_GUIDE,
        code_sha256=twoobj.code_sha256(),
        colours=COLOURS,
        ordered_pair_index=[[COLOURS[a], COLOURS[b]] for a, b in PAIRS],
        sender_blocks=config.sender_layers,
        seen_pairs_two_slot_sender_block=config.sender_layers[0],
        receiver_blocks=config.target_layers,
        control_thresholds=dict(
            native_and_text_min=twoobj.CONTROL_THRESHOLD,
            carrier_accuracy_center=0.25,
            carrier_accuracy_tolerance=0.05,
            recorded_carrier_label_A_min=0.75,
            recorded_seen_pairs_min=SEEN_MIN,
            receiver_to_receiver_min=SELF_MIN,
        ),
        per_seed=[],
    )
    if config.model_provenance:
        result["tokenizer_sha256"] = dict(
            sender=sender.tokenizer_fingerprint,
            receiver=receiver.tokenizer_fingerprint,
        )
        result["models"] = dict(
            sender=model_record(config.sender, config.sender_rev, sender),
            receiver=model_record(config.receiver, config.receiver_rev, receiver),
        )
        # Filled from the no-message control of each seed; replaces the modal
        # label that the default note reports from an earlier run.
        result["no_message_modal_labels"] = {}
        result["reading_notes"][0] = result["reading_notes"][0].replace(
            "in compose_bridge_full the modal label was B.",
            "no_message_modal_labels holds the labels measured in this run.",
        )
    if config.selection_criterion == "accuracy":
        result["reading_notes"].append(ACCURACY_SELECTION_NOTE)
    items = profiles(config.contexts, base_contexts=config.base_contexts)
    if "per_seed_by_seed" in plan:
        result["reading_notes"].append(PLAN_BY_SEED_NOTE)
    if config.matched_fit_size:
        result["reading_notes"].append(MATCHED_FIT_NOTE)
        if not config.smoke:
            result["reading_notes"].append(MATCHED_COUNTS_NOTE)
        if config.fit_orders:
            note = HALF_FIT_SMOKE_NOTE if config.smoke else HALF_FIT_NOTE
            result["reading_notes"].append(note)
        # Profile ids below config.contexts are the contexts of the first colour pair.
        result["matched_fit_assignment"] = {
            tag: [
                dict(
                    base_context=base,
                    nouns=items[base].nouns,
                    template=items[base].template,
                    order=sender_order(items[context], config),
                    context=context,
                )
                for base, context in enumerate(matched_contexts(config, tag))
            ]
            for tag in MATCHED_ASSIGNMENTS
        }
    tokens = token_ids(sender), token_ids(receiver)
    count = 0

    def counted(*_args):
        nonlocal count
        count += 1

    def verify(actual, expected):
        if actual != expected:
            raise RuntimeError(f"Batched forward count {actual}, expected {expected}")

    with ExitStack() as stack:
        with Path(config.out).open("x", encoding="utf-8") as out:
            out.write(json.dumps(result) + "\n")
        output = stack.enter_context(gzip.open(config.rows_out, "xt", encoding="utf-8"))
        for path in output_paths(config)[2:]:
            path.touch(exist_ok=False)
        for backend in (sender, receiver):
            stack.callback(backend.model.register_forward_pre_hook(counted).remove)
        states = {}
        # Complete every seed's text and native preflight before fitting.
        for seed in config.seeds:
            rows = queries(items, seed)
            report = dict(
                seed=seed,
                complete=False,
                cells=[],
                planned_forwards=plan_for_seed(plan, seed)["per_seed"],
                batched_forwards_by_phase={},
                splits=[
                    dict(
                        regime=k,
                        fold=f,
                        **asdict(s),
                        **(dict(measured=k in measured) if new_options else {}),
                    )
                    for (k, f), s in splits(config, seed).items()
                ],
            )
            if "seen_pairs" not in measured:
                report["seen_pairs_two_slot_at_least_0_80"] = None
            result["per_seed"].append(report)
            start = count
            try:
                states[seed] = preflight(config, receiver, sender, rows, tokens, output, report)
                verify(count - start, plan_for_seed(plan, seed)["preflight"])
                if config.model_provenance:
                    result["no_message_modal_labels"][str(seed)] = [
                        {
                            key: q[key]
                            for key in (
                                "object_index",
                                "modal_label",
                                "modal_label_share",
                                "modal_label_tied",
                            )
                        }
                        for q in report["controls"]["no_message"]["per_query"]
                    ]
            except Exception as exc:
                report["abort_reason"] = str(exc)
                raise
            finally:
                report["batched_forwards"] = count - start
                report["batched_forwards_by_phase"]["preflight"] = count - start
                checkpoint(config, report)
        # Gate all seeds on the receiver fit, then record cross-model transfer for
        # all seeds before spending forwards on the held-out matrix.
        for phase in ("receiver", "seen", "matrix"):
            if phase == "seen" and "seen_pairs" not in measured:
                continue
            for report in result["per_seed"]:
                seed = report["seed"]
                expected_forwards = plan_for_seed(plan, seed)
                curve_per_cell = expected_forwards["test_alpha_curve"] // (
                    len(config.sender_layers) * len(config.target_layers)
                )
                bank, targets, baseline = states[seed]
                start, previous = count, report["batched_forwards"]
                try:
                    regimes = ("seen_pairs",) if phase != "matrix" else None
                    games = prepare_games(
                        config, receiver, queries(items, seed), seed, tokens[1], regimes
                    )
                    if phase == "receiver":
                        train, _, outer = games["seen_pairs", 0]
                        control = receiver_control(
                            receiver, targets[0], train, outer, baseline, output, seed, config
                        )
                        report["controls"]["receiver_to_receiver"] = control
                        verify(count - start, expected_forwards["receiver_to_receiver"])
                        if any(q["accuracy"] < SELF_MIN for q in control["per_query"]):
                            raise RuntimeError("Blocking receiver_to_receiver known-good failed")
                        continue
                    mean_controls = {}
                    if phase == "matrix" and config.mean_only_control:
                        mean_controls = measure_mean_only(
                            receiver, targets, baseline, games, seed, output, config
                        )
                        verify(count - start, expected_forwards["mean_only"])
                    donors = donor_maps(config, seed)
                    cells = product(config.sources, config.sender_layers, config.target_layers)
                    for source, sl, rl in cells:
                        first = (source, sl, rl) == ("two_slot", config.sender_layers[0], 0)
                        if phase == "seen" and not first:
                            continue
                        selected = games
                        if first and phase == "matrix":
                            selected = {k: v for k, v in games.items() if k[0] != "seen_pairs"}
                        cell_start = count
                        cell = measure_cell(
                            receiver,
                            items,
                            bank,
                            targets,
                            baseline,
                            selected,
                            donors,
                            source,
                            sl,
                            rl,
                            report,
                            output,
                            config,
                        )
                        if phase == "matrix":
                            expected = expected_forwards["per_cell"] - (
                                expected_forwards["seen_fold"] if first else 0
                            )
                            if source == END:
                                expected += curve_per_cell
                            verify(count - cell_start, expected)
                        if first and phase == "matrix" and "seen_pairs" in measured:
                            report["cells"][0]["regimes"].update(cell["regimes"])
                            cell = report["cells"][0]
                        else:
                            report["cells"].append(cell)
                        if mean_controls:
                            for regime, stats in cell["regimes"].items():
                                stats["conditions"]["mean_only"] = mean_controls[rl][regime]
                        if phase == "seen":
                            intact = cell["regimes"]["seen_pairs"]["conditions"]["intact"]
                            report["seen_pairs_two_slot_at_least_0_80"] = [
                                q["accuracy"] >= SEEN_MIN for q in intact["per_query"]
                            ]
                            verify(count - start, expected_forwards["seen_fold"])
                        output.flush()
                        report["batched_forwards"] = previous + count - start
                        checkpoint(config, report)
                    if phase == "matrix":
                        verify(count - start, expected_forwards["matrix"])
                        verify(previous + count - start, expected_forwards["per_seed"])
                        report["complete"] = True
                        del states[seed]
                except Exception as exc:
                    report["abort_reason"] = str(exc)
                    raise
                finally:
                    report["batched_forwards"] = previous + count - start
                    report["batched_forwards_by_phase"][phase] = count - start
                    checkpoint(config, report)
        verify(count, plan["total"])
        output.close()
        result.update(complete=True, batched_forwards=count)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=Path(config.out).parent, delete=False
        ) as pending:
            path = Path(pending.name)
            stack.callback(path.unlink, missing_ok=True)
            json.dump(result, pending, allow_nan=False, indent=2)
            pending.write("\n")
        path.replace(config.out)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sender", "sender-rev", "receiver", "receiver-rev", "out", "rows-out"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--batch-size", type=int, default=88)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--game-alphas", type=float, nargs="+", default=ridge.GAME_ALPHAS)
    parser.add_argument("--noun-orders", choices=("fixed", "both"), default="fixed")
    parser.add_argument("--receiver-blocks", type=int, nargs="+")
    parser.add_argument("--sender-blocks", type=int, nargs="+")
    parser.add_argument("--fit-orders", choices=("forward", "reversed"), nargs="+", default=())
    parser.add_argument(
        "--context-holdout", choices=("template", "noun_pair"), nargs="+", default=()
    )
    parser.add_argument("--mean-only-control", action="store_true")
    parser.add_argument("--test-alpha-curve", action="store_true")
    parser.add_argument("--selection-criterion", choices=("logp", "accuracy"), default="logp")
    parser.add_argument("--matched-fit-size", action="store_true")
    parser.add_argument("--regimes", nargs="+")
    parser.add_argument("--open-blocks", action="store_true")
    parser.add_argument("--record-models", action="store_true")
    args = vars(parser.parse_args(argv))
    args["seeds"] = tuple(args["seeds"] or ((0,) if args["smoke"] else range(5)))
    args["game_alphas"] = tuple(sorted(args["game_alphas"]))
    for name in ("receiver_blocks", "sender_blocks", "fit_orders", "context_holdout", "regimes"):
        if args[name] is not None:
            args[name] = tuple(args[name])
    config = Config(**args)
    config.validate()
    return config


def main(argv=None):
    config = parse_args(argv)
    require_new_outputs(config)
    planned_forwards(config)
    receiver = twoobj.TwoObjBackend(config.receiver, config.receiver_rev, config.device)
    sender = twoobj.TwoObjBackend(config.sender, config.sender_rev, config.device)
    run_compose_bridge(config, receiver, sender)


if __name__ == "__main__":
    main()
