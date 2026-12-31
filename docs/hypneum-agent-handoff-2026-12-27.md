# Research handoff for Model-stitch agents

This note is an orientation aid. The repository README remains the source for the current pilot status and provenance. The framing and score notes under `docs/prereg/latent-bridge-zo/` are exploratory material, not a registered or frozen protocol.

## Research question and next checks

The project asks whether a receiver uses the assignments carried by a message, beyond recovering the set of items or a cue that identifies the answer. Keep three questions separate: whether information is present in a representation, whether a decoder can recover it when given the relevant position, and whether the receiver uses the message under a held-out exchange.

For follow-up work, keep complete exchanges as the evaluation unit. Reserve names, orderings, pairings, and receivers before model selection. Compare reciprocal assignments, targeted content swaps, and controls that preserve the available item set while changing the relation. Record answer-level outcomes alongside the all-required-answers group criterion. A high marginal answer rate alone does not establish reciprocal use or recomposition.

## Follow-up on 28 December 2026

[Granite D1](../studies/granite_double/README.md) held out both directions of the colour pair and a template. A group required eight correct answers. Both single-state conditions reached the floor under that rule. Keep this comparison separate from section 2t, where the aligned two-slot control supplies the role correspondence. The source code is available here. The original acquisition logs remain private.

## Starting points

- `docs/prereg/latent-bridge-zo/framing-2026-12-18.md` for the motivating distinction and scope.
- `docs/prereg/latent-bridge-zo/results-2026-12-20.md` and the referenced research-cell files for the pilot's provenance and limits.
- `experiments/latent_bridge_zo/` and `tests/` for the implementation and its existing checks.

## Claim discipline

Treat a message-level association as evidence of use only when the receiver succeeds on reserved, reciprocal exchanges and fails the matched interventions that remove the relevant relation. Distinguish exploratory reader fitting from a held-out reader qualification. Do not generalize a result from one model pair, host, or source-state family to model communication generally. Any new threshold, reader, or test family needs an explicit protocol update before it informs a confirmatory claim.

## Locating the Granite evidence · 2026-12-28

The [fixed-question donor audit](prereg/latent-bridge-zo/donor-audit-2026-12-26.md)
uses `donor_panel.py`. In the [results](prereg/latent-bridge-zo/results-2026-12-20.md),
section 2s documents the names game and the earlier revision of
`make_cells21.py`. The additional checks described there used constructed inputs.

Section 2t documents a separate [composition table](superpowers/research/2026-12-20-latent-bridge-zo/cells-compose-granite.json)
and its [derivation](superpowers/research/2026-12-20-latent-bridge-zo/make_cells22.py).
Read `per_seed` by question and `per_seed_sender_order` for pooled counts.
For reversed sender order, reverse the two canonical question indices
when reporting positions by mention. Keep the original target when
comparing intact and colour-swapped donors. Checking whether the answer
follows the donor uses a different target. A marginal gain on both
questions does not identify which scenes were answered correctly twice.

## Reading guide · 2026-12-28

```mermaid
flowchart TD
    A["Keep receiver questions fixed"] --> B["Swap donor colours"]
    A --> C["Reverse mention order"]
    B --> D["Track both original targets"]
    C --> E["Check each object separately"]
```

[Back to the README](../README.md) · [Logo (SVG)](assets/hypneum-logo.svg)
