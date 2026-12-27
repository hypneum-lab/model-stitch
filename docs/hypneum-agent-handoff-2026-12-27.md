# Research handoff for Model-stitch agents

This note is an orientation aid. The repository README remains the source for the current pilot status and provenance. The framing and score notes under `docs/prereg/latent-bridge-zo/` are exploratory material, not a registered or frozen protocol.

## Research question and next checks

The project asks whether a receiver uses the assignments carried by a message, beyond recovering the set of items or a cue that identifies the answer. Keep three questions separate: whether information is present in a representation, whether a decoder can recover it when given the relevant position, and whether the receiver uses the message under a held-out exchange.

For follow-up work, keep complete exchanges as the evaluation unit. Reserve names, orderings, pairings, and receivers before model selection. Compare reciprocal assignments, targeted content swaps, and controls that preserve the available item set while changing the relation. Record answer-level outcomes alongside the all-required-answers group criterion. A high marginal answer rate alone does not establish reciprocal use or recomposition.

## Starting points

- `docs/prereg/latent-bridge-zo/framing-2026-12-18.md` for the motivating distinction and scope.
- `docs/prereg/latent-bridge-zo/results-2026-12-20.md` and the referenced research-cell files for the pilot's provenance and limits.
- `experiments/latent_bridge_zo/` and `tests/` for the implementation and its existing checks.

## Claim discipline

Treat a message-level association as evidence of use only when the receiver succeeds on reserved, reciprocal exchanges and fails the matched interventions that remove the relevant relation. Distinguish exploratory reader fitting from a held-out reader qualification. Do not generalize a result from one model pair, host, or source-state family to model communication generally. Any new threshold, reader, or test family needs an explicit protocol update before it informs a confirmatory claim.

The [fixed-question donor audit](prereg/latent-bridge-zo/donor-audit-2026-12-26.md)
uses `donor_panel.py`. The [Granite result](prereg/latent-bridge-zo/results-2026-12-20.md)
records the earlier revision of `make_cells21.py`. The later checks have only
been exercised on synthetic inputs.
