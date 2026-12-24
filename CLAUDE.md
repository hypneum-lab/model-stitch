# model-stitch

Maps between the hidden states of two frozen language models, and
whether the receiver uses the message. Exploratory pilot of Hypneum Lab,
extracted from nerve-wml (`docs/provenance/commit-map.tsv`).

## Commands

```bash
uv sync --locked --extra dev
uv run python -m pytest
uv run ruff check .
```

## Rules

- Exploratory as long as no protocol is frozen.
- Every number in a note comes from a `cells*.json` file derived by a
  `make_cells*.py` script with a recount.
- Never modify a file of `experiments/latent_bridge_zo/` already
  referenced by a `code_sha256` without a new run.
- Compute on macM1 or on the GPU host, never on the laptop.
- Dependencies: `uv.lock` is the baseline; a version bump is a pull request
  reviewed line by line by the PI, never an automatic update.
- Draft pull requests only; the PI merges.
- Commits: subject <= 50 characters, body <= 72 per line, no AI
  attribution.
