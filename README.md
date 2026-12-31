# model-stitch

Swap the colours of two objects in the sender's message. Ask the
receiver the same two questions again. Did it swap both answers?

Model-stitch maps hidden states between two frozen language models.
The two questions let us check whether a colour follows its object
when the sender names the other object first.

![Two-object task · Read the values / Bind the roles. Does the answer follow the right object when the order changes?](docs/assets/hypneum-overview.svg)

[Which target goes with each question?](docs/hypneum-agent-handoff-2026-12-27.md)

## Status

The [exploratory results](docs/prereg/latent-bridge-zo/results-2026-12-20.md)
cover a Qwen pair and a Granite pair. Sections 2s and 2t introduce
Granite. Query seeds can share sender states and fitted maps, so repeated
scores need to be interpreted within each protocol. This pilot has no
confirmatory freeze.

### Granite D1 · 28 December 2026

The [double holdout study](studies/granite_double/README.md) excluded
both orientations of the colour pair and held out a template. Both
single-state messages fell below the discrimination threshold. The
experiment leaves the choice of message site open.

## Reading the two-object task

Start with the intact message, then try silence and the swapped donor.
Score all three against the original answers. To check whether the
receiver followed the swap, score it again against the donor's answers.
Keep the two answers for each scene together. Two good averages can
come from different scenes.

In section 2t, the aligned two-slot control supplies the correspondence.
The positional control tests sensitivity to mention order. The report
limits interpretation of the held-out noun pairs to the forward order.
Block, penalty and fit size also vary together.

See the [Granite composition cells](docs/superpowers/research/2026-12-20-latent-bridge-zo/cells-compose-granite.json)
and their [derivation](docs/superpowers/research/2026-12-20-latent-bridge-zo/make_cells22.py)
for the per-query counts and the fields copied from the original summary.

## Where to read

- [`framing-2026-12-18.md`](docs/prereg/latent-bridge-zo/framing-2026-12-18.md):
  the framing note. It is not a preregistration.
- [`results-2026-12-20.md`](docs/prereg/latent-bridge-zo/results-2026-12-20.md):
  exploratory read-outs. Each number is a cell of a `cells*.json` file
  in `docs/superpowers/research/2026-12-20-latent-bridge-zo/`.
- [Fixed-question donor check](docs/prereg/latent-bridge-zo/donor-audit-2026-12-26.md)
  compares source following with intact accuracy and reports missing choices.

The [research handoff](docs/hypneum-agent-handoff-2026-12-27.md)
maps the two Granite tasks to their respective derivations.

## Layout

- `experiments/latent_bridge_zo/`: experiment code.
- `tests/`: tests.
- `docs/`: notes, derived cells, provenance.

## Running the tests

```bash
uv sync --locked --extra dev
uv run python -m pytest
uv run ruff check .
```

## Provenance

Extracted on 2026-12-24 from `hypneum-lab/nerve-wml`, branch
`docs/latent-bridge-zo` (pull request #138, head `0909d99`), with
`git filter-repo`. File paths and contents are unchanged. Commit
identifiers have changed; the correspondence is in
[`docs/provenance/commit-map.tsv`](docs/provenance/commit-map.tsv). One
commit message was corrected.

The pilot was named `latent-bridge-zo`, "zo" standing for zeroth-order
optimisation, which no longer describes the code. The directory and
package names keep it: the cells files record the sha256 of the code,
and the notes cite these paths, so neither was touched.

## Environment of the runs

Read from the virtual environment of the host that ran the pilot, one
RTX 4090 host:

| Package | Version |
|---|---|
| Python | 3.12.3 |
| torch | 2.16.0 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| scikit-learn | 1.10.0 |
| transformers | 5.27.1 |
| tokenizers | 0.23.3 |
| safetensors | 0.8.0 |

`pyproject.toml` takes these as lower bounds. `uv.lock` pins the resolved
versions with their hashes. Packages read from that host are constrained to
its versions; the NVIDIA, CUDA and triton wheels are resolved from torch's
metadata. The development tools were not on that host and are held at the
versions of the nerve-wml lock file.

## References to other repositories

Some references in the notes and tests point outside this repository:

- `docs/prereg/n10d/protocol.md` is in `hypneum-lab/nerve-wml`.
- `src/bouba_sens/nerve.py` is in `hypneum-lab/bouba_sens`.
- `library:references/notes/...` are reading notes of a private library of
  the lab; they are not in this repository.
- Commit identifiers cited in the tests and in this file are those of
  nerve-wml;
  [`docs/provenance/commit-map.tsv`](docs/provenance/commit-map.tsv) gives
  the corresponding ones here.

## Raw files

Raw result files are not in the repository. The cells files record the
sha256 of their raw inputs.

## LLM assistance

Code written by Codex from briefs, reviewed by Claude Opus; some
derivation scripts (among them `make_cells14.py` to `make_cells16.py`)
and the repository scaffold by Claude Sonnet; notes drafted with Claude
and checked by Claude Opus review passes; no second human reader yet.

## Licence

MIT, see [`LICENSE`](LICENSE).
## Agent handoff

See [research handoff](docs/hypneum-agent-handoff-2026-12-27.md) for a concise guide to reciprocal-reader qualification and the limits of the current exploratory pilot.
