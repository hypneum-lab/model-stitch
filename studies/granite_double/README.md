# Granite D1 · double holdout

This experimental directory keeps the D1 study separate from the historical
implementation in `experiments/latent_bridge_zo`. No model weights, trial
archives or service configuration belong in this checkout.

## What the comparison established

Both orientations of the test colour pair were excluded from fitting
in every stratum. The primary condition also held out the template
while keeping the names familiar. A group passed only when all eight
answers were correct across both orientations, mention orders and
questions. The two presentations reuse the same groups.

At the chosen layer and penalty, both single-state messages reached
the floor of the decision rule. The observed direction cannot establish
a better site or equivalence. The aligned two-slot control supplies the
role mapping during fitting and evaluation. It tests assisted transfer.
Where names are held out, the arbitrary canonical order adds ambiguity
even when the template is familiar.

The compact record is held in the private review under
`verification/granite-double-20261228/results/`. Start with
`cells-release.json` for the joint rule, `details.md` for the question,
order and donor breakdown, and `cells-appendix.json` for the recount.
The role breakdown and overlap between presentations are retrospective.

## Which version to reproduce

- The private source snapshot for acquisition and the initial scorers is
  `74c86b362aa7d20306c163744dddba500c8856b0`. Use the original files from
  that revision when checking the acquisition manifest. The subsequent
  formatting pass changes source file digests. It also adds a separate
  release check for model provenance, ties, control strata and the joint
  decision.
- For inference the overlay consisted of `design.py`, `granite_double.py`
  and `test_double.py` next to the unmodified package files from
  `944c8d797620f75618141c9265a4f833d03dbede`. It did not use the branch
  tip's implementation. GPU acquisition used the existing offline launcher,
  file manifest and lock. Do not rerun it to inspect the results.
- The French review directory `verification/granite-double-20261228`
  holds the protocol, compact results, provenance and host-specific wrappers.
  It records the operational decisions and scope. No dependencies were added
  to the package or its lockfile.

## Reproduce the checks

On an authorized compute host, in a fresh directory, copy the analysis
files, design and manifests. The model-free steps below use the standard
library. The acquisition tests require the pinned ML environment and the
overlay layout described above.

```sh
python3.14 -B audit_design.py --self-test
python3.14 -B audit_design.py design.json
bash qualify.sh
```

The fixture created by `qualify.sh` forces a particular role reversal.
It is intentionally artificial. Keep its file names and logs separate from
the model results. The acquisition-only integration command, from the
overlay root, is `python -B -m unittest -v experiments.latent_bridge_zo.test_double`.

For real archives, the private host wrapper invokes the following passes
for each seed, then the joint check. Use fresh output names. The original
raw input is required to verify all digests.

```sh
for seed in 28101 28102; do
    rows="rows-$seed.jsonl.gz"
    python3.14 -B make_cells_double.py design.json "$rows" "cells-$seed.json"
    python3.14 -B make_cells_twins.py "$rows" > "cells-twins-$seed.json"
    python3.14 -B make_cells_sanity.py design.json "$rows" > "cells-sanity-$seed.json"
    python3.14 -B recount.py "$rows" > "recount-$seed.json"
done
python3.14 -B make_cells_result.py > cells-result.json
python3.14 -B make_cells_release.py > cells-release.json
```

Use the release decision only after all commands exit successfully. The
single-layout directions are diagnostics. They can never substitute for the
joint rule. A failure at any stage suspends the conclusion. The two layouts
vary distractors, donors and questions over one finite, shared set of cases.
They provide no independent training replications.
