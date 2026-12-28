# Granite D1 · double holdout

This experimental directory keeps the D1 study separate from the historical
implementation in `experiments/latent_bridge_zo`. No model weights, trial
archives or service configuration belong in this checkout.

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
