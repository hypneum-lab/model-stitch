#!/bin/bash
# Run only with synthetic controls in the analysis root.
set -euo pipefail
umask 077
if ! test -s synthetic.jsonl.gz; then
    python3.14 -B synthetic_rows.py design.json
fi
python3.14 -B make_cells_double.py design.json synthetic.jsonl.gz fixture-cells.json
python3.14 -B make_cells_sanity.py design.json synthetic.jsonl.gz >fixture-sanity.json
python3.14 -B make_cells_twins.py synthetic.jsonl.gz >fixture-twins.json
python3.14 -B recount.py synthetic.jsonl.gz >fixture-recount.json
python3.14 -B -m unittest -v test_result
