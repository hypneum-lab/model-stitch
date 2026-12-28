#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ulimit -c 0
umask 077
shopt -s nullglob
root="$PWD"
d=$(cd "$(dirname "$0")" && pwd)
test ! -e "$d/launch.rc"
trap 'rc=$?; echo "exit=$rc"; date -u; printf "%s\n" "$rc" > "$d/launch.rc"' EXIT
date -u
exec 9<queue21.lock
flock -n 9 || exit 91
sha256sum -c - <<'SUM'
48de75ee16d753926a7d633daf56e3f69e75f88e871d1e47cd780dfbb6d8a05c  code18.sha256
7f5965c78f1d939898f95242f2ac1b3aa902741248b0bbb750b5e4513611e572  lbz-run2.sh
c1c1ed1d11bd05144b053cc85712ae55715a1176dba14e5291177c69f00f9dde  models-granite-pair.manifest
SUM
export LBZ_CODE="$d/code" LBZ_MODELS="$root/models-granite-pair"
export LBZ_MANIFEST="$root/models-granite-pair.manifest"
LBZ_RECEIVER_FILES=$(awk -F'\t' '$1=="receiver"{n++} END{print n}' "$LBZ_MANIFEST")
LBZ_SENDER_FILES=$(awk -F'\t' '$1=="sender"{n++} END{print n}' "$LBZ_MANIFEST")
export LBZ_RECEIVER_FILES LBZ_SENDER_FILES
for seed in 28101 28102; do
    tag="d1-$seed"
    rows="$d/rows-$seed.jsonl.gz"
    test ! -e "$rows" && test ! -e "$d/run-$seed.json" || exit 93
    if compgen -G "results/granite_double-$tag-*" >/dev/null; then exit 93; fi
    test ! -e "$d/STOP" && test ! -e STOP && test ! -e .STOP || exit 92
    (cd "$d" && sha256sum --strict -c manifest.sha256)
    (cd "$LBZ_CODE" && sha256sum --strict --quiet -c "$root/code18.sha256")
    for py in granite_double.py design.py test_double.py; do
        cmp "$d/$py" "$LBZ_CODE/experiments/latent_bridge_zo/$py"
    done
    test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 18000
    ./lbz-run2.sh run "$tag" granite_double yes --seeds "$seed" \
        --design "$d/results/design.json" --rows-out "$rows"
    gzip -t "$rows"
    results=(results/granite_double-"$tag"-*.json)
    test "${#results[@]}" -eq 1
    cp "${results[0]}" "$d/run-$seed.json"
    cp "${results[0]%.json}.gpu" "$d/run-$seed.gpu"
    (cd "$d" && sha256sum "rows-$seed.jsonl.gz" "run-$seed.json" "run-$seed.gpu" > "done-$seed.sha256")
    date -u
done
