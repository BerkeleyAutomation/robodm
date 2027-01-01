#!/usr/bin/env bash
# Convert RLDS shards with the authors' ICRA converter, then measure sizes and check the content.
set -eo pipefail
DATASET=${DATASET:-berkeley_cable_routing}
STEP=${STEP:-64}
MAX_SHARDS=${MAX_SHARDS:-64}
ICRA=/opt/icra/venv/bin/python
export PYTHONPATH=/opt/icra/src
HERE=$(cd "$(dirname "$0")" && pwd)
python "$HERE/fetch_data.py" "$WORK/rlds" "$DATASET" "$STEP" "$MAX_SHARDS"
cd "$WORK"
for mode in ffv1 ffv1rgb vla; do
    rm -rf "${WORK:?}/$mode/$DATASET"
    start=$(date +%s)
    $ICRA "$HERE/check.py" convert "$WORK" "$DATASET" "$mode" > "$WORK/convert_${mode}_$DATASET.log" 2>&1
    grep "^converted" "$WORK/convert_${mode}_$DATASET.log"
    echo "[time] $DATASET $mode conversion: $(($(date +%s) - start)) s"
done
$ICRA "$HERE/check.py" hdf5 "$WORK" "$DATASET"
$ICRA "$HERE/check.py" evaluate "$WORK" "$DATASET"
if [ "${HEAD:-1}" = 1 ]; then
    # the current package (not a criterion)
    PYTHONPATH= python "$HERE/check.py" head "$WORK" "$DATASET" 2> "$WORK/head_$DATASET.log"
fi
