#!/usr/bin/env bash
# Reproduce the canonical manuscript results from the shipped traces.
#
# Usage:
#   bash run_all.sh [--perm 100] [--force-unpack] [--with-cnn] [--include-legacy] [--with-external-traces]
#
# Notes:
#   * Default outputs go to results/ (or $QUIC_CT_WS/results if QUIC_CT_WS is set),
#     and manuscript table CSVs + verification report go to results/tables/.
#   * Three scripts needing raw traces that are not shipped (canonical_sessions.py,
#     canonical_crossbatch.py, canonical_volume_shift.py -> Table 13) are skipped
#     unless --with-external-traces is passed and their traces/ directories exist.
#     Their committed result JSONs are already in results/ and are used for Table 13.
#   * canonical_cnn.py (requires torch) is skipped unless --with-cnn is passed;
#     results/canonical_cnn.json is already shipped.
#   * repro_extras.py is an earlier non-canonical pipeline (unrounded features,
#     includes the 2% lossy condition in leaked N=10) and is only run when
#     --include-legacy is passed.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PERM=100
FORCE_UNPACK=0
WITH_CNN=0
INCLUDE_LEGACY=0
WITH_EXT_TRACES=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --perm) PERM="$2"; shift 2 ;;
    --force-unpack) FORCE_UNPACK=1; shift ;;
    --with-cnn) WITH_CNN=1; shift ;;
    --include-legacy) INCLUDE_LEGACY=1; shift ;;
    --with-external-traces) WITH_EXT_TRACES=1; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

PY="${PYTHON:-python3}"
WS="${QUIC_CT_WS:-$ROOT}"
mkdir -p "$WS/results"

echo "=== [1/3] Unpacking trace archives ==="
if [[ "$FORCE_UNPACK" -eq 1 ]]; then
  "$PY" code/unpack_traces.py --force
else
  "$PY" code/unpack_traces.py
fi

echo "=== [2/3] Running canonical analyses on shipped traces ==="
"$PY" code/canonical_pipeline.py
"$PY" code/canonical_window.py
"$PY" code/canonical_probe_budget.py
"$PY" code/make_fillable_numbers.py
"$PY" code/make_truncation_table.py
"$PY" code/measure_class_bytes.py
"$PY" code/canonical_tables.py
"$PY" code/canonical_adapt.py
"$PY" code/canonical_adapt_pairs.py
"$PY" code/canonical_c1.py
"$PY" code/canonical_c1_cvsafe.py
"$PY" code/canonical_ci.py
"$PY" code/canonical_lossy.py --out "$WS/results/canonical_lossy.json"
"$PY" code/canonical_grouped.py
"$PY" code/canonical_grouped_second.py

"$PY" code/perclass_ci.py "$WS/data/controlled" --out "$WS/results/perclass_ci.json"

"$PY" code/netem/compare_netem.py \
  --base "$WS/data/netem/base" \
  --delay "$WS/data/netem/d5:5" "$WS/data/netem/d10:10" "$WS/data/netem/d20:20" "$WS/data/netem/d30:30" \
  --json "$WS/results/results_netem.json"

"$PY" code/compute_table_extras.py --ws "$WS" --perm "$PERM" --out "$WS/results/table_extras.json"

if [[ "$WITH_CNN" -eq 1 ]]; then
  echo "Running canonical_cnn.py (requires torch)..."
  "$PY" code/canonical_cnn.py
else
  echo "[skip] canonical_cnn.py (pass --with-cnn with torch installed; canonical_cnn.json is shipped)"
fi

if [[ "$INCLUDE_LEGACY" -eq 1 ]]; then
  echo "Running legacy repro_extras.py (--perm $PERM)..."
  DATA_LEAKED="$WS/data/leaked" DATA_CONTROLLED="$WS/data/controlled" "$PY" code/repro_extras.py --perm "$PERM"
else
  echo "[skip] repro_extras.py (legacy non-canonical pipeline; pass --include-legacy to run)"
fi

echo "--- Session-transfer / volume-shift scripts ---"
if [[ "$WITH_EXT_TRACES" -eq 1 ]]; then
  for s in canonical_sessions canonical_crossbatch canonical_volume_shift; do
    echo "Running $s.py..."
    "$PY" "code/$s.py"
  done
else
  echo "[skip] canonical_sessions.py, canonical_crossbatch.py, canonical_volume_shift.py"
  echo "       (raw traces for batch2/batch3/scale05/scale20 are not shipped; committed JSONs are used)"
fi

echo "=== [3/3] Exporting manuscript table CSVs and verification report ==="
"$PY" code/export_manuscript_tables.py --results-dir "$WS/results" --out-dir "$WS/results/tables"
echo "All done. Table CSVs are in $WS/results/tables/."
