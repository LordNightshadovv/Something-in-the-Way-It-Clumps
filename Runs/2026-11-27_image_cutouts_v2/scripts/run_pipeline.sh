#!/bin/bash
# Run the stages of the full image-cutout build in order, one at a time (never in parallel).
# usage: run_pipeline.sh <stage> ...   with CACHE (tile-validity cache dir) and SCRATCH (temp dir) set, WORKERS <= 4.
# Stages: extract compare arrays splits catalogue normalization checks determinism tests sheets provenance
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
PY=${PY:-/Users/vold/opt/anaconda3/bin/python}
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
S="$R/scripts"
WORKERS=${WORKERS:-4}
: "${CACHE:?set CACHE}"
: "${SCRATCH:?set SCRATCH}"
for stage in "$@"; do
  echo "=== stage: $stage  $(date '+%F %T')"
  case "$stage" in
    extract)       $PY "$S/build_cutouts_v2.py" --cache-dir "$CACHE" --workers "$WORKERS" ;;
    compare)       $PY "$S/compare_prior.py" ;;
    arrays)        $PY "$S/build_arrays.py" --workers "$WORKERS" ;;
    splits)        $PY "$S/build_splits_v2.py" ;;
    catalogue)     $PY "$S/build_catalogue_inputs.py" --work-dir "$SCRATCH/catalogue" ;;
    normalization) $PY "$S/fit_normalization.py" ;;
    checks)        $PY "$S/run_checks_v2.py" --cache-dir "$CACHE" --workers "$WORKERS" ;;
    determinism)   $PY "$S/determinism_check.py" --cache-dir "$CACHE" --scratch "$SCRATCH" --workers 3 ;;
    tests)         CUTOUTS_V2_CACHE_DIR="$CACHE" $PY -m pytest -p no:cacheprovider --basetemp="$SCRATCH/pytest" "$R/tests" 2>&1 | tee "$R/outputs/tests.log" ;;
    sheets)        $PY "$S/make_sheets_v2.py" ;;
    provenance)    $PY "$S/make_provenance_v2.py" --cache-dir "$CACHE" ;;
    *) echo "unknown stage $stage"; exit 2 ;;
  esac
done
