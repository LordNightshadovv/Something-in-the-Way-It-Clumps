#!/usr/bin/env bash
# One-shot scoring run of the round-2 / round-3 test plan.  Documents the exact command sequence; every python step refuses test mode on its own
# (ts_common.start: committed non-DRAFT plan, --authorised-plan-sha == SHA-256 of the plan file, fresh output directory, lock file).
#
#   ./run_test.sh dry  [WORKDIR]               dry run on the VALIDATION partition (reproduces the frozen validation results; nothing held-out is touched)
#   ./run_test.sh test <PLAN_SHA256> [WORKDIR] the real run.  NOT AUTHORISED YET.  Needs the plan committed, status without DRAFT, and the user's go-ahead.
#
# Layout: <WORKDIR>/{export,receipt.json,freeze_verification.json,s3_image,s4_build,s4_catalogue_mac,s4_catalogue_pt10,s5_metrics}  on the Mac; pt10 root PT10_ROOT
# (relative to pt10's home) is a repository-shaped copy (Runs/2026-11-30_test_scoring_v1/scripts, the image-probe-v1 / v2, tabular-fair-comparison and
# round-2-save script directories, the frozen week-9 model.py, Policies/<plan>, FROZEN records, Models/ heads and catalogue models) plus
# {export,receipt.json,s2_extract,s3_image,s4_build,s4_catalogue_pt10}.  Expected runtime (test sets about the size of validation): export 15 s,
# freeze checks 4 s each step, extraction 8 jobs about 40 s on the pt10 GPU, image scoring 10 s, catalogue 10 s, metrics + bootstrap (2000 draws, plan seed) about 1 min;
# the dry run end to end took about 230 s.
#
# SCORE ONCE: in test mode every python step creates its own NEW --out directory and refuses an existing one.  So the script itself refuses, BEFORE step 0,
# when WORK or PT10_ROOT exist (it never reuses a directory); a failed test run is therefore never resumed in place: investigate, then use new names.
# The default test PT10_ROOT carries the date-time.  In dry mode the same refusal applies unless TS_ALLOW_EXISTING=1 (ignored in test mode).
# Environment: MACPY (Mac interpreter), PT10_ROOT, PT10_IMG_PY (torch env), PT10_CAT_PY (LightGBM env), TS_ALLOW_EXISTING (dry only).
set -euo pipefail
trap 'rc=$?; echo "run_test.sh FAILED (exit $rc) near line $LINENO; WORK=${WORK:-?} PT10_ROOT=${PT10_ROOT:-?}.  Do not rerun into the same directories (score once): use new names after finding the cause." >&2' ERR
MODE="${1:?usage: run_test.sh dry [WORKDIR] | test <PLAN_SHA256> [WORKDIR]}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN="$REPO/Runs/2026-11-30_test_scoring_v1"; SC="$RUN/scripts"
PLAN="$REPO/Policies/round2_round3_test_plan_v1.json"
VALRES="$RUN/outputs/dryrun_validation/05_metrics_bootstrap/paired_differences.csv"     # validation numbers of the C3 side-by-side table
MACPY="${MACPY:-/Users/vold/opt/anaconda3/bin/python3}"
STAMP="$(date +%Y%m%d-%H%M%S)"
PT10_IMG_PY="${PT10_IMG_PY:-\$HOME/astro-probe-20261127/venv/bin/python}"     # torch + numpy / pandas / scipy
PT10_CAT_PY="${PT10_CAT_PY:-\$HOME/astro-week9-pilot-20261121/runtime/bin/python}"   # LightGBM 4.6.0 (CPU)
if [ "$MODE" = "test" ]; then
  PART=test; SHA="${2:?plan sha256 required}"; WORK="${3:-$RUN/outputs/test_run}"
  PT10_ROOT="${PT10_ROOT:-astro-test-scoring-$STAMP}"                          # relative to pt10's home; fresh by default
  [ "$(shasum -a 256 "$PLAN" | cut -d' ' -f1)" = "$SHA" ] || { echo "the plan file's SHA-256 is not the authorised one"; exit 2; }
  AUTH=(--authorised-plan-sha "$SHA")
elif [ "$MODE" = "dry" ]; then
  PART=validation; WORK="${2:-/tmp/ts_dry_run_$STAMP}"; AUTH=()
  PT10_ROOT="${PT10_ROOT:-astro-ts-dry-$STAMP}"
else echo "mode must be dry or test"; exit 2; fi
RECEIPT_ARG=()
echo "mode $MODE, partition $PART, work dir $WORK, pt10 root ~/$PT10_ROOT"

# pre-flight (nothing is created or read yet): plain pt10 directory name, interpreters present, pt10 reachable, and FRESH directories on both machines
case "$PT10_ROOT" in ""|*[!A-Za-z0-9._-]*) echo "ABORT: PT10_ROOT must be a plain name (letters, digits, '.', '_', '-'): '$PT10_ROOT'"; exit 2;; esac
[ -x "$MACPY" ] || { echo "ABORT: MACPY '$MACPY' is not executable"; exit 2; }
[ -f "$VALRES" ] || { echo "ABORT: the validation reference table $VALRES is missing"; exit 2; }
STATE="$(ssh pt10 "if [ -e $PT10_ROOT ]; then echo EXISTS; else echo FREE; fi; if test -x $PT10_IMG_PY && test -x $PT10_CAT_PY; then echo PY_OK; else echo PY_MISSING; fi" 2>/dev/null | tr '\n' ' ' || true)"
case "$STATE" in "FREE PY_OK "|"EXISTS PY_OK ") ;;
  *) echo "ABORT: pt10 is not reachable or its interpreters ($PT10_IMG_PY, $PT10_CAT_PY) are missing (state: '$STATE')"; exit 3;; esac
if [ "$PART" = "test" ] || [ "${TS_ALLOW_EXISTING:-0}" != 1 ]; then
  case "$STATE" in "EXISTS "*) echo "ABORT before step 0: ~/$PT10_ROOT already exists on pt10 (score once: a run never reuses a directory).  Choose a new PT10_ROOT."; exit 3;; esac
  if [ -e "$WORK" ] || [ -L "$WORK" ]; then echo "ABORT before step 0: the work directory $WORK already exists (score once: a run never reuses a directory).  Choose a new one."; exit 3; fi
fi
mkdir -p "$WORK"

# 0. (test only, Mac) the git guards, once; writes the receipt the pt10 steps check (pt10 has no git repository).  Touches no partition data.
if [ "$PART" = "test" ]; then
  "$MACPY" -B "$SC/ts_common.py" issue-receipt --authorised-plan-sha "$SHA" --out "$WORK/receipt.json"
  RECEIPT_ARG=(--guard-receipt "\$HOME/$PT10_ROOT/receipt.json")
  "$MACPY" -B "$SC/ts_common.py" verify-freezes > "$WORK/freeze_verification.json"          # all three freeze records, every hash recomputed
fi

# 1. Mac: export (round 3 labels v3.2 + round 2 labels v3.1; x variants allsub + v1; brightness allsub / v1 / nosub), partition rows only
"$MACPY" -B "$SC/01_export_test.py" --partition "$PART" ${AUTH[@]+"${AUTH[@]}"} --out "$WORK/export"

# 2. rsync to pt10: exports, scripts, plan, receipt, model heads and the freeze records the pt10 hash checks use (repository-shaped tree)
if [ "$PART" = "test" ]; then ssh pt10 "mkdir $PT10_ROOT"; else ssh pt10 "mkdir -p $PT10_ROOT"; fi
( cd "$REPO" && rsync -a --relative --exclude __pycache__ \
    Runs/2026-11-30_test_scoring_v1/scripts Runs/2026-11-28_image_probe_v2/scripts Runs/2026-11-28_image_probe_v2/FROZEN_round3.json \
    Runs/2026-11-28_image_probe_v2/configs Runs/2026-11-28_tabular_fair_comparison_v1/FROZEN_round3.json Runs/2026-11-27_image_probe_v1/scripts \
    Runs/2026-11-28_tabular_fair_comparison_v1/scripts Runs/2026-11-29_round2_save_v1/scripts/r2s_common.py Runs/2026-11-21_week9_maruccia/scripts/model.py \
    Policies/round2_round3_test_plan_v1.json Models/round2_shared_clumps_2026-11-27/FROZEN.json \
    Models/round3_post_antigravity/image_probe_v2/2026-11-28_image_probe_v2__label_v3_2 \
    Models/round2_shared_clumps_2026-11-27/image_probe_v1/v1_selected "pt10:$PT10_ROOT/" )
rsync -a "$WORK/export/" "pt10:$PT10_ROOT/export/"
if [ "$PART" = "test" ]; then rsync -a "$WORK/receipt.json" "pt10:$PT10_ROOT/receipt.json"; fi          # the pt10 steps need it; a failure aborts the run

# 3. pt10: feature extraction (8 jobs of the plan: round 3 allsub gray x 2 nets x A,B; round 2 v1 gray x 2 nets x A,B)
ssh pt10 "cd $PT10_ROOT/Runs/2026-11-30_test_scoring_v1/scripts && $PT10_IMG_PY -I -B 02_extract.py --partition $PART ${AUTH[*]:-} ${RECEIPT_ARG[*]:-} \
  --export-dir \$HOME/$PT10_ROOT/export/export_v3_2 --out \$HOME/$PT10_ROOT/s2_extract"

# 4. pt10: image heads (round 3: 60, round 2: 36); features from step 3, labels from the two exports
ssh pt10 "cd $PT10_ROOT/Runs/2026-11-30_test_scoring_v1/scripts && $PT10_IMG_PY -I -B 03_score_image.py --partition $PART ${AUTH[*]:-} ${RECEIPT_ARG[*]:-} \
  --export-dir \$HOME/$PT10_ROOT/export/export_v3_2 --features-dir \$HOME/$PT10_ROOT/s2_extract/features \
  --export-dir-r2 \$HOME/$PT10_ROOT/export/export_v3_1 --features-dir-r2 \$HOME/$PT10_ROOT/s2_extract/features --r2-layout v2 \
  --freeze-check models --out \$HOME/$PT10_ROOT/s3_image"

# 5. Mac: catalogue inputs (frozen week-9 / tfc loaders, held-out rows through the guarded loader) and the RF + linear models;  6. pt10: LightGBM + round-2 forests
#    (the inputs travel as s4_build/inputs/{*.csv, INPUTS_MANIFEST.json}; MODEL_HASHES.json is the hash reference of pt10, which has no repository)
"$MACPY" -B "$SC/04_score_catalogue.py" --phase build_inputs --partition "$PART" ${AUTH[@]+"${AUTH[@]}"} --out "$WORK/s4_build"
"$MACPY" -B "$SC/04_score_catalogue.py" --phase predict --partition "$PART" ${AUTH[@]+"${AUTH[@]}"} --inputs "$WORK/s4_build/inputs" --out "$WORK/s4_catalogue_mac" \
  --families random_forest linear --rounds r3
( cd "$WORK/s4_build" && rsync -a --files-from=MODEL_FILES.txt "$REPO/" "pt10:$PT10_ROOT/" && rsync -a inputs MODEL_HASHES.json "pt10:$PT10_ROOT/s4_build/" )
ssh pt10 "cd $PT10_ROOT/Runs/2026-11-30_test_scoring_v1/scripts && $PT10_CAT_PY -I -B 04_score_catalogue.py --phase predict --partition $PART ${AUTH[*]:-} ${RECEIPT_ARG[*]:-} \
  --inputs \$HOME/$PT10_ROOT/s4_build/inputs --out \$HOME/$PT10_ROOT/s4_catalogue_pt10 --only r3:lightgbm r2:lightgbm r2:random_forest"

# 7. rsync back, then Mac: metrics, seed aggregation, cohorts, paired cluster bootstrap (plan seed), tables incl. the C3 validation-vs-test side by side
rsync -a "pt10:$PT10_ROOT/s3_image/" "$WORK/s3_image/"
rsync -a "pt10:$PT10_ROOT/s4_catalogue_pt10/" "$WORK/s4_catalogue_pt10/"
"$MACPY" -B "$SC/05_metrics_bootstrap.py" --partition "$PART" ${AUTH[@]+"${AUTH[@]}"} --out "$WORK/s5_metrics" \
  --preds-dir "$WORK/s3_image" --preds-dir "$WORK/s4_catalogue_mac" --preds-dir "$WORK/s4_catalogue_pt10" --index-dir "$WORK/export/export_v3_2" \
  --validation-results "$VALRES"
echo "done: $WORK/s5_metrics/tables.md"
