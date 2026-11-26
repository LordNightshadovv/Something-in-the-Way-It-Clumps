#!/bin/sh
# Order in which the independent verification was run.  Use -B (the -I flag ignores PYTHONDONTWRITEBYTECODE).
PY=/Users/vold/opt/anaconda3/bin/python
cd "$(dirname "$0")"
$PY -B -I s01_build_cache.py > log_s01_build_cache.txt 2>&1
$PY -B -I s02_collect_pilot_interp.py > log_s02_collect_pilot_interp.txt 2>&1
$PY -B -I s03_checks_abcd.py > log_s03_checks_abcd.txt 2>&1
$PY -B -I s03b_float32_diagnostic.py > log_s03b_float32_diagnostic.txt 2>&1
$PY -B -I s03c_extras.py > log_s03c_extras.txt 2>&1
$PY -B -I s04_selection_checks.py > log_s04_selection_checks.txt 2>&1
$PY -B -I s04b_selection_extras.py > log_s04b_selection_extras.txt 2>&1
$PY -B -I s05_coverage_all_parents.py > log_s05_coverage_all_parents.txt 2>&1
$PY -B -I s05b_edge_exposure.py > log_s05b_edge_exposure.txt 2>&1
$PY -B -I s06_bright_clump_loss.py > log_s06_bright_clump_loss.txt 2>&1
$PY -B -I s07_summary.py > log_s07_summary.txt 2>&1
