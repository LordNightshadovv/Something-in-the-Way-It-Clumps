#!/bin/sh
# Order of the v2 independent verification (restartable: v01, v02 skip finished work).  Use -B (the -I flag ignores PYTHONDONTWRITEBYTECODE).
# <= 3-4 worker processes; run niced.  v10 is the single labelled import step and is run last.
PY=/Users/vold/opt/anaconda3/bin/python
cd "$(dirname "$0")"
for s in v01_cache v02_candidate_table v03_rule_table v04_fits_vs_arrays v05_independent_pixels v06_geometry_background_all v07_splits v08_catalogue_inputs v09_normalization v10_IMPORT_STEP_loader v11_summary; do
  nice -n 10 $PY -B -I $s.py > log_$s.txt 2>&1
done
