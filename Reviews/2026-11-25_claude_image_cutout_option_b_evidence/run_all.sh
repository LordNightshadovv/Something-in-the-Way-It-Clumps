#!/bin/sh
# Order of the option-B independent verification (restartable: b01 and b02 skip finished work; others are fast).
# Use -B (the -I flag ignores PYTHONDONTWRITEBYTECODE).  b08 is the single labelled import step and should be run last.
PY=/Users/vold/opt/anaconda3/bin/python
cd "$(dirname "$0")"
for s in b01_exterior_masks b02_candidate_table b03_rows_and_compare b04_section_counts b05_brightness_loss b06_extracted_cutouts b07_own_fill b09_celld_composition b08_IMPORT_STEP_model_input_fill b10_summary; do
  $PY -B -I $s.py > log_$s.txt 2>&1
done
