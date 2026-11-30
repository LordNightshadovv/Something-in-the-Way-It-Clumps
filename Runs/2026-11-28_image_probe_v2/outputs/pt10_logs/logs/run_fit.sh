#!/bin/bash
cd ~/astro-probe-20261128
date +%s > logs/fit_start.epoch
OMP_NUM_THREADS=2 JOBLIB_TEMP_FOLDER=$PWD/tmp PROBE_WORK_V2=$PWD ~/astro-probe-20261127/venv/bin/python -I scripts/fit_probe_v2.py --config configs/rerun_config.json --jobs 8 --run-id 2026-11-28_image_probe_v2__label_v3_2 > logs/fit_20261129.log 2>&1
echo EXIT $? >> logs/fit_20261129.log
date +%s > logs/fit_end.epoch
