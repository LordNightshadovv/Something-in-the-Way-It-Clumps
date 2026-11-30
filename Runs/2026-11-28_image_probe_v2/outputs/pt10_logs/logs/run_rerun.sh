#!/bin/bash
cd ~/astro-probe-20261128
PROBE_WORK_V2=$PWD/rerun_determinism ~/astro-probe-20261127/venv/bin/python -I scripts/extract_features_v2.py --config configs/rerun_config.json --samples B --buffers 0 --variants allsub --reps gray rgb2 --nets resnet18 convnext_tiny > logs/rerun_determinism_20261129.log 2>&1
echo EXIT $? >> logs/rerun_determinism_20261129.log
