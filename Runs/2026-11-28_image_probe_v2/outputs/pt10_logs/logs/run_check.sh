#!/bin/bash
cd ~/astro-probe-20261128
PROBE_WORK_V2=$PWD ~/astro-probe-20261127/venv/bin/python -I scripts/check_extraction_v2.py --work $PWD --v1-summary ~/astro-probe-20261127/outputs/extraction_summary.json --rerun-summary rerun_determinism/outputs/extraction_summary_v2.json > logs/check_extraction_20261129.log 2>&1
echo EXIT $? >> logs/check_extraction_20261129.log
