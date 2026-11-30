#!/bin/bash
cd ~/astro-probe-20261128
PROBE_WORK_V2=$PWD ~/astro-probe-20261127/venv/bin/python -I scripts/verify_heads_v2.py --heads Models/round3_post_antigravity/image_probe_v2/2026-11-28_image_probe_v2__label_v3_2 > logs/verify_full_20261129.log 2>&1
echo EXIT $? >> logs/verify_full_20261129.log
