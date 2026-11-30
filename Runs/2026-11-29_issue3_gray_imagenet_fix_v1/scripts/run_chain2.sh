#!/bin/bash
# Replaces phase B of run_chain.sh by a prioritised presence list (area 'none', field + target first).
cd ~/astro-probe-20261128-issue3/scripts
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=~/astro-probe-20261127/venv/bin/python
OUT=~/astro-probe-20261128-issue3
until grep -q "phase B" $OUT/logs/chain.log; do sleep 3; done
pkill -f run_chain.sh; pkill -f "refit_resnet18.py --out-fits $OUT/fits_clip10 --tasks presence"
sleep 2
ONLY=()
for v in allsub v1 nosub; do ONLY+=("B__b0__${v}__gray__resnet18__none__field_target__none__presence"); done
for rep in gray_imagenet gray_clip rgb2 rgb2_clip rgb2_imagenet; do for v in allsub v1; do ONLY+=("B__b0__${v}__${rep}__resnet18__none__field_target__none__presence"); done; done
for v in allsub v1 nosub; do ONLY+=("B__b0__${v}__gray__resnet18__none__field__none__presence"); ONLY+=("A__b0__${v}__gray__resnet18__none__field_target__none__presence"); done
for b in 1 5; do for v in allsub v1 nosub; do ONLY+=("B__b${b}__${v}__gray__resnet18__none__field_target__none__presence"); done; done
echo "$(date +%T) phase P1: ${#ONLY[@]} prioritised presence configurations, clip 10"
nice -n 5 $PY -I refit_resnet18.py --out-fits $OUT/fits_clip10 --tasks presence --only "${ONLY[@]}" --jobs 4
echo "$(date +%T) phase P2: remaining presence configurations (log N options)"
nice -n 5 $PY -I refit_resnet18.py --out-fits $OUT/fits_clip10 --tasks presence --jobs 4
echo "$(date +%T) chain2 finished"
