#!/bin/bash
# Phase chain for the issue-3 refits (pt10).  <=8 threads: 4 joblib workers x 2 BLAS threads.
cd ~/astro-probe-20261128-issue3/scripts
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=~/astro-probe-20261127/venv/bin/python
OUT=~/astro-probe-20261128-issue3
while pgrep -f "refit_resnet18.py --out-fits $OUT/fits_clip10 --tasks binary_class mean_class presence --only B__b0__v1" >/dev/null; do sleep 5; done
echo "$(date +%T) phase A: class tasks, all ResNet-18, clip 10" 
nice -n 5 $PY -I refit_resnet18.py --out-fits $OUT/fits_clip10 --tasks binary_class mean_class --jobs 4
echo "$(date +%T) phase S1: class tasks, clip 5"
nice -n 5 $PY -I refit_resnet18.py --out-fits $OUT/fits_clip5 --clip 5 --tasks binary_class mean_class --jobs 4
echo "$(date +%T) phase S2: class tasks, floor 0.1 x median sd (no clip)"
nice -n 5 $PY -I refit_resnet18.py --out-fits $OUT/fits_floor0.1 --clip 0 --floor-rel 0.1 --tasks binary_class mean_class --jobs 4
echo "$(date +%T) phase B: presence, all ResNet-18, clip 10"
nice -n 5 $PY -I refit_resnet18.py --out-fits $OUT/fits_clip10 --tasks presence --jobs 4
echo "$(date +%T) chain finished"
