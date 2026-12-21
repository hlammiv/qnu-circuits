#!/bin/bash
# Haar-sample checks of analysis/l3e4/summary.py's formula (one thread).
# From the qnu-circuits root:  PY=python3 ./analysis/l3e4/run_haar.sh
# WAIT=1 first waits until the zproj N = 5 part-0 stream of run_zproj.sh has finished.
PY=${PY:-python3}
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=analysis/l3e4
if [ "$WAIT" = 1 ]; then
  while pgrep -u "$(id -u)" -f 'l3e4.py zproj 11 5 0.2 all 0 2' > /dev/null; do sleep 60; done
fi
$PY $D/l3e4.py haar B 11 3 0.2 4,-1 40
$PY $D/l3e4.py haar B 11 4 0.2 6,0 40
$PY $D/l3e4.py haar A 11 3 0.2 6,0 40
$PY $D/l3e4.py haar A 11 4 0.2 8,0 40
