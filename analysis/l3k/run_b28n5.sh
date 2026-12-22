#!/usr/bin/env bash
# (B) 28 modes N = 5: top orbits by F and Lambda, dt $1, state file $2
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=6 NUMBA_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
nice -n 10 ${PYTHON:-python3} analysis/l3k/l3k.py surv B 28 5 $1 file:analysis/l3k/states/$2
