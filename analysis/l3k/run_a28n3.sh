#!/usr/bin/env bash
# (A) 28 modes N = 3: $1 = dt, $2 = state file
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 10 ${PYTHON:-python3} analysis/l3k/l3k.py surv A 28 3 $1 file:$2
