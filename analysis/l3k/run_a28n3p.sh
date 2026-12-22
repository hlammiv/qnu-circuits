#!/usr/bin/env bash
# (A) 28 modes N = 3, guided list, part $1 of $2, dt 0.0125
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 10 ${PYTHON:-python3} analysis/l3k/l3k.py surv A 28 3 0.0125 file:analysis/l3k/states/A28_N3_t1.txt $1 $2
