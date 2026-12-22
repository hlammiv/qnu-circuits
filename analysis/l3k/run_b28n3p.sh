#!/usr/bin/env bash
# (B) 28 modes N = 3, every orbit representative, part $2 of $3, dt $1
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 10 ${PYTHON:-python3} analysis/l3k/l3k.py surv B 28 3 $1 file:analysis/l3k/states/B28_N3_all.txt $2 $3
