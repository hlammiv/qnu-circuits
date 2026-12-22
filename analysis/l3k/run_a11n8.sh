#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 10 ${PYTHON:-python3} analysis/l3k/l3k.py surv A 11 8 0.2 file:analysis/l3k/states/A11_N8.txt $1 $2
