#!/usr/bin/env bash
# (B) 28 modes N = 3: dt convergence of the top orbits
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 10 ${PYTHON:-python3} analysis/l3k/l3k.py surv B 28 3 $1 file:analysis/l3k/states/$2
