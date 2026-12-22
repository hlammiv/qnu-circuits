#!/usr/bin/env bash
# (B) 11 modes N = 10 leading-order K (one dt suffices: LO K is dt independent, see N = 11 / l3e3)
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=6 NUMBA_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
nice -n 10 ${PYTHON:-python3} analysis/l3k/l3k.py lo 10 orbits 0.4 --batch=1
