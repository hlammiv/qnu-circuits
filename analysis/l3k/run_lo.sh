#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY="nice -n 10 ${PYTHON:-python3}"
$PY analysis/l3e3/kernel.py build flav 2 3 4
$PY analysis/l3k/l3k.py lo 11 all 0.4,0.2 --batch=1
$PY analysis/l3k/l3k.py lo 10 orbits 0.4,0.2 --batch=1
