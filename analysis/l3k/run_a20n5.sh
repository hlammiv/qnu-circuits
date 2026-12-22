#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="nice -n 10 ${PYTHON:-python3}"
$PY analysis/l3k/l3k.py surv A 20 5 0.2 "$1"
