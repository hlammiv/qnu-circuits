#!/bin/bash
# usage: chain.sh <chainname> [wait-pid ...] -- "<run.py args>" "<run.py args>" ...
# runs the jobs one after another, 1 thread each (from the c6e2 copy root)
cd "$(dirname "$0")/../.."
name=$1; shift
while [ "$1" != "--" ]; do while kill -0 "$1" 2>/dev/null; do sleep 30; done; shift; done; shift
ulimit -v 55000000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
k=0
for job in "$@"; do
  k=$((k+1))
  timeout 28000 nice -n 10 python3 analysis/c6e2/run.py $job > analysis/c6e2/logs/${name}_$k.out 2>&1
done
