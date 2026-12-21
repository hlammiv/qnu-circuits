#!/bin/bash
# Per-step Z projection runs of analysis/l3e4 (three single-threaded streams).
# From the qnu-circuits root:  PY=python3 ./analysis/l3e4/run_zproj.sh
PY=${PY:-python3}
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=analysis/l3e4
mkdir -p $D/logs
(
  $PY $D/l3e4.py zproj 11 3 0.2 all
  $PY $D/l3e4.py zproj 11 4 0.2 all
  $PY $D/l3e4.py zproj 11 6 0.2 "1,-2;1,2;2,-2;2,0;2,2;3,0"
  $PY $D/l3e4.py zproj 20 3 0.2 "1,-3;2,3;3,2"
  NOREF=1 $PY $D/l3e4.py zproj 20 4 0.2 "1,-3;1,3;2,-3;2,3"
) > $D/logs/s0.log 2>&1 &
NOREF=1 $PY $D/l3e4.py zproj 11 5 0.2 all 0 2 > $D/logs/s1.log 2>&1 &
(
  NOREF=1 $PY $D/l3e4.py zproj 11 5 0.2 all 1 2
  NOREF=1 $PY $D/l3e4.py zproj 11 7 0.2 "1,-2;1,0;1,2;2,-2;2,0;2,2;3,0"
) > $D/logs/s2.log 2>&1 &
wait
echo done > $D/logs/done
