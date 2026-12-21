#!/bin/bash
# C6d jobs, two single-threaded lanes (run from the qnu-circuits root).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PY=${PY:-python3}
O=analysis/c6d/logs
mkdir -p $O
(
  $PY analysis/c6d/c6d.py census --tw=cyc,p99 --modes=nt,ft --N=2,3,4,5 > $O/census.out 2>&1
  $PY analysis/c6d/c6d.py rank > $O/rank.out 2>&1
  $PY analysis/c6d/c6d.py verify --tw=p99 --modes=nt --N=2,3 > $O/verify_nt.out 2>&1
  $PY analysis/c6d/c6d.py verify --tw=p99 --modes=ft --N=2 > $O/verify_ft.out 2>&1
) &
(
  $PY analysis/c6d/c6d.py trotter --tw=cyc --N=3 --states=top3 > $O/trot_cyc3.out 2>&1
  $PY analysis/c6d/c6d.py trotter --tw=cyc --N=4 --states=top3 > $O/trot_cyc4.out 2>&1
  $PY analysis/c6d/c6d.py trotter --tw=p99 --N=3 --states=all > $O/trot_p3.out 2>&1
  $PY analysis/c6d/c6d.py trotter --tw=p99 --N=4 --states=all > $O/trot_p4.out 2>&1
  $PY analysis/c6d/c6d.py trotter --tw=p99 --N=5 --states=top10 > $O/trot_p5.out 2>&1
  $PY analysis/c6d/c6d.py trotter --tw=p99 --N=4 --dt=0.1 --states=top3 > $O/trot_p4b.out 2>&1
) &
wait
echo ALLDONE > $O/done
