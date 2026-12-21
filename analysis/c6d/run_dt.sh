#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="nice -n 10 $HOME/miniforge3/envs/sage/bin/python3"
O=analysis/c6d/logs
( for N in 3 4; do $PY analysis/c6d/c6d.py trotter --tw=cyc --N=$N --dt=0.1 --states=top3; $PY analysis/c6d/c6d.py trotter --tw=cyc --N=$N --dt=0.05 --states=top3; done > $O/dt_cyc.out 2>&1 ) &
( $PY analysis/c6d/c6d.py trotter --tw=p99 --N=3 --dt=0.1 --states=top3; for N in 3 4; do $PY analysis/c6d/c6d.py trotter --tw=p99 --N=$N --dt=0.05 --states=top3; done > $O/dt_p99.out 2>&1 ) &
wait; echo done > $O/dt_done
