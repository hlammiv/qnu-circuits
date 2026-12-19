#!/usr/bin/env bash
# L3e3 production runs (LO Trotter constant of (B), 11 modes).  Run from anywhere:
#
#   THREADS=12 bash analysis/l3e3/run_server.sh <stage>
#
# stages (in this order; each is resumable: finished states are skipped):
#   unit     kernel vs product space N = 2..5 and the class-kernel builds (flav + mass), ~5 min
#   n6       optional: the 220 mirror partners of the N = 6 orbits already in parts/ (a full
#            mirror-invariance check at N = 6, ~0.5 h on 12 threads)
#   n7       174 N = 7 mirror orbits                   (~1 h on 12 threads; 2.7 h on 4)
#   n8       89 N = 8 mirror orbits                    (~2.5 h on 12 threads; 6.5 h on 4)
#   n9       31 N = 9 mirror orbits (55 states)        (~5 h on 12 threads; 13 h on 4)
#   mirror   both members of the top raw / pf mirror pairs at N = 6..9 (spot check)
#   mass8    mass-basis LO of the top raw and top pf N = 8 states, split by mass sector
#            (the reference the phase-2 sector cross-check compares with)
#   summary  l3e3.json / l3e3.png
#
# Times scale from the local benchmark (N = 8 largest sector, 1 state, dt = 0.2: 236 s on 4
# threads of a loaded machine) and assume ~linear thread scaling; each stage runs dt = 0.4 and
# 0.2 (x1.5 the dt = 0.2 cost; the two agree to < 1e-3, so the 0.4 run is only the check).
# Memory (peak RSS per process): N <= 7 < 1.5 GB; N = 8 1.6 GB measured at batch 1, ~3 GB at
# batch 4; N = 9 ~5 GB at batch 1, ~7 GB at batch 2 (estimated).
# Parallel parts: PARTS=k runs k processes of THREADS/k threads each (states are split by
# momentum sector, balanced by Fock dim x #states).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
THREADS=${THREADS:-12}
PARTS=${PARTS:-1}
TPP=$(( THREADS / PARTS )); [ "$TPP" -ge 1 ] || TPP=1
export OMP_NUM_THREADS=$TPP NUMBA_NUM_THREADS=$TPP MKL_NUM_THREADS=$TPP OPENBLAS_NUM_THREADS=$TPP
LOG="$HERE/parts"
mkdir -p "$LOG"
PY="python3 $HERE/l3e3.py"

run_parts() {   # N states batch [dts]
  local N=$1 st=$2 batch=$3 dts=${4:-0.4,0.2}
  local pids=()
  for ((p = 0; p < PARTS; p++)); do
    $PY surv "$N" "$st" "$dts" "$p" "$PARTS" --batch="$batch" > "$LOG/run_N${N}_p${p}.log" 2>&1 &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
}

top_states() {  # N -> prints the top raw and top pf states and their mirrors, "/"-joined
  python3 - "$1" <<'EOF'
import json, sys, os
N = int(sys.argv[1])
here = os.path.join("analysis", "l3e3")
sys.path.insert(0, here)
import l3e3 as L
rs = [json.loads(l) for l in open(os.path.join(here, "parts", f"lo_B_11_N{N}.jsonl"))]
k = lambda r, key: r.get(key + "_inf", r[key])
out = []
for key in ("K", "K_phasefixed"):
    r = max(rs, key=lambda r: k(r, key))
    out += [r["state"], L.fmt(L.mirror(L.parse(r["state"])))]
print("/".join(dict.fromkeys(out)))
EOF
}

case "${1:-}" in
  unit)    $PY unit
           python3 "$HERE/kernel.py" build flav 2 3 4
           python3 "$HERE/kernel.py" build mass 2 3 4 ;;
  n6)      run_parts 6 all 8 ;;
  n7)      run_parts 7 orbits 8 ;;
  n8)      run_parts 8 orbits 4 ;;
  n9)      run_parts 9 orbits 2 ;;
  mirror)  for N in 6 7 8 9; do
             f="$LOG/lo_B_11_N${N}.jsonl"; [ -s "$f" ] || continue
             $PY surv "$N" "$(top_states "$N")" 0.4,0.2 --batch=2 >> "$LOG/run_mirror.log" 2>&1
           done ;;
  mass8)   $PY surv 8 "$(top_states 8)" 0.2 --mass --batch=2 > "$LOG/run_mass8.log" 2>&1 ;;
  summary) python3 "$HERE/summary.py" ;;
  *)       sed -n '2,26p' "$0"; exit 1 ;;
esac
