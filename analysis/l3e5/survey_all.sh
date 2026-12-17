#!/bin/bash
# All C(11, N) all-e Slater states, (B) at dt = 0.2, split over `parts` processes.  Usage: survey_all.sh N part parts
cd "$(dirname "$0")/../.."
python3 -c "
import itertools, sys
sys.path.insert(0, '.')
from qnu import grid
cs = list(itertools.combinations(grid.modes(3, True), $1))
for k, c in enumerate(cs):
    if k % $3 == $2: print(';'.join(f'{a},{b}' for a, b in c))
" | while read st; do python3 analysis/l3e5/l3e5.py prod $1 "$st" 0.2 layers-cyclic 30 2>&1 | grep -E "prod N|Error"; done
