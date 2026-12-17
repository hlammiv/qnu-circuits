#!/bin/bash
# N = 5 / 6 survey of all-e Slater states, (B) at dt = 0.2 (l3e5.py prod).  Usage: survey.sh N count seed
cd "$(dirname "$0")/../.."
N=$1; C=$2; SEED=$3
python3 -c "
import itertools, random, sys
sys.path.insert(0, '.')
from qnu import grid
M = grid.modes(3, True)
cs = list(itertools.combinations(M, $N)); random.Random($SEED).shuffle(cs)
for c in cs[:$C]: print(';'.join(f'{a},{b}' for a, b in c))
" | while read st; do python3 analysis/l3e5/l3e5.py prod $N "$st" 0.2 layers-cyclic 30 2>&1 | grep -E "prod N|Error|error"; done
