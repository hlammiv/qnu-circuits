# L1c2: fault-tolerant cost of the assembled (B) step

![l1c2](l1c2.png)

Scripts:
- `l1c2.py`: writes `l1c2.json`;
- `plot.py`: draws `l1c2.png/.pdf`.

Code:
- `qnu/ftmbu.py`: measurement-based uncomputation (MBU);
- `qnu/muxw.py`: `ft_opt` ('exact', 'mbu') and `ft_negate`;
- `qnu/kinetic.py`: the 'flagsq' kinetic design;
- `qnu/assembly_b.py`: `kinetic_design` 'flags' / 'flagsq', `kinetic_opts`, `branch=`.

Tests: `tests/test_ftmbu.py`, plus additions to `test_muxw.py`, `test_kinetic.py` and `test_assembly_b.py`.

## Setup

- 11 modes, order 2, layers-cyclic schedule, δt = 0.1.
- N = 3 and 4; ΔE_tol = 0, 0.3, 1.
- Census taken after `merge_1q`. MBU is counted on the executed branch; both measurement outcomes give equal counts (checked).
- Every pair term is checked on all 1089 physical columns.
- Every assembled step is checked against `PairwiseProduct` over 3 compiled steps. For N = 3 there is also 1 step on the plain whole-circuit simulator.
  - All circuits agree to ≤ 1.1e-12.
  - Register leak is 0.

## Results

**One pair term** (Fig. (a)), T count:

| ΔE_tol | C5w | exact | MBU | MBU + negation |
|---|---|---|---|---|
| 0 | 462 | 366 | **192** | 240 |
| 0.3 | 380 | 284 | **146** | 194 |
| 1 | 380 | 284 | **146** | 194 |

MBU halves the adder (288 → 96 T). It also cuts the flavor flags (174 → 96 T at ΔE_tol = 0).

**Kinetic layer, one register:**

| design | SUM | T | notes |
|---|---|---|---|
| walk | 13 | 0 | 17 general rotations |
| flags (C2) | 1002 | 1002 | |
| flagsq exact | 148 | 72 | |
| flagsq MBU | 102 | **36** | 18 single-level rotations |

**Assembled step** (Fig. (b)), SUM / T per order-2 step:

| | ΔE_tol | C5w NT | C5w FT | MBU + walk | MBU + flagsq |
|---|---|---|---|---|---|
| N = 3 | 0 | 3444 / – | 4344 / 2310 | 3514 / 960 | 3781 / 1068 |
| | 0.3 | 2779 / – | 3679 / 1900 | 3029 / 730 | 3296 / 838 |
| | 1 | 2754 / – | 3654 / 1900 | 3004 / 730 | 3271 / 838 |
| N = 4 | 0 | 6862 / – | 8662 / 4620 | 7002 / 1920 | 7358 / 2064 |
| | 0.3 | 5532 / – | 7332 / 3800 | 6032 / 1460 | 6388 / 1604 |
| | 1 | 5482 / – | 7282 / 3800 | 5982 / 1460 | 6338 / 1604 |

The NT column is the near-term design; its T count is not meaningful.

## Findings

- **MBU cuts the FT (B) step T count by 2.2–2.6×** against C5w, for example 1900 → 730–838 at N = 3, ΔE_tol = 0.3. The FT circuit's SUM count also comes within 9–19% of the NT circuit's.
- **Kinetic choice is a T-versus-rotation trade.**
  - The walk kinetic has no T but uses general rotations.
  - flagsq has 108 more T per step at N = 3, but swaps 51 general rotations for 54 single-level ones.
  - Fig. (c) shows the trade. The choice depends on the rotation-synthesis cost model (L3). Both designs are kept.
- **Single-level line gates** remove general rotations (920 → 450) at the cost of +545 rotations and +455 SUM. Whether that pays depends on the synthesis cost model (L3).
- **Negating C+T** (`ft_negate`) does not pay: +48 T per pair term.
- **No near-term flavor reduction.** The fewest SUM for one zero-flag node, over all 2^8 value patterns, is 6, the same as the C3 node.
- **Rotations dominate the FT cost.** After MBU, the step has about 1065 rotations against 730–840 T, so angle synthesis is now the leading FT cost.
