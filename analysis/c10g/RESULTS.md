# C10g: the wrapped total-momentum label in treatment (B)

Code:
- `qnu/muxw.py`: new `pair_term_mux2` option `z_label="wrapped"` (default `"balanced"`). It passes through `assembly_b.build_assembly_b(..., pair_opts=dict(z_label="wrapped"))`.
- `qnu/pairterm.py`:
  - `wrapped_z_trits(modes)` picks the per-component Z trits.
  - `wrap_balanced(v, m)` gives the wrapped value.
  - `make_layout(n, n_pool, nZ=None)` drops the unused Z pad wires.
  - `zcode_fn(kind, n, nZ=None)` returns the wrapped code.
  - `adder_circuit` now sizes the `ours` / `ours_ft` adder by the layout's Z wires.
- `qnu/ftmbu.py`: `adder_pair` is sized the same way.
- Defaults are unchanged. With the option off, the circuits are identical op for op, matrices included. This was checked against the pre-change modules: the 11-mode NT, MBU and `ft_negate` pair terms, the 12-mode full grid with `sym="xy"`, and an 11-mode N = 3 assembled step.
- Tests: additions to `tests/test_muxw.py` (7 tests, about 3 min).

Script (from the `qnu-circuits` root):
- `c10g.py labels | pair --grid=g | step --grid=g [--N=3,4] [--verify=1] | merge` writes `parts/*.json`, and `merge` writes `c10g.json` with the tables below.
- Timings:
  - `pair`: 5 min on 11 modes; about 40 min per window on 20 modes (all-column checks); 40 min for one 28-mode variant.
  - `step`: 25 min on 11 modes with verification; 20–40 min per window on 20 modes.

## What reads the Z register

`pair_term_mux2` touches the Z wires in these places. Each is either a lookup on the code, or it commutes with the wrap.

| consumer | what it does with Z | wrap-safe? |
|---|---|---|
| adder A, A† | writes Z = z1 + z2 | now mod 3^nZ_a per component (no final carry) |
| S (`sym`): sign flag f_a = [Z_a < 0] | fitted shift lookup on the Z_a codes (raises if the sign is not a function of the code) | lookup |
| S: Z_a → −Z_a controlled on f_a | trit-wise negation = −Z mod 3^nZ_a | commutes with the wrap |
| trees T_j (and the `inert_terms`, junction merges) | multiplexed rotations keyed on `PrepTerm.zcode` | lookup |
| flag forms / support flag | z1 only (the Z codes only enter the simulated input rows) | — |
| label diagonal D_j and its pruning (`prune_label`, `inactive="auto"`) | fitted diagonal on the Z label | lookup |
| closing phase Φ and the label-offset compensation | fitted diagonal on (Z, z1) and on Z | lookup |

**No consumer needs the full Z.**
- Exactness needs the label to be injective on **every** physical block Z, null blocks included. A null block Z has θ = 0 in every D_j, but it would inherit θ from a non-null block with the same label.
- `wrapped_z_trits` therefore takes the fewest trits that are injective on all blocks. It also checks `truncation.aliased_blocks`, which covers the non-null blocks.
- On the three grids, this all-block choice is no larger than the non-null-only choice (C10a).

| grid | Z range (x; y) | wrapped nZ | adder NT SUM (A) | FT T (MBU), A + A† | pair-term qutrits |
|---|---|---|---|---|---|
| 11 flux | 2..6; −4..4 | (2, 2) | 60 → **18** | 96 → **36** | 18 → 16 |
| 20 flux | 2..8; −6..6 | (2, 3) | 60 → **39** | 96 → **66** | 18 → 17 |
| 28 full | −6..6; −6..6 | (3, 3) | 60 (no change) | 96 | 18 |

## Savings (best existing tree specs, replayed with `tree_spec`)

Tree choices:
- 11 modes: the C5j frame scan's best choice and C5j's "both" choice (`analysis/c5j`).
- 20 and 28 modes: L2d's `search` and `flag` specs (`analysis/l2d/l2d.json`).
- The cheaper checked candidate is used: NT by SUM, FT by T. Each label picks its own candidate, but both labels chose the same one everywhere.

Census conventions:
- NT counts are after `merge_1q`.
- FT counts use `adder="ours_ft"`, `ft_opt="mbu"`, on the executed branch. Both branches have equal T (asserted).
- "FT rotations" is L2d's `rot` (unchanged by the label: the adder has no rotations).
- Every balanced number reproduces C5j / L2d exactly.

**Pair term:**

| grid | ΔE_tol | NT SUM | NT depth₂ | FT T (MBU) | FT SUM | FT rotations | qutrits |
|---|---|---|---|---|---|---|---|
| 11 flux | 0 | 569 → **485** | 432 → 394 | 144 → **84** | 631 → 491 | 260 | 18 → 16 |
| 11 flux | 0.3 | 496 → **410** | 369 → 333 | 122 → **62** | 574 → 432 | 205 | 18 → 16 |
| 11 flux | 1 | 487 → **401** | 375 → 326 | 124 → **64** | 561 → 419 | 218 | 18 → 16 |
| 20 flux | 0 | 1759 → **1713** | 1563 → 1547 | 230 → **200** | 1761 → 1687 | 949 | 18 → 17 |
| 20 flux | 0.3 | 1462 → **1420** | 1292 → 1284 | 182 → **152** | 1494 → 1424 | 913 | 18 → 17 |
| 20 flux | 1 | 1277 → **1231** | 1138 → 1136 | 150 → **120** | 1327 → 1253 | 891 | 18 → 17 |
| 28 full | 0 / 0.3 / 1 | 2341 / 2128 / 1989 (unchanged) | – | 218 / 206 / 150 (unchanged) | – | – | 18 |

**Order-2 step** (δt = 0.1, layers-cyclic, walk kinetic; per step over one relabeling cycle):

| grid | N | ΔE_tol | NT SUM | NT depth₂ | FT T (MBU) | FT rotations | qutrits | max err (3 steps) |
|---|---|---|---|---|---|---|---|---|
| 11 flux | 3 | 0 | 2884 → **2464** | 2169 → 1981 | 720 → **420** | 1300 | 23 → 21 | 1.7e-13 |
| 11 flux | 3 | 0.3 | 2519 → **2089** | 1854 → 1676 | 610 → **310** | 1025 | 23 → 21 | 1.2e-13 |
| 11 flux | 3 | 1 | 2474 → **2044** | 1884 → 1641 | 620 → **320** | 1090 | 23 → 21 | 1.2e-13 |
| 11 flux | 4 | 0 | 5742 → **4902** | 4330 → 3574 | 1440 → **840** | 2600 | 28 → 26 | 1.6e-13 |
| 11 flux | 4 | 0.3 | 5012 → **4152** | 3700 → 2844 | 1220 → **620** | 2050 | 28 → 26 | 1.2e-13 |
| 11 flux | 4 | 1 | 4922 → **4062** | 3760 → 2734 | 1240 → **640** | 2180 | 28 → 26 | 1.1e-13 |
| 20 flux | 3 | 0 | 8876 → **8646** | 7840 → 7760 | 1150 → **1000** | 4745 | 23 → 22 | census only |
| 20 flux | 3 | 0.3 | 7391 → **7181** | 6485 → 6445 | 910 → **760** | 4565 | 23 → 22 | census only |
| 20 flux | 3 | 1 | 6466 → **6236** | 5716 → 5705 | 750 → **600** | 4455 | 23 → 22 | 2.0e-13 |
| 20 flux | 4 | 0 | 17698 → **17238** | 15656 → 15496 | 2300 → **2000** | 9490 | 28 → 27 | census only |
| 20 flux | 4 | 0.3 | 14728 → **14308** | 12946 → 12866 | 1820 → **1520** | 9130 | 28 → 27 | census only |
| 20 flux | 4 | 1 | 12878 → **12418** | 11407 → 11386 | 1500 → **1200** | 8910 | 28 → 27 | census only |
| 28 full | 3, 4 | all | unchanged (L2d) | | | | 23 / 28 | |

The 11-flux N = 3, ΔE_tol 0.3 FT row uses C5j's "both" trees: 610 T. That is 10 T below the c5j choice that L2d quotes (620).

## Verification

- **Pair terms (wrapped):** checked against `U_pair_rank1`, global phase included.
  - Columns: all 1089 (11 modes) and all 3600 (20 modes), for every candidate and window.
  - NT at t = 0.37 and 2.1, FT (MBU) at t = 0.37.
  - Max error 4.5e-14 on 11 modes and 3.1e-13 on 20 modes; leak 0 on every column.
- **28 modes:** the wrapped circuit is the balanced one **op for op** (SHA-1 over all ops and matrices). This was checked for the 0.3 `flag` variant, NT and FT. The balanced circuits were already checked by L2d on all 7056 columns. The unit test repeats the identity on a rank-fit pair term at ΔE_tol 1.
- **Assembled steps** (compiled circuit, prep included, vs `PairwiseProduct` over 3 steps, piece leak 0, two Slater states):
  - 11 modes, N = 3 and 4, every window, NT and FT, both labels: ≤ 2.2e-13.
  - 20 modes, N = 3, ΔE_tol 1, NT and FT, both labels: ≤ 2.2e-13, about 5 min per build and check.
  - The other 20-mode steps are census only. Their pair terms are checked column by column above, and the step census equals the sum of its parts.

## Findings

- **11 modes (reference grid):**
  - Pair term: −84 to −86 NT SUM (−15 to −17%) and −60 T (−42 to −49%), with 2 fewer qutrits.
  - N = 3 step: −420 to −430 SUM, about −17%. FT T drops from 720 / 610 / 620 to **420 / 310 / 320**, −42 to −49%.
  - N = 4: −840 to −860 SUM and −600 T per step.
  - Two-qutrit depth falls 9–27%, because the adder's carry chain sits on the critical path and its 3-trit carry is gone.
- **20 modes (standard (B) grid):** the x component wraps mod 9 and y keeps 3 trits.
  - Pair term: −42 to −46 SUM (−3%) and −30 T (−13 to −20%), 1 fewer qutrit.
  - N = 4 step at ΔE_tol 0.3: 14728 → **14308 SUM**, 1820 → **1520 T** (−16%).
  - The T saving is larger in relative terms than the SUM saving, because the adder is a large share of the FT T but a small share of the NT SUM on this grid.
- **28 modes (control):** no change. Z spans −6..6 in both components, so 3 trits are needed per component, which equals the balanced register.
- **C10f's forecast was confirmed:** "about 5 × 84 SUM per step on 11 modes" is 420–430 here. On 20 modes, 39 instead of 60 SUM per adder gives −42 per pair term (−46 at ΔE_tol 0 and 1).
- **Beyond the adder:** the lookups refit on the new codes. Φ and S change by 0–4 SUM; D_j SUM is unchanged in every case. All costs in the wrapped tables are from built circuits.
- **Tree search not rerun.** The searched tree specs were not re-optimized for the wrapped label. The searched objective (2 SUM(T) + flag + D_j) does not contain the adder, and the label-dependent part moved by ≤ 4 SUM, so a new search would most likely pick the same trees.
- **Recommendation:** turn on `z_label="wrapped"` for (B) on 11 and 20 modes. It is free on 28 modes. For FT resource estimates it is the largest single T saving left in the (B) pair term on 11 modes.
