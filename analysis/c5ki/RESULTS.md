# C5k / C5i: the pair-term state preparation W priced for fault tolerance

![c5ki](c5ki.png)

*(a) FT cost of one (B) pair term at ΔE_tol = 0.3 (T-equivalents, Clifford+D measured, L3cd compiled-census rates at the grid's δ), relative to the pair term L3 uses, split by piece (trees T_j, the phase Φ, the reflection S, the rest: adder, flavor stage). Each bar adds one change: L3 = the FT pair term L3 uses, +neg = Clifford+T negations in S, +lookup = Clifford+T sign lookup in S, +search = FT tree search. (b) Totals to t = 6 at ε = 1e-3 after / before, against N. (c) Wall time of the sparse fits, dense vs FFT OMP (one thread; the 28-mode flag search time of the dense engine is L2d's).*

> **Adopted:** the C5k pair term is now the headline FT pricing of (B) 11 walk / 11 flagsq / 20 / 28 in `analysis/l3cd` (`l3cd.json`; the pre-C5k values are kept under `B_FT_preC5k`). NT keeps C10h's pair terms. `c5ki.py` reads its baseline δ and totals from `B_FT_preC5k`, so its numbers below are unchanged.

## Answer

- **C5k pays in FT: −14 to −22 % per (B) pair term at ΔE_tol = 0.3, and the same fraction off the (B) totals** (N = 4, ε = 1e-3, Clifford+D measured: (B) 11 2.93e8 → **2.34e8**, (B) 20 2.39e9 → **1.85e9**, (B) 28 7.88e9 → **6.78e9** T-eq; ratios 0.80 / 0.77 / 0.86, flat in N and the same under Clifford+D unitary and Clifford+R).
- Three changes, each exact on all physical columns:
  1. **Clifford+T negations in S** (`ft_negate`, L1c2's option): L1c2 dropped it for +48 T, but it removes 14–37 non-Clifford V gates (3 reflections each). −1.6 to −4.6 %.
  2. **Clifford+T sign lookup in S** (`ft_lookup`, new): the fitted lookup's 9 general phases per side become 27 T per side (MBU). −1.8 to −7.2 %.
  3. **FT tree search** (new objective, `fit="best_rot"`): coordinate descent on the priced FT cost of the whole pair term over the per-layer z1 order × fit and the pair-level fit. −4.5 to −19 %.
- **FT T goes up (62 → 162 on 11 modes), rotations go down (201 → 161 diagonals, 51 → 41 non-diagonal).** At δ ≈ 1e-9 one R_Z is ~120 T, so this is the right trade. NT is unchanged: the FT specs are NT-worse (414 → 510 SUM), so NT and FT keep separate specs, as in C10g / C10h.
- **C5i, faster sparse fit: done.** An FFT engine for the OMP fits (`set_omp_engine("fft")`) gives the same circuits op for op (11 / 20 / 28 modes; the 11-mode flag search: all 96 candidates identical) and is 5.4× faster on 28 modes (build 440 → 81 s; L2d's flag search 4992 → 895 s, same spec).
- **C5i, Φ† with S: does not pay.** Φ fitted inside S's frame (flags as extra variables, so Φ† could sit next to S) costs more: 38 → 48 / 148 → 162 / 299 → 353 SUM. The only diagonal of S is its lookup walk (9 / 12 / 12 SUM per side), an upper bound on any Φ†-lookup merge; S's negations are not diagonal.
- (A) is not affected in L3's totals: its collective step uses the C6c W, not this one. For the pairwise (A) pair term the same three changes give −25 / −13 / −12 % on 11 / 20 / 28 modes.

## Code

- `qnu/muxw.py` (all opt-in; defaults unchanged):
  - `set_omp_engine("fft")`, `_omp_fft`, `_lines_fft_ops`, `_fourier_fft_ops` (C5i). Every OMP candidate is a character block on Z_3^m, so blockᵀv for all candidates is one m-dimensional FFT of size 3^m. Gram blocks are updated incrementally, and no (K, N, 2) block array is formed. Same candidates, weights and tie rule as `omp_blocks`. Default engine: `"dense"`.
  - `fit="best_rot"` for `fit_lines` / `fit_phase` / `pair_term_mux2` / `tree_spec` (C5k): the candidates of `"best"`, ordered by fewest line (phase) gates, then SUM. Only fits exact to 1e-11 on their constraints are kept.
  - `lookup_ft`, `lookup_plan_ft`, `_lookup2_ft` and `pair_term_mux2(..., ft_lookup=True)` (C5k). S's sign lookup in exact Clifford+T:
    - The table is written as F(x_i, x_j) + c·x_l (11 modes: the 2-trit sign; 20 / 28 modes: the 2-trit sign of the low trits − the top trit).
    - F = q + c₂₂x²y², with q by `ftmbu.shift2` and the x²y² part as a = y² (one C'(X)), t += c₂₂x²a (cubic shift2), a cleared by MBU.
    - Cost: 27 T per side with MBU (36 without), no synthesized gate. `reflection_circuit(lookup=)` takes the builder.
- `tests/test_c5ki.py`: 16 tests:
  - engine identity on random fits and on the 11-mode pair term;
  - `best_rot` exactness;
  - lookups exact on random 2-trit tables and on the 11/20/28-mode sign tables, both signs, with and without MBU;
  - the FT pair term with `ft_negate` + `ft_lookup` exact on all 1089 columns, for (B) 0.3 and (A);
  - an assembled FT step on a 4-mode grid against `PairwiseProduct`;
  - defaults unchanged.
  
  On the server: 126 passed (`test_c5ki`, `test_muxw`, `test_pairterm`, `test_stateprep`).
- `analysis/c5ki/c5ki.py` (sections `fft`, `cands`, `descent`, `pair`, `phi`, `step`, `totals`, `merge`) and `plot.py`. Reads `analysis/c10g/c10g.json` and `analysis/l2d/parts/pair_z3-full_*.json` / `search_z3-full_0.3_flag.json` (the baseline specs; `l2d/parts` is untracked), `analysis/l3cd/l3cd.py` (`per_factor`, `price`) and `l3cd.json` (rows, compiled-census ratios). It writes `parts/*.json` (not committed) and `c5ki.json`.

## Setup

- Grids and options as C10g / C10h / L2d:
  - 11 / 20 flux: `sym="y"`, wrapped Z label;
  - 28 full: `sym="xy"`, balanced label;
  - all grids: `fit="best"`, `flag="support"`, `junction`, `inactive="auto"`.
- FT builds: `adder="ours_ft"`, `ft_opt="mbu"`. The census is taken after `merge_1q` on the executed MBU branch, with both branches checked equal.
- **Baseline** = the FT pair term L3 uses (C10g's wrapped FT choice on 11 / 20 modes, L2d's on 28). It is rebuilt here and matches the recorded census.
- **FT price** of a census:

  T + 4(ζ9 + z9/diag · n_diag) + rz · 2 n_diag · t_RZ(δ) + ref · 3 n_nondiag · t_refl(δ)

  - n_diag = single + general.
  - The rates are Clifford+D measured (L3cd).
  - rz, ref and z9/diag are L3cd's compiled-census ratios for the grid.
  - δ is that of the grid's (B) row at N = 4, ε = 1e-3 (2.7e-9 / 6.9e-10 / 5.0e-10).
- **Search** (`cands`, `descent`):
  - Per layer: all 24 z1 orders × fits {best, rank, best_rot}, each tree priced alone.
  - Coordinate descent on the price of the whole FT pair term (with `ft_negate`, `ft_lookup`) over the pair-level fit {best, best_rot} and the K cheapest trees per layer. K = 6 (11; 20 at 0.3; 20 and 28 (A)), 4 (28 at 0.3; 20 at 0, 1), 8 (11 (A)).
  - The descent starts from the baseline spec and sweeps until nothing changes (2–3 sweeps). 9–53 whole-term builds per window.

## One pair term (FT; price in T-eq)

| grid | ΔE_tol | baseline | + C+T negation | + C+T lookup | + FT search (C5k) | C5k / baseline |
|---|---|---|---|---|---|---|
| 11 flux | 0.3 | 53 408 | 50 947 | 47 301 | **42 906** | 0.803 |
| 11 flux | 0 | 62 523 | 60 295 | 56 650 | **46 115** | 0.738 |
| 11 flux | 1 | 52 722 | 50 261 | 46 615 | **44 528** | 0.845 |
| 11 flux | (A) | 56 214 | 53 753 | 50 107 | **42 298** | 0.752 |
| 20 flux | 0.3 | 229 819 | 226 029 | 221 887 | **178 958** | 0.779 |
| 28 full | 0.3 | 350 139 | 341 614 | 333 205 | **302 648** | 0.864 |
| 28 full | (A) | 341 182 | 332 377 | 323 968 | **300 783** | 0.882 |
| 20 flux | 0 | 226 818 | 223 027 | 218 886 | **183 076** | 0.807 |
| 20 flux | 1 | 221 289 | 217 775 | 213 633 | **187 839** | 0.849 |
| 20 flux | (A) | 200 136 | 196 069 | 191 928 | **173 723** | 0.868 |

Census (T / single / general / non-diagonal / ζ9), baseline → C5k:

| grid | ΔE_tol | baseline | C5k | FT SUM | NT SUM of the FT spec | max err (all columns) |
|---|---|---|---|---|---|---|
| 11 flux | 0.3 | 62 / 21 / 180 / 51 / 34 | 162 / 11 / 150 / 41 / 22 | 432 → 700 | 414 → 510 | 3.1e-14 (1089) |
| 11 flux | 0 | 84 / 30 / 184 / 78 / 64 | 188 / 25 / 128 / 61 / 62 | 491 → 818 | 485 → 640 | 3.9e-14 (1089) |
| 11 flux | 1 | 64 / 17 / 185 / 47 / 44 | 166 / 21 / 157 / 33 / 20 | 419 → 657 | 401 → 467 | 3.2e-14 (1089) |
| 11 flux | (A) | 54 / 13 / 219 / 36 / 20 | 156 / 9 / 171 / 22 / 4 | 395 → 701 | 377 → 511 | 3.0e-14 (1089) |
| 20 flux | 0.3 | 152 / 30 / 821 / 112 / 79 | 264 / 19 / 634 / 94 / 119 | 1424 → 2128 | 1420 → 1930 | 5.8e-12 (3600) |
| 28 full | 0.3 | 206 / 119 / 1184 / 147 / 109 | 442 / 139 / 1000 / 115 / 121 | 2142 → 2910 | 2128 → 2514 | 4.4e-13 (7056) |
| 28 full | (A) | 114 / 69 / 1296 / 64 / 46 | 342 / 64 / 1175 / 26 / 6 | 1847 → 2929 | 1773 → 2477 | 9.6e-14 (7056) |
| 20 flux | 0 | 200 / 69 / 709 / 161 / 182 | 314 / 70 / 541 / 143 / 195 | 1687 → 2182 | 1713 → 2020 | 6.6e-14 (3600) |
| 20 flux | 1 | 120 / 20 / 845 / 70 / 43 | 234 / 26 / 714 / 54 / 43 | 1253 → 1755 | 1231 → 1539 | 4.6e-14 (3600) |
| 20 flux | (A) | 84 / 12 / 796 / 42 / 22 | 198 / 10 / 708 / 22 / 18 | 1113 → 1651 | 1067 → 1409 | 3.7e-14 (3600) |

- Every intermediate variant (+ negation, + lookup) was also checked on all columns (≤ 3.5e-13, leak 0).
- **Where the savings come from** (11 modes, 0.3):
  - S goes from 9 general + 8 non-diagonal gates per side to none, at +51 T per side.
  - The search removes 26 diagonals and adds 4 non-diagonal gates: one more tree block, against fewer lines in the trees, Φ and D_j.
- The descent's per-layer picks are mostly `best_rot` trees (some layers keep `best`), and the pair-level fit is `best_rot` (Φ and D_j) in every window.
- **28 modes gains least from the search (−9 % at 0.3, −7 % (A)).** K = 4 at 0.3, and the candidate tables were priced with the pre-filter `best_rot`, so a wider descent may find more.

## Per step and totals

Assembled FT order-2 step (layers-cyclic, δt = 0.1, walk kinetic), census per step, baseline → C5k:

| grid | N | T | single | general | non-diagonal | check |
|---|---|---|---|---|---|---|
| 11 flux | 3 | 310 → 810 | 105 → 55 | 951 → 801 | 255 → 205 | compiled vs `PairwiseProduct`, 3 steps, 2 states: 2.2e-13, leak 0 |
| 11 flux | 4 | 620 → 1620 | 210 → 110 | 1868 → 1568 | 510 → 410 | census |
| 20 flux | 3 | 760 → 1320 | 153 → 98 | 4192 → 3257 | 560 → 470 | census |
| 20 flux | 4 | 1520 → 2640 | 304 → 194 | 8326 → 6456 | 1120 → 940 | census |

- The baselines reproduce L3's (B) rows exactly.
- The changes are exactly (pairs per step) × (pair-term change), as L3's law assumes.

Totals to t = 6 at ε = 1e-3:
- L3cd's headline pricing: Kmax step counts, compiled census, Clifford+D measured.
- The per-pair change is applied to 2C(N,2) − ⌊N/2⌋ pair terms per step. δ is recomputed for the new factor count.
- Step counts do not change (same unitary).

| case | N = 3 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| (B) 11 | 7.62e7 → 6.11e7 | 2.93e8 → **2.34e8** | 1.52e9 → 1.21e9 | 1.27e10 → 1.02e10 | 8.07e10 → 6.43e10 |
| (B) 20 | 6.51e8 → 5.04e8 | 2.39e9 → **1.85e9** | 1.31e10 → 1.01e10 | 1.09e11 → 8.44e10 | 6.91e11 → 5.33e11 |
| (B) 28 | 2.15e9 → 1.85e9 | 7.88e9 → **6.78e9** | 4.30e10 → 3.70e10 | 3.59e11 → 3.09e11 | 2.26e12 → 1.95e12 |

- Ratios: 0.80 / 0.77 / 0.86 for (B) 11 / 20 / 28. They are flat in N and equal (±0.002) under Clifford+D unitary and Clifford+R measured.
- **(A)/(B) at N = 4 (11 modes) moves from 2.2× to 2.7×.** (A) uses the collective C6c step and is unchanged.
- **NT totals are unchanged.** The NT pair terms stay C10h's. C5i's FFT engine changes no circuit, and the Φ† / S merge was not adopted.

## C5i: the sparse fit

| | dense | FFT | same circuit |
|---|---|---|---|
| 11 flux, one pair term (FT spec, NT build) | 5.3 s | 5.0 s | yes, op for op |
| 11 flux, flag search (96 candidates) | 108 s | 109 s | all candidate rows identical |
| 20 flux, one pair term | 65.8 s | 24.6 s | yes |
| 28 full, one pair term | 440 s | 81 s | yes |
| 28 full, L2d flag search | 4992 s (L2d) | 895 s | same spec as L2d |

- On 28 modes, 91 % of a dense build was OMP, and 87 % of that was the Φ fit (m = 10; up to 13 012 candidate characters at weight cap 6, × 724 points, six caps).
- The FFT engine costs O(m 3^m) per product, against O(K N) per product for the dense one. On 11 modes both are fast.
- `_omp_fft` skips candidates whose projected Gram trace fell below 1e-10 of the original. This guards against rounding in the incremental update; no case was found where it changes a pick.

## C5i: Φ† with S

- **The frame move does not pay.** Φ is a diagonal on (Z, z1) in the original frame, and S (flag lookup, then negations) sits between Φ† and the trees. Pulling Φ† through S gives a diagonal Φ̃(Z', z1', f) in the canonical frame. On the same points and values it costs more NT SUM (walk of the cheapest of rank / OMP fits):

  | grid | points | Φ (original frame) | Φ̃ (canonical frame + flags) | S lookup per side |
  |---|---|---|---|---|
  | 11 flux | 100 | 38 | 48 | 9 |
  | 20 flux | 364 | 148 | 162 | 12 |
  | 28 full | 724 | 299 | 353 | 12 + 12 |

- **What a direct merge could save is small.** The lookup is the only diagonal in S (in the Fourier basis of the flag, which commutes with Φ†), and it already pivots on its own wire. A joint walk can at most share its 9–12 SUM per side, 2–4 % of the pair term. The negations are not diagonal.
- **In FT the question is moot.** With `ft_lookup` and `ft_negate`, S has no synthesized gate left.

## Caveats

- The FT price uses fitted per-gate rates (L3cd). The search optimizes the model census (2 R_Z per diagonal, 3 reflections per non-diagonal gate) scaled by L3cd's compiled-census ratios, not a compiled census of each candidate.
- The objective is at one δ per grid (N = 4, ε = 1e-3); the ranking does not change with δ in practice, since T is ≤ 1 % of the price.
- The 20-mode C5k pair term is exact to 5.8e-12, against ≤ 4.4e-13 elsewhere. All fits passed their 1e-8 exactness checks, and the `best_rot` fits additionally passed 1e-11 on their constraints, so the 5.8e-12 is the accumulated rounding of a longer circuit.
- `ft_lookup` needs a sign table on 2 varying trits, or on 3 varying trits that is a 2-trit table plus a linear trit; this holds on 11 / 20 / 28 modes. Otherwise `lookup_plan_ft` raises.
- Further FT levers not tried: the tree blocks' fixed V gates (2 per block, 3 reflections each) are now the largest fixed cost; a Clifford+T two-level rotation basis would remove them.

## C5k2: wider search, and classical tree levels without V gates

- **Adopted in `analysis/l3cd`:** its (B) FT rows now use C5k2 at ΔE_tol = 0.3 (C5k kept under `B_FT_C5k`); the totals below are now the l3cd headline.
- **The wider search alone does not pay.** On 28 modes (0.3) it found 300 993 T-eq against C5k's 302 648 (0.995). The setup:
  - K = 8 distinct candidates per layer (C5k used 4);
  - candidate tables rebuilt with the 1e-11 exactness filter applied before pricing;
  - two starts (C5k spec, baseline spec), which converge to the same spec.

  On 20 modes (0.3) it returns C5k's spec exactly (K = 10, starts C5k / baseline / greedy).
- **New lever: classical tree levels (`tree_classical=True`) pay −3 to −19 % per pair term, −4 % on the 20 / 28-mode (B) totals.**
  - Many tree blocks have angles 0 or π on every point: 9 of 16 blocks on 11 modes, 26 of 40 on 20, 17 of 46 on 28 (0.3; `c5k2_blocks.py` -> `c5k2_blocks.json`, the same for the lever and the adopted descent specs; 8 / 22 / 16 of them are built without V gates). Such a level is a classical step, but C5k builds it as V† (walk) V, i.e. 2–3 synthesized non-diagonal gates.
  - C5k2 builds it in exact Clifford+T with no V gate:
    - both blocks classical: t += h(c);
    - R01 classical: t += f(c), then the R12 block as usual;
    - R12 classical: the R01 block, then t → −t iff g(c)² = 1.
  - h, f, g are F₃ polynomials of degree ≤ 2 fitted on the points. Each square costs one C'(X) (3 T); the controlled negation is 12 T. g² is used so the step is clean on every input, including off-point inputs where g = 2. An earlier version controlled on g directly; it left an ancilla dirty there and failed the all-columns check on 11 modes, ΔE_tol = 0.
- **Every pair term below is exact on all physical columns, leak 0:** 1089 / 3600 / 7056 columns, ≤ 6.6e-12.

One pair term, FT price (T-eq, same pricing and δ as above):

| grid | ΔE_tol | baseline | C5k | C5k2 | C5k2 / C5k | C5k2 / baseline | spec |
|---|---|---|---|---|---|---|---|
| 11 flux | 0.3 | 53 408 | 42 906 | **41 654** | 0.971 | 0.780 | C5k spec + classical |
| 11 flux | 0 | 62 523 | 46 115 | **37 466** | 0.812 | 0.599 | C5k spec + classical |
| 11 flux | 1 | 52 722 | 44 528 | **43 982** | 0.988 | 0.834 | C5k spec + classical |
| 11 flux | (A) | 56 214 | 42 298 | 42 298 | 1 | 0.752 | C5k (classical: 1.027, not adopted) |
| 20 flux | 0.3 | 229 819 | 178 958 | **171 824** | 0.960 | 0.748 | descent with classical |
| 20 flux | 0 | 226 818 | 183 076 | **166 636** | 0.910 | 0.735 | C5k spec + classical |
| 20 flux | 1 | 221 289 | 187 839 | **184 641** | 0.983 | 0.834 | C5k spec + classical |
| 20 flux | (A) | 200 136 | 173 723 | 173 723 | 1 | 0.868 | C5k (classical: 1.000) |
| 28 full | 0.3 | 350 139 | 302 648 | **290 123** | 0.959 | 0.829 | descent with classical |
| 28 full | (A) | 341 182 | 300 783 | 300 783 | 1 | 0.882 | C5k (classical: 1.000) |

Census (T / single / general / non-diagonal / ζ9), C5k → C5k2:

| grid | ΔE_tol | C5k | C5k2 | FT SUM | NT SUM of the FT spec | max err |
|---|---|---|---|---|---|---|
| 11 flux | 0.3 | 162 / 11 / 150 / 41 / 22 | 300 / 13 / 154 / 30 / 8 | 700 → 832 | 510 → 642 | 4.8e-14 |
| 11 flux | 0 | 188 / 25 / 128 / 61 / 62 | 602 / 25 / 120 / 30 / 16 | 818 → 1542 | 640 → 1362 | 8.5e-14 |
| 11 flux | 1 | 166 / 21 / 157 / 33 / 20 | 344 / 21 / 157 / 30 / 14 | 657 → 923 | 467 → 733 | 5.2e-14 |
| 20 flux | 0.3 | 264 / 19 / 634 / 94 / 119 | 672 / 18 / 646 / 58 / 82 | 2128 → 2722 | 1930 → 2524 | 1.0e-13 |
| 20 flux | 0 | 314 / 70 / 541 / 143 / 195 | 1052 / 67 / 537 / 88 / 112 | 2182 → 3528 | 2020 → 3360 | 1.5e-13 |
| 20 flux | 1 | 234 / 26 / 714 / 54 / 43 | 432 / 28 / 712 / 42 / 24 | 1755 → 2083 | 1539 → 1867 | 6.9e-14 |
| 28 full | 0.3 | 442 / 139 / 1000 / 115 / 121 | 1270 / 134 / 967 / 100 / 82 | 2910 → 4833 | 2514 → 4455 | 6.6e-12 |

- **The trade: T goes up, non-diagonal gates and ζ9 go down.** On 20 modes (0.3): +408 T, −36 non-diagonal, −37 ζ9. The NT SUM goes up (the polynomial shifts are SUM-heavy), so NT keeps its own specs.
- **On 28 modes the search matters more than on 20.**
  - The C5k spec with classical levels alone gives 295 801 (0.977).
  - The descent with classical levels (K = 8; starts C5k + classical, and the cheapest tree per layer) reaches 290 123 (0.959). It spent 111 whole-term builds at ~70 s each.
  - On 20 modes the descent (K = 10, three starts, 178 builds) reaches 171 824 against 173 890 for the C5k spec alone.
- **On 28 modes most tree V gates remain.** Non-diagonal gates go 115 → 100 only, because most 28-mode levels are not classical (12 of 24 levels are rotations in both blocks).
- **(A) does not gain:** its single tree has no classical block on 28 modes, and on 11 modes the changed junk phases make Φ dearer (1.027), so C5k is kept.
- **Still open: the remaining V gates of rotation levels.** A two-level rotation basis needs 1/√2 entries, which qutrit Clifford+T cannot give exactly (2 is inert in Q(ζ9)). Clifford-basis alternatives (Fourier frames) need 2 constraints per point per block, i.e. about twice the lines, which costs more than the V gates (~10 % of the price).

Totals to t = 6 at ε = 1e-3 (L3cd headline pricing; its (B) FT rows already use C5k; change per pair term = C5k2 − C5k, times 2C(N,2) − ⌊N/2⌋ pair terms per step; Clifford+D measured):

| case | N = 3 | 4 | 8 | 16 | 32 | C5k2 / C5k |
|---|---|---|---|---|---|---|
| (B) 11 | 6.11e7 → 5.94e7 | 2.34e8 → **2.27e8** | 1.21e9 → 1.17e9 | 1.02e10 → 9.86e9 | 6.43e10 → 6.24e10 | 0.970 |
| (B) 20 | 5.04e8 → 4.84e8 | 1.85e9 → **1.77e9** | 1.01e10 → 9.67e9 | 8.44e10 → 8.10e10 | 5.33e11 → 5.11e11 | 0.959 |
| (B) 28 | 1.85e9 → 1.78e9 | 6.78e9 → **6.49e9** | 3.70e10 → 3.54e10 | 3.09e11 → 2.95e11 | 1.95e12 → 1.86e12 | 0.957 |

- Against the pre-C5k totals (`B_FT_preC5k`) the ratios are 0.78 / 0.74 / 0.82. They are flat in N and the same within 0.003 under Clifford+D unitary and Clifford+R.
- Per-pair-term change C5k2 − C5k (T / single / general / non-diagonal / ζ9):
  - 11: +138 / +2 / +4 / −11 / −14;
  - 20: +408 / −1 / +12 / −36 / −37;
  - 28: +828 / −5 / −33 / −15 / −39.
- **Caveat: the compiled-census ratios (`census_corr`) are L3j's, measured on circuits that still had the classical-level V gates;** they were applied unchanged.

Code and files:
- `qnu/muxw.py` (opt-in; defaults unchanged op for op):
  - `build_tree(classical=)`, `pair_term_mux2(tree_classical=)`;
  - `classical_level`, `gf3_solve`, `gf3_poly2_fit`, `gf3_squares`, `poly_shift`;
  - `_merge_lines` skips classical steps (no junction merge across them).
- `tests/test_c5k2.py`: 14 tests:
  - F₃ fits and square decompositions;
  - `poly_shift` exact on every input;
  - the negation step clean on all inputs;
  - the 11-mode FT pair term with `tree_classical` on all 1089 columns (0.3 and 0);
  - defaults unchanged.
- `analysis/c5ki/c5k2.py` (sections `lever`, `cands`, `descent`, `pair`, `totals`, `merge`; imports c5ki's helpers):
  - writes `c5k2.json` (`summary` per window; `totals`);
  - writes bulky `parts2/` (not committed).
  - `c5ki.json` and its specs are untouched.
