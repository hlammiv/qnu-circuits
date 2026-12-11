# C10f: is z_max = 4 worth it? Gates per Trotter step against truncation error

![C10f](c10f.png)

*2D grids, N = 3, order-2 Trotter step. (a) Truncation error vs z_max (from c10). (b) Near-term SUM and (c) fault-tolerant T per step: (B) pair-term product (filled, solid) and (A) collective step (open, dashed), flux (blue) and full (orange) grids. (d)–(f) Error against (B) SUM, (B) FT rotation units and (A) SUM per step; labels give z_max. Solid: μ = 0.05; dotted: μ = 0.3.*

Scripts (from the `qnu-circuits` root):
- `c10f.py <section> ... [--grids=z4-flux,...] [--dE=...] [--case=...] [--best]` merges into `c10f.json` (file lock, so sections can run in parallel). Sections:
  - `pair`: one (B) pair term per grid and ΔE_tol, NT and FT, plus the kinetic diagonal (seconds on ≤ 20 modes, about 5 min per variant on 48 modes, mostly the column check);
  - `stepb`: assembled (B) step on 11 and 20 modes (about 15 min);
  - `wsearch`: C6c-style search for the (A) basis change W on grids without a C6c preset (5–20 min on ≤ 20 modes; on 48 modes it had not finished after 70 min and was stopped);
  - `twirl`, `stepa`: (A) twirl length, W, point cost, assembled (A) step (minutes on ≤ 35 modes; 80 modes needs more than 3 GB);
  - `ref3d`: one missing 3D N = 3 reference of c10 (`--case=N3-mu0.3-3D-full-z4`, about 45 min and 5 GB);
  - `combine`: error vs cost tables (reads `../c10/c10.json`).
- `plot.py` draws `c10f.png/.pdf`.
- No change to `qnu/`.

## Setup

- Grids: `grid.modes(z_max, flux)`, 2D, z_max = 2..5. Flux: 4 / 11 / 20 / 35 modes. Full: 12 / 28 / 48 / 80 modes. z_max ≤ 4 fits 5 qutrits per neutrino, z_max = 5 needs 7.
- Physics parameters as in C5w/L1c2: `Params(mu=0.3, dm21=0.3, dm31=1.0)`, δt = 0.1 for steps, t = 0.37 for single pair terms.
- **(B) pair term**: `muxw.pair_term_mux2` with `sym="y"` (flux) or `"xy"` (full), half lines, shared Φ, label offsets (C5w defaults). Pool 4 ancillas for n = 2, 6 for n = 3 (z_max = 5).
  - **Rank fits** (`fit="rank"`, default order) on every grid, so the grids are compared like for like.
  - `fit="best", order="search"` (the C5w setting) on 4, 11, 12, 20 and 28 modes, NT at ΔE_tol = 0.3 (all three windows on 11 modes). It is 0.77–0.91× the rank-fit SUM there (table below). It takes 8 min on 20 modes and 27 min on 28 modes per pair term, and was not run on 35 / 48 / 80 modes.
  - NT: native adder (`adder="ours"`). FT: `adder="ours_ft", ft_opt="mbu"` (L1c2), counted on the executed branch; both branches have equal T (checked).
- **(B) step**, N = 3, order 2, layers-cyclic: 5 pair terms + 3 kinetic `walk` diagonals per step. The FT step uses MBU pair terms and the walk kinetic (0 T, general rotations), i.e. L1c2's "MBU + walk".
- **(A) step**, N = 3, order 2, kg ordering: kinetic, then 2L − 1 point bodies (C6c, fused, census after `merge_1q`). W is the C6c preset on 11 / 28 / 35 modes, the result of a new C6c-style search on 4 / 12 / 20 modes, and the `build_W_opt` default (no search) on 48 / 80 modes.
- **Census**: SUM and two-qutrit depth after `merge_1q`. FT: T count, and rotation units in model (ii) (single-level 1, general diagonal 2, non-diagonal 2), as in C5w/L1c2. The NT circuits' T count is not meaningful.
- **Error**: c10's observable O(t) = ⟨n_{e, z_a}⟩, error = max_t |O − O_ref| against the family's largest grid (2D flux: z_max = 7, 67 modes; 2D full: z_max = 6, 112 modes). c10 already had the 2D N = 3 references; only the 3D ones were missing (C10f.3 below).

## Exactness checks

Every circuit that is costed here was checked.
- **(B) pair terms**: against `U_pair_rank1` (global phase included), on all physical columns for 4 / 11 / 12 modes (144 / 1089 / 1296) and on 300 random columns otherwise. Max error 2.8e-12 (48 modes), ≤ 8e-13 elsewhere. Leak 0 on every column.
- **(B) steps** (11 and 20 modes, NT and FT): 3 compiled steps vs `PairwiseProduct`, error ≤ 3.4e-13, piece leak 0. The per-step census equals 5 × pair term + 3 × kinetic **exactly** (SUM and T), e.g. 20 modes NT 10156 = 5 × 2015 + 3 × 27.
- **(A) W**: `build_W_opt` checks both special columns (≤ 1e-10) and unitarity on every grid.
- **(A) one point** at N = 2, against the exact group exponentials (global phase included), 200 random momentum pairs with random flavors (60 on 48 modes; the 80-mode (A) circuits were costed from the register census only and not simulated), NT and FT: error ≤ 2.6e-13, leak 0.
- **(A) point cost** fits a N + b C(N,2) exactly at N = 2, 3, 4 on every grid (b = 9 SUM, as in C6c).
- The 11-mode numbers reproduce C5w / L1c2 / C6c: (B) best fit 548 / 681 / 543 SUM per pair term, (B) MBU 146 T per pair term (0.3), (A) step 21012 SUM and 38610 T.

## C10f.1 Cost per order-2 step, N = 3

**(B) pair term and step, ΔE_tol = 0.3** (rank fits; "best" = `fit="best"`, order search):

| grid | M | pair SUM (best) | pair FT T | pair FT units | step NT SUM (best) | step depth₂ | step FT T | step FT units |
|---|---|---|---|---|---|---|---|---|
| z2 flux | 4 | 264 (240) | 126 | 136 | 1335 (1215) | 805 | 630 | 722 |
| z2 full | 12 | 753 (686) | 168 | 791 | 3813 (3478) | 2873 | 840 | 4033 |
| **z3 flux** | **11** | **662 (548)** | **146** | **757** | **3349 (2779)** | 2699 | **730** | **3887** |
| z3 full | 28 | 2696 (2235) | 240 | 3826 | 13594 (11289) | 12419 | 1200 | 19340 |
| **z4 flux** | **20** | **2015 (1551)** | **218** | **2879** | **10156 (7836)** | 9201 | **1090** | **14572** |
| z4 full | 48 | 6717 | 312 | 10564 | 33798 | 32483 | 1560 | 53180 |
| z5 flux | 35 | 5296 | 374 | 8089 | 26630 | 24810 | 1870 | 40763 |
| z5 full | 80 | not finished (one rank-fit build + check ran > 70 min; stopped) | | | | | | |

The kinetic walk costs 5 / 16 / 13 / 38 / 27 / 71 / 50 / 120 SUM per register on 4 / 12 / 11 / 28 / 20 / 48 / 35 / 80 modes.

**(B) pair term vs ΔE_tol** (NT SUM / FT T, rank fits):

| grid | ΔE_tol = 0 | 0.3 | 1 |
|---|---|---|---|
| z3 flux (11) | 805 / 192 | 662 / 146 | 695 / 144 |
| z3 full (28) | 3002 / 264 | 2696 / 240 | 2353 / 168 |
| z4 flux (20) | 2415 / 292 | 2015 / 218 | 1685 / 168 |
| z4 full (48) | 7924 / 436 | 6717 / 312 | 5077 / 168 |
| z5 flux (35) | 7674 / 666 | 5296 / 374 | 3818 / 264 |

**(A) collective step**:

| grid | M | non-null Z | L (= min. lattice index) | W source | W+flags+W†, per register NT SUM / FT T | point N = 3 NT SUM / FT T | step NT SUM | step FT T | step FT units |
|---|---|---|---|---|---|---|---|---|---|
| z2 flux | 4 | 5 | 6 | search | 26 / 48 | 117 / 144 | 1320 | 1584 | 1116 |
| z2 full | 12 | 33 | 35 | search | 158 / 264 | 507 / 792 | 35049 | 54648 | 19956 |
| **z3 flux** | **11** | 27 | **28** | C6c preset | 116 / 234 | 381 / 702 | **21012** | **38610** | **16596** |
| z3 full | 28 | 93 | 105 | C6c preset | 404 / 702 | 1245 / 2106 | 260337 | 440154 | 115584 |
| **z4 flux** | **20** | 57 | **66** | search | 254 / 582 | 795 / 1746 | **104244** | **228726** | **66207** |
| z4 full | 48 | 165 | 183 | default (no search) | 858 / 1542 | 2607 / 4626 | 951786 | 1688490 | 311346 |
| z5 flux | 35 | 113 | 125 | C6c preset | 458 / 960 | 1407 / 2880 | 350511 | 717120 | 163152 |
| z5 full | 80 | 293 | 323 | default (no search) | 1798 / 2502 | ≈ 5420 / 7500 | ≈ 3.5 M (formula) | ≈ 4.8 M (formula) | — |

- The twirl length L equals the exhaustive minimal sublattice index on every grid; the new values are **L = 66 (20 modes)**, **183 (48)**, 323 (80), 6 (4) and 35 (12).
- L is 1.04–1.2 × the number of non-null blocks, i.e. it grows like M².

## C10f.2 Accuracy vs cost

Truncation error at N = 3 (c10, 2D), and the cost multiplier of each grid relative to the 11-mode flux grid (rank fits for (B)):

| grid | M | err μ = 0.05 | err μ = 0.3 | (B) NT SUM | (B) FT T | (B) FT units | (A) NT SUM | (A) FT T |
|---|---|---|---|---|---|---|---|---|
| z2 flux | 4 | 0.174 | 0.499 | 0.40× | 0.86× | 0.19× | 0.06× | 0.04× |
| **z3 flux** | **11** | **0.097** | **0.371** | **1** (3349) | **1** (730) | **1** (3887) | **1** (21012) | **1** (38610) |
| **z4 flux** | **20** | **0.054** | **0.122** | **3.0×** | **1.5×** | **3.7×** | **5.0×** | **5.9×** |
| z5 flux | 35 | 0.030 | 0.069 | 8.0× | 2.6× | 10.5× | 16.7× | 18.6× |
| z2 full | 12 | 0.365 | 0.604 | 1.1× | 1.2× | 1.0× | 1.7× | 1.4× |
| z3 full | 28 | 0.158 | 0.110 | 4.1× | 1.6× | 5.0× | 12.4× | 11.4× |
| z4 full | 48 | 0.064 | 0.034 | 10.1× | 2.1× | 13.7× | 45× | 44× |

N = 2 for comparison (c10): flux z3 → z4 goes 0.064 → 0.036 (μ = 0.05) and 0.151 → 0.081 (μ = 0.3); full z3 → z4 goes 0.065 → 0.026 and 0.051 → 0.022.

## C10f.3 3D N = 3 references (finished)

The three cases c10 left open all finished (exact Fock-sector evolution, same setup and observable as c10, `ref3d` keys in `c10f.json`):

| case | modes | sector dim | wall time | O(T) |
|---|---|---|---|---|
| N = 3, μ = 0.05, 3D full z_max = 4 | 256 | 95032 | 44 min | 0.938 |
| N = 3, μ = 0.3, 3D full z_max = 4 | 256 | 95032 | 47 min | 0.576 |
| N = 3, μ = 0.3, 3D flux z_max = 5 | 217 | 12547 | 1 min | 0.565 |

- c10's stop was a time budget, not memory: the 3D-full sector has 95k states and 28M nonzeros (about 0.5 GB CSR, 5 GB peak while building it), and `expm_multiply` over the 81 time points takes about 45 min on one thread. The 3D-flux z_max = 5 case was simply never reached in c10's run; it takes a minute.
- Updated 3D convergence (error to the family's largest grid):

  | family | N, μ | z_max = 2 | 3 | 4 | ref |
  |---|---|---|---|---|---|
  | 3D full | 3, 0.05 | 0.256 | **0.027** | — | z4 (256) |
  | 3D full | 3, 0.3 | 0.195 | **0.018** | — | z4 (256) |
  | 3D flux | 3, 0.3 | 0.225 | 0.062 | **0.022** | z5 (217) |
  | 3D flux | 3, 0.05 | 0.253 | 0.088 | 0.030 | z5 (217) (c10) |

- 3D full converges about 10× per z_max step at N = 3, as at N = 2 (c10). With these references, N = 3 shows the same pattern as N = 2: the full family converges fastest.

## Findings

- **(B) is cheap to grow; (A) is not.**
  - (B) per-step NT SUM goes 3349 → 10156 (3.0×) from z_max = 3 to 4 on flux grids. With the best fits it is 2779 → 7836 (2.8×). It scales roughly as M^1.7–1.9 (the W trees, Φ and the flavor stage grow with the number of blocks and pairs; the adder and S do not).
  - FT T per (B) step grows only 1.5× (730 → 1090), because T comes from the adder and the flavor flags, not from W. FT rotation units grow 3.7× (3887 → 14572); rotations are now the leading FT cost (L1c2), so the FT multiplier is set by the synthesis cost per rotation: between 1.5× (rotations free) and 3.7× (rotations dominant).
  - (A) per-step cost grows 5.0× (NT SUM) and 5.9× (FT T), because both the twirl length (28 → 66) and the per-register W (116 → 254 SUM) grow.
- **What z_max = 4 buys (flux, N = 3):** the error to the z_max = 7 reference drops 1.8× at μ = 0.05 (0.097 → 0.054) and 3.0× at μ = 0.3 (0.371 → 0.122). At N = 2 it is 1.8× at both μ. In (d), at μ = 0.05 the flux curve is a straight line, error ∝ SUM^−0.5 to SUM^−0.6 on every segment, so z_max = 4 is neither especially good nor bad value there. At μ = 0.3 the z3 → z4 segment is the steepest one (error ∝ SUM^−1.0, against −0.3 for z2 → z3 and −0.6 for z4 → z5): this is where z_max = 4 pays most.
- **Flux vs full at equal (B) cost.**
  - Full grids cost 2.9–4.1× more (B) SUM per step than flux grids at the same z_max (more modes and more blocks), but converge faster.
  - z4 flux (20 modes, 10156 SUM) and z3 full (28 modes, 13594 SUM) cost about the same. Their errors are 0.054 / 0.122 (flux) and 0.158 / 0.110 (full) at μ = 0.05 / 0.3.
  - z4 full (48 modes, 33798 SUM) reaches 0.064 / 0.034; z5 flux (35 modes, 26630 SUM) reaches 0.030 / 0.069.
  - So per gate neither family dominates: flux is better at μ = 0.05, full at μ = 0.3. The errors are measured against different limits (c10: the flux cut is a different physical model), so this comparison says how fast each model converges, not which is closer to the isotropic answer.
- **In FT T, (B) grows slowly with z_max.** z4 full costs 1560 T per step, 2.1× the 11-mode step.
- **(A) on full grids is expensive.** z3 full is already 12× the 11-mode (A) step (260k SUM, 440k T); z4 full is 45× (952k SUM, 1.69M T per step, with the unsearched W).

## Recommendation (C10f)

- **(B), the pairwise product: make z_max = 4 flux (20 modes) the standard grid.** It keeps 5 qutrits per neutrino, costs 3.0× the NT SUM of the 11-mode step (2.8× with the C5w best fits: 7836 vs 2779 SUM), 1.5× the T and 3.7× the FT rotation units, and cuts the N = 3 truncation error 1.8× (μ = 0.05) to 3.0× (μ = 0.3). Keep the 11-mode grid as the small hardware demonstration grid and as the regression grid.
- **Add the full grid as the isotropic control for (B), at z_max = 3 (28 modes) for near-term runs and z_max = 4 (48 modes) for resource estimates.** z3 full costs about the same as z4 flux (13.6k vs 10.2k SUM) at the same 5 qutrits, and z4 full is the cheapest grid with N = 3 error ≤ 0.065 at both μ. Report the two families side by side: they are different models (c10), and the full family is the one that approximates isotropic physics.
- **(A), the collective step: stay at z_max = 3 flux (11 modes).** At z_max = 4 the step costs 5× (104k SUM, 229k T per step) for the same 1.8–3× accuracy gain, and (A)'s case at small N is exact antisymmetry, not accuracy per gate (C6). Full grids are not useful for (A) at near-term scale (z3 full: 260k SUM per step). If (A) is run on 20 modes, extend the W search first: with only 3 seeds it already cut the per-register cost 25% below the default (338 → 254 SUM).

## Open items

- `fit="best"` (OMP over all lines) was run up to 28 modes (27 min for one pair term). On 35 / 48 / 80 modes the rank-fit numbers are upper bounds; the 11 / 20 / 28-mode ratios (0.83× / 0.77× / 0.83×) suggest a similar saving.
- The (A) W search on 48 modes (all special-code pairs, 2 column orders, greedy + 1 seed) was stopped after 70 min, NT and FT, to keep the shared machine's load down. The 48-mode (A) rows use the `build_W_opt` default W; on 11 / 12 / 20 / 28 / 35 modes the searched W is 10–25% cheaper per register than that default (NT SUM 130 / 176 / 338 / 460 / 510 → 116 / 158 / 254 / 404 / 458; FT T 10–24% lower), so the 48-mode (A) cost is an upper bound by about that margin.
- The (B) pair term on 80 modes did not finish: the first variant (NT, rank fit, build plus 300-column check) was still running after 74 min and was stopped. z_max = 5 full needs 7 qutrits per neutrino, so it is outside the C10f question.
- The (A) step on 80 modes was not assembled (the job needed more than 3 GB locally and was stopped on the shared machine to keep its load down). The table gives 2L × point(N = 3) from the default-W register cost (1798 SUM / 2502 T per register); this formula overestimates the assembled step by about 1.5% on 11 modes.
- Single-level line gates (L1c2's FT option) and the flagsq kinetic were not costed on the new grids; the FT rows use general lines and the walk kinetic.
- The wrapped / label Z encodings of C10a (18 instead of 60 SUM per adder on 11 modes) are not used; with them the (B) numbers drop by about 5 × 84 SUM per step on 11 modes. On 20 modes the alias-free wrap is (2, 3) trits, 39 instead of 60 SUM per adder.
