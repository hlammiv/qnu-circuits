# C5: state preparation W and the first full pair term

> **Referee pass (2026-12-10).** The mux walk's phase gates are mostly general diagonals, not single-level phases (census by type: `recount_by_type.py`, `.out`, `.json`). With exact ζ9-class gates excluded and a general or two-level gate counted as two phases, the Givens W is the FT choice above ≈8–25 T per phase. Mux stays the NT choice. Statements below are corrected in place.

![cost of one pair term by piece](c5_costs.png)

*One pair term in treatment (A), broken down by piece: the adder (A and A†), W and W†, and the flavor stage.*
- *Left: near-term SUM count, with the multiplexed-tree W and the fitted-diagonal flavor stage.*
- *Middle and right: fault-tolerant T count and number of non-Clifford+T single-qutrit gates for three variants: G/C3 = flag/Givens W with the C3 multiplexer; M/C3 = multiplexed-tree W with C3; M/fit = multiplexed-tree W with the fitted flavor stage.*
- *Every bar is a built circuit, verified as described in "Verification" below.*

Code:
- `qnu/stateprep.py`: W, its building blocks, `check_W`, and a sparse simulator;
- `qnu/pairterm.py`: the pair term A† W M W† A and its verification.

Tests: `tests/test_stateprep.py` and `tests/test_pairterm.py`. The default set takes about 60 s; the 28/35-mode W and the full 1089-column checks are marked `slow`.

Scripts:
- `w_designs.py` writes `w_costs.csv` and `w_block_costs.csv`;
- `pair_term.py` writes `pair_costs.csv` and `pair_verify.csv`;
- `plot_costs.py` draws the figure above.

Run each from the qnu-circuits root:

```
bash -c 'ulimit -v 3500000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 3600 python3 analysis/c5/w_designs.py'
bash -c 'ulimit -v 3500000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 5400 python3 analysis/c5/pair_term.py'   # about 1 h; append variant names to rerun only those
python3 analysis/c5/plot_costs.py
```

We use two metrics:
- **near-term (NT)**: the number of SUM-type gates (`resources.nearterm_counts`); single-qutrit gates are free.
- **fault-tolerant (FT)**: the T count and T depth (`resources.ft_counts`), plus the number of non-Clifford+T single-qutrit gates. These are split into:
  - `n_rot`: angles that depend on the data or on t;
  - `n_fixed`: fixed angles that do not depend on the data.

## What W has to do (and what it does not)

W only has to satisfy W|Z, r_Z⟩ = e^{iα_Z}|Z, f̂_Z⟩ for each non-null Z. The identity W M W† = 1 + Σ_Z P_Z ⊗ (U_F − 1) holds for any W that preserves Z and returns its ancillas clean, provided M is the identity on null-Z physical states. That gives three freedoms that the designs exploit:
- the **global phase of each block is free**: one offset per term in the final phase diagonal of the tree, and the Givens W needs no phase fix-ups at all;
- **W's action on every other input is free**: `test_W_free_on_other_inputs`;
- **null and unphysical Z are don't-cares** for control pruning.

## C5.0–C5.5 building blocks (all exact to about 1e-13 against dense targets)

| block | SUM | note |
|---|---|---|
| C5.0 single-qutrit prep (a,b,c) | 0 | R01, R12, diag phase |
| C5.1 toy pair step, 27×27 | — | W [ctrl-U_F] W† = exp(−iλt\|f⟩⟨f\|⊗Π_sym) |
| C5.2/3 uniformly controlled R^{jk}, c controls | 3^c (fixed φ), 3·3^c (varying φ) | diagonal synthesized by a SUM walk |
| C5.4 two-qutrit prep (Möttönen, k=2) | 9 | |
| C5.5 C5.4 multiplexed on one Z qutrit | 36 | |

## C5a/b: W designs on the full grid

**(i) mux: a multiplexed Möttönen tree.**
- Each level of the z1 trits uses uniformly controlled R01 and R12. The controls are all Z trits plus the trits above that level.
- Each rotation is V diag(e^{−iθ/2}, e^{iθ/2}, 1) V†, so only a diagonal needs to be synthesized.
- The angle functions are fitted with a sparse real Fourier interpolation that uses only the points that are actually specified (physical (Z, prefix)). Characters are added greedily in Hamming-weight order. This is the control pruning/fusion of arXiv:2503.08866 [Balaji:2025afl], applied to don't-cares.
- The diagonal is then a walk over the Fourier support: a TSP heuristic on Z_3^m, exact BFS when small.
- No ancillas, T = 0, but almost every single-qutrit gate is an arbitrary rotation.

**(ii) givens: a per-block flag plus Givens steps.**
- Per Z, one shared flag on the **minimal set of Z trits that separates Z** from the other physical Z codes: 2–4 trits instead of 6 on 11 modes.
- Under the flag:
  - one transfer ref → u₁ (a controlled X shift, or a two-level swap when the shift cannot be pruned);
  - u−1 data splits;
  - one fixed split per unordered pair u → (u − Eu)/√2, which uses the antisymmetry.
- Each step is a Clifford SUM ladder from the pivot, then a pruned-control phase reflection U = V diag(e^{iγ},1,1) V† (a generalized Householder), then the inverse ladder. The order of the steps is a Prim tree on Hamming distance.
- NT: controlled diagonals natively. FT: a Toffoli-style tree onto one flag, then h = (y−v)² + (t−l)², at 12 T per control.
- `joint` prunes over Z∪z1 per step with no shared flag. It is always worse.

Measured costs of W alone (`w_costs.csv`). Every row passes `check_W` on every non-null block: max error ≤ 4e-12, zero leakage, ancillas returned to |0⟩.

| grid | tr. | design | SUM | depth | T | n_rot | n_fixed | anc |
|---|---|---|---|---|---|---|---|---|
| 11 | A | **mux** | **346** | 341 | 0 | 307 | 16 | 0 |
| 11 | A | givens-nt | 1502 | 1220 | 789 | 192 | 552 | 3 |
| 11 | A | **givens-ft** | 2261 | 1885 | **2073** | **69** | 150 | 5 |
| 11 | A | givens-nt-joint | 2573 | 2023 | 1296 | 345 | 963 | 3 |
| 11 | A | givens-ft-joint | 3593 | 2755 | 3405 | 69 | 150 | 5 |
| 11 | B0 | mux-layered(4) | 452 | 430 | 2 | 400 | 64 | 0 |
| 11 | B0 | givens-nt | 1720 | 1411 | 762 | 12 | 867 | 3 |
| 11 | B0 | givens-ft | 2515 | 2059 | 2253 | 6 | 177 | 5 |
| 28 | A | mux | 2282 | 2282 | 8 | 2121 | 16 | 0 |
| 28 | A | givens-nt | 12826 | 10595 | 5367 | 3099 | 4971 | 5 |
| 28 | A | givens-ft | 19933 | 16569 | 18651 | 807 | 1086 | 7 |
| 28 | B0 | mux-layered(7) | 3978 | 3884 | 2 | 3517 | 112 | 0 |
| 28 | B0 | givens-ft | 22287 | 17823 | 20481 | 180 | 1395 | 7 |
| 35 | A | mux | 3072 | 3069 | 0 | 2917 | 22 | 0 |
| 35 | A | givens-nt | 23511 | 19360 | 10767 | 5661 | 8184 | 6 |
| 35 | A | givens-ft | 35385 | 28565 | 33375 | 1386 | 1725 | 8 |
| 35 | B0 | mux-layered(15) | 7676 | 7548 | 3 | 6715 | 314 | 0 |
| 35 | B0 | givens-ft | 41058 | 30017 | 37350 | 99 | 1929 | 10 |

**The choice per metric, for W alone.**
- **NT: mux.** It uses 4–8× fewer SUM gates than givens-nt, and no ancillas.
- **FT: depends on the cost model (see the census below); with per-phase costing, the Givens W.**
  - Givens-ft uses fewer data-dependent angles: n_rot is 2–4× lower. But it pays 2–33k T for that, and it adds fixed-angle non-Clifford+T gates (`n_fixed`, three per antisymmetric split).
  - Count every non-Clifford+T single-qutrit gate (n_rot + n_fixed) at c T each. Givens-ft then beats mux only if c > 2073/(323−219) ≈ 20 (11 modes) or c > 18643/(2137−1893) ≈ 76 (28 modes). It never wins on 35 modes, where it has more of these gates (3111 vs 2939) and 33k more T.
  - Correction: the rotations of mux are mostly *general* diagonals diag(1,e^{iα},e^{iβ}) produced by the SUM walk (565 general vs 77 single-level of 698 gates on 11 modes), not single-level phases. The data splits of givens are two-level unitaries, but 120 / 1138 / 1888 of its gates are ζ9-class, exact with ≤2 ancillas.
  - The same holds for the whole pair term (next section).

**Treatment (B).**
- The Givens W handles every energy class of a Z with one circuit: class j uses the j-th unphysical z1 code as its reference. The flavor label is then the pruned Z trits plus the z1 trits whose reference differs.
- The mux tree needs reference 0, so (B) uses one layer per class index: 4/7/15 layers on 11/28/35 modes.
- B0 costs 1.1–1.3× (A) for givens. It costs 1.3–2.5× (A) for mux, because the layer count grows.
- (B) has far fewer data rotations (n_rot 6–180 vs 69–1386), because most classes have support 2 and their state is fixed by the antisymmetry.

**Cost against block size** (`w_block_costs.csv`, givens, one block):
- the cost grows linearly in the support s;
- linear fits: NT ≈ 15–24 SUM per amplitude; FT ≈ 25–34 T per amplitude (slope grows with the number of Z trits); data rotations = 3(u−1) per block;
- **estimate** for W over a grid: T_W ≈ 34·Σ_Z s_Z and SUM_W ≈ 24·Σ_Z s_Z, with Σ s = 100 / 724 / 1150 on 11 / 28 / 35 modes;
- mux SUM ≈ the number of distinct (Z, prefix) tree points after Fourier fitting: 346 SUM for 437 points on 11 modes.

## C5c: one full pair term A† W M W† A

The circuit is: the adder A (Z = z1 + z2 written onto fresh Z wires), W†, the flavor stage M, W, then A†. The flavor stage M is exp(−iθ_Z Π_sym) on the two flavor qutrits, multiplexed on the Z label and controlled on z1 = reference.

Flavor-stage options:
- **C3**: the C3 multiplexer `flavor.controlled_flavor_gate`, with the label pruned to 4 of 6 Z trits on 11 modes (the smallest set that keeps physical Z with different θ apart);
- **fit**: the frame V†B12…B12V once, a flag y for z1 = ref, h = (y−v)² − (t+1)², then one fitted diagonal on (label, h).

Adder options:
- `ours`: native;
- `ours_ft`: Clifford+T exact;
- `bcrs`: the unsigned BCRS code Z + 3^n − 1.

**Verification** (`pair_verify.csv`, `pair_term.py`). Each column is compared with `evolution.U_pair_rank1`, exactly, global phase included; leakage is any amplitude outside the physical subspace or on dirty ancillas.
- 11 modes: all 1089 physical columns at t = 0.37, 0.9, 2.1, for every variant in (A) and in (B) with ΔE_tol = 0.
- 28 and 35 modes, (A): 400 random columns at t = 0.9.
- 58 runs in total. Max error 1.1e-11, max leakage exactly 0.

### Costs on 11 modes, treatment (A) (measured, t = 0.9)

| variant | adder | W + W† | flavor | **total** | depth | qutrits (anc.) |
|---|---|---|---|---|---|---|
| **NT: mux W + fit** (SUM) | 120 | 692 | 108 | **920** | 800 | 18 (8) |
| NT: mux W + C3 (SUM) | 120 | 692 | 403 | 1215 | 1097 | 17 (7) |
| NT: givens W + fit (SUM) | 120 | 3004 | 108 | 3232 | 2560 | 18 (8) |
| NT: givens W + C3, BCRS adder (SUM) | 176 | 3100 | 403 | 3679 | 2936 | 17 (7) |
| **FT: mux W + fit** (T / non-Cl.+T 1q) | 288 / 0 | 0 / 646 | 48 / 52 | **336 / 698** | T-depth 124 | 18 (8) |
| FT: mux W + C3 (T / 1q) | 288 / 0 | 0 / 646 | 2454 / 15 | 2742 / 661 | 1518 | 23 (13) |
| FT: givens W + C3 (T / 1q) | 288 / 0 | 4146 / 438 | 2454 / 15 | 6888 / 453 | 5206 | 23 (13) |
| FT: givens, interleaved (T / 1q) | 288 / 0 | 5166 / 467, W M W† together | — | 5454 / 467 | 4312 | 25 (15) |
| FT: givens W + C3, BCRS adder (T / 1q) | 480 / 0 | 4242 / 438 | 2454 / 15 | 7176 / 453 | 5396 | 23 (13) |

Treatment (B), ΔE_tol = 0, 11 modes (measured):

| variant | SUM | T | non-Cl.+T 1q |
|---|---|---|---|
| NT: mux W (4 layers) + fit | 1424 | 196 | 1196 |
| NT: givens W + fit | 4056 | 1548 | 2286 |
| FT: mux W + fit | 1604 | 484 | 1116 |
| FT: mux W + C3 | 5348 | 4420 | 954 |
| FT: givens W + C3 | 11682 | 11142 | 380 |
| FT: givens, interleaved | 7614 | 7074 | 416 |

### Larger grids, treatment (A) (measured: built and sample-verified)

| grid | NT: mux + fit, SUM | FT: mux + fit, T / 1q | FT: mux + C3, T / 1q | FT: givens + C3, T / 1q | FT: givens interleaved, T / 1q |
|---|---|---|---|---|---|
| 11 | 920 | 336 / 698 | 2742 / 661 | 6888 / 453 | 5454 / 467 |
| 28 | 4900 | 352 / 4433 | 12442 / 4292 | 49728 / 3804 | 40014 / 3881 |
| 35 | 6526 | 360 / 6059 | 13194 / 5935 | 79944 / 6279 | 72222 / 6337 |

**Dominant piece.**
- NT: W + W† is 75% / 93% / 94% of the SUM count on 11 / 28 / 35 modes.
- FT, best variant (mux + fit):
  - W + W† carries 93–97% of the non-Clifford+T gates, mostly general diagonals;
  - the T count, 336–360, is mostly the Clifford+T adder (288).
- FT with the C3 multiplexer: the flavor stage dominates the T count (2.5k–13k T).
- FT with the Givens W: W dominates the T count (60–83%).

**Chosen design per metric.**
- **NT: mux W + fit flavor**, with the `ours` adder.
- **FT: Givens W (interleaved) + C3 flavor, under per-phase costing.**
  - Census by gate type (`recount_by_type.out`), with model (i) every non-Clifford+T gate = 1 unit, and model (ii) single-level = 1, general diagonal = 2, two-level (nondiag) = 2, ζ9-class excluded (exact with ancillas):

| grid | variant | T | ζ9 | single | general | nondiag | units (i) | units (ii) |
|---|---|---|---|---|---|---|---|---|
| 11 | mux/fit | 336 | 22 | 77 | 565 | 34 | 698 | 1275 |
| 11 | G/C3 | 6888 | 120 | 39 | 0 | 294 | 453 | 627 |
| 11 | G/interleaved | 5454 | 120 | 53 | 0 | 294 | 467 | 641 |
| 28 | mux/fit | 352 | 104 | 1279 | 3016 | 34 | 4433 | 7379 |
| 28 | G/C3 | 49728 | 1138 | 140 | 0 | 2526 | 3804 | 5192 |
| 28 | G/interleaved | 40014 | 1138 | 217 | 0 | 2526 | 3881 | 5269 |
| 35 | mux/fit | 360 | 0 | 409 | 5604 | 46 | 6059 | 11709 |
| 35 | G/C3 | 79944 | 1888 | 241 | 0 | 4150 | 6279 | 8541 |
| 35 | G/interleaved | 72222 | 1888 | 299 | 0 | 4150 | 6337 | 8599 |

  - Break-even T per unit above which Givens beats mux/fit: model (i) 27 / 78 / never (G/C3) and 22 / 72 / never (interleaved) on 11 / 28 / 35 modes; model (ii) 10 / 23 / 25 (G/C3) and 8 / 19 / 23 (interleaved).
  - Any realistic single-phase synthesis costs more than ≈25 T, so under model (ii) the Givens W is the FT choice. Model (i) is kept for comparison; it treats a general diagonal as one gate.

**Estimates** (not built; fits to the three measured grids, with Σs = Σ_Z s_Z the total support of the f̂_Z):
- NT pair term ≈ 120 + (5.3–7)·Σs SUM; W + W† costs 6.9 / 6.3 / 5.3 SUM per amplitude on the measured grids, falling slowly with size;
- FT pair term (mux) ≈ 290–360 T + (5.3–7)·Σs non-Clifford+T gates, mostly general diagonals.
- Σs = 100 / 724 / 1150 on 11 / 28 / 35 modes (C4). Larger grids need Σs from `qnu.grid`.

## Design notes and findings
- **Free per-block phase.** The fit absorbs one free offset per term, which lowers the Fourier support (`fit_sparse_fourier(..., groups=)`).
- **Don't-cares.** Only the (Z, z1-prefix) points that are actually used are fitted. Null and unphysical Z are not, and neither are other inputs (W only has to map the reference correctly).
- **Treatment (B) with one Givens W.** The j-th class of a Z uses the j-th unphysical z1 code as its reference. The flavor label is then the pruned Z trits plus the reference trits that vary between classes. A swap transfer is used where the X shift cannot be pruned: 9 / 103 / 68 of them on 11 / 28 / 35 modes.
- **Interleaved FT assembly.** Per Z: flag, steps†, D_Z, steps, unflag, inside one V†B12…B12V frame. It saves 10–21% T over global Givens assembly.
  - It is exact only if the Z flag separates Z from every physical Z, null ones included, because null-Z states can sit on block-Z z1 codes.
  - A first version that separated Z only from the non-null Z failed (error 1e-2). It was fixed and is now checked in `test_pair_term_interleaved_sampled`.
- **Label pruning.** The C3 label needs 4 of 6 Z trits on 11 modes.
- **Adders.** BCRS works through the same pipeline (unsigned Z code). It costs more in both metrics: 176 vs 120 SUM, and 480 vs 288 T, as `analysis/c1a` predicts.

## Open issues
- **Synthesis constant.** The FT choice flips at ≈8–25 T per phase (model ii); it ties to C3d and to costing the ζ9-class gates with ancillas.
- **Single-level tree W.** A mux walk whose phases are single-level by construction (or phase-gradient rotations) could reverse the FT choice; not built.
- **Serial depth.** The mux tree is serial: SUM depth ≈ SUM count. Parallelizing the Fourier walk across levels is not done.
- **Treatment (B) for mux.** Mux needs one layer per class index (4 / 7 / 15 layers), or a class register (C7b).
- **Givens W.** A fixed antisymmetric split costs 3 fixed non-Clifford+T gates. An exact (u − Eu)/√2 gate would remove 150–1700 of them, but this does not change the ranking above.
- **C3 multiplexer.** It is the T bottleneck whenever it is used. The fitted flavor stage avoids it; C3c (unary iteration) is still open for the C3 route.
- **Sample-only checks.** The 28/35-mode pair terms are checked on 400 sampled columns. W on those grids is checked on every block (`w_costs.csv`).
- **Package files.** No existing package file was modified, and no bug was found in them.
