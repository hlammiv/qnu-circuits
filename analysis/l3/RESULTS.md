# L3: resource estimates for (A) and (B)

![l3](l3.png)

*Order-2 Trotter step, μ = 0.3, dm21 = 0.3, dm31 = 1.0, ΔE_tol = 0.3 for (B). Markers are built circuits (censused); dotted lines are the formulas below, i.e. extrapolations.*
- *(a) Near-term two-qudit gates per step vs N: (A) collective step (C6c) on 11 / 20 flux modes, (B) pairwise step (C5j / L2d) on 11 / 20 / 28 modes, and the forward-scattering baseline of Turro et al. (qutrit CX and qubit CNOT).*
- *(b) FT T-equivalents per step: T + 39 ζ9 + c(δ) × rotation units, PG synthesis model at δ = 1e-10 (c = 1368 T per unit).*
- *(c) Total FT cost to t = 6 vs target Trotter error ε. The synthesis budget is also ε, so the total error is ≤ 2ε. Lines: PG model. Bands at N = 4: LB to MP models. N = 16 is extrapolated.*
- *(d) Our cost per step divided by the Turro et al. cost per step.*

Scripts (from the `qnu-circuits` root):
- `l3.py census`: the (A) step on 11 modes for N = 2–8 and 16, NT and FT. This is a census only, with no simulation. It takes about 6 min and the log is `census.out`.
- `l3.py bound`: commutator norms for the pairwise Strang step. It takes about 2 min.
- `l3.py tables` (the default): reads the json files of c6c, c10f, c5j, l1c2, l2d, l2a, m1, c6e2, c6e3 and l1c, writes `l3.json` and prints `l3.out`.
- `plot.py`: draws `l3.png/.pdf`.
- No change to `qnu/`.

## Setup

- **Cost model.** It is the census of the earlier tasks (`twirl.census` after `merge_1q`).
  - NT: SUM count and two-qutrit depth (depth₂).
  - FT: T, T-depth, ζ9-class gates, and rotations by kind (single-level, general diagonal, non-diagonal). Units (ii) count single = 1, general = 2, non-diagonal = 2.
  - The T count of an NT circuit is not meaningful.
- **Circuits.**
  - (A): M1/L2a circuit with the C6c W, kg ordering and the walk kinetic. 11 modes (L = 28, 55 points per step); 20 modes from C10f (L = 66).
  - (B): layers-cyclic order. 11 modes: C5j pair term, FT with MBU (L1c2). 20 / 28 modes: L2d.
  - Kinetic layer: walk, or flagsq on 11 modes only.
- **FT synthesis models** (T per rotation unit at precision δ):
  - **LB** = 8 log₆(1/δ). This is the counting lower bound of `c1a/RESOURCES.md`. It is heuristic, not a construction.
  - **PG** = 72 ⌈log₃(1/δ)⌉ − 144. Phase-gradient addition with the C1 exact adder, as estimated in `c2/RESULTS.md`. The phase-gradient register is not built.
  - **MP** = 624 log₃(1/δ). The metaplectic upper bound (BCKW, conditional) at 39 T per R, from `c3/RESULTS.md`.
  - ζ9-class gates cost 39 T each. **Assumption:** this is the R-class cost with one borrowed ancilla (Glaudell–Ross–van de Wetering–Yeh), applied to every ζ9 gate.
  - δ = ε / (total rotation units), i.e. a linear worst-case sum. This is conservative for (A): with deterministic compilation, C6e3 measured a synthesis error of only 80–170 δ.

## Results

### L3a: primitives per order-2 step (`l3.json` `tables.L3a`)

| case | N | NT SUM | NT depth₂ | FT T | FT T-depth | ζ9 | single | general | nondiag | units (ii) | qutrits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (A) 11, C6c | 2 | 13507 | 6454 | 25740 | 12540 | 2420 | 334 | 466 | 4732 | 10730 | 16 |
| (A) 11, C6c | 3 | 21012 | 7456 | 38610 | 12540 | 3630 | 1002 | 699 | 7098 | 16596 | 24 |
| (A) 11, C6c | 4 | 29018 | 7963 | 51480 | 12540 | 4840 | 2004 | 932 | 9464 | 22796 | 32 |
| (A) 11, C6c (new census) | 8 | 66052 | 9991 | 102960 | 12540 | 9680 | 9352 | 1864 | 18928 | 50936 | 64 |
| (A) 11, C6c (new census) | 16 | 164168 | 14047 | 205920 | 12540 | 19360 | 40080 | 3728 | 37856 | 123248 | 128 |
| (A) 20, C10f | 3 | 104244 | 34760 | 228726 | 74932 | 15720 | 2373 | 1257 | 30660 | 66207 | 24 |
| (B) 11, C5j, walk | 3 | 2519 | 1854 | 620 | 540 | 170 | 95 | 951 | 270 | 2537 | 23 |
| (B) 11, C5j, walk | 4 | 5012 | 3700 | 1240 | 1080 | 340 | 190 | 1868 | 540 | 5006 | 28 |
| (B) 11, C5j, flagsq | 3 / 4 | = walk | = walk | 728 / 1384 | – | 170 / 340 | 149 / 262 | 900 / 1800 | 270 / 540 | 2489 / 4942 | 23 / 28 |
| (B) 20 flux, L2d | 3 | 7391 | 6485 | 910 | 720 | 395 | 153 | 4192 | 560 | 9657 | 23 |
| (B) 20 flux, L2d | 4 | 14728 | 12946 | 1820 | 1440 | 790 | 304 | 8326 | 1120 | 19196 | 28 |
| (B) 28 full, L2d | 3 | 10754 | 9366 | 1030 | 800 | 545 | 637 | 6004 | 735 | 14115 | 23 |
| (B) 28 full, L2d | 4 | 21432 | 18702 | 2060 | 1600 | 1090 | 1246 | 11952 | 1470 | 28090 | 28 |

- The (A) FT depth₂ is 15584 / 16586 / 17093 (N = 2 / 3 / 4) and the (A) NT T-depth is not meaningful. The (B) FT depth₂ is in `l3.json`.
- **flagsq rows.** They are the C5j step with the walk swapped for flagsq per register (+36 T, −16 units). This substitution is exactly additive: it was checked on the L1c2 steps.
- **One-time state preparation.** The C9d antisymmetrizer costs C(N,2)(27L+1) + 3⌊(N−2)²/4⌋ SUM and 75L·C(N,2) T, with L = 5.

### L3b: scaling laws (`tables.L3b`)

**(A), 11 modes.** Fitted on N = 2–8 and **checked exactly at N = 16** (new census):

| quantity | law |
|---|---|
| NT SUM | 6503 N + 501 C(N,2) |
| FT T | 12870 N |
| ζ9 (FT) | 1210 N |
| units (ii) | 5198 N + 334 C(N,2) |
| depth₂ (NT) | 5935 + 507 N for N ≥ 3 |
| depth₂ (FT) | 15065 + 507 N for N ≥ 3 |
| T-depth | 12540, independent of N |
| width | 8N qutrits |

Only the pair-phase layer (334 single-level rotations and 9 × 55 + 6 SUM per C(N,2)) is quadratic.

**(A), 20 modes** (formula, labelled): NT SUM = 33563 N + 1185 C(N,2) and FT T = 76242 N. These are calibrated on the N = 3 step and the C10f point fit.

**(B).** A step has 2C(N,2) − ⌊N/2⌋ pair terms (5 and 10 measured at N = 3, 4) plus N kinetic layers. Per pair term / per register, solved from N = 3, 4:

| grid | NT SUM | depth₂ | FT T | units (ii) | ζ9 |
|---|---|---|---|---|---|
| 11 | 496 / 13 | 368 / 4 | 124 / 0 (flagsq: 124 / 36) | 487 / 34 (flagsq: 487 / 18) | 34 / 0 |
| 20 | 1462 / 27 | 1290 / 12 | 182 / 0 | 1896 / 59 | 79 / 0 |
| 28 | 2128 / 38 | 1864 / 15 | 206 / 0 | 2781 / 70 | 109 / 0 |

- **Width.** Serial: 5N + max(8, ⌈(N−1)/2⌉ + 1). Parallel layers (a model, not built): 5N + 8⌊N/2⌋.

**Extrapolation (N ≥ 5 for (B); N = 24, 32 for (A) 11; N ≠ 3 for (A) 20):**

| N | (A) 11 SUM / FT T / units | (A) 20 SUM | (B) 11 SUM / FT T / units | (B) 20 SUM | qutrits (A) / (B) serial / (B) parallel | prep SUM / T |
|---|---|---|---|---|---|---|
| 8 | 66052 / 102960 / 50936 (meas.) | 3.0e5 | 25896 / 6448 / 25596 | 76240 | 64 / 48 / 72 | 3835 / 10500 |
| 16 | 164168 / 205920 / 123248 (meas.) | 6.8e5 | 115280 / 28768 / 113528 | 339616 | 128 / 89 / 144 | 16467 / 45000 |
| 32 | 456592 / 411840 / 332000 | 1.7e6 | 484512 / 121024 / 476400 | 1427776 | 256 / 177 / 288 | 68131 / 186000 |

### L3c: Trotter error (`tables.L3c`)

**Empirical constant** K = err_A(6) / δt², at the smallest δt; C = K / 6.

| product | N = 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| (A) collective kg, 11 | 0.83 | 1.01 | 1.33 | 1.36 |
| (A) pairwise layered, 11 | – | 1.19 | 1.72 | 2.27 |
| (B) 0.3, 11 | – | 0.103 | 0.115 | 0.215 |
| (B) 0.3, 20 (l1c set / mid) | – | 0.103 / 0.073 | 0.134 / 0.41 | – |
| (B) 0.3, 28 (l1c set / mid) | – | 0.103 / 0.035 | 0.115 / 0.61 | – |

- **Linearity in t.** err(t) ≈ C t δt² holds only roughly (l2a, N = 4, δt = 0.05). The fit through the origin gives C = 0.236. An affine fit gives slope 0.195 and intercept 0.18, against C(t = 6) = 0.222. So t = 6 values are used.
- **Steps to t = 6:** n = ⌈6 √(K/ε)⌉.

| case | ε = 1e-2 | 1e-3 |
|---|---|---|
| (A) 11, N = 4 | 70 | 219 |
| (B) 11, N = 4 | 21 | 65 |
| (B) 20, N = 4 | 22 | 70 |
| (B) 28, N = 4 | 21 | 65 |

For N > 5 (11 modes) and N > 4 (20 / 28 modes), K is held at the largest measured N. **This is an assumption.** If K grows like N, n grows like √N.

**Rigorous bound.** The form is Childs et al. Prop. 10 as used by Amitrano et al. App. B: ‖S₂(δt) − e^{−iδtH}‖ ≤ α δt³, so err(t) ≤ α t δt². Terms are [K_total, pairs in step order]. The pattern norms are computed matrix-free on 3 registers.

| case | α, exact partial sums, N = 3 | α, triangle count, N = 3 / 4 / 5 / 32 | α / C_emp at N = 3 | steps at ε = 1e-3, N = 3 (bound vs empirical) |
|---|---|---|---|---|
| (B) 0.3, 11 | 2.94 | 5.4 / 66 / 263 / 1.5e6 | 172 (exact), 314 (count) | 1079 vs 61 |
| (A) pairwise, 11 | 8.52 | 21 / 203 / 788 / 4.4e6 | 43 / 103 | 2108 vs 207 |
| (B) 0.3, 20 | 6.18 | 9.5 / 118 / 475 / 2.7e6 | 361 / 557 | 1436 vs 61 |

- The bound is 40–560× above the measured constant. The triangle count grows like N³–N⁴ (four-register terms are bounded by 2‖[h,h]‖‖h‖), while the measured K stays nearly flat. As in Amitrano et al., the bound is not useful for step counts. **All totals use the empirical K.**
- The collective (A) step has 3L = 84 group terms that do not conserve Z (L2c). Its bound was not computed: the partial sums are dense on the 33^N space.

### FT cost model: totals to t = 6 (`tables.totals`, `tables.FT`)

T-equivalents for N = 4 (measured steps), ε = 1e-3, LB / **PG** / MP:

| case | n | raw T | T-eq LB | **T-eq PG** | T-eq MP | δ |
|---|---|---|---|---|---|---|
| (A) 11 | 219 | 1.1e7 | 5.5e8 | **6.9e9** | 6.3e10 | 2e-10 |
| (B) 11, walk | 65 | 8.3e4 | 2.9e7 | **3.8e8** | 3.6e9 | 3e-9 |
| (B) 11, flagsq | 65 | 9.2e4 | 2.9e7 | **3.7e8** | 3.6e9 | 3e-9 |
| (B) 20 | 70 | 1.3e5 | 1.3e8 | **1.7e9** | 1.6e10 | 7e-10 |
| (B) 28 | 65 | 1.4e5 | 1.8e8 | **2.4e9** | 2.2e10 | 6e-10 |

At N = 16 (extrapolated, PG, ε = 1e-3): (A) 11 4.0e10, (B) 11 1.4e10, (B) 20 4.4e10.

### L3d: Turro et al. (arXiv:2407.13914) baseline (`tables.L3d`)

**Their circuit:**
- **Per pair term:** 4 qutrit CX (Table II, all-to-all or linear). As qubits: 18 CNOT all-to-all, or 30 on a linear chain (circuit B).
- **Swap network:** depth N layers per sweep.
- **Gate count, Eq. (19):** N_CX [k C(N,2) − (⌈k/2⌉−1)⌈N/2⌉ − ⌊(k−1)/2⌋⌊N/2⌋] for k alternating SW / SW⁻¹ sweeps. The brackets were read from the PDF text; the reading reproduces the 14 gates of their Fig. 2b (N = 4, k = 3).
- **Per Strang step:** two sweeps, so N_CX (2C(N,2) − N).
- **FT:** 4 Clifford CX plus one generic single-qutrit G(θ) per pair (C3), i.e. 2 units and 0 T.

| N | Turro qutrit CX / qubit CNOT | ours (B) 11 SUM (ratio) | (B) 20 SUM (ratio) | (A) 11 SUM (ratio) | FT units ours (B) 11 / Turro |
|---|---|---|---|---|---|
| 3 | 12 / 54 | 2519 (210×) | 7391 (616×) | 21012 (1751×) | 2537 / 6 |
| 4 | 32 / 144 | 5012 (157×) | 14728 (460×) | 29018 (907×) | 5006 / 16 |
| 8 | 192 / 864 | 25896 (135×) | 76240 (397×) | 66052 (344×) | 25596 / 96 |
| 32 | 3840 / 17280 | 484512 (126×) | 1427776 (372×) | 456592 (119×) | 476400 / 1920 |

- **The models differ.** Turro et al. use forward scattering, one fixed momentum per neutrino and all-to-all J_ij. Here the 11 / 20 modes are dynamical: every pair term has to address the momentum registers (adder, W trees, flags).
- **What the ratio is.** It is the price of momentum exchange: about 124× per pair term in qutrit gates on 11 modes, 366× on 20, and about 28× against their qubit CNOT count. (A) loses at small N and drops toward the (B) ratio at large N, because its per-particle cost is O(N).
- **Per unit time.** No error constant for their model is in this repo, and their runs used 1–few steps. The per-step ratio only becomes a per-unit-time ratio at equal δt.
- **Our steps do not merge across steps.** Their alternating sweeps merge the boundary layers, which gives about C(N,2) pair terms per unit δt. Our relabeled layers merge only inside a step.

## Findings

- **(A)'s laws are exact up to N = 16.** NT SUM 6503N + 501C(N,2), FT T 12870N, units 5198N + 334C(N,2), depth₂ 5935 + 507N. The new N = 5–8 and 16 censuses confirm the C6c a·N + b·C(N,2) structure for the whole step, not just one point. Its T-depth (12540) does not grow with N.
- **Rotations are the FT cost.**
  - In every case, synthesis is > 98% of the T-equivalents (raw T is 0.1–2%).
  - The 39-T ζ9 assumption changes totals by < 1% under PG (up to about 8% for (A) under LB).
  - Every model is c(δ) × units, so the ranking of (A) vs (B) does not depend on the synthesis constant a. Only the absolute scale does: LB to MP spans 115×.
- **(B) wins in FT and NT for every N where both have been built.**
  - At N = 4: 18× fewer T-equivalents to t = 6 (ε = 1e-3). That is 4.5× fewer units per step times 3.4× fewer steps, because K_B is about 10× smaller.
  - Per step, (A) 11 becomes cheaper than (B) 11 only at **N ≥ 29** (NT SUM) or **N ≥ 18–19** (FT T-eq, all models).
  - To t = 6 at fixed ε, with K held flat, (A) does not overtake (B) below N ≈ 187 (LB) or N = 200 (PG / MP).
  - Caveat: (A) and (B) are different Hamiltonians at μ = 0.3 (L2d). This compares the cost of simulating each model, not the accuracy for one physical system.
- **Walk vs flagsq kinetic (11 modes, FT).** flagsq wins whenever a rotation unit costs more than 2.25 T. That holds in every model (LB ≥ 60 T at δ = 1e-6). The saving is small, 1.3% of the (B) total at N = 4, because the kinetic layers carry about 3% of the units.
- **Grid choice in FT.** (B) on 20 modes costs 4.6× the 11-mode total (N = 4, ε = 1e-3, PG), set by units (3.8×). 28-full costs 6.3×. (A) on 20 modes costs 4.1× (A) on 11 at N = 4.
- **Near-term to t = 6, ε = 1e-2, N = 4:**
  - (A) 11: 2.0M SUM in 70 steps;
  - (B) 11: 1.1e5 SUM in 21 steps;
  - (B) 20: 3.3e5 SUM in 22 steps.

  Only (B) 11 is within about 1e5 two-qutrit gates.
- **The commutator bound is loose** by 40× ((A) pairwise) to 170–360× ((B)) at N = 3 (exact partial sums), and its triangle count grows like N³–N⁴. Use the empirical constants.

## Open items

- (B) at N ≥ 5 has no leak-cancelling short relabeling schedule (L1h, L1i). The cost formula holds for the layered order; the error constant at N = 5 (0.215) is from c6e2.
- K for N > 5 is an assumption (flat). An N = 6–8 classical (B) and (A) run (T9) would fix the total-cost extrapolation.
- The (B) parallel-layer depth and width (5N + 8⌊N/2⌋) is a model; it was not built.
- (A) on 20 modes for N ≠ 3 is from the formula. Its K is taken from 11 modes.
- **Synthesis.**
  - The PG model needs a qutrit phase-gradient register and constant adder, which are not built.
  - The ζ9 cost (39 T) is assumed for all ζ9-class gates.
  - The linear error budget is conservative for (A) under deterministic compilation (C6e3: 80–170 δ). Using δ = ε/170 instead would raise δ by about 3e4 at N = 4 and lower c(δ) by about half (PG: 1368 → 648 T), which still leaves (A) about 9× above (B).
- Turro et al.: their Eq. (19) brackets were read from the PDF text extraction (consistent with their Fig. 2b). Their Trotter constant is not known here, so there is no per-unit-time comparison.
- Small doc slip found in `analysis/l2d/RESULTS.md`: "the walk kinetic grows from 13 to 108 SUM per register (20 modes) and 152 (28 modes)". Per register it is 27 / 38 SUM (`c10f` kinetic, and l2d `kin` = 81 at N = 3); 108 / 152 are the N = 4 totals. Not edited here.
