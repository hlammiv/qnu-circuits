# L3: resource estimates for (A) and (B)

![l3](l3.png)

*Order-2 Trotter step, μ = 0.3, dm21 = 0.3, dm31 = 1.0, ΔE_tol = 0.3 for (B). Markers are built circuits (censused); dotted lines are the formulas below, i.e. extrapolations.*
- *(a) Near-term two-qudit gates per step vs N: (A) collective step (C6c) on 11 / 20 flux modes, (B) pairwise step (C5j / L2d, wrapped Z label of C10g on 11 / 20) on 11 / 20 / 28 modes, and the forward-scattering baseline of Turro et al. (qutrit CX and qubit CNOT).*
- *(b) FT T-equivalents per step: T + 39 ζ9 + c(δ) × rotation units, PG synthesis model at δ = 1e-10 (c = 1368 T per unit).*
- *(c) Total FT cost to t = 6 vs target Trotter error ε. The synthesis budget is also ε, so the total error is ≤ 2ε. Lines: PG model. Bands at N = 4: LB to MP models. N = 16 is extrapolated (step cost and K, see L3c).*
- *(d) Our cost per step divided by the Turro et al. cost per step.*

Scripts (from the `qnu-circuits` root):
- `l3.py census`: the (A) step on 11 modes for N = 2–8 and 16, NT and FT. This is a census only, with no simulation. It takes about 6 min and the log is `census.out`.
- `l3.py bound`: commutator norms for the pairwise Strang step. It takes about 2 min.
- `l3.py tables` (the default): reads the json files of c6c, c10f, c10g, c5j, l1c2, l2d, l2a, m1, c6e2, c6e3, l1c and l3e, writes `l3.json` and prints `l3.out`.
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
  - (B) on 11 and 20 modes uses the C10g wrapped Z label (`z_label="wrapped"`, step costs from `c10g/c10g.json` parts). On 28 modes the wrapped label is the balanced one (C10g).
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
| (B) 11, C5j + C10g wrapped, walk | 3 | 2089 | 1676 | 310 | 265 | 170 | 105 | 951 | 255 | 2517 | 21 |
| (B) 11, C5j + C10g wrapped, walk | 4 | 4152 | 2844 | 620 | 530 | 340 | 210 | 1868 | 510 | 4966 | 26 |
| (B) 11, C5j + C10g wrapped, flagsq | 3 / 4 | = walk | = walk | 418 / 764 | – | 170 / 340 | 159 / 282 | 900 / 1800 | 255 / 510 | 2469 / 4902 | 21 / 26 |
| (B) 20 flux, L2d + C10g wrapped | 3 | 7181 | 6445 | 760 | 585 | 395 | 153 | 4192 | 560 | 9657 | 22 |
| (B) 20 flux, L2d + C10g wrapped | 4 | 14308 | 12866 | 1520 | 1170 | 790 | 304 | 8326 | 1120 | 19196 | 27 |
| (B) 28 full, L2d | 3 | 10754 | 9366 | 1030 | 800 | 545 | 637 | 6004 | 735 | 14115 | 23 |
| (B) 28 full, L2d | 4 | 21432 | 18702 | 2060 | 1600 | 1090 | 1246 | 11952 | 1470 | 28090 | 28 |

- The (A) FT depth₂ is 15584 / 16586 / 17093 (N = 2 / 3 / 4) and the (A) NT T-depth is not meaningful. The (B) FT depth₂ is in `l3.json`.
- **flagsq rows.** They are the wrapped C5j step with the walk swapped for flagsq per register (+36 T, −16 units). This substitution is exactly additive: it was checked on the L1c2 steps.
- **(B) FT rows on 11 modes** use C10g's cheaper "both" tree choice (C5j), so the units are 2517 / 4966 instead of the 2537 / 5006 of the C5j choice. The NT depth₂ is the average over one relabeling cycle (fractional).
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

> **Superseded:** the (A) 20 formula below splits gate kinds with N = 3 ratios at every N; `analysis/l3cd` now uses the exact per-kind a·N + b·C(N,2) law fitted to the measured L3i2 steps at N = 2, 3 (7 % higher at N = 4, 2.3× at N = 32). Current totals are in l3cd.

**(A), 20 modes** (formula, labelled): NT SUM = 33563 N + 1185 C(N,2) and FT T = 76242 N. These are calibrated on the N = 3 step and the C10f point fit.

**(B).** A step has 2C(N,2) − ⌊N/2⌋ pair terms (5 and 10 measured at N = 3, 4) plus N kinetic layers. Per pair term / per register, solved from N = 3, 4:

| grid | NT SUM | depth₂ | FT T | units (ii) | ζ9 |
|---|---|---|---|---|---|
| 11 (wrapped) | 410 / 13 | 183 / 254 | 62 / 0 (flagsq: 62 / 36) | 483 / 34 (flagsq: 483 / 18) | 34 / 0 |
| 20 (wrapped) | 1420 / 27 | 1282 / 12 | 152 / 0 | 1896 / 59 | 79 / 0 |
| 28 | 2128 / 38 | 1864 / 15 | 206 / 0 | 2781 / 70 | 109 / 0 |

- The 11-mode depth₂ split (183 / 254) comes from cycle-averaged depths and is not meaningful per term; the SUM, T and units splits are exact.
- **Width** (11 modes, wrapped: 6 shared qutrits per pair term). Serial: 5N + max(6, ⌈(N−1)/2⌉ + 1). Parallel layers (a model, not built): 5N + 6⌊N/2⌋.

**Extrapolation (N ≥ 5 for (B); N = 24, 32 for (A) 11; N ≠ 3 for (A) 20):**

| N | (A) 11 SUM / FT T / units | (A) 20 SUM | (B) 11 SUM / FT T / units | (B) 20 SUM | qutrits (A) / (B) serial / (B) parallel | prep SUM / T |
|---|---|---|---|---|---|---|
| 8 | 66052 / 102960 / 50936 (meas.) | 3.0e5 | 21424 / 3224 / 25388 | 74056 | 64 / 46 / 64 | 3835 / 10500 |
| 16 | 164168 / 205920 / 123248 (meas.) | 6.8e5 | 95328 / 14384 / 112600 | 329872 | 128 / 89 / 128 | 16467 / 45000 |
| 32 | 456592 / 411840 / 332000 | 1.7e6 | 400576 / 60512 / 472496 | 1386784 | 256 / 177 / 256 | 68131 / 186000 |

### L3c: Trotter error (`tables.L3c`)

**Empirical constant** K = err_A(6) / δt², at the smallest δt; C = K / 6.

| product | N = 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| (A) collective kg, 11 | 0.83 | 1.01 | 1.33 | **2.36** (1.36) | **2.97** (2.12) | **3.11** (1.19) | **1.89** (1.65) |
| (A) pairwise layered, 11 | – | 1.19 | 1.72 | 2.27 | – | – | – |
| (B) 0.3, 11 | – | 0.103 | 0.115 | **0.657** (0.215) | **0.820** (0.528) | infeasible | infeasible |
| (B) 0.3, 20 (l1c set / mid) | – | 0.103 / 0.073 | 0.134 / 0.41 | – | – | – | – |
| (B) 0.3, 28 (l1c set / mid) | – | 0.103 / 0.035 | 0.115 / 0.61 | – | – | – | – |

- **N ≥ 5 (11 modes) is from L3e** (`../l3e/l3e.json` `K_for_l3`). Two all-e Slater states were run per N; the bold value is the larger one and is the one used, and the other state is in brackets. N ≤ 4 is unchanged (max over 3 states for (A); the l1c set for (B)).
  - N = 5 was 1.36 (A) and 0.215 (B) from c6e2's single state. The second state raises it to 2.36 and 0.657.
  - K depends on the state by 1.1–3.1× at fixed N. That is as large as its N dependence.
  - (B) at N ≥ 7 needs ≥ 0.8e9 product-space amplitudes and does not fit 16 GB (L3e).

- **Linearity in t.** err(t) ≈ C t δt² holds only roughly (l2a, N = 4, δt = 0.05). The fit through the origin gives C = 0.236. An affine fit gives slope 0.195 and intercept 0.18, against C(t = 6) = 0.222. So t = 6 values are used.
- **Steps to t = 6:** n = ⌈6 √(K/ε)⌉.

| case | ε = 1e-2 | 1e-3 |
|---|---|---|
| (A) 11, N = 4 | 70 | 219 |
| (B) 11, N = 4 | 21 | 65 |
| (B) 20, N = 4 | 22 | 70 |
| (B) 28, N = 4 | 21 | 65 |

**K beyond the measured N** (no longer held flat):
- 11 modes: K = b N, least squares on the K above at N ≥ 5. b = 0.382 for (A) (N = 5–8) and 0.134 for (B) (N = 5, 6). This gives K(16) = 6.1 and 2.15. It is an extrapolation. The (A) data fit N^0.96 over N = 3–8, but the rms scatter is 35% (state dependence).
- 20 / 28-mode (B): K at N = 4 times the 11-mode (B) ratio K₁₁(N) / K₁₁(4). **This is an assumption.**
- (A) 20 modes: K of (A) 11 modes (as before).
- Sensitivity: an affine fit K = a + b N over N ≥ 3 gives K(16) = 5.2 (A) and 3.5 (B) (see FT crossovers).

**Rigorous bound.** The form is Childs et al. Prop. 10 as used by Amitrano et al. App. B: ‖S₂(δt) − e^{−iδtH}‖ ≤ α δt³, so err(t) ≤ α t δt². Terms are [K_total, pairs in step order]. The pattern norms are computed matrix-free on 3 registers.

| case | α, exact partial sums, N = 3 | α, triangle count, N = 3 / 4 / 5 / 32 | α / C_emp at N = 3 | steps at ε = 1e-3, N = 3 (bound vs empirical) |
|---|---|---|---|---|
| (B) 0.3, 11 | 2.94 | 5.4 / 66 / 263 / 1.5e6 | 172 (exact), 314 (count) | 1079 vs 61 |
| (A) pairwise, 11 | 8.52 | 21 / 203 / 788 / 4.4e6 | 43 / 103 | 2108 vs 207 |
| (B) 0.3, 20 | 6.18 | 9.5 / 118 / 475 / 2.7e6 | 361 / 557 | 1436 vs 61 |

- The bound is 40–560× above the measured constant. The triangle count grows like N³–N⁴ (four-register terms are bounded by 2‖[h,h]‖‖h‖), while the measured K grows about like N (L3e). As in Amitrano et al., the bound is not useful for step counts. **All totals use the empirical K.**
- The collective (A) step has 3L = 84 group terms that do not conserve Z (L2c). Its bound was not computed: the partial sums are dense on the 33^N space.

### FT cost model: totals to t = 6 (`tables.totals`, `tables.FT`)

T-equivalents for N = 4 (measured steps), ε = 1e-3, LB / **PG** / MP:

| case | n | raw T | T-eq LB | **T-eq PG** | T-eq MP | δ |
|---|---|---|---|---|---|---|
| (A) 11 | 219 | 1.1e7 | 5.5e8 | **6.9e9** | 6.3e10 | 2e-10 |
| (B) 11, walk | 65 | 4.3e4 | 2.9e7 | **3.7e8** | 3.6e9 | 3e-9 |
| (B) 11, flagsq | 65 | 5.2e4 | 2.9e7 | **3.7e8** | 3.5e9 | 3e-9 |
| (B) 20 | 70 | 1.1e5 | 1.3e8 | **1.7e9** | 1.6e10 | 7e-10 |
| (B) 28 | 65 | 1.4e5 | 1.8e8 | **2.4e9** | 2.2e10 | 6e-10 |

Larger N (PG, ε = 1e-3; steps extrapolated beyond N = 4 for (B), K as in L3c):

| case | N = 8 | 16 | 32 | N = 16 before L3e |
|---|---|---|---|---|
| (A) 11 | 1.9e10 (K meas.) | 8.8e10 | 3.5e11 | 4.0e10 |
| (B) 11, walk | 6.9e9 | 4.8e10 | 3.0e11 | 1.4e10 |
| (B) 20 | 3.0e10 | 2.1e11 | 1.3e12 | 4.4e10 |

- The N = 4 rows move by < 1% (C10g): units −0.8% and raw T −48% on 11 modes. Raw T is under 2% of the T-equivalents.
- At N ≥ 8 the totals rise 1.2–6.3× against the flat-K estimate. (B) rises more than (A), because its K grows 7× from N = 4 to 6 while (A)'s grows 2.2×.

### L3d: Turro et al. (arXiv:2407.13914) baseline (`tables.L3d`)

**Their circuit:**
- **Per pair term:** 4 qutrit CX (Table II, all-to-all or linear). As qubits: 18 CNOT all-to-all, or 30 on a linear chain (circuit B).
- **Swap network:** depth N layers per sweep.
- **Gate count, Eq. (19):** N_CX [k C(N,2) − (⌈k/2⌉−1)⌈N/2⌉ − ⌊(k−1)/2⌋⌊N/2⌋] for k alternating SW / SW⁻¹ sweeps. The brackets were read from the PDF text; the reading reproduces the 14 gates of their Fig. 2b (N = 4, k = 3).
- **Per Strang step:** two sweeps, so N_CX (2C(N,2) − N).
- **FT:** 4 Clifford CX plus one generic single-qutrit G(θ) per pair (C3), i.e. 2 units and 0 T.

| N | Turro qutrit CX / qubit CNOT | ours (B) 11 SUM (ratio) | (B) 20 SUM (ratio) | (A) 11 SUM (ratio) | FT units ours (B) 11 / Turro |
|---|---|---|---|---|---|
| 3 | 12 / 54 | 2089 (174×) | 7181 (598×) | 21012 (1751×) | 2517 / 6 |
| 4 | 32 / 144 | 4152 (130×) | 14308 (447×) | 29018 (907×) | 4966 / 16 |
| 8 | 192 / 864 | 21424 (112×) | 74056 (386×) | 66052 (344×) | 25388 / 96 |
| 32 | 3840 / 17280 | 400576 (104×) | 1386784 (361×) | 456592 (119×) | 472496 / 1920 |

- **The models differ.** Turro et al. use forward scattering, one fixed momentum per neutrino and all-to-all J_ij. Here the 11 / 20 modes are dynamical: every pair term has to address the momentum registers (adder, W trees, flags).
- **What the ratio is.** It is the price of momentum exchange: about 103× per pair term in qutrit gates on 11 modes, 355× on 20 (wrapped label), and about 23× against their qubit CNOT count. (A) loses at small N and drops toward the (B) ratio at large N, because its per-particle cost is O(N).
- **Per unit time.** No error constant for their model is in this repo, and their runs used 1–few steps. The per-step ratio only becomes a per-unit-time ratio at equal δt.
- **Our steps do not merge across steps.** Their alternating sweeps merge the boundary layers, which gives about C(N,2) pair terms per unit δt. Our relabeled layers merge only inside a step.

## Findings

- **(A)'s laws are exact up to N = 16.** NT SUM 6503N + 501C(N,2), FT T 12870N, units 5198N + 334C(N,2), depth₂ 5935 + 507N. The new N = 5–8 and 16 censuses confirm the C6c a·N + b·C(N,2) structure for the whole step, not just one point. Its T-depth (12540) does not grow with N.
- **Rotations are the FT cost.**
  - In every case, synthesis is > 98% of the T-equivalents (raw T is 0.1–2%).
  - The 39-T ζ9 assumption changes totals by < 1% under PG (up to about 8% for (A) under LB).
  - Every model is c(δ) × units, so the ranking of (A) vs (B) does not depend on the synthesis constant a. Only the absolute scale does: LB to MP spans 115×.
- **(B) wins in FT and NT for every N where both have been built.**
  - At N = 4: 18× fewer T-equivalents to t = 6 (ε = 1e-3). That is 4.6× fewer units per step times 3.4× fewer steps, because K_B is about 12× smaller.
  - Per step, (A) 11 becomes cheaper than (B) 11 only at **N ≥ 43** (NT SUM, wrapped (B)) or **N ≥ 19–20** (FT T-eq, all models).
  - **The gap closes with N.** K_B / K_A rises from 0.087 (N = 4) to 0.28 (N = 5, 6) (L3e), so the step-count advantage of (B) drops from 3.4× to about 1.9×. (A)/(B) to t = 6 (PG, ε = 1e-3) is 18× at N = 4, 2.8× at N = 8 and 1.8× at N = 16.
  - To t = 6 at fixed ε, (A) overtakes (B) at **N ≈ 46–48** with the K = b N extrapolation, and at N ≈ 23–24 with the affine one. With K flat (before L3e) it was N ≈ 187–200. This crossover is set by the K extrapolation beyond N = 6 for (B), which is uncertain (state dependence of K, no (B) run at N ≥ 7).
  - Caveat: (A) and (B) are different Hamiltonians at μ = 0.3 (L2d). This compares the cost of simulating each model, not the accuracy for one physical system.
- **Walk vs flagsq kinetic (11 modes, FT).** flagsq wins whenever a rotation unit costs more than 2.25 T. That holds in every model (LB ≥ 60 T at δ = 1e-6). The saving is small, 1.3% of the (B) total at N = 4, because the kinetic layers carry about 3% of the units.
- **Grid choice in FT.** (B) on 20 modes costs 4.7× the 11-mode total (N = 4, ε = 1e-3, PG), set by units (3.9×). 28-full costs 6.4×. (A) on 20 modes costs 4.1× (A) on 11 at N = 4.
- **Near-term to t = 6, ε = 1e-2, N = 4:**
  - (A) 11: 2.0M SUM in 70 steps;
  - (B) 11: 8.8e4 SUM in 21 steps;
  - (B) 20: 3.2e5 SUM in 22 steps.

  Only (B) 11 is within about 1e5 two-qutrit gates.
- **The commutator bound is loose** by 40× ((A) pairwise) to 170–360× ((B)) at N = 3 (exact partial sums), and its triangle count grows like N³–N⁴. Use the empirical constants.

## Open items

- (B) at N ≥ 5 has no leak-cancelling short relabeling schedule (L1h, L1i). The cost formula holds for the layered order; the error constants at N = 5, 6 are from L3e.
- **K beyond the measured N.** L3e measured K classically up to N = 8 for (A) and N = 6 for (B). (B) at N ≥ 7 does not fit in 16 GB. Beyond that, K = b N is an extrapolation.
  - K depends on the initial state by up to 3× at fixed N, and only two states were run per N (N ≥ 5). The totals use the max of these, not a worst case.
  - The (B) 20 / 28-mode K for N > 4 is scaled from 11 modes (assumption).
  - The to-t6 crossover moves from N ≈ 47 to 23 between the two fit forms.
- **(A): most of the N = 8 error is out of the Z sector** (L3e: 97% of err_A in amplitude for one state, 85% for the other). A Z measurement (L2a) could cut K_A at large N. This is not modelled.
- The (B) parallel-layer depth and width (5N + 6⌊N/2⌋ on 11 modes) is a model; it was not built.
- **C10g refresh.** (B) step costs on 11 and 20 modes are now the C10g wrapped-label steps. On 11 modes the C10g "both" FT trees are also used.
  - 11 modes, N = 4: −17% NT SUM, FT T 1240 → 620, units 5006 → 4966, 2 fewer qutrits.
  - 20 modes, N = 4: 14728 → 14308 SUM, 1820 → 1520 T, 1 fewer qutrit.
  - The 28-mode rows are unchanged. The N = 4 totals move by < 1%, because rotations dominate; the main effects are NT SUM and width.
- (A) on 20 modes for N ≠ 3 is from the formula. Its K is taken from 11 modes.
- **Synthesis.**
  - The PG model needs a qutrit phase-gradient register and constant adder, which are not built.
  - The ζ9 cost (39 T) is assumed for all ζ9-class gates.
  - The linear error budget is conservative for (A) under deterministic compilation (C6e3: 80–170 δ). Using δ = ε/170 instead would raise δ by about 3e4 at N = 4 and lower c(δ) by about half (PG: 1368 → 648 T), which still leaves (A) about 9× above (B).
- Turro et al.: their Eq. (19) brackets were read from the PDF text extraction (consistent with their Fig. 2b). Their Trotter constant is not known here, so there is no per-unit-time comparison.
- Small doc slip found in `analysis/l2d/RESULTS.md`: "the walk kinetic grows from 13 to 108 SUM per register (20 modes) and 152 (28 modes)". Per register it is 27 / 38 SUM (`c10f` kinetic, and l2d `kin` = 81 at N = 3); 108 / 152 are the N = 4 totals. Not edited here.
