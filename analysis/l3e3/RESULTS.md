# L3e3: leading-order (LO) Trotter constant of (B) for every state, N = 3–9

![K_LO vs N](l3e3_k.png)

**Figure 1.** K_LO of (B) on 11 modes vs N: every state (dots), the max over states (line), the l3e6 / l3e7 finite-δt maxima (crosses), and the cover analysis/l3cd uses beyond N = 7 (dashed). (a) Phase-fixed, (b) raw. The raw max is 10% / 3% above the raw cover 3.41 N at N = 8 / 9.

![LO vs measured](l3e3.png)

**Figure 2.** K_LO is the δt → 0 Trotter constant of (B), from the leading BCH term in the Fock sector (t = 6, μ = 0.3, dm21 = 0.3, dm31 = 1, 11 modes, layers-cyclic, all-e states). "Measured" is the direct (B) run of analysis/l3e6 and analysis/l3e5.
- (a) Raw K, LO / measured, per state. Small dots are the δt = 0.2 surveys (exhaustive at N = 3–5). Squares and diamonds are the δt = 0.1 and 0.05 runs.
- (b) The same for phase-fixed K. Seven δt = 0.2 points, plus one δt = 0.1 point, lie outside the frame (all raw-dominated states, see below).
- (c) The finite-δt excess c = (K_meas / K_LO − 1) / δt². One state at N = 4 gives c = 1.85 at both δt = 0.1 and 0.05, so the excess is a clean δt² term. c grows with N.
- (d) K_LO against the measured K at the finest δt of each state.

## Answer: K_LO (δt → 0), max over states

| N | states | K_LO raw | K_LO pf | l3e6 value (finite δt) raw / pf | LO raw maximiser | LO pf maximiser |
|---|---|---|---|---|---|---|
| 3 | all 165 | 2.337 | 1.990 | 2.40 / 2.04 | 1,−2;1,−1;2,2 | the same |
| 4 | all 330 | 8.370 | 6.720 | 8.84 / 7.18 | 1,−2;1,−1;2,1;2,2 | its mirror |
| 5 | all 462 | 10.672 | 5.590 | 10.91 / 5.74 | 1,−2;1,−1;1,2;2,1;2,2 | 1,−2;1,−1;1,1;2,1;2,2 |
| 6 | all 242 mirror orbits | 18.417 | **6.067** | 19.16 / 5.83 (guided) | 1,−2;1,−1;1,1;1,2;2,−2;2,2 | **1,−2;1,−1;1,1;2,−1;2,1;2,2** (not in the guided set) |
| 7 | all 174 mirror orbits | 22.841 | **5.917** | 23.87 / 5.31 (guided) | 1,−2;1,−1;1,1;1,2;2,−2;2,−1;2,2 | 1,−1;1,0;1,1;1,2;2,−2;2,−1;2,1 (and mirror) |
| 8 | all 89 mirror orbits | 30.076 | 6.025 | — | 1,−2;1,−1;1,1;1,2;2,−2;2,−1;2,1;2,2 | 1,−1;1,0;1,1;1,2;2,−2;2,−1;2,0;2,1 (and mirror) |
| 9 | all 31 mirror orbits | 31.460 | 6.204 | — | 1,−2;1,−1;1,1;1,2;2,−2;2,−1;2,0;2,1;2,2 | 1,−2;1,−1;1,0;1,1;2,−1;2,0;2,1;2,2;3,0 |

How to read the table:
- **K_LO is the constant the step count needs.** At the δt of a production run, n = ⌈6 √(K/ε)⌉ steps put δt ≈ √(ε/K) far below 0.1, so the asymptotic constant applies.
- **The l3e6 values are 2–5% above K_LO** because they come from δt = 0.1–0.2. The excess is the c δt² term of panel (c), not an LO deficit.
- **N = 6, 7 phase-fixed: the guided maxima were low.** The exhaustive LO runs find 6.07 (N = 6) and 5.92 (N = 7), 7% and 16% above the best guided states (LO to LO). The raw maximisers were in the guided sets.
- **(B) pf is flat in N:** 6.7, 5.6, 6.1, 5.9, 6.0, 6.2 for N = 4–9 (Pauli blocking). The cover max(7.2, 1.15 N) used beyond N = 7 is 15–25% above it at N = 8, 9.
- **Raw keeps growing,** about 3.5 N: 8.4, 10.7, 18.4, 22.8, 30.1, 31.5.
- **Mirror and mass checks at N = 6–9:** both members of the top mirror pairs agree to ≤ 2e-13; the N = 8 mass-basis LO matches the flavour basis to 1e-14.

## Validation against the plan's criteria

| check | criterion | result | |
|---|---|---|---|
| 1. kernel vs product space, every cycle step | ≤ 1e-12 | N = 2–6: max rel. dev. 4.7e-13; W anti-Hermitian to 1e-15; N = 2 has only the [K,[K,V]] and [V,[V,K]] classes | pass |
| 2a. LO vs measured, δt = 0.05 | LO ≤ 1% below | 0.40–0.50% below (2 states; raw and pf) | pass |
| 2b. LO vs measured, δt = 0.1 | LO ≤ 3% below | raw 0.3–2.6% below for N ≤ 6, 3.2–5.3% at N = 7; pf 0.6–3.1% for N ≤ 5, 3.1–4.3% at N = 6–7 (excluding one raw-dominated N = 7 state, below) | fail as stated; see below |
| 2c. Spearman, LO vs δt = 0.2 surveys | ≥ 0.99 | raw 0.9998 / 0.99994 / 0.9995 (N = 3 / 4 / 5); pf 0.9999 / 0.9999 / **0.987** | pf at N = 5 fails; see below |
| 2d. same maximiser, LO vs δt = 0.2 survey (modulo mirror) | same | N = 3, 5: yes. N = 4: pf yes, raw no | see below |
| 3. N = 6, 7 guided maximisers | LO / measured vs N | raw 0.974 (N = 6), 0.957 (N = 7); pf 0.969 (N = 6), 0.959 (N = 7), all at δt = 0.1 | measured |
| 4. mass basis, N = 4 and 5 | ≤ 1e-10 | flavour vs mass LO agree to 9e-15 (N = 4) and 2e-14 (N = 5); sector weights sum to 1; no weight moves between mass sectors (≤ 6e-15) | pass |
| mirror invariance | (empirical) | every mirror pair run (76 / 156 / 220 at N = 3 / 4 / 5, 7 at N = 6) agrees to ≤ 5e-14 | pass |
| ⟨ψ \| φ⟩ imaginary | (derivation) | \|Re⟨ψ\|φ⟩\| / \|⟨ψ\|φ⟩\| ≤ 2e-13 | pass |

Why the 2b, 2c and 2d misses do not count against LO:
- **2b is a δt² effect, not an LO error.** One N = 4 state has c = 1.85 at δt = 0.1 and 1.85 at δt = 0.05. One N = 5 state has c = 1.79 and 1.59. So the measured value converges to K_LO as δt². Any error in the LO itself would leave a constant offset.
- **The coefficient c grows with N.** For the top states it is about 0.6 at N = 3, 1.5–2.2 at N = 4, 2.2–3.2 at N = 5, 2.6–4.5 at N = 6, and 3.3–5.6 at N = 7. The 3% criterion at δt = 0.1 assumed c ≤ 3. The criterion that tests LO is the δt = 0.05 one, and it passes.
- **2c and 2d compare against δt = 0.2, where the top states are nonperturbative.** There err = K δt² ≈ 0.4. Examples:
  - The N = 4 raw maximiser ordering flips between δt = 0.2 (8.84 vs 8.82) and δt = 0.1 (8.38 vs 8.49). At δt = 0.1 the measured maximiser is the LO one.
  - The N = 5 phase-fixed ranking at δt = 0.2 includes raw-dominated states whose pf is mostly higher order (pf ratios 0.03–1.33).
- **Raw-dominated states: the pf constant has a large δt² correction.** Example: the N = 7 raw maximiser has K_raw = 22.8 and LO pf of only 0.095, but measures 0.50 at δt = 0.1. Its pf error comes from the O(δt⁴) cross terms with the large phase error, not from the LO term. This does not touch the max-over-states pf: 0.50 is a tenth of the pf maximiser's 5.3. But it should be remembered for large-K_raw states at coarse δt.

## Method (what the code does)

- **One Strang step.** A step is exp(δt X + δt³ E_k + …), with E_k = Σ_j (1/12)[B_j,[B_j,X_j]] − (1/24)[X_j,[X_j,B_j]] (`bch.py`; tested against logm).
- **Reduction to 4 registers.** Expanding into elementary terms (K_r, P_ij), every nonzero nested commutator acts on ≤ 4 registers. On the antisymmetric space it can be relabelled to registers 0..3 and reduced modulo S_4.
- **Only 10 commutator classes remain at b = 4.** There are 7 at b = 3 and 3 at b = 2. Two of the b = 4 classes, and one of the b = 3, vanish on the antisymmetric space.
- **Class kernels.** M_t = Q₄† [a,[b,c]] Q₄ is a C(33,4) × C(33,4) sparse matrix in colex order (`kernel.py`). The 10 class kernels take 45 s and 0.9 GB to build, once per parameter set (flavour, mass). They do not depend on N.
- **Step kernels.** W_{N,k} = Σ coef_{N,k}(t) M_t / C(N,4).
- **For layers-cyclic every step has the same coefficients**, so W_k = W.
- **Fock applier (`sq4.py`).** A numba gather over output determinants applies W as a 4-body operator. For each 4-subset B of D′ it walks row B, skips partners that overlap the rest, merge-ranks the new determinant in colex order (dense lookup table) and applies the sign sgn(B,R)·sgn(A,R).
- **LO error.** φ = δt Σ_k U(T − t_k) W U(t_k) ψ, with t_k the step midpoints. W is applied once to all midpoint states as a block of right-hand sides, and φ is accumulated by a Horner recursion (`l3e3.py`). The exact propagation uses scipy's Al-Mohy–Higham algorithm with its parameters fixed once per sector and a numba CSR product.
- **Outputs.** K_raw = ‖φ‖ and K_pf = ‖φ − ⟨ψ|φ⟩ψ‖. Each run uses δt = 0.4 and 0.2 and records the Richardson value K_inf. The 0.2 value is within 7e-4 of K_inf for every state with K > 0.5, because the midpoint rule of a smooth integral converges fast.

## Corrections to the plan

- **No per-N kernel builds and no server time for them.** The class kernels are N-independent and cost 45 s on a laptop. W_N is a 10-term linear combination.
- **W_k does not depend on the step for layers-cyclic,** so there is no cycle-fluctuation term. The plan's "δt = 0.1 step grid" is unnecessary: K_LO at δt_quad = 0.2 is converged to < 1e-3.
- **Normalisation, spectator embedding and signs as proposed: confirmed.** The 1/C(N,4) factor and the 4-body support claim are exact, checked against the full product-space BCH at N = 2–6.
- **The δt = 0.1 "≤ 3% below" criterion is too tight from N ≈ 5 on.** Replace it with the δt = 0.05 criterion, or with the requirement that c be the same at two δt.
- **One application per vector is slower than planned.** The plan assumed 15 s on 12 threads at N = 8; the extrapolation from N = 7 gives about 25 s. The gather is memory-latency bound (≈ 90 ns per kernel entry per thread). Batching all 30 midpoint vectors into one gather recovers about 10×, so the per-state cost ends up below the plan's 5–15 min.

## Cost (measured)

| N | largest sector Fock dim | one state, δt = 0.2 (30 midpoints), 4 threads | peak RSS |
|---|---|---|---|
| 6 | 36,783 | 17 s | < 1 GB |
| 7 | 125,625 | 53 s | < 1.5 GB |
| 8 | 384,177 | 236 s (+30 s setup) | 1.6 GB at batch 1, ~3 GB at batch 2 |
| 9 | 976,690 | ~7 min (31 orbits in 6 h incl. paused time) | ~5 GB at batch 2 |

- Every stage ran δt = 0.4 and 0.2. N = 7 ran locally (4 threads), N = 8 locally and on a 32-core server (2 × 4 threads), N = 9 on the server (4 threads).
- N = 8 at batch 4 needs > 4 GB (a 384,177 × 120 complex block); use batch ≤ 2 under a 4 GB limit.
- `run_server.sh` holds the stages: `unit`, `n6`, `n7`, `n8`, `n9`, `mirror`, `mass8`, `summary`; THREADS=k, PARTS=p.

## Exact cross-check at N = 8: not run

- The planned check (exact (B) Trotter run on the N3 = 0 mass sectors of the top N = 8 states) would measure the finite-δt factor c at N = 8; it does not test the δt → 0 value.
- The reachable product-space component is ≈ 120 GB per state, beyond the memory available. Not run.
- The LO value is already checked against exact runs to 0.4–0.5% at δt = 0.05 (N = 4, 5), and the mass-basis LO at N = 8 (`mass8`) matches the flavour-basis LO to 1e-14.

## Files

- `bch.py`: BCH classes and coefficients per step.
- `kernel.py`: class kernels. `kernels/` is git-ignored; rebuild with `python3 analysis/l3e3/kernel.py build flav|mass`.
- `sq4.py`: the Fock applier and the parallel CSR product.
- `l3e3.py`: the driver (`unit`, `surv`, `mass`, `bench`, `summary`).
- `summary.py`: writes `l3e3.json` and `l3e3.png` / `.pdf` (validation, Figure 2).
- `plot_k.py`: `l3e3_k.png` / `.pdf` (Figure 1).
- `tests/test_l3e3.py`: pytest, 5 tests, about 2 min.
- `run_server.sh`: the server stages above.
- `parts/lo_B_11_N{N}.jsonl`: one record per state, with K, K_phasefixed, their `_inf` values and `by_dt`.
- `parts/*_mass.jsonl`: mass-sector splits.
- `parts/bench.jsonl`: timings.
