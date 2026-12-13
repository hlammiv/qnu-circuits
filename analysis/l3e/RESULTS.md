# L3e: Trotter error constants K at N = 6, 7, 8

![l3e](l3e.png)

*11 modes, μ = 0.3, dm21 = 0.3, dm31 = 1.0, t = 6, order 2. K = err_A(6) / δt² at the smallest δt, with err_A = ‖P_A ψ(6) − ψ_exact(6)‖ against exact Fock-sector evolution (as in L2a, c6e2, L3).*
- *(a) K vs N. (A): the collective leak-free step (C6c twirl, kg order). (B): the windowed H_eff at ΔE_tol 0.3, pairwise Strang, layers-cyclic. Circles: the nested all-e state chain (N ≤ 5 from earlier tasks). Diamonds: a second all-e state. Solid line: the K that L3 now uses (max over the states run at each N). Dotted: the K = b N fit on N ≥ 5 that L3 uses beyond the largest measured N.*
- *(b) err/δt² vs δt for every N ≥ 5 run with two or more δt. Dashed: second state.*

Code: no change to `qnu/`. The products reuse `analysis/c6e2/fock.py` and `run.py`.

Scripts (from the `qnu-circuits` root):
- `l3e.py check`: the two fast products against the c6e2 ones (N = 3, 4), about 1 min.
- `l3e.py run A|B N dt[,dt...] [alt]` writes `parts/<A|B>_N<N>[alt]_dt<dt>.json`. The exact reference is cached in `scratch/` (not kept).
- `l3e.py merge` writes `l3e.json` and prints the tables (`merge.out`).
- `plot.py` draws `l3e.png/.pdf`.
- Cost, 1 thread: (A) 1–9 s per step at N = 5–6, 45 s at N = 7, 12 min at N = 8. (B) N = 6: 95–165 s per step. The N = 8 runs took 6 h (δt = 0.2) and 12 h (δt = 0.1) on the shared run machine.

## Setup

- **States.** One all-e Slater determinant per N, nested ("chain"):
  - N = 4: the L2a state (1,−1), (1,0), (1,1), (3,0);
  - N = 5 adds (2,0) (the c6e2 a5 / b5 state);
  - N = 6, 7, 8 add (2,1), (2,−1), (1,2). Z = (10,1), (12,0), (13,2).
- **Second state** (y-symmetric, all e), run because K turned out to depend strongly on the state:
  - N = 5: (1,0), (1,±1), (2,±1); N = 6: (1,0), (1,±1), (2,±1), (3,0);
  - N = 7: (1,0), (1,±1), (1,±2), (2,0), (3,0); N = 8: (1,0), (1,±1), (1,±2), (2,0), (2,±1).
- **(A) representation.** The c6e2 Fock-space collective step on all C(33, N) determinants (1.1M / 4.3M / 13.9M at N = 6 / 7 / 8), made lean:
  - determinants sorted by occupation mask, so each Givens rotation is a monotone (streaming) partner map;
  - numba rotation kernel, int8 occupations, int32 maps;
  - the diagonal of each Givens decomposition is folded into the first rotation that touches each orbital (exact).
  - The `_Collective` factor list is built at N = 2 (its phase tables are 33^N); only its N-independent one-body data are used.
  - err_A is taken over the whole Fock space, so it includes the weight the collective step moves out of the Z sector (L2c / L2a).
- **(B) representation.** The c6e2 pairwise product on the product-space momentum sector, with each factor applied in exact block form:
  - For registers S = (i, j) or (r,), the sector is sorted by (S momentum, rest, local). Each factor is then one dense d_P × d_P block per S momentum P.
  - P_A is evaluated in the Fock sector: f = Q†ψ, err_A = ‖f − f_exact‖, leak = (‖ψ‖² − ‖f‖²)^½.
- **Exact reference:** `nbody.sector_H` + `expm_multiply`. Sector dims (chain / second state): 35 073 / 36 783 (N = 6), 120 723 / 88 878 (7), 328 206 / 180 282 (8). Split check U(6) vs U(3.78)U(2.22) ≤ 6e-15.

**Which N were feasible:**

| N | (A) Fock dim | (B) product-sector dim | (A) | (B) |
|---|---|---|---|---|
| 6 | 1.1M | 3.5–3.7e7 (0.6 GB per vector) | done | done |
| 7 | 4.3M | 0.8–1.0e9 (up to 16 GB per vector) | done | **infeasible** |
| 8 | 13.9M | about 3e10 | done | **infeasible** |

- (B) at N ≥ 7 does not fit the 16 GB cap. The pairwise product leaves the antisymmetric space, so it needs the product-space sector. Even with the y-reflection symmetry and complex64, one vector would be about 4 GB, plus an in/out buffer and 21 index maps of the same length.
- (A) at N = 8, δt = 0.05 (12 more hours at about 12 min per step) was stopped. N = 8 has δt = 0.2 and 0.1 (chain) and 0.2 (second state).

## Checks

- **Fast products vs c6e2** (`parts/check.json`, N = 3, 4, a few steps): (A) ≤ 2.5e-14; (B) ≤ 3.5e-15; P_A in the Fock sector vs P_A in the product space ≤ 2.5e-15.
- **Earlier numbers reproduced:**
  - (A) N = 5, δt = 0.4: 0.2316 (c6e2: 2.32e-1).
  - (B) N = 5, δt = 0.2: 8.646e-3 (c6e2: 8.65e-3).
  - (B) N = 4, δt = 0.2 / 0.1 / 0.05: K = 0.1132 / 0.1131 / 0.1130 for this one state. L3's 0.1154 is the l2d max over three states.
- Norm deviation ≤ 1e-11. Collective leak out of A: 0 by construction.

## Results

**K = err_A(6) / δt²** (`l3e.json`, `rows`, `second_state`, `K_for_l3`). K(δt) is listed from the smallest δt up.

| case | N | chain state: K(δt) | slope | second state: K(δt) | **K for L3** |
|---|---|---|---|---|---|
| (A) | 5 | 1.359 / 1.363 / 1.379 / 1.447 (c6e2, δt = 0.05–0.4) | 2.03 | 2.358 / 2.365 / 2.390 | **2.36** |
| (A) | 6 | 2.124 / 2.131 / 2.157 | 2.01 | 2.972 / 3.004 (0.1, 0.2) | **2.97** |
| (A) | 7 | 3.110 / 3.121 / 3.163 | 2.01 | 1.189 / 1.187 (0.1, 0.2) | **3.11** |
| (A) | 8 | 1.653 / 1.638 (0.1, 0.2) | 1.99 | 1.887 (0.2) | **1.89** |
| (B) | 5 | 0.2148 / 0.2150 / 0.2161 (c6e2) | 2.00 | 0.6568 / 0.6582 / 0.6645 | **0.657** |
| (B) | 6 | 0.5284 / 0.5292 / 0.5330 | 2.01 | 0.820 (0.2) | **0.820** |

- N ≤ 4 are unchanged in L3. (A): 1.01 (N = 3) and 1.33 (N = 4), max of 3 states. (B): 0.103 and 0.115, l2d.
- **Fit quality in δt:** err/δt² varies by ≤ 1.7% over δt = 0.2–0.05 for every new run (≤ 1.2% for (B)). The log-log slope is 1.99–2.01. The δt² law holds, so K at δt = 0.2 is within 2% of the δt → 0 value.
- **(A) error out of the Z sector:** at N = 8 almost all of err_A is weight outside Z = (13,2). In amplitude it is 0.016 of 0.0165 at δt = 0.1 (97%), and 85% for the second state. At N = 7 it is 19% (chain) and 71% (second). L2a found 25% at N = 4. This part could be removed by measuring Z (L2a).
- **(B) leak** ‖(1 − P_A)ψ(6)‖ at δt = 0.1: 5.2e-4 (N = 6), against err_A 5.3e-3.

**Fits of K vs N** (on the K for L3; `fits`):

| case | K = b N on N ≥ 5 (used by L3) | rms / max rel. resid. | K(16) | K = a + b N on N ≥ 3 (sensitivity) | K(16) | power law, all N |
|---|---|---|---|---|---|---|
| (A) | b = 0.382 | 0.35 / 0.62 | 6.1 | 0.488 + 0.295 N, resid 0.31 / 0.51 | 5.2 | N^0.96 |
| (B) | b = 0.134 | 0.02 / 0.02 (2 points) | 2.15 | −0.79 + 0.269 N, resid 0.86 / 1.5 | 3.5 | N^3.4 |

- The fit is done on N ≥ 5 because (B) has no leak-cancelling schedule from N = 5 on (L1h, L1i), and because N ≥ 5 is where two states were run for both treatments.

## Findings

- **K is not flat in N.** Max over states:
  - (A) 1.33 → 2.36 → 2.97 → 3.11 → 1.89 for N = 4 → 8;
  - (B) 0.115 → 0.657 → 0.820 for N = 4 → 6.
  - A K ∝ N model fits (A) as well as any two-parameter form (the power-law exponent is 0.96).
- **The state matters as much as N.** At fixed N the two states differ by 1.1–3.1× (largest: (B) N = 5, 3.1×; (A) N = 7, 2.6×). That is often more than the change from one N to the next. The chain K is not even monotone: (A) N = 7 → 8 drops from 3.11 to 1.65.
  - At N = 4, l2d's `mid` state already gives (B) K = 0.58 against 0.115 for the l1c set (L3c). So most of the (B) rise from N = 4 to 5 is state choice.
  - Two states per N are a small sample. The K for L3 is a max over at most two states (three at N = 3, 4), not a worst case.
- **(B)/(A) ratio** of K (max over states): 0.087 (N = 4), 0.28 (N = 5, 6). The (B) advantage in step count shrinks from about 3.4× (N = 4) to about 1.9×.
- **Order 2 holds at every N.**
- **(B) N ≥ 7 is out of reach classically under 16 GB.** Its K beyond N = 6 comes from the fit (labelled as an extrapolation in L3).
