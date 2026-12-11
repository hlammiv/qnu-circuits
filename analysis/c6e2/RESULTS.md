# C6e2: collective vs pairwise Strang error at N = 4 and N = 5, and treatment (B) at ΔE_tol = 0

![error at t = 6 vs dt for N = 4, 5 (A), treatment (B), and the collective/pairwise ratio vs N](c6e2.png)

*μ = 0.3, dm21 = 0.3, dm31 = 1.0, 11-mode grid, t = 6, order 2 (palindromic Strang, kinetic half-steps outermost). Error = ‖P_A ψ(6) − ψ_exact(6)‖ against the exact Fock-sector evolution.*
- *(a) N = 4, (A): the four group orderings of the collective step, and the pairwise product in lexicographic and `layers-cyclic` (L1h) pair order. Crosses: pairwise leak ‖(1 − P_A)ψ(6)‖. The collective leak is exactly 0 (see Method).*
- *(b) The same for N = 5, plus the pairwise A_5 relabeling cycle (`alt`).*
- *(c) Treatment (B). ΔE_tol = 0: collective gk (twirl L = 92, 276 groups) vs pairwise lexicographic and layers-cyclic, for N = 3, 4, 5. ΔE_tol = 0.3, N = 5: pairwise only (no twirl exists for ΔE_tol > 0). At N = 5 the two lexicographic pairwise curves coincide (see the (B) tables), so the ΔE_tol = 0 one is hidden.*
- *(d) Ratio of the collective gk error to the pairwise error at δt = 0.1, vs N. N = 2, 3 (A) are from `../c6e`.*

Code: no library change. Group orderings are set in the script (`run.py: group_order`, as in `../c6e/order2.py`), independent of the library default.

Scripts:
- `run.py <section> <product ...> [dt=...]` writes `results/<section>__<product>[__dt...].json`; `run.py check` and `run.py check_compact` validate the fast products against `qnu`;
- `fock.py`: the two compact representations (Method);
- `chain.sh` runs `run.py` jobs in sequence, 1 thread each; logs in `logs/`;
- `plot.py` merges `results/` into `c6e2.json`, prints the tables, and draws the figure.

**States** (Slater determinants, all orbitals flavor e):
- N = 3: the three L1f states, Z = (4,0), dim 243;
- N = 4: (1,−1), (1,0), (1,1), (3,0); Z = (6,0), dim 1776 (as in C6e, L1f, L1h);
- N = 5: (1,−1), (1,0), (1,1), (3,0), (2,0); Z = (8,0), dim 9120, the largest N = 5 sector on 11 modes (151 sectors). (A), (B, ΔE_tol = 0) and (B, ΔE_tol = 0.3) give different sector Hamiltonians there (‖H_A − H_B‖_F = 194, 173).

## Summary

- **The collective advantage keeps growing with N in (A).** Collective gk / pairwise lexicographic at δt = 0.1: **1.01, 0.62, 0.39, 0.27** for N = 2, 3, 4, 5. Against the layered pairwise order: 0.46 (N = 4), 0.31 (N = 5).
  - The collective error constant is flat in N: err/δt² (δt = 0.05) = 0.79 (N = 4), 0.71 (N = 5). The pairwise constant grows: 2.05 → 2.67 (lexicographic), 1.72 → 2.27 (layered).
  - Caveat, as in C6e: one state per N.
- **Order 2 holds** for every product down to δt = 0.05: err/δt² varies by ≤ 12% over δt = 0.4–0.05 (collective) and ≤ 6% over 0.2–0.05 (pairwise).
- **Ordering.** gk is the best of the four orderings at N = 4 and N = 5 (random is within 1.13× / 1.17×). kg is 1.68× (N = 4) and 1.91× (N = 5) worse than gk; stride is the worst, 1.84× / 2.09×.
- **Treatment (B) at ΔE_tol = 0** (where the twirl exists):
  - all errors are 6–40× smaller than in (A) at equal δt and N;
  - collective gk vs pairwise lexicographic at δt = 0.1: 0.41 (N = 3), 0.24 (N = 4), 0.13 (N = 5);
  - **but the layered pairwise order closes the gap:** collective gk / pairwise layers-cyclic = 0.41 (N = 3), **1.09** (N = 4), 0.42 (N = 5). At N = 4 the layered pairwise product is 9% more accurate in A than the collective step, and its leak is only 5e-6 at δt = 0.1.
  - kg is again much worse (2.6× gk at N = 3, 3.7× at N = 4; at N = 3 kg is worse than pairwise).
- **Pairwise at N = 5** (first numbers):
  - (A): the leak is ≈ 0.23 err_A for the lexicographic order (6.1e-3 at δt = 0.1). The 5-step layer rotation lowers it only at δt ≤ 0.1 (2.7× at 0.1, 3.0× at 0.05) and raises it at δt ≥ 0.2 (1.6×). The gain is far smaller than at N = 4 (8×, 18×).
  - (B) ΔE_tol = 0.3: layers-cyclic halves err_A (2.06×) and lowers the leak 2.8–5.4× (1.9e-4 at δt = 0.1).
  - The A_5 relabeling cycle (`alt`, 120 steps) is no better than no relabeling: the runs (15–120 steps) never complete a cycle.
- **What did not fit, and how it was replaced.** The first-quantized product-space form at N = 5 (33^5 = 39.1M amplitudes, 0.63 GB per vector) costs 11 s per one-body factor on the 32-core run machine (2 threads), i.e. ~30 min per collective Strang step (169 factors): ≥ 15 h for δt = 0.2 alone. Both products were therefore run in compact, exactly equivalent representations (Method), validated against `qnu` to ≤ 7e-14. Not run: the collective (B, ΔE_tol = 0) step at N = 5 for δt = 0.05 (~3 h on the loaded machine; δt = 0.2, 0.1 only).

## Method: compact representations (`fock.py`)

- **Collective step on the antisymmetric space.** Every factor of the collective step is S_N invariant, so on A it acts as Γ(U) (one-body basis changes) or as a diagonal (group phases). The state is stored as the C(33, N) Slater-determinant amplitudes (237 336 for N = 5, 40 920 for N = 4).
  - Γ(U) is applied as a product of adjacent-orbital Givens rotations (U = G_1^† … G_m^† D). Each rotation only mixes determinants that differ by moving one fermion between orbitals p and p + 1 (sign +1); determinants with both occupied get det G.
  - The group basis changes are kron(1_3, Q) with Q 11 × 11, i.e. 3 × 55 rotations per factor.
  - Frame bookkeeping (one basis change per factor) is identical to `_Collective.run`. The leak is identically 0 in this representation; the product-space runs of C6e already showed it at round-off.
  - Cost: 0.4–1 s per step at N = 4 (vs 11 s locally and > 24 s on the run machine in product space), 6–20 s at N = 5 (L = 28), 40–90 s at N = 5 (L = 92), single thread on a loaded machine.
- **Pairwise product on the product-space momentum sector.** Every pair and kinetic factor conserves total momentum, and the product-space sector is S_N-closed. N = 5, Z = (8,0): 1 338 930 product states (vs 39.1M). Each factor is a sparse matrix (pair unitary: 7509 nonzeros of 1089², exact block form). P_A is a signed sum of 120 index permutations. 2–9 s per step at N = 5.
- **Checks** (`run.py check`, `check_compact`):
  - Fock collective vs `EV._Collective.run` (orderings kg, gk, random; (A) and ΔE_tol = 0): ≤ 7e-14 at N = 3, ≤ 3e-14 at N = 4.
  - Sector pairwise vs `PairwiseProduct.run` (cycles none, layers-cyclic, alt; (A) and ΔE_tol = 0.3; N = 3, 4): ≤ 4e-15, and P_A agrees to ≤ 3e-15.
  - The runs reproduce C6e (N = 4, (A): gk 7.95e-3, kg 1.33e-2, pairwise 2.05e-2 at δt = 0.1) and L1f (N = 3, (B): err_A 2.53e-3 / 4.10e-3 at ΔE_tol = 0 / 0.3, δt = 0.2).
  - N = 5 exact reference: `expm_multiply`; U(6)ψ vs U(3.78)U(2.22)ψ agree to 1e-14.

## Results: treatment (A)

err at t = 6 (pairwise: err in A). Leak = ‖(1 − P_A)ψ(6)‖ at δt = 0.4 / 0.2 / 0.1 / 0.05; collective leak = 0.

**N = 4, Z = (6,0)** (C6e had only kg, gk, pairwise lex at δt ≥ 0.1):

| product | δt = 0.4 | 0.2 | 0.1 | 0.05 | err/δt² (0.05) | leak |
|---|---|---|---|---|---|---|
| collective kg | 2.26e-1 | 5.39e-2 | 1.33e-2 | 3.32e-3 | 1.33 | 0 |
| collective gk | 1.39e-1 | 3.24e-2 | 7.95e-3 | 1.98e-3 | 0.79 | 0 |
| collective stride | 2.48e-1 | 5.93e-2 | 1.47e-2 | 3.66e-3 | 1.46 | 0 |
| collective random | 1.56e-1 | 3.65e-2 | 8.99e-3 | 2.24e-3 | 0.90 | 0 |
| pairwise lex | 3.28e-1 | 8.20e-2 | 2.05e-2 | 5.11e-3 | 2.05 | 7.0e-2 / 1.7e-2 / 4.2e-3 / 1.1e-3 |
| pairwise layers-cyclic | 2.88e-1 | 7.03e-2 | 1.73e-2 | 4.30e-3 | 1.72 | 1.2e-1 / 5.5e-3 / 5.2e-4 / 6.2e-5 |

**N = 5, Z = (8,0)** (first N = 5 numbers):

| product | δt = 0.4 | 0.2 | 0.1 | 0.05 | err/δt² (0.05) | leak |
|---|---|---|---|---|---|---|
| collective kg | 2.32e-1 | 5.52e-2 | 1.36e-2 | 3.40e-3 | 1.36 | 0 |
| collective gk | 1.27e-1 | 2.91e-2 | 7.14e-3 | 1.78e-3 | 0.71 | 0 |
| collective stride | 2.51e-1 | 6.04e-2 | 1.50e-2 | 3.73e-3 | 1.49 | 0 |
| collective random | 1.45e-1 | 3.38e-2 | 8.32e-3 | 2.07e-3 | 0.83 | 0 |
| pairwise lex | 4.21e-1 | 1.07e-1 | 2.67e-2 | 6.68e-3 | 2.67 | 1.0e-1 / 2.4e-2 / 6.1e-3 / 1.5e-3 |
| pairwise layers-cyclic | 3.74e-1 | 9.25e-2 | 2.29e-2 | 5.68e-3 | 2.27 | 1.6e-1 / 3.8e-2 / 2.3e-3 / 5.0e-4 |
| pairwise A_5 (`alt`) | 4.22e-1 | 1.08e-1 | 2.68e-2 | 6.69e-3 | 2.67 | 1.3e-1 / 3.1e-2 / 6.5e-3 / 1.5e-3 |

**Ratio to pairwise at δt = 0.1, (A), 11 modes** (N = 2, 3 from C6e):

| N | gk / pw lex | kg / pw lex | random / pw lex | stride / pw lex | gk / pw layers-cyclic |
|---|---|---|---|---|---|
| 2 | 1.01 | 1.09 | 1.08 | 1.24 | — (= lex) |
| 3 | 0.62 | 0.76 | 0.57 | 0.81 | — |
| 4 | 0.39 | 0.65 | 0.44 | 0.72 | 0.46 |
| 5 | **0.27** | 0.51 | 0.31 | 0.56 | **0.31** |

## Results: treatment (B)

**ΔE_tol = 0**, collective (twirl L = 92, 276 groups) vs pairwise; err in A at t = 6; leak at δt = 0.2 / 0.1 / 0.05.

| N | product | δt = 0.2 | 0.1 | 0.05 | err/δt² (0.05) | leak |
|---|---|---|---|---|---|---|
| 3 | collective gk | 1.04e-3 | 2.61e-4 | 6.51e-5 | 0.026 | 0 |
| 3 | collective kg | 2.69e-3 | 6.72e-4 | 1.68e-4 | 0.067 | 0 |
| 3 | pairwise lex | 2.53e-3 | 6.34e-4 | 1.59e-4 | 0.063 | 2.2e-3 / 5.5e-4 / 1.4e-4 |
| 3 | pairwise layers-cyclic | 2.54e-3 | 6.34e-4 | 1.59e-4 | 0.063 | 1.3e-4 / 1.7e-5 / 2.1e-6 |
| 4 | collective gk | 1.96e-3 | 4.89e-4 | 1.22e-4 | 0.049 | 0 |
| 4 | collective kg | 7.26e-3 | 1.81e-3 | 4.52e-4 | 0.181 | 0 |
| 4 | pairwise lex | 7.98e-3 | 2.00e-3 | 5.00e-4 | 0.200 | 2.9e-3 / 7.4e-4 / 1.8e-4 |
| 4 | pairwise layers-cyclic | 1.80e-3 | 4.49e-4 | 1.12e-4 | 0.045 | 4.1e-5 / 5.1e-6 / 6.3e-7 |
| 5 | collective gk | 2.40e-3 | 5.97e-4 | — | 0.060 (0.1) | 0 |
| 5 | pairwise lex | 1.77e-2 | 4.43e-3 | — | 0.44 (0.1) | 3.1e-3 / 7.8e-4 / — |
| 5 | pairwise layers-cyclic | 5.68e-3 | 1.42e-3 | — | 0.14 (0.1) | 5.1e-4 / 7.7e-5 / — |

- At N = 3 the layered order is the C3 cycle (same pair order as lex up to relabeling), so its err_A equals lex; only the leak drops.
- N = 4: the layered pairwise order is as accurate as collective gk (ratio 1.09) and leaks ≤ 5e-6 at δt ≤ 0.1. N = 5: collective gk is 2.4× better than layered at δt = 0.2.

**ΔE_tol = 0.3, N = 5** (pairwise only):

| product | δt = 0.2 | 0.1 | 0.05 | err/δt² (0.05) | leak |
|---|---|---|---|---|---|
| pairwise lex | 1.77e-2 | 4.43e-3 | 1.11e-3 | 0.44 | 3.3e-3 / 8.3e-4 / 2.1e-4 |
| pairwise layers-cyclic | 8.65e-3 | 2.15e-3 | 5.37e-4 | 0.21 | 1.2e-3 / 1.9e-4 / 3.9e-5 |
| pairwise A_5 (`alt`) | 1.77e-2 | 4.43e-3 | 1.11e-3 | 0.44 | 3.7e-3 / 6.7e-4 / 1.5e-4 |

- For this state the pairwise lex err_A at ΔE_tol = 0.3 equals that at ΔE_tol = 0 to 3e-4 relative (1.7674e-2 vs 1.7668e-2); the leaks differ (3.3e-3 vs 3.1e-3).

## Caveats

- One initial state per N (three at N = 3), one sector per N, t = 6 only.
- (B) collective only at ΔE_tol = 0; at N = 5 only δt = 0.2, 0.1.
- The pairwise leak is reported at t = 6, not as the max over [0, 6] (L1f / L1h report the max).
- Run times in `results/*.json` (`seconds`) are on a shared, loaded machine; they are not cost estimates.
