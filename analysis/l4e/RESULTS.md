# L4e: N-scaling of the kinetic clock t₅₀(S_K), N = 3–10 on 11 modes

![l4e](l4e.png)

*Treatment (A), 11-mode flux grid, dm21 = 0.3, dm31 = 1.0, PDG-like angles (as l4). Exact evolution to t = 50 (t = 25 for N = 10, μ = 0.1). States ee, e/μ, coh on the l4 chain, extended by (1,−2) at N = 9 and (2,2) at N = 10.*
- *(a) Progress of S_K to its plateau vs t μ, e/μ state, μ = 0.3, N = 3 (light) to 10 (dark).*
- *(b) t₅₀(S_K) μ vs N. Filled: median over the three states. At N = 10 only e/μ has a rise above the 0.02 cut, so that point is e/μ alone. Open markers: single states. Lines: power-law fits over N = 4–10, median (solid) and e/μ alone (dashed). Grey: flat and ∝ N^(−1/2) through the overall median.*
- *(c) Size of the kinetic rise, S_K plateau − log N, against the Pauli ceiling log 11 − log N.*
- *(d) A second kinetic clock: half-rise of D_K, the fraction of neutrinos moved out of their initial modes (median of the states that pass the 0.02 cut).*

## Answer first

- **t₅₀(S_K) μ does not follow a power law in N on 11 modes.** It stays at 0.04–0.09 for both μ and every N = 3–10. It falls by about 1.7× from N = 4 to N = 7 and then rises again from N = 8 to 10.
- **The fits do not distinguish flat from N^(−1/2):**

  | fit of t₅₀(S_K) μ ∝ N^b | μ = 0.1 | μ = 0.3 |
  |---|---|---|
  | median of 3 states, N = 4–10 | b = +0.02 ± 0.33 | b = −0.26 ± 0.26 |
  | median, N = 4–9 (all 3 states at every N) | −0.18 ± 0.40 | −0.46 ± 0.29 |
  | e/μ alone, N = 4–10 | −0.19 ± 0.33 | −0.50 ± 0.21 |
  | median, N = 3–10 | −0.08 ± 0.23 | −0.23 ± 0.17 |

  - The errors are least-squares errors from the scatter. The points are not scattered randomly: the curve has a minimum at N = 7 (b over N = 6–10 is +1.2 / +0.6), so the size of b depends on which N go into the fit.
- **t₅₀ ∝ 1/μ holds.** t₅₀(S_K) μ agrees between μ = 0.1 and 0.3 to within a factor of 1.25 at every N, and the medians at N = 9 and 10 are 0.071 / 0.069 (μ = 0.1) and 0.064 / 0.066 (μ = 0.3). This extends the l4 statement t₅₀ ≈ (0.05–0.1)/μ to N = 10.
- **Why N = 9–10 cannot settle the N-dependence here: Pauli blocking on 11 modes (panel c).**
  - The S_K rise shrinks with N, from 0.8–0.9 nats at N = 3 to 0.03–0.17 at N = 9. At N = 10 it is 0.07 for e/μ and ≤ 0.004 for ee and coh.
  - With 10 neutrinos of one flavor (or one rotated flavor) on 11 modes, a single hole is left and the mode occupations barely move. The 0.02 cut of l4 then leaves t₅₀ undefined.
  - For N ≥ 8 the clock measures a small residual reshuffle near the ceiling log 11 − log N, not the randomization of a dilute gas. The rise after N = 7 is most likely this saturation effect, not dynamics.
- **The second clock agrees.** t₅₀(D_K) μ is 0.04–0.28 with no trend (fits N^(−0.25 ± 0.79) at μ = 0.1 and N^(0.09 ± 0.52) at μ = 0.3). Its N = 3–4 values at μ = 0.1 are inflated by early oscillations of D_K.
- **So the 1/√N (incoherent) vs flat (single-pair hop) question needs a larger grid,** for example the 20-mode grid at N = 6–8, where the filling stays below about 40%. This is not a run-time question: 11 modes at N ≥ 9 are too full.

| t₅₀(S_K) μ, median of 3 states | N = 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10* |
|---|---|---|---|---|---|---|---|---|
| μ = 0.1 | 0.066 | 0.069 | 0.062 | 0.044 | 0.039 | 0.052 | 0.071 | 0.069 |
| μ = 0.3 | 0.071 | 0.077 | 0.076 | 0.053 | 0.045 | 0.050 | 0.064 | 0.066 |
| ΔS_K = plateau − log N, e/μ, μ = 0.3 | 0.82 | 0.78 | 0.58 | 0.52 | 0.34 | 0.26 | 0.17 | 0.07 |

\* e/μ alone.

## Setup

- **Code.** `l4e.py` reuses `../l4x/l4xlib.py` (observables, Slater states, shared-bound Chebyshev steps) and through it `../l4/l4lib.py`; there is no change to `qnu/`.
  - Only (A) is run. Under F and B0 (N ≥ 5) S_K stays at log N (l4), so they have no kinetic clock.
- **Chain.** l4's 8-mode chain, then (1,−2) for N = 9 and (2,2) for N = 10. The 11th mode, (2,−2), stays empty.
  - Sectors: N = 9, Z = (14, 0), dimension 922 419, nnz 74M. N = 10, Z = (16, 2), dimension 1 925 292, nnz 170M.
- **Time grid.** As l4, 100 steps to t₁ = 0.6/μ (resolution 0.006/μ), then steps of 0.5.
  - The run stops at t_max = 50 rather than 200. The S_K plateau is the mean over [t_max/2, t_max]; for N = 10, μ = 0.1 t_max = 25 (plateau over [12.5, 25]), to save time.
  - t₅₀ is linearly interpolated between grid points (`t50_SK_interp`). It is left empty when the total change is below 0.02, as in l4.
- **Runs.** Every N = 3–10 at μ = 0.1 and 0.3, three states each, 1 thread per job (`parts/A_N<N>_mu<mu>.json`).
  - Cost on a loaded shared machine: N = 9 took 3.6–4.7 h and 3.9 GB peak. N = 10 took 10.2 h (μ = 0.3) and 6.2 h (μ = 0.1, t_max = 25), at 8.9 GB peak. The Chebyshev matvec dominates.
  - `python3 analysis/l4e/l4e.py run N mu tmax`, then `merge` (writes `l4e.json` and `merge.out`) and `plot.py`.

## Checks

- **Shorter t_max does not change t₅₀.** For N = 3–8 at μ = 0.3, t₅₀(S_K) with the plateau over [25, 50] equals the l4 value (plateau over [100, 200]) for all 18 (N, state) pairs, to the 0.02 grid step: 0.26 vs 0.28 at N = 5 (coh), 0.18 vs 0.20 at N = 6 and N = 8 (coh), and identical elsewhere (`t50_SK_l4` column in `merge.out`).
- **Plateau window.** Taking the plateau from t ≥ 10 instead (`t50_SK_p10`) moves t₅₀ by at most one early grid step (0.06 at μ = 0.1, N = 6, e/μ).
- **Drift.** The S_K plateau drifts by ≤ 0.014 between [t_max/4, t_max/2] and [t_max/2, t_max] for N ≥ 8 (≤ 0.1 at N = 3).
- **Norm.** The norm deviation at t_max is ≤ 1e-13 in every run (`norm_dev`), and at most 2e-12 at the logged intermediate times.

## Caveats

- **One chain, three states, one grid.** The N = 9, 10 chain extension is a choice. Another empty mode at N = 10 would give a different sector.
- **Only e/μ is a useful probe at N ≥ 9.** The ee and coh states sit in a nearly frozen single-flavor Fermi sea (l4 Finding 1, l4x L4c); at N = 10 their S_K changes by ≤ 0.004.
- **t₅₀ is a crude clock** (see l4): it uses a half-way crossing of a curve that overshoots (panel a, N = 8), it is grid-resolved to 0.006/μ, and its meaning changes as the rise shrinks.
- **The coherent-hopping caveat of l4 still applies:** the time scale is the pair-hop rate 2μλ in a finite box, not a collision rate. The CSY plane-wave estimates are not tested.
