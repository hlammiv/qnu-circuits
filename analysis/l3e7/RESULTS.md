# L3e7: firmer max-over-states Trotter constants K for (A) and (B)

![K vs N](l3e7.png)

**Figure.** K = err / δt² at t = 6 (second order, μ = 0.3, dm21 = 0.3, dm31 = 1). Same definitions and code path as l3e6.
- Dots: every state run at δt = 0.2 on 11 modes.
- Lines and markers: the max over states and over every δt run. Circles: 11 modes; squares: 20 modes; triangles: 28 modes.
- Filled marker: every state of the (grid, N) is covered. Open marker: a guided sample.
- Arrow: only a saturated δt was run (err ≈ 1), so the value is a lower bound.
- Black crosses: the scaling guess K_g(N) = K_11(N) · K_g(4) / K_11(4).

Panels:
- (a) Phase-fixed K, the headline.
- (b) Raw K = err_A / δt², the footnote.

## Answer: K table (max over states and δt, the value to use)

"δt" is the δt of the value used. ⁺ marks a value that moved against l3e6. "States" counts states covered: for (B) one state per symmetry orbit was run, and every member of the orbit counts (see "Symmetry").

| treatment | grid | N | states covered | δt | K_pf | K_raw | l3e6 K_pf / K_raw |
|---|---|---|---|---|---|---|---|
| (A) | 11 | 3 | all 165 | 0.2 | 2.15 | 2.96 | 2.15 / 2.96 |
| (A) | 11 | 4 | all 330 | 0.2 / 0.1 | 2.41 | 4.05 | 2.41 / 4.05 |
| (A) | 11 | 5 | all 462 | 0.2 / 0.1 | 2.83 | 4.72 | 2.83 / 4.72 |
| (A) | 11 | 6 | 46 of 462 (26 new, varV-guided) | 0.2 | 3.04 | 5.28 | 3.04 / 5.28 |
| (A) | 11 | 7 | 22 of 330 (2 new) | 0.2 | 3.36 | 5.24 | 3.36 / 5.24 |
| (A) | 20 | 3 | 143 of 1140, varV-guided | 0.2 / 0.1 | 9.05 | 10.12 | new |
| (A) | 20 | 4 | 78 of 4845 (61 new, varV-guided) | 0.2 / 0.1 | 10.93 | 14.61 | 10.93 / 14.61 |
| (A) | 28 | 4 | 8 of 20475 (2 + 6 guided) | 0.0125, converged | **1163** | **1276** | not run |
| (B) | 11 | 3 | all 165 | 0.2 | 2.04 | 2.40 | 2.04 / 2.40 |
| (B) | 11 | 4 | all 330 | 0.2 | 7.18 | 8.84 | 7.18 / 8.84 |
| (B) | 11 | 5 | all 462 | 0.1 | 5.74 | 10.91 | 5.74 / 10.91 |
| (B) | 11 | 6 | 309 of 462 (162 of 242 orbits) | 0.1 / 0.2 | **6.26** ⁺ | 19.16 | 5.83 / 19.16 |
| (B) | 11 | 7 | 16 of 330 (10 of 174 orbits) | 0.1 | 5.31 | 23.87 | 5.31 / 23.87 |
| (B) | 20 | 3 | all 1140 | 0.2 | 4.98 | 6.08 | new |
| (B) | 20 | 4 | all 4845 | 0.2 / 0.1 | 23.72 | 28.79 | 23.72 / 28.79 |
| (B) | 20 | 5 | 96 of 15504 (50 of 7824 orbits) | 0.1 | 20.27 | 31.75 | new |
| (B) | 28 | 4 | **all 20475** (l3e6: 122) | 0.025 | 104.7 | 118.6 | 104.7 / 118.6 |

Did any max move?
- **Only (B) 11 modes N = 6 phase-fixed moved:** 5.83 → 6.26 (+7%). The new state is (1,−2),(1,−1),(1,1),(2,±1),(2,2). By δt it gives 5.85 / 6.26 / 6.11 at 0.2 / 0.1 / 0.05.
- Every other l3e6 max stands to within 0.01. That includes 28-mode (B), which is now exhaustive.
- New entries: (A) and (B) on 20 modes at N = 3 and N = 5, the scaling test; and (A) on 28 modes, δt-converged.

## (B) on 28 modes, N = 4: now exhaustive, the max stands

- **All 20475 states** are covered: 2666 symmetry orbits, one state each.
  - Tiers by predictor rank (orbits): top 150 by Λ or F (174 orbits); 150 random; Λ/F ranks 150–400 (278); 400–800 (412). All at δt = 0.05.
  - The remaining 1602 orbits ran at δt = 0.1.
- **Max per tier** (pf / raw):
  - top 150: 84.7 / 96.2; random 150: 49.9 / 58.8; ranks 150–400: 61.9 / 70.3; ranks 400–800: 59.3 / 66.3.
  - tail at δt = 0.1: 40.2 / 46.6. Its top 12 rerun at δt = 0.05 change by ≤ 6% (max 40.4 / 47.9), so the tail is converged and far below.
- **The l3e6 maximiser stands:** two back-to-back pairs, (±1,±2),(0,±1). K_pf = 104.7, K_raw = 118.6 (δt = 0.025; converged, l3e6 footnote ²).
- The runner-up is still the l3e6 second orbit, 95.1 / 110.5 at δt = 0.05. The best orbit new in l3e7 is 84.7 / 96.2.
- **The predictors did not miss it.** It is rank 1 by F and rank 2 by Λ of 2666 orbits. Spearman with K at δt = 0.05 / 0.1: Λ 0.78 / 0.87, F 0.77 / 0.78.

## (A) on 20 and 28 modes, N = 4

20 modes:
- 78 states run (l3e6: 17). The list is the top 40 orbits by varV, all mirror images (see "Symmetry"), plus the l3e6 states.
- **The max stands:** (1,±3),(2,±3), K_pf = 10.93, K_raw = 14.61. It is varV rank 1. The best new state is (1,−2),(1,3),(2,−3),(2,2) at K_pf = 9.35; the best new raw is 11.63.
- varV is the right (A) predictor here too. At N = 3 on 20 modes (143 states) its Spearman with K is 0.93 and its top state is the max; Λ and F give 0.64 and 0.14.
- δt: 10.93 / 10.91 (pf) and 14.14 / 14.61 (raw) at δt = 0.2 / 0.1 (l3e6).

28 modes (new):
- **K_pf = 1163, K_raw = 1276, eleven times (B) (105 / 119).** The max is the (B) second orbit, (−2,−2),(−2,−1),(2,1),(2,2), at δt = 0.0125.
- **Converged in δt.** For state (−2,−1),(−1,0),(1,0),(2,1):

  | δt | 0.1 | 0.05 | 0.025 | 0.0125 | 0.00625 |
  |---|---|---|---|---|---|
  | K_raw | 94 (saturated) | 176 | 932 | 1146 | 1166 |
  | K_pf | 94 | 176 | 904 | 1072 | 1086 |
  | out-of-Z leak | 0.38 | 0.134 | 0.037 | 0.0095 | 0.0024 |

  - The step from 0.0125 to 0.00625 changes K by 1.7% (raw) and 1.3% (pf). δt ≥ 0.05 is outside the asymptotic regime, so the earlier "≥ 94" was far too low.
- **Flat over states.** Eight states (the two (B) maximiser orbits plus six guided by varV, F and Λ_A) give K_raw 725–1276 and K_pf 699–1163 at δt = 0.0125. With this little spread a missed state is unlikely to be much higher; the guided picks are not above the (B) orbits.
- Cost: one thread per state, 19–20 h at δt = 0.0125 and 27 h at 0.00625 on the loaded machine (Fock dim 1.9 M, 105 collective groups).

## 11 modes, N = 6 and 7

- **(B) N = 6:** 162 of 242 orbits (l3e6: 23 states).
  - Tiers: top 40 by Λ or F (61 orbits), 30 random, then the rest in random order (48 of 128 done).
  - **New pf max 6.26** (δt = 0.1; 5.85 at δt = 0.2; 6.11 at δt = 0.05) for (1,−2),(1,−1),(1,1),(2,±1),(2,2). It is F rank 50 (Λ rank 9). l3e6 had 5.83.
  - Raw max unchanged: 19.16, the top-Λ state.
  - The random 30 reach only 2.84 / 7.00.
- **(B) N = 7:** 4 more orbits (top Λ and top F), each 1–2 h at 4 threads. Raw 8.2–19.1, pf 0.3–4.9. Max unchanged: 23.87 / 5.31.
- **(A) N = 6:** 26 new states, the top 25 varV orbits with both mirror images. Max unchanged: 3.04 / 5.28, the corner state. The best new state is (1,−2),(1,1),(2,−1),(2,0),(2,2),(3,0) at 2.78 / 2.84.
- **(A) N = 7:** 2 new states (varV top 2 orbits), 1.5–6 h each. Best 1.93 / 2.15. Max unchanged: 3.36 / 5.24.

## Scaling test: K_g(N) = K_11(N) · K_g(4) / K_11(4) on 20 modes

| treatment | N | states | measured pf / raw | guess pf / raw | measured / guess |
|---|---|---|---|---|---|
| (A) | 3 | 143 of 1140, varV-guided | 9.05 / 10.12 | 9.75 / 10.69 | 0.93 / 0.95 |
| (B) | 3 | all 1140 | 4.98 / 6.08 | 6.74 / 7.82 | 0.74 / 0.78 |
| (B) | 5 | 50 of 7824 orbits, guided; δt = 0.1 | 20.27 / 31.75 | 18.97 / 35.56 | 1.07 / 0.89 |
| (A) | 5 | not run | | | |

- **Verdict: the guess holds to about ±25%.** It overestimates at N = 3 and underestimates (B) pf at N = 5 by 7%.
- So it is not a bound. For a cover at N ≥ 5, use the measured value where there is one, or the guess × 1.1.
- (B) N = 5 on 20 modes is a guided sample (50 of 7824 orbits: top 20 by Λ or F, 10 random). Its max is Λ rank 2, varV rank 2.
- (A) N = 5 on 20 modes was not run (Fock dim 5.5 M; several hours per state).

## Symmetry

- **(B) K is invariant under the grid point group:** D4 on the 28-mode grid, the mirror z_y → −z_y on the flux grids.
  - Checked on every pair of symmetric states already run: relative spread ≤ 7e-9 over all (B) surveys.
  - So (B) surveys run one state per orbit. This cuts the 28-mode N = 4 survey from 20475 to 2666 states.
- **(A) is not mirror symmetric.** The collective factor order (kg) breaks the mirror.
  - On 11 modes at N = 3–5, the two mirror images differ by a median 11–23%.
  - Among the top 10 orbits, the larger image is up to 2.5× the smaller in K_pf.
  - The l3e6 (A) lists dropped mirror images. The l3e7 (A) lists run every image of each selected orbit.
  - The l3e6 maxima still stand: the N = 5 exhaustive max is a mirror-symmetric state, and at N = 6, 7 the max states are mirror-symmetric too.

## Recommendation for the L3 totals (changes against l3e6 only)

- **(B) 28 modes K(4) = 105 pf / 119 raw:** confidence now high (exhaustive, δt-converged).
- **(B) 11 modes:** max(7.2, 1.15 N) still covers every measured N, including the new N = 6 value 6.26 (cover 6.9).
- **(A) 20 modes K(4) = 10.9 / 14.6:** confidence medium (66 varV-guided states, varV validated at N = 3).
- **(A) 28 modes K(4) = 1163 pf / 1276 raw:** confidence medium (δt-converged; 8 of 2666 orbits, flat over them). At ε = 10⁻³ this is n = 6471 steps against 1942 for (B) on 28 modes. No (A) 28-mode step census exists yet, so there is no gate total.
- **Other grids and N:** the scaling guess is good to about 25%. Use the measured values in the table where they exist.

## Not done
- **(A) on 28 modes:** 8 of 2666 orbits; no step census (gate count per step) for the full-plane grid, so no total.
- **(A) on 11 modes, N = 6 and 7, all states.** This was not affordable: 15–30 min per state at N = 6 and 1.5–6 h at N = 7 on a shared core. Coverage is 46 of 462 and 22 of 330.
- **(B) on 11 modes, N = 6:** 80 orbits not run, all from the random rest tier. The random tiers so far reach at most 4.20 / 8.74. **N = 7:** 10 of 174 orbits; the last top-F state did not finish.
- **(A) on 20 modes, N = 5:** not run. **(B) on 20 modes, N = 5:** 50 orbits only.
- δt checks of non-maximal new states were not run.

## Files
- `l3e7.py`: imports `analysis/l3e6/l3e6.py` unchanged; writes to `parts/`. CLI: `surv`, `seq` (several state files in one process), `pred` (predictor table per orbit, with varV), `symcheck`.
- `pick.py`: tiered orbit lists from `states/pred_<grid>_N<N>.jsonl`. It skips orbits already run; for (A) it writes every image.
- `summary.py`: writes `l3e7.json` and `l3e7.png` / `.pdf` from the l3e6 + l3e7 parts and the l3e5 (B) 11-mode runs.
- `states/`: predictor tables and the state lists run.
- `parts/surv_<A|B>_<grid>_N<N>_dt<dt>.jsonl`: one record per state, the same format as l3e6.
