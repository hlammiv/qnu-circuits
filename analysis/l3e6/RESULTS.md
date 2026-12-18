# L3e6: max-over-states Trotter constant K for (A) and (B), phase-fixed and raw

![K vs N](l3e6.png)

**Figure.** K = err / δt² at t = 6 (second order, μ = 0.3, dm21 = 0.3, dm31 = 1).
- Dots: every state run at δt = 0.2, on 11 modes.
- Lines: the max over states and over every δt run.
- Open markers: N = 4 on the 20-mode (square) and 28-mode (triangle) grids.
- Dotted lines: the bN cover fits.
- Black crosses in (b): the (B) K(4) that L3c / l3cd used.

Panels:
- (a) Phase-fixed K, the headline: min over one global phase of ||e^{iφ} f − ψ_exact|| / δt². For (A) the weight outside the Z sector is added in quadrature.
- (b) Raw K = err_A / δt², the footnote.

## Answer: K table (max over states, the value used)

Each entry is the max over the states run and over every δt run. If a finer δt gave a larger value, that value is the one shown. "all" means every state of the (grid, N) was run.

| | grid | N | states | (A) K_pf | (A) K_raw | (B) K_pf | (B) K_raw |
|---|---|---|---|---|---|---|---|
| | 11 | 3 | all 165 | 2.15 | 2.96 | 2.04 | 2.40 |
| | 11 | 4 | all 330 | 2.41 | 4.05 | 7.18 | 8.84 |
| | 11 | 5 | all 462 | 2.83 | 4.72 | 5.74 ¹ | 10.91 ¹ |
| | 11 | 6 | (A) 20, (B) 23 of 462, guided | 3.04 | 5.28 | 5.83 ¹ | 19.16 |
| | 11 | 7 | (A) 20, (B) 6 of 330, guided | 3.36 | 5.24 | 5.31 ¹ | 23.87 ¹ |
| | 20 | 4 | (A) 17, guided; (B) all 4845 | 10.93 | 14.61 ¹ | 23.72 | 28.79 ¹ |
| | 28 | 4 | (B) 122 of 20475, guided | not run | not run | **104.7** ² | **118.6** ² |

¹ The δt = 0.1 value of the δt = 0.2 maximiser is the larger one, so it is the value shown.

² The δt = 0.2 value is saturated, so the converged value is shown. Values of the maximiser by δt:

| δt | 0.2 | 0.1 | 0.05 | 0.025 |
|---|---|---|---|---|
| raw | 23.6 | 78.2 | 117.2 | 118.6 |
| pf | 23.3 | 76.1 | 104.4 | 104.7 |

Maximiser states (the full lists are in `l3e6.json`):
- **(A), 11 modes:** the "corner" family (1,±2),(2,±2),(3,0), plus central modes as N grows. The same family holds the max at N = 5, 6 and 7.
- **(B) raw, 11 modes:** the top-Λ states, built from the (1,±2),(2,±2) wide-angle modes.
- **(B) pf, 11 modes:** the top-F states.
- **(B), 20 modes:** (1,∓3),(1,∓2),(2,±2),(2,±3).
- **(B), 28 modes:** two back-to-back pairs, (±1,±2),(0,±1). Back-to-back pairs exist only on the full-plane grid.

## Reconciliation with the L3c / l3cd K(4) = 0.577 / 0.410 / 0.609

**The difference is the state set, not the K definition.**

L3c and l3e6 use the same K:
- K = err_A(t = 6) / δt², with err_A = ||P_A ψ(6) − ψ_exact(6)||, measured on the same (B) at ΔE_tol = 0.3 with layers-cyclic ordering.
- Both feed the same step count n = ceil(6 √(K/ε)).

What L3c measured:
- L3c took K(4) from `l2d` (`summary.trotter`, the smallest δt).
- l2d ran two hand-picked low-momentum states per grid: LO4 = (1,−1),(1,0),(1,1),(3,0) and "mid" = (1,±1),(2,±1).
- Each was run with three flavour variants.
- L3c used the max of these.

l3e6 reproduces those numbers on the same states. The table gives l3e6 values at δt = 0.2, all-e flavour; the parenthesis gives the l2d value at δt = 0.2.

| grid | LO4 | "mid" | rank of "mid" among the states run |
|---|---|---|---|
| 11 | 0.113 (0.116) | 0.581 (0.581) | 168th of 330 |
| 20 | 0.133 (0.134) | 0.413 (0.414) | 3025th of 4845 |
| 28 | 0.113 (0.115) | 0.605 (0.612) | not in the sample |

So the L3c K(4) is a median-ish state, not the max. Medians over all states: 0.61 on 11 modes and 0.81 on 20 modes.

Max over states vs the L3c values, raw:
- 11 modes: 8.84 vs 0.577, ×15.
- 20 modes: 28.8 vs 0.410, ×70.
- 28 modes: 118.6 vs 0.609, ×195.

Why the max states are so much larger:
- **Wide-angle modes.** (1,±2), (2,±2) and, on 20 modes, (1,±3) and (2,±3) carry the largest pair weight λ ∝ (1 − cos θ).
- **Back-to-back pairs on the 28-mode grid.** These reach λ = 2 per pair. They scatter into every other back-to-back pair of equal |p| inside the window.
- **Saturation on the 28-mode grid.** At δt = 0.2 the error is about 0.9, so there K(0.2) underestimates K by ×5.
- **11-mode and 20-mode maximisers are converged.** δt = 0.2, 0.1 and 0.05 agree to within 15%. Example: 20-mode pf 23.7 / 23.2 / 22.7.

Flavour caveat:
- l2d took the max over three flavour states (eeee, eemumu, coherent). l3e6 runs all-e only.
- On the LO4 / "mid" states the flavour max is at most 3% above all-e.

**For the totals:** use the l3e6 values above in n = ceil(6 √(K/ε)). Same definition, max over states.
- Step counts for (B) grow by √(K_new / K_old).
- Raw: about ×3.9 on 11 modes, ×8.4 on 20 modes and ×14 on 28 modes at N = 4.
- With the phase-fixed headline the factors are slightly smaller.

## (B) 11-mode phase-fixed: N = 4 (7.18) is above N = 5 (5.74). Checks:
- **N = 5 covers all 462 states.** These are the analysis/l3e5 runs, with the same code path. l3e6 reproduces them: (1,±2),(1,0),(2,±1) gives K 5.3369 and pf 3.6415 in both.
- **The definition is the same as at N = 4:** δt = 0.2, layers-cyclic, ΔE_tol = 0.3, and the same min-over-phase. The δt = 0.1 checks lower N = 4 (6.82) and raise N = 5 (5.74), but the order holds.
- **Physical reason: Pauli blocking.** The phase-fixed error comes from the momentum-changing classes, mainly (3,±1) at λ = 4 (see l3e5). It tracks F = Σ λ × #occupied pairs × #empty partner pairs (Spearman 0.83–0.88 at N = 3–6).
- **max F stops growing:** 9.3 at N = 3, 16.0 at N = 4, 17.6 at N = 5 and N = 6, and 16.0 at N = 7. Extra particles fill the partner pairs, so the phase-fixed K of (B) is flat at N = 4–7, about 5.3–7.2.

## How the N = 6, 7 states were picked
- **(B): Λ and F work.** Λ ranks raw K (Spearman 0.93–0.96 at N = 3–6). F ranks phase-fixed K (0.83–0.88). The N = 6 and 7 lists are top-Λ ∪ top-F (l3e5 and states/).
- **(A): Λ and F do not work.** At N = 5, Λ/F give Spearman 0.49/0.27 against raw K and 0.63/0.50 against phase-fixed K. The whole-Z-block versions lamA/FA are weaker still.
- **(A) used varV = ⟨V²⟩ − ⟨V⟩² instead**, the variance of the bare interaction in the initial state. Its Spearman with phase-fixed K is 0.81 / 0.85 / 0.80 at N = 3 / 4 / 5. Its top 10 contains the phase-fixed max at N = 3 and 5, and comes within 2% at N = 4. Against raw K it gives 0.70 / 0.72 / 0.57.
- **(A) lists** (states/A_11_N{6,7}*.txt):
  - top-varV ∪ top-Λ;
  - the l3e chain and second state;
  - the "corner" family: (1,±2),(2,±2),(3,0) plus 1–2 further modes, which contains the exhaustive N = 5 maximiser.
  - This gives 20 states at N = 6 and 20 at N = 7.
- **20 / 28 modes:** top-Λ, top-F and top-varV, plus random states.
  - On 28 modes, the 91 states made of two back-to-back pairs were added after the first sample showed them on top.
  - On 28 modes Λ and F rank poorly (Spearman 0.3–0.5), so that set is the least certain.

## Fits on 11 modes, N = 5–7 (fits_K_bN forms; the K are the table values)

| | bN least squares | bN cover | a + bN least squares | a + bN cover (LS slope) |
|---|---|---|---|---|
| (A) pf | 0.509 N | **0.566 N** | 1.49 + 0.265 N | 1.51 + 0.265 N |
| (A) raw | 0.836 N | 0.944 N | 3.51 + 0.261 N | 3.71 + 0.261 N |
| (B) pf | 0.917 N | **1.148 N** | 6.90 − 0.212 N | 7.11 − 0.212 N |
| (B) raw | 3.06 N | 3.41 N | −20.9 + 6.48 N | −19.7 + 6.48 N |

## Recommendation for the L3 totals

| treatment | K_pf, headline | confidence | K_raw, footnote |
|---|---|---|---|
| (A), 11 modes | 2.15 / 2.41 at N = 3 / 4, then **0.57 N** for N ≥ 5 | high to N = 5 (exhaustive); medium at N = 6–7 (guided, 20 states each, the same family on top) | 2.96 / 4.05, then 0.94 N |
| (B), 11 modes | **max(7.2, 1.15 N)**; 2.04 at N = 3 | high to N = 5; medium at N = 6–7 | 2.40 / 8.84, then 3.41 N |
| (B), 20 modes | K(4) = 23.7 | high (exhaustive, δt-converged) | 28.8 |
| (B), 28 modes | K(4) = 105 | low to medium (122 of 20475 states, guided; converged in δt) | 119 |
| (A), 20 modes | K(4) = 10.9 | medium-low (17 states, guided; the wide-angle family, as for (B)) | 14.6 |

Notes on the recommendations:
- **(A) affine alternative.** The affine cover 1.51 + 0.265 N covers every measured N from 3 to 7, but it extrapolates more slowly. 0.57 N is the conservative choice for N > 7.
- **(B) phase-fixed is flat, not linear.** The 1.15 N cover is a conservative choice beyond N = 7, not a measured trend.
- **(B) raw does grow about linearly.** Most of it is the global-phase energy shift (l3e5).
- **20 / 28 modes at N ≠ 4.** Scale as L3 did, K_g(N) = K_g(4) × K_11(N) / K_11(4), with the new values. The ratios at N = 4 are:
  - (B) pf: 3.3 for 20 modes, 14.6 for 28 modes;
  - (B) raw: 3.3 for 20 modes, 13.4 for 28 modes.
  - This scaling is an assumption, untested beyond N = 4.

## Caveats
- **Guided sampling.** At N = 6 and 7 on 11 modes, and for 20-mode (A) and 28-mode (B), the "max" is a max over guided samples. It is a lower bound on the true max.
- **28-mode survey δt.** The 28-mode survey ran at δt = 0.05. Only its maximiser was checked further, at δt = 0.025: 118.6 vs 117.2.
- **(A) N = 7 raw max not checked at δt = 0.1.** This is the corner state with (2,±1), 5.24. Every (A) δt = 0.1 check agreed within 1%, including the neighbouring state 5.17 → 5.18.
- **(A) on 28 modes was not run.** It is not a case in the totals. Its compute went to the 28-mode (B) δt convergence.
- **Flavour.** All states are all-e Slater determinants. See the reconciliation section for the flavour caveat.

## Files
- **`l3e6.py`:** the survey driver. CLI: `surv`, `check`, `rank`.
  - It reuses l3e2 / l3e5 for (B) and the lean Fock collective for (A).
  - It defines `RankFockSpace`, which ranks Fock states by colex order instead of an int64 mask, so grids with more than 63 orbitals work.
  - It defines the predictors.
- `pick.py`: writes predictor-guided state lists.
- `summary.py`: writes `l3e6.json` (table, by-δt maxima, Spearman ranks, fits) and `l3e6.png` / `.pdf`.
- `states/*.txt`: the state lists.
- `parts/surv_<A|B>_<grid>_N<N>_dt<dt>.jsonl`: one record per state.

Checks run:
- The lean Fock (A) matches qnu.evolution._Collective at N = 2 to ≤ 8e-14 on all grids.
- The (A) and (B) runs reproduce l3e5 at N = 5.
