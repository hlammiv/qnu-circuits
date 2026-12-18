# L3cd: L3 totals priced with published qutrit synthesis (Clifford+D, Clifford+R)

![l3cd](l3cd.png)

*(a) T per synthesized gate vs. its precision. Bands span measured to unitary gadgets. (b) T-equivalents to t = 6 on 11 modes at ε = 1e-3 vs. N, for (A) and (B); the band is Clifford+D measured to unitary.*

Scripts (from the `qnu-circuits` root): `l3cd.py` (seconds) writes `l3cd.json` and `l3cd.out`; `plot.py` draws the figure; `plot_resources.py` redraws L3's four-panel resources figure (`resources.png/pdf`, used in the notes) with the FT panels priced by Clifford+D. There are no new circuits: the per-step census by gate kind comes from `analysis/l3` (and `analysis/l3h` for the axis W).

> **Update (L3e6):** the totals table below uses L3's step counts. The notes and figures use the max-over-states Trotter constant from `analysis/l3e6` (section "Trotter constant" below): phase-fixed K in the `*_Kmax` columns (headline), raw err_A K in `*_Kraw` (footnote). At N = 4 this raises (B) 11 about 8.6x and (A) 11 about 1.4x, and gives (A)/(B) = 3.9x.

## Why

L3/L3f priced synthesized rotations with our own c(δ) models:
- LB, a counting heuristic;
- the phase-gradient (PG) estimate;
- MP, BCKW Conj. 29 × 39 T per R;
- the built PG adder.

None is a synthesis compiler. This folder replaces them with published compilers that find Clifford+T approximants.

## Pricing rules

- **Clifford+D** (Clifford + signed ζ₉ diagonals). Exact synthesis by sde peeling. The approximation searches Householder-form approximants of R_Z(θ) = diag(e^{−iθ/2}, e^{iθ/2}, 1), with Frobenius error ε.
  - R_Z, phase-copy fits: 4.5 + 6.36 log₃(1/ε) T (measured gadgets), 6.4 + 9.70 log₃(1/ε) (unitary).
  - Householder reflection, as-found fit: 13.6 + 6.37 log₃(1/ε) (measured), 22.5 + 9.70 log₃(1/ε) (unitary).
  - A D₄-type ζ₉ phase costs 4 T (measured) or 7 T (unitary). This replaces the 39 T assumed in L3. Every ζ₉-type phase diag(1, ζ₉^a, ζ₉^b) with a + b ≢ 0 (mod 3) is D₄^{±1} up to Cliffords.
- **Clifford+R Householder** (Gustafson et al., arXiv:2503.20203): N_R = 3.20 + 10.77 log₁₀(1/ε) R gates per R_Z or reflection, at 4 T (measured) or 7 T (unitary) per R. ζ₉ phases are priced as above.
- **Gate kinds** (from `qnu.resources.ft_counts`):
  - **single-level phase diag(e^{iφ}, 1, 1) → 2 R_Z.** Its spectrum {e^{iφ}, 1, 1} cannot be matched to {e^{−iθ/2}, e^{iθ/2}, 1} by Cliffords and global phase, so one R_Z is not enough. A qubit would need one.
  - general diagonal → 2 R_Z.
  - non-diagonal gate → 3 Householder reflections.
- **Error budget.** δ = ε / (number of synthesized factors). Each factor gets δ in Frobenius norm, which bounds the operator norm. For Householder-form errors, ‖·‖_F = √2 ‖·‖_op exactly, so this is conservative by about 2 T per factor.
- **Check:** at ε = 1e-10 the rules reproduce the paper's 138 / 210 T per R_Z and 460 / 706 T per arbitrary gate.

| T per gate at 1e-10 | R_Z | diagonal (2 R_Z) | arbitrary (3 refl.) |
|---|---|---|---|
| Clifford+D, measured | 138 | 284 | 460 |
| Clifford+D, unitary | 210 | 432 | 706 |
| Clifford+R, measured | 444 | 913 | 1393 |
| Clifford+R, unitary | 776 | 1598 | 2437 |
| built PG (L3f) | – | 477 | 2385 |

## Totals (N = 4, ε = 1e-3, T-equivalents to t = 6)

| case | LB | built PG | **CD meas** | CD unit | CR meas | CR unit | MP |
|---|---|---|---|---|---|---|---|
| (A) 11 | 5.5e8 | 5.3e9 | **1.09e9** | 1.67e9 | 3.3e9 | 5.8e9 | 6.3e10 |
| (A) 11, axis W | – | 1.75e9 | **1.07e9** | 1.60e9 | 3.3e9 | 5.8e9 | – |
| (A) 20 | 2.3e9 | 2.5e10 | **4.6e9** | 7.0e9 | 1.4e10 | 2.4e10 | 2.6e11 |
| (B) 11 walk | 2.9e7 | 1.23e8 | **4.5e7** | 6.9e7 | 1.4e8 | 2.5e8 | 3.6e9 |
| (B) 20 | 1.3e8 | 4.3e8 | **1.85e8** | 2.8e8 | 5.9e8 | 1.0e9 | 1.6e10 |
| (B) 28 | 1.8e8 | 5.8e8 | **2.6e8** | 4.0e8 | 8.3e8 | 1.5e9 | 2.2e10 |

- **Absolute costs.** Clifford+D (measured) lowers (B) by 2.7× and (A) by 4.9× relative to the built PG. The totals end up 1.5× (B) and 2.0× (A) above the counting heuristic LB.
- **(A)/(B) at N = 4 is 24×** under both Clifford+D and Clifford+R, against 43× with the built PG. Clifford+D charges a non-diagonal gate only 1.6× a diagonal (built PG: 5×), so (A)'s non-diagonal frames lose most of their penalty. They are still 83% of (A)'s cost.
- **The axis W stops paying off under Clifford+D.** It swaps 9464 non-diagonal gates per step (28 392 reflections) for 15 140 general diagonals (30 280 R_Z) and 4× the exact T. The (A) total moves from 1.09e9 to 1.07e9, against ÷3.0 under PG.
- **(A)/(B) vs. N** (Clifford+D measured, measured K and K = bN beyond): 94, 33, 24, 9.5, 7.9, 3.9, 2.8, 1.8 at N = 2, 3, 4, 5, 6, 8, 16, 32. (A) does not overtake (B) by N = 32 under any model. LB and the L3 per-unit models reach 1.2 at N = 32.
- **Per step** (δ = 1e-10, Clifford+D measured), (A) 11 / (B) 11 walk = 26.8, 9.0, 6.3, 4.6, 3.8, 2.8, 2.0, 1.6, 1.2, 1.07 at N = 2, 3, 4, 5, 6, 8, 12, 16, 24, 32. Per step, (A) becomes cheaper only from N ≈ 35 (it was N ≈ 19 under the L3 per-unit models).
- **The ranking is model-independent.** Clifford+D and Clifford+R differ by a nearly constant factor of 3.0–3.2 (measured), so the comparisons from L3 hold for both.
- ε = 1e-2, N = 4, Clifford+D measured: (B) 11 1.2e7, (B) 20 4.9e7, (A) 11 3.0e8.

## Trotter constant: max over all states (l3e6; `*_Kmax` = phase-fixed, `*_Kraw` = raw)

L3 took (B) K at N <= 4 from two hand-picked low-momentum states (l2d LO4 and "mid"). L3e6 ran every state on 11 modes up to N = 5 and on 20 modes at N = 4, and guided samples beyond. Same K definition (err(t = 6)/dt^2), same n = ceil(6 sqrt(K/eps)).
- **K used:** 11 modes measured at N = 3-7, then the bN cover fit (A pf 0.57 N, raw 0.94 N; B pf max(7.2, 1.15 N), raw 3.41 N); N = 2 uses N = 3. 20 / 28 modes: measured at N = 4 ((A) 20: 10.9 / 14.6 from 17 guided states; (B) 20: 23.7 / 28.8 from all states; (B) 28: 105 / 119 from 122 guided states, converged in dt), scaled by K11(N)/K11(4) elsewhere (an assumption).
- **Phase-fixed** removes one global phase per initial state; for (B) about 97% of err_A is such a phase (l3e5). It is the right measure for observables of a fixed initial state, not inside phase estimation.
- **N = 4, eps = 1e-3, Clifford+D measured (unitary), phase-fixed K:** (B) 11 **3.9e8** (5.9e8), (B) 20 **2.7e9** (4.2e9), (A) 11 **1.5e9** (2.3e9), (A) 20 1.4e10. Clifford+R measured: (B) 11 1.2e9, (B) 20 8.7e9, (A) 11 4.5e9. Raw K: (B) 11 4.3e8, (B) 20 3.0e9, (A) 11 2.0e9.
- **(A)/(B) at N = 4 is 3.9x** on 11 modes (3.7x Clifford+R; 4.5x raw), down from 10.5x; on 20 modes 5.0x. Against N (11 modes, CD measured, pf): 32, 10.2, 3.9, 3.4, 2.9, 2.0, 1.4, 1.1, 0.86, 0.74 at N = 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, so (B) becomes the more expensive treatment near N = 20.
- **Near term, eps = 1e-2, N = 4 (SUM gates):** (B) 11 6.7e5, (B) 20 4.2e6, (B) 28 1.3e7; (A) 11 2.7e6 (raw: 7.4e5, 4.6e6, 1.4e7; 3.5e6).

## Side fix

`analysis/l3f/l3f.json` (totals section) was recomputed against the current `analysis/l3/l3.json`; it had been computed before the L3e update (measured K, C10g costs).
- N = 4 changes slightly: (B) 11 is 1.23e8 instead of 1.26e8, and (A)/(B) is 43× instead of 42×.
- N = 16 changes substantially: (B) 11 is 1.49e10 instead of 4.6e9.

## Caveats

- The Clifford+D and Clifford+R rates are fits for R_Z targets, applied per factor. Our rotations were not run through either compiler.
- A diagonal is priced as 2 R_Z, which is an upper bound. A direct search for two-parameter diagonals might do better.
- The 3-reflection rate is the paper's projection from the R_Z fit. The paper measures reflection targets about 6% cheaper end to end.
- Synthesis widths (none for Clifford+D beyond the gadget ancilla) are not in L3's qutrit counts.
