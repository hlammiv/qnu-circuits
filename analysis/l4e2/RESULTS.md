# L4e2: N-scaling of the kinetic clock t₅₀(S_K), N = 3–7 on 20 modes

![l4e2](l4e2.png)

*Treatment (A), 20-mode flux grid (g20), dm21 = 0.3, dm31 = 1.0, PDG-like angles (as l4, l4e). States ee, e/μ, coh on the l4 8-mode chain, `CHAIN[:N]`. Evolution to t = 50, except N = 7 at μ = 0.1, which stops at t = 25. Grey: the 11-mode l4e values.*
- *(a) Progress of S_K to its plateau vs t μ, e/μ state, μ = 0.3, N = 3 (light) to 7 (dark).*
- *(b) t₅₀(S_K) μ vs N. Filled: median over the three states. Open: single states. Lines: power-law fits over N = 4–7. Faint ×: 11-mode medians (l4e). Grey: flat and ∝ N^(−1/2) through the overall median.*
- *(c) Size of the kinetic rise, S_K plateau − log N, against the ceilings log 20 − log N and log 11 − log N.*
- *(d) Clocks that do not use the plateau: the time for S_K to rise by a fixed 0.10 nats (circles) or 0.25 nats (squares), × μ, median of the 3 states. Legend: fits over N = 3–7. Dotted open markers: the same on 11 modes.*

## Answer first

- **t₅₀(S_K) μ, as defined in l4/l4e, is not flat on 20 modes. It falls with N, and more steeply than N^(−1/2):**

  | fit of t₅₀(S_K) μ ∝ N^b (median of 3 states) | μ = 0.1 | μ = 0.3 |
  |---|---|---|
  | N = 4–7 | b = −1.11 ± 0.25 | b = −0.82 ± 0.15 |
  | N = 4–7, all runs cut at t_max = 25 | −1.06 ± 0.17 | −0.82 ± 0.17 |
  | N = 3–7 | −0.48 ± 0.32 | −0.31 ± 0.25 |
  | single states, N = 4–7 (ee / e/μ / coh) | −1.16 / −2.41 / −1.11 | −0.83 / −0.94 / −0.82 |

  - The errors are least-squares errors from the scatter. N = 3 sits below N = 4 at both μ (as on 11 modes), so fits that include it are flatter.
- **This fall comes from the shrinking size of the rise, not from a faster rate (panels c, d).**
  - ΔS_K = plateau − log N falls from 1.17 to 0.78 nats (ee, μ = 0.3) between N = 4 and 7. It stays at 0.72–0.80 of the ceiling log 20 − log N (1.61 → 1.05), so the finite grid still limits the rise at 20–35% filling.
  - t₅₀ is the time to reach half of that rise, so it shortens as the rise gets smaller.
  - **The plateau-free clocks are nearly flat.** The time to gain a fixed 0.10 or 0.25 nats of S_K, × μ, fits N^(−0.12 … −0.16) ± 0.11 over N = 3–7 and N^(−0.26 … −0.32) ± 0.16 over N = 4–7, at both μ.
  - These clocks do not fall smoothly. They are equal at N = 3–5 to within 6% and about 15% lower and equal at N = 6–7. That is a step at the addition of the low-|z| chain mode (1, 1), not a power law.
- **Verdict.**
  - The initial kinetic randomization rate per μ is **flat in N** within about 15% over N = 3–7. The fits favor b ≈ 0 over b = −1/2: N^(−1/2) is 3–4 fit errors away over N = 3–7 and 1.1–1.6 errors away over N = 4–7. This is the single-pair-hop picture.
  - The l4 clock t₅₀(S_K) falls faster than N^(−1/2) at N = 4–7. On grids this small it measures the ceiling as much as the dynamics.
  - The flat-vs-N^(−1/2) question for the rate is answered here only for N ≤ 7 and for one chain. The N^(−1/2) scaling of the incoherent picture is not seen.
- **t ∝ 1/μ holds.** The plateau-free clocks × μ agree between μ = 0.1 and 0.3 to within 5% at every N (for example 0.0163 / 0.0161 at N = 3 and 0.0148 / 0.0146 at N = 7 for 0.10 nats). t₅₀ μ agrees to within 11% for N ≤ 6. At N = 7 it is 0.031 against 0.040, because the μ = 0.1 run stops at t = 25 (Checks).
- **N = 8 does not fit the budget, so the scan stops at N = 7.** The N = 8 sector (Z = (13, 2)) has dimension 14.8M. Scaling the estimate by its overshoot at N = 6, 7 (1.25–1.29×) gives about 2.5G nnz, so the CSR alone is about 48 GB against a 20 GB budget.

| 20 modes | N = 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|
| filling N / 20 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 |
| sector dimension | 486 | 10 110 | 93 057 | 559 116 | 3 984 996 |
| t₅₀(S_K) μ, median, μ = 0.1 | 0.047 | 0.058 | 0.054 | 0.040 | 0.031* |
| t₅₀(S_K) μ, median, μ = 0.3 | 0.050 | 0.062 | 0.058 | 0.045 | 0.040 |
| t(ΔS_K = 0.10) μ, median, μ = 0.1 / 0.3 | 0.0163 / 0.0161 | 0.0170 / 0.0167 | 0.0172 / 0.0169 | 0.0143 / 0.0141 | 0.0148 / 0.0146 |
| t(ΔS_K = 0.25) μ, median, μ = 0.1 / 0.3 | 0.031 / 0.029 | 0.032 / 0.030 | 0.032 / 0.031 | 0.027 / 0.026 | 0.028 / 0.027 |
| ΔS_K, ee / e/μ / coh, μ = 0.3 | 0.96 / 0.85 / 1.01 | 1.17 / 1.04 / 1.18 | 1.04 / 0.94 / 1.08 | 0.97 / 0.91 / 0.99 | 0.78 / 0.77 / 0.80 |
| ceiling log 20 − log N | 1.90 | 1.61 | 1.39 | 1.20 | 1.05 |
| 11 modes (l4e): t₅₀(S_K) μ, median, μ = 0.1 / 0.3 | 0.066 / 0.071 | 0.069 / 0.077 | 0.062 / 0.076 | 0.044 / 0.053 | 0.039 / 0.045 |

\* t_max = 25, plateau over [12.5, 25]; with every N cut at t_max = 25 the μ = 0.1 row reads 0.045 / 0.057 / 0.051 / 0.040 / 0.031.

- **Comparison with 11 modes.**
  - At the same N, t₅₀ μ on 20 modes is 10–30% shorter than on 11 modes, and the fall from N = 4 to 7 is similar: ×0.65 (μ = 0.3) and ×0.54 (μ = 0.1, with the t_max = 25 point) on 20 modes, against ×0.57–0.58 on 11.
  - The fall seen on 11 modes at N = 4–7 is therefore not only Pauli blocking near a full grid. It is the same amplitude effect, at a lower ceiling.
  - On 11 modes the fixed-rise clock *rises* with N (0.25 nats: 0.044 → 0.065–0.073 at N = 3 → 7), because 0.25 nats is a growing fraction of a shrinking rise there (the e/μ rise is 0.34 nats at N = 7). On 20 modes the rise stays at ≥ 0.77 nats at μ = 0.3.
- **Second clock (D_K).** The half-rise of D_K (fraction of neutrinos moved) is dominated by early oscillations, as in l4e: over N = 3–7 it fits N^(−2.2 ± 0.3) (μ = 0.3) and N^(−2.6 ± 0.9) (μ = 0.1), with jumps of 2.5–5× between neighboring N. It is not usable.
  - The time to move a fixed 10% of the neutrinos fits N^(−0.31 ± 0.14) (μ = 0.3) and N^(−0.43 ± 0.17) (μ = 0.1) over N = 3–7, with the same N = 5 → 6 step. It is less clean than the S_K clocks, and it lies between flat and N^(−1/2).

## Setup

- **Code.** `l4e2.py` reuses `../l4e/l4e.py` (time grid, `rise`, `rise_interp`, `powfit`) and `../l4x/l4xlib.py` (observables, Slater states, shared-bound Chebyshev steps), and through them `../l4/l4lib.py`. There is no change to `qnu/`.
- **Grid and chain.** g20 = `grid.modes(4, True)`, as l4x L4c.
  - The chain is l4's 8-mode chain, `CHAIN[:N]`, the same as in the l4x g20 runs. No extension is needed for N ≤ 8, and at least 13 of the 20 modes start empty.
  - Sectors: Z = (4, 0), (7, 0), (9, −1), (10, 0), (12, 0) for N = 3–7. At N = 7 the CSR has nnz = 506M (dimension 4.0M).
- **Definitions.** These are the same as in l4e, so the numbers compare directly.
  - S_K is the entropy of the mode occupations N_m / N.
  - t₅₀ is the first time (S_K − S_K(0)) / (plateau − S_K(0)) ≥ 0.5, linearly interpolated, with the plateau the mean over [t_max/2, t_max]. It is left empty when the change is below 0.02; this never happens here.
  - D_K = ½ Σ_m |N_m(t) − N_m(0)| / N.
  - New in l4e2: `t_dSK010` and `t_dSK025`, the first time S_K − S_K(0) reaches 0.10 or 0.25 nats (interpolated, no plateau), and `t_DK010`, the first time D_K reaches 0.1. They are applied to the l4e 11-mode parts as well (`l4e_ref_tmu_dSK` in `l4e2.json`).
- **Time grid.** As l4/l4e: 100 steps to t₁ = 0.6/μ, then Chebyshev steps of 0.5, to t_max = 50.
  - N = 7 at μ = 0.1 was run to t_max = 25 only, as l4e did for N = 10, to save about 3 h. The cost is covered in Checks.
- **N = 7 engineering, in the driver only.**
  - The CSR is assembled by copying the row chunks of `qnu.nbody.sector_H` into one preallocated array (`_LowPeakSparse.vstack`), so it is not held twice. The arrays are the same.
  - The matvec is a numba `prange` CSR × (dim, 3) kernel (`ParCSR`, 4 threads); it agrees with scipy to 0.0 on a random block.
  - N ≤ 6 ran single-threaded with the scipy matvec.
- **Runs** (`parts/A_N<N>_mu<mu>.json`, three states each):
  - N = 3–6 at μ = 0.1 and 0.3, 1 thread each, four at a time;
  - then N = 7 at μ = 0.3 and at μ = 0.1, one after the other with 4 threads each.
  - `python3 analysis/l4e2/l4e2.py est | run N mu tmax | merge` (merge writes `l4e2.json`; its stdout is `merge.out`), then `plot.py`.
- **Cost** (shared machine, load 3–22):
  - N = 6: 41–47 min per μ at 1 thread, 1.6 GB.
  - N = 7, μ = 0.3: 6.6 h at 4 threads (4 min build, 4 min spectral bounds, 76 min for the first 100 short steps). Peak RSS 16.3 GB.
  - N = 7, μ = 0.1 (t_max = 25): 1.9 h, 16.3 GB.
  - N ≤ 5: ≤ 11 min.

## Checks

- **The driver reproduces l4x on 20 modes exactly.** `parts/val_A_N4_mu0.3_t200.json` (N = 4, μ = 0.3, run to t = 200) equals the l4x g20 chain run `g20_A_N4_mu0.3_t200_chain.json` at all 147 common times, for all three states, to the stored 6 digits (max |ΔS_K| = 0; `val_l4x` in `l4e2.json`).
  - The late S_K (t ≥ 100) is 2.466 for e/μ, the l4x L4c value 2.47.
  - nnz (501 852 at N = 4, 53 953 536 at N = 6) and the dimensions equal l4x.
- **t_max = 50 against l4x's t_max = 200** (μ = 0.3; N = 4, 5, and N = 6 for ee and e/μ, the states l4x ran): t₅₀ is lower by 1–3.4% for ee and coh and by 2–7% for e/μ (0.271 vs 0.291 at N = 4). The median moves by ≤ 3.4% (`t50_SK_l4x` column).
- **t_max = 25 against 50** (same run, cut; `t50_SK_tmax25`): the median moves by ≤ 2% at μ = 0.3 (3.6% at N = 3) and by ≤ 7% at μ = 0.1 (N = 5). Cutting every run at 25 gives the same N = 4–7 exponents (table above), so the μ = 0.1 trend does not come from the shorter N = 7 run.
- **The N = 7, μ = 0.1 point is the weakest.**
  - At t = 25 its S_K still drifts by 0.035–0.062 between [6.25, 12.5] and [12.5, 25], and its rise (0.50–0.57) is smaller than at N = 6 (0.66–0.79) and at μ = 0.3 (0.77–0.80). The plateau, and so t₅₀, are probably underestimated.
  - The plateau-free clocks do not have this problem. Their N = 7 values agree between μ = 0.1 and 0.3 to within 1–4%.
- **Plateau window.** Taking the plateau from t ≥ 10 instead (`t50_SK_p10`) changes t₅₀ by at most one grid step (0.06 at μ = 0.1).
- **Norm.** The norm deviation at t_max is ≤ 5e-14 in every run.
- **Memory estimate.** `NB.estimate_sector_bytes` overshoots the actual nnz by 1.25× (N = 6) and 1.29× (N = 7) on this grid (`parts/est.json`).

## Caveats

- **One chain, three states.** Each N adds a specific mode. The step between N = 5 and 6 in every clock coincides with adding (1, 1), the lowest-|z| mode after (1, 0). A different chain or random mode sets (l4x L4d) would show how much of the N-dependence is mode composition.
- **Small range in N.** N = 3–7 is a factor 2.3 in N, and N = 3 behaves differently from N ≥ 4 on both grids. An exponent of ±0.15 is the best these data resolve.
- **The ceiling still matters at 20 modes.** ΔS_K tracks log 20 − log N. A grid large enough that the ceiling stops shrinking with N (for example N ≤ 7 on ≥ 40 modes) is out of reach for exact evolution at N = 7.
- **The coherent-hopping caveat of l4/l4e applies.** The time scale is the pair-hop rate in a finite box, not a collision rate. CSY plane-wave estimates are not tested.
- **t_max ≤ 50** (25 for N = 7 at μ = 0.1). Single-flavor states are known to keep evolving much longer (l4x L4b). The early clocks used here are not affected.
