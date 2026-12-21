# L3e4: state-averaged Trotter constant K and the Z-measured (A)

![l3e4](l3e4.png)

**Figure.** K = err(t = 6) / δt² (second order, μ = 0.3, dm21 = 0.3, dm31 = 1, all-e Slater states), from the per-state records of l3e3 / l3e5 / l3e6 / l3e7 plus the new per-step-projection and Haar-sample runs here.
- (a) Phase-fixed K on 11 modes vs N. Solid: max over states (the l3cd headline). Dashed: mean over product (Slater) states. Dotted: Haar RMS over superpositions within one Z sector. (A): δt = 0.2, exhaustive at N = 3–5. (B): leading order (δt → 0, l3e3), exhaustive at N = 3–9.
- (b) Every state's K_pf / max at N = 4, ranked. (A)'s K is spread evenly; (B)'s max is carried by a few percent of the states.
- (c) (A) on 11 modes: K_pf with Z measured against K_pf without. Crosses: Z measured once at t = 6 (from the records, every (A) 11 state at δt = 0.2). Dots: Z projected after every step (new runs). Points under the diagonal lose error; at the top right (the max states) they sit on it.
- (d) Totals to t = 6 at ε = 10⁻³ (Clifford+D measured, compiled census, l3cd logic) with K = max (solid), Haar (dotted), mean (dashed). Filled markers: the avg/max ratio was measured at that N. Open: the largest ratio measured on that grid is used (an assumption).

## Answer

- **State-averaged K is 2–20× below the max, and the gain is larger for (B) than for (A).**
  - Mean over product initial states, as a fraction of the max (phase-fixed): (A) 11: 0.29 / 0.40 / 0.45 at N = 3 / 4 / 5. (B) 11 (LO): 0.10 / 0.08 / 0.18 / 0.23 / 0.27 / 0.24 at N = 3–8. (B) 20: 0.07 / 0.05 at N = 3 / 4. (B) 28: 0.19 at N = 4.
  - The Haar average (a typical superposition within one Z sector) gives less: (A) 0.42–0.60, (B) 11 0.22–0.72, rising with N, (B) 20 0.12–0.18, (B) 28 0.24. A superposition turns (B)'s state-dependent Trotter phase into a relative phase, so phase fixing no longer removes it.
- **Steps scale as √(ratio).** At N = 4, ε = 10⁻³:
  - (A) 11: 295 → 187 (mean) / 217 (Haar).
  - (B) 11: 492 → 142 / 231.
  - (B) 20: 925 → 202 / 318.
  - (B) 28: 1942 → 840 / 954.
- **Totals (Clifford+D measured, N = 4, ε = 10⁻³; (B) with C5k2, (A) with L3i2 and the C6h count-register pair layers):**
  - (A) 11: 2.9e8 → 1.8e8 (mean) / 2.1e8 (Haar).
  - (B) 11: 2.3e8 → 6.2e7 / 1.0e8.
  - (A)/(B) on 11 modes is 1.3× with the max, and grows to 2.9× (mean) and 2.0× (Haar).
  - The (A)/(B) crossover moves from N ≈ 6 (max) to N ≈ 8–12 (mean), and stays at N ≈ 6 (Haar).
  - So averaging does not help (A) relative to (B). The (B) max comes from a few percent of the states (panel b).
- **Z-measured (A) barely changes the max.**
  - Measuring Z once at t = 6 and post-selecting lowers the max-over-states K_pf by 0.2–3%: 2.15 → 2.13, 2.41 → 2.38, 2.83 → 2.80 at N = 3–5 on 11 modes; 10.9 → 10.7 on 20 modes; 1163 → 1161 on 28 modes.
  - Projecting Z after every step (new runs, exhaustive at N = 3–5) gives the same max to ≤ 0.5%: 2.150 / 2.406 / 2.817. Per state it is within 1% of the end-only value (median).
  - The heralded failure probability is L² with L ≈ (0.8–2.2) δt² on 11 / 20 modes, so it is negligible at production δt.
  - The out-of-Z weight is large only for typical (low-K) states: the mean K_pf drops 0.63 → 0.52, 0.97 → 0.81, 1.28 → 1.06 at N = 3–5. It also dominates for some low-K states at N = 7–8 (l3e: 1.65 → 0.55 raw at N = 8), but not at the maximisers.
  - **No new runs are needed for the end-of-run Z measurement.** The per-state records (K_pf, out_of_Z) determine it exactly. The new per-step runs confirm it.
- **Recommendation:** keep the max (phase-fixed) as the headline. Quote mean and Haar as "typical product state" and "typical superposition" footnotes. Do not adopt Z measurement as a cost reduction for (A): it buys ≤ 3% in K and costs a Z-register computation and measurement.

## Definitions: which "average"

K_s = err_s(6) / δt² for initial state s. The set S is every all-e Slater determinant of the (grid, N); (B) records are one per symmetry orbit, expanded to every member. The step count is n = ⌈6 √(K/ε)⌉ in all cases.

| name | definition | what it guarantees |
|---|---|---|
| max | max_s K_s (pf) | every product state reaches error ≤ ε. The l3cd headline. |
| mean | (1/\|S\|) Σ_s K_s (pf) | average error ≤ ε over product initial states. For a mixture ρ = Σ_s p_s \|s⟩⟨s\| (uniform p), ‖ρ_T − ρ‖₁ ≤ 2 Σ_s p_s err_s, so it bounds ensemble observables. Per-state phase fixing is legitimate here: each state's phase drops out of ρ. |
| Haar | RMS of K_pf over Haar-random superpositions of the all-e states of one Z sector, then dimension-weighted over sectors | a typical (2-design) pure state. By concentration of measure almost every such state has K ≈ this value once d is large. |
| rms (raw) | √(mean_s K_raw,s²) | equals the Haar RMS of raw K exactly: E_ψ ‖Δψ‖² = ‖Δ P_S‖_F² / d = (1/d) Σ_s ‖Δ s‖². |

How the Haar value is computed (no new runs; checked by direct sampling below):
- Raw: E‖Δψ‖² = mean_s K_raw,s² (trace identity).
- Phase-fixed: E K_pf² = mean_s K_raw,s² − (\|Σ_s c_s\|² + x) / (d(d+1)).
  - c_s = ⟨s\|Φ\|s⟩ is the per-state phase error. It is the l3e3 overlap for (B) LO. At finite δt it is i·sign(phase_s)·√(K_raw² − K_pf²), which agrees with the exact finite-δt form 2 − 2\|mean ⟨ψ_s\|f_s⟩\| to ≤ 1e-3 (`check_haar_LOform_vs_exact_maxreldev`).
  - x = ‖PΦP‖_F² is not known from diagonal data. It lies in [Σ\|c_s\|², d·mean K_raw²]. The lower end, i.e. the larger (conservative) Haar value, is used. Both ends are in `l3e4.json`; they differ only for small sectors.
- **Why Haar loses most of the phase fixing.** The (B) error of a product state is ~97% a state-dependent phase (l3e5): the energy shift ⟨s\|δt² E\|s⟩ of the Trotter effective Hamiltonian. In a superposition those shifts become relative phases, so they are physical. Only their sector mean (the trace) is still a removable global phase. That is why Haar/max is 2–3× mean/max for (B), and why it grows with N.

Which one is physically appropriate:
- **Worst case (max)** is right when the initial state is not fixed in advance, or for any certified statement. It stays the headline.
- **Mean** is right for a simulation that averages over product initial states (an ensemble, or sampled initial configurations), and as the "typical product state" figure. The median is lower still for (B): 0.01–0.8 vs max 2–6.
- **Haar** is right for a generic entangled or superposed initial state, e.g. a flavour-coherent state or a state prepared by an earlier evolution.
- **A specific known initial state** should use its own K. For (B) on 11 modes this is cheap with the l3e3 LO kernel (seconds to minutes per state up to N = 9). It is the only option better than max that is still a guarantee.

## Avg/max ratios (phase-fixed unless marked)

Ratios are to the max over the same set. "Haar" is the dimension-weighted sector RMS; "worst Z" is the Haar value of the worst sector. Every set is exhaustive.

| treatment | grid | N | K source | states | max K_pf | mean | median | Haar | worst Z | mean/max | Haar/max | raw: rms/max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (A) | 11 | 3 | δt = 0.2 | 165 | 2.15 | 0.63 | 0.41 | 0.91 | 1.49 | 0.29 | 0.42 | 0.33 |
| (A) | 11 | 4 | δt = 0.2 | 330 | 2.41 | 0.97 | 0.91 | 1.30 | 2.04 | 0.40 | 0.54 | 0.34 |
| (A) | 11 | 5 | δt = 0.2 | 462 | 2.83 | 1.28 | 1.25 | 1.69 | 2.28 | 0.45 | 0.60 | 0.38 |
| (B) | 11 | 3 | LO | 165 | 1.99 | 0.20 | 0.010 | 0.53 | 1.14 | 0.10 | 0.27 | 0.27 |
| (B) | 11 | 4 | LO | 330 | 6.72 | 0.55 | 0.12 | 1.48 | 4.55 | 0.08 | 0.22 | 0.22 |
| (B) | 11 | 5 | LO | 462 | 5.59 | 1.01 | 0.38 | 2.20 | 3.46 | 0.18 | 0.39 | 0.31 |
| (B) | 11 | 6 | LO | 462 | 6.07 | 1.41 | 0.65 | 3.18 | 4.69 | 0.23 | 0.52 | 0.32 |
| (B) | 11 | 7 | LO | 330 | 5.92 | 1.59 | 0.79 | 3.84 | 5.39 | 0.27 | 0.65 | 0.40 |
| (B) | 11 | 8 | LO | 165 | 6.03 | 1.43 | 0.77 | 4.31 | 6.62 | 0.24 | 0.72 | 0.45 |
| (B) | 11 | 9 | LO | 55 | 6.20 | 0.84 | 0.11 | 3.81 | 7.45 | 0.14 | 0.61 | 0.62 |
| (B) | 20 | 3 | δt = 0.2 | 1140 | 4.98 | 0.34 | 0.027 | 0.91 | 2.33 | 0.07 | 0.18 | 0.17 |
| (B) | 20 | 4 | δt = 0.2 | 4845 | 23.7 | 1.13 | 0.38 | 2.80 | 8.97 | 0.05 | 0.12 | 0.13 |
| (B) | 28 | 4 | δt = 0.025–0.1 | 20475 | 105 | 19.6 | 17.3 | 25.2 | 48.4 | 0.19 | 0.24 | 0.25 |

- **LO vs finite δt.** For (B) 11 at N = 3, 4 the δt = 0.2 ratios agree with LO to 3% (0.097 / 0.081 mean, 0.26 / 0.22 Haar).
- **The (B) max is an outlier, (A)'s is not.** For (B) the median is 0.5–13% of the max. For (A) it is 19–44%.
- **One global phase over all sectors** (instead of one per sector) raises Haar by 5–25% at N ≤ 7 and by 36–62% at N = 8, 9 (`haar_pf_allZ`).
- **Haar formula vs direct sampling** (`l3e4.py haar`: 40 Haar-random superpositions per sector, δt = 0.2, the sector of each N = 3, 4 maximiser):

| sector | d | sampled RMS K_pf | formula | sampled RMS K_raw | formula (exact identity) |
|---|---|---|---|---|---|
| (A) 11 N = 3, Z = (6,0) | 7 | 1.42 ± 0.07 | 1.41–1.49 | 1.50 ± 0.08 | 1.53 |
| (A) 11 N = 4, Z = (8,0) | 9 | 1.46 ± 0.07 | 1.41–1.48 | 1.52 ± 0.07 | 1.49 |
| (B) 11 N = 3, Z = (4,−1) | 8 | 1.08 ± 0.05 | 1.12–1.17 | 1.30 ± 0.08 | 1.33 |
| (B) 11 N = 4, Z = (6,0) | 18 | 4.23 ± 0.20 | 3.87–3.96 | 4.81 ± 0.25 | 4.40 |

  All agree within 1.6 standard errors.

## Impact on steps and totals

`summary.py` re-prices every l3cd row (all cases, N = 2–32, ε = 10⁻² and 10⁻³) with K = K_max × ratio.
- **Ratios used.** (B) 11 uses the LO ratios. Other grids use their own exhaustive ratios. (A) 20 uses the (A) 11 ratios. At an unmeasured N the largest ratio measured on that grid is used (open markers in (d)).
- **What changes.** Only the step count changes. The per-step gates, the compiled census and the synthesis δ follow l3cd. δ = ε / (n × rotations), so fewer steps also loosen δ slightly.
- Full rows are in `l3e4.json` (`reprice_rows`: `n_*`, `Teq_{CD,CR}_{meas,unit}_{max,mean,haar,Zend}`, `nt_sum_*`).

T-equivalents to t = 6, Clifford+D measured, ε = 10⁻³ ((B) with C5k2, (A) with L3i2 and count layers; * = ratio measured at that N):

| case | N | n max | T max | n mean | T mean | n Haar | T Haar |
|---|---|---|---|---|---|---|---|
| (A) 11 | 3 | 279 | 2.2e8 | 151* | 1.1e8 | 182* | 1.4e8 |
| (A) 11 | 4 | 295 | 2.9e8 | 187* | 1.8e8 | 217* | 2.1e8 |
| (A) 11 | 5 | 320 | 4.7e8 | 215* | 3.1e8 | 247* | 3.6e8 |
| (A) 11 | 8 | 404 | 8.6e8 | 272 | 5.7e8 | 312 | 6.6e8 |
| (A) 11 | 16 | 572 | 2.5e9 | 384 | 1.6e9 | 441 | 1.9e9 |
| (B) 11 walk | 3 | 268 | 5.9e7 | 84* | 1.8e7 | 139* | 3.0e7 |
| (B) 11 walk | 4 | 492 | 2.3e8 | 142* | 6.2e7 | 231* | 1.0e8 |
| (B) 11 walk | 5 | 449 | 3.8e8 | 191* | 1.6e8 | 282* | 2.3e8 |
| (B) 11 walk | 8 | 466 | 1.2e9 | 227* | 5.6e8 | 395* | 9.9e8 |
| (B) 11 walk | 16 | 814 | 9.9e9 | 422 | 5.0e9 | 688 | 8.3e9 |
| (B) 20 | 4 | 925 | 1.8e9 | 202* | 3.6e8 | 318* | 5.8e8 |
| (B) 28 | 4 | 1942 | 6.5e9 | 840* | 2.7e9 | 954* | 3.1e9 |
| (A) 20 | 4 | 628 | 2.4e9 | 398 | 1.5e9 | 462 | 1.8e9 |

(A) 11 / (B) 11 walk, Clifford+D measured, ε = 10⁻³:

| N | 2 | 3 | 4 | 5 | 6 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|
| max (l3cd) | 13.1 | 3.7 | 1.28 | 1.24 | 0.93 | 0.73 | 0.33 | 0.25 | 0.15 | 0.11 |
| mean | 17.2 | 6.5 | 2.9 | 2.0 | 1.32 | 1.03 | 0.44 | 0.33 | 0.20 | 0.14 |
| Haar | 11.9 | 4.7 | 2.05 | 1.54 | 0.99 | 0.67 | 0.30 | 0.23 | 0.14 | 0.10 |

- Beyond N = 9 (B) on 11 modes has no all-e average (N ≤ 11). The 0.27 / 0.72 held there are assumptions, as is (A)'s 0.45 / 0.60 beyond N = 5.

## Z-measured (A)

"(A)" here is the collective (A) step of l3e6. Its weight leaves the total-momentum sector Z at O(δt²) amplitude. l3e6 adds that weight in quadrature to K_pf.

Two versions of measuring Z:
- **End of run.** Measure Z once at t = 6 and post-select on the initial Z (success probability 1 − L², with L = out_of_Z), then renormalise. With ‖v‖ = 1, err_Z² = 2 − 2\|⟨ψ\|f⟩\| / √(1 − L²) and \|⟨ψ\|f⟩\| = 1 − err_pf² / 2. This follows exactly from each record's (K_phasefixed, out_of_Z), so it needs no new run. A direct rerun at N = 3, 4 agrees to ≤ 3e-8 relative (2e-4 on the smallest-K N = 3 states).
- **Every step.** Project onto Z after each Strang step, post-select, and renormalise at the end. This changes the dynamics, so it was run (`l3e4.py zproj`): every state at N = 3–5 on 11 modes, plus the max states at N = 6, 7 (11 modes) and N = 3, 4 (20 modes). The unprojected rerun inside the same job reproduces l3e6 to 2.5e-11 at N = 4.

| grid | N | states | K_pf max (l3e6/7) | Z at end: max | Z every step: max | L/δt² max | mean K_pf → Z at end → every step |
|---|---|---|---|---|---|---|---|
| 11 | 3 | all 165 | 2.150 | 2.131 | 2.150 | 0.80 | 0.63 → 0.51 → 0.52 |
| 11 | 4 | all 330 | 2.404 ¹ | 2.378 | 2.406 | 0.93 | 0.97 → 0.81 → 0.81 |
| 11 | 5 | all 462 | 2.811 ¹ | 2.778 | 2.817 | 1.03 | 1.28 → 1.06 → 1.07 |
| 11 | 6 | 46 guided | 3.024 | 2.942 | 2.986 (max state) | 1.16 | |
| 11 | 7 | 22 guided | 3.328 | 3.228 | 3.296 (max state) | 1.35 | |
| 20 | 3 | 143 guided | 8.91 | 8.81 | 9.21 (max state) | 1.85 | |
| 20 | 4 | 78 guided | 10.91 | 10.71 | 11.09 (max state) | 2.25 | |
| 28 | 4 | 8 guided | 1163 | 1161 | not run (20 h per state) | 77 | |

¹ Finest δt per state. The l3cd value 2.41 / 2.83 is the δt = 0.2 maximum.

- **Max states: Z measurement buys 0.2–3%.** Per-step projection is not better than end-only. For the 20-mode maximisers it is 2–5% worse than both: post-selecting at every step reshapes the trajectory.
- **Survival probability.** p_keep ≥ 0.998 on 11 modes and 0.97 on 20 modes at δt = 0.2. L ∝ δt², so it → 1 at production δt (δt ≈ 0.02).
- **Where Z matters: typical states.** For the mean state the out-of-Z share is about 35% of err² at N = 3–5. For specific low-K states at N = 7–8 it is most of the error (l3e raw: 1.19 → 0.84 at N = 7 "alt", 1.65 → 0.55 at N = 8), which is where l3e's "97% outside Z" came from. The maximisers are dominated by in-sector error.
- **Totals.** Using the Z-measured max ratio (0.97–0.99) changes (A) totals by ≤ 2% (`Teq_*_Zend`), before the cost of computing and measuring Z.
- **New runs needed?** None for the end-of-run version. Per-step projection at N ≥ 6 for every state, and (A) on 28 modes, were not run. The max-state results and the flat ratios give no reason to expect a change.

## Caveats
- The averages are over all-e Slater states, the same state set as the max. Flavour-mixed product states were not run. For all-e states on 11 modes N ≤ 11, and the N = 8, 9 sets are small (165, 55 states) and near full filling.
- (A) averages are at δt = 0.2, the l3e6 survey δt. Its maxima agree with δt = 0.1 to 1%. (B) on 11 modes uses LO (δt → 0). (B) 20 uses δt = 0.2. (B) 28 uses the finest δt per orbit (0.025–0.1; the δt = 0.1 tail is converged to 6%, l3e7).
- (A) mean/max grows with N (0.29, 0.40, 0.45 at N = 3, 4, 5), so holding 0.45 beyond N = 5 may be optimistic. (B) LO mean/max peaks at 0.27 (N = 7); 0.27 is used beyond N = 9.
- (A) 20 and (A) 28 have only guided samples, so they have no average. (A) 20 uses the (A) 11 ratios in the re-pricing (assumption). The (A) 28 rows of l3cd (key `A28`) are not re-priced.
- l3cd's own outputs are unchanged. `summary.py` imports `l3cd.price` and asserts it reproduces every `Teq_*_Kmax` of `l3cd.json` to 1e-12 before re-pricing.

## Files
- `summary.py`: statistics, Haar formula, Z-measured K and the re-pricing. Writes `l3e4.json` and `l3e4.out`.
- `l3e4.py`: the new runs. `zproj` runs (A) with Z projected after every step (l3e6 code path; it also reruns without projection as a check). `haar` runs Haar-random superpositions in one sector (the check of the formula).
- `run_zproj.sh`, `run_haar.sh`: the server batches (single-threaded streams).
- `plot.py`: writes `l3e4.png` / `.pdf`.
- `parts/zproj_A_<grid>_N<N>_dt<dt>.jsonl`, `parts/haar_<A|B>_11_N<N>_Z<zx>,<zy>_dt0.2.jsonl`: one record per state / sample.
