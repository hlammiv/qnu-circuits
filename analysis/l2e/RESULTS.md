# L2e: when does (B) approximate (A)? Small-μ scan

![l2e](l2e.png)

*Exact sector evolution, 11- and 20-mode flux grids, N = 3, 4, the l2d `l1c` and `mid` state sets (all e, mixed e/μ, coherent (e+μ)/√2), μ = 0.01, 0.02, 0.05, 0.1, 0.3. Every quantity X is compared against (A) and normalised by the interaction signal max_t |X_A − X_free|, where "free" is H at μ = 0 (kinetic + vacuum).*
- *(a)–(c) Relative error of (B) at ΔE_tol = 0.3 and at ΔE_tol = 0 in the one-body entropy S, the electron fraction n_e and the Loschmidt echo, over μt ≤ 3. Line: median of 24 cases; band: range.*
- *(d) Infidelity 1 − |⟨ψ_A|ψ_X⟩|² (max over t), median. Solid: μt ≤ 3; dashed: t ≤ 6.*
- *(e), (f) S(t) against μt for one state (20 modes, N = 4 `mid`, e/μ), at μ = 0.02 and μ = 0.3.*

**Answer.**
- (B) at ΔE_tol = 0.3 reproduces (A) only for **μ ≲ 0.02**, i.e. 2Nμ ≲ 0.16 ≈ ΔE_tol/2.
- At **μ = 0.05**, the value the todo proposed, the condition already fails: 2Nμ = 0.4 at N = 4, which exceeds ΔE_tol = 0.3. (B) misses about a third of the entropy and n_e change and two thirds of the echo change.
- From μ ≈ 0.1 up, (B) is a separate model. Its error is as large as the interaction effect itself.
- **The comparison has to be made at fixed μt, not at t ≤ 6.** At t ≤ 6 and small μ, (A) differs from the free evolution only by the O(μ/ΔE) off-shell dressing. (B) drops that dressing by construction, so its relative error stays at 0.6–1.3 at *every* μ (dashed lines in (d) track "free").

Scripts (from the `qnu-circuits` root; no change to `qnu/`):
- `l2e.py run <grid> <N> <set> <mu>` evolves (A), (B03), (B0) and the free Hamiltonian with the l4 Chebyshev propagator (δt = 0.05) to t = max(6, 3/μ). It writes `parts/` (26 MB, not committed).
- `l2e.py merge` writes `l2e.json`: per-case metrics, a `summary` per (horizon, μ), and the two example trajectories.
- `plot.py` draws `l2e.png/.pdf`.
- Cost: 40 runs, about 1.5 CPU-hours on a laptop (the sectors are 243–6492 states).

## Numbers

Median over 24 cases (2 grids × N = 3, 4 × 2 sets × 3 states). The relative error is max|X_B − X_A| / max|X_A − X_free|.

| μ | 2Nμ (N = 4) | rel. err. S, B03 / B0 | rel. err. n_e, B03 | rel. err. echo, B03 | 1 − F, B03 / B0 / free |
|---|---|---|---|---|---|
| **horizon μt ≤ 3** | | | | | |
| 0.01 | 0.08 | **0.05** / 0.15 | 0.06 | 0.06 | **0.024** / 0.048 / 0.95 |
| 0.02 | 0.16 | **0.14** / 0.30 | 0.08 | 0.13 | **0.08** / 0.11 / 0.97 |
| 0.05 | 0.4 | 0.34 / 0.64 | 0.33 | 0.68 | 0.40 / 0.36 / 0.85 |
| 0.1 | 0.8 | 0.52 / 0.86 | 1.1 | 0.91 | 0.61 / 0.64 / 0.80 |
| 0.3 | 2.4 | 0.73 / 0.99 | 1.2 | 0.85 | 0.97 / 0.89 / 0.89 |
| **horizon t ≤ 6** | | | | | |
| 0.01 | | 0.74 / 1.0 | 0.96 | 0.91 | 0.007 / 0.011 / 0.013 |
| 0.05 | | 0.67 / 1.0 | 1.2 | 0.93 | 0.12 / 0.16 / 0.19 |
| 0.3 | | 0.68 / 1.0 | 1.3 | 0.85 | 0.88 / 0.85 / 0.83 |

- **Crossover.** At μt ≤ 3 the B03 infidelity grows roughly as μ^1.7–1.8 from μ = 0.01 to 0.05 (0.024 → 0.08 → 0.40) and then saturates. The relative errors in S and n_e pass 0.3 between μ = 0.02 and 0.05.
- **Absolute sizes at μt ≤ 3.**
  - μ = 0.01: |ΔS| = 0.03–0.05 nats and |Δn_e| = 0.004–0.019 (medians per grid and N).
  - μ = 0.02: 0.09–0.16 nats and 0.007–0.033.
  - μ = 0.05: 0.28–0.33 nats and 0.01–0.04.
- **N and grid.** At μ ≤ 0.02, N = 4 is not worse than N = 3 in relative S and n_e error (0.04–0.13 on 11 modes, 0.05–0.23 on 20). The infidelity does grow with N and with the grid (μ = 0.02: 0.03 / 0.13 on 11 modes for N = 3 / 4, 0.10 / 0.22 on 20 modes). At N = 3 the 20-mode grid is up to 3.5× worse in relative n_e error (0.18 vs 0.05 at μ = 0.02).
- **ΔE_tol = 0.3 vs 0 (= H^(K)).**
  - At μ ≤ 0.02 the window cuts the entropy error by 2–3× (0.05 vs 0.15 at μ = 0.01) and halves the infidelity (0.024 vs 0.048).
  - n_e is the same for both: flavor populations change only through the vacuum term, which (B) keeps exactly.
  - At μ ≥ 0.05 the two are equally wrong in fidelity.
- **What the residual at small μ is.** At μ = 0.01 the B03 entropy error is 0.027 nats at t ≤ 6, and it is the same 0.027 at μt ≤ 3 (11 modes, N = 3, `l1c`). It does not grow with time, so it is the dropped first-order dressing (amplitude ~2μλ/ΔE ≥ ΔE_tol), not a secular error. Comparing (B) after undoing the Schrieffer–Wolff frame rotation would remove it; this was not done.

## Checks

- The free Hamiltonian keeps every Slater state a Slater state: S_free = log N at all t, to round-off (panels e, f).
- Norm drift is ≤ 1e-12 in every run (`norm_dev` in parts).
- The same Chebyshev propagator was checked against `expm_multiply` in l4 (≤ 5e-15).
- At μ = 0.3, t ≤ 6, 20 modes, N = 4, the S difference of 0.8–1.0 nats reproduces the l2d "window error" (0.3–1.3 nats).

## Caveats

- The relative errors use the max over the horizon of |X_A − X_free| as the scale. For n_e at μ ≥ 0.1 this signal is small (a few 10⁻²), so ratios above 1 there are not meaningful.
- Only first-order (B) is tested; the C7c second-order term is parked.
- 3 states × 2 sets per (grid, N). At μ ≥ 0.05 the ranges in (a)–(c) cover a factor 3–10.
