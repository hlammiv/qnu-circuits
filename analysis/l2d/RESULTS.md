# L2d: treatment (B) on the production grids (20-mode flux, 28-mode full)

![l2d](l2d.png)

*(a) NT SUM per order-2 step vs ΔE_tol, N = 3, 4, on 11 / 20 / 28 modes. (b) FT T and rotations per N = 3 step (MBU, walk kinetic). (c) Trotter error at t = 6 vs δt, ΔE_tol = 0.3. (d) Antisymmetry leak vs t, δt = 0.1. (e) CSY one-body entropy, N = 4 eeee, (A) vs (B) on each grid. (f) Window error in the entropy, max_t |S_(B) − S_(A)|.*

Scripts (from the `qnu-circuits` root):
- `l2d.py <section>`: sections `search`, `pair`, `step`, `exact`, `trotter`, `trunc`, `merge`. Each run writes one file in `parts/`; `merge` builds `l2d.json` with a `summary`. The module docstring documents the options.
- `plot.py` draws `l2d.png/.pdf`.
- `parts/` (the per-run files, about 4.5 MB) is not committed; `l2d.json` holds all of it.
- No change to `qnu/`. The `trotter` section reuses the sector-restricted pairwise product of `analysis/c6e2` (checked against `qnu.pairwise.PairwiseProduct` to ≤ 1.1e-14 on 11, 20 and 28 modes).

## Setup

- Grids (C10f): **z_max = 4 flux, 20 modes** (standard for (B)); **z_max = 3 full, 28 modes** (isotropic control); z_max = 3 flux, 11 modes (reference). All 5 qutrits per neutrino.
- `Params(mu=0.3, dm21=0.3, dm31=1.0)`, order 2, layers-cyclic schedule, t up to 6.
- **Pair term:** `muxw.pair_term_mux2`, `fit="best"`, `flag="support"`, `junction=True`, `inactive="auto"` (C5w + C5h + C5j), with the per-layer tree choice from two searches:
  - `search`: the C5w order search (6-order prefilter);
  - `flag`: the C5j flag-aware search (all 24 orders × 2 fits, label diagonal in the objective). 63–83 min per pair term.
  - The cheaper checked choice is used: NT by SUM, FT by T.
  - The global z1 frame of C5j was not scanned (27 searches per window would take a day per grid).
- **Initial states:**
  - l1c / l2a set: N = 3 on (1,−1), (1,1), (2,0), Z = (4,0); N = 4 on (1,−1), (1,0), (1,1), (3,0), Z = (6,0). Flavors eee / eeμ / coherent (e+μ)/√2, and eeee / eμeμ / coherent.
  - `mid` set (states whose (B) dynamics reaches modes outside the 11-mode grid): N = 3 on (1,0), (2,−1), (2,1), Z = (5,0); N = 4 on (1,−1), (1,1), (2,−1), (2,1), Z = (6,0).
  - `edge` set (truncation scan only): N = 3 on (1,−2), (1,2), (3,0); N = 4 adds (2,0).

## Circuits

**Pair term** (NT SUM / FT T with MBU; all physical columns: 3600 on 20 modes, 7056 on 28; NT at t = 0.37 and 2.1, FT at 0.37; error ≤ 1.5e-12, leak 0):

| grid | ΔE_tol = 0 | 0.3 | 1 | C10f rank fit (NT, 0 / 0.3 / 1) |
|---|---|---|---|---|
| 11 flux (C5j) | 569 / 144 | 496 / 122 | 487 / 124 | 805 / 662 / 695 |
| **20 flux** | **1759 / 230** | **1462 / 182** | **1277 / 150** | 2415 / 2015 / 1685 |
| 28 full | 2341 / 218 | 2128 / 206 | 1989 / 150 | 3002 / 2696 / 2353 |

- 0.73–0.76× the C10f rank fits on 20 modes, 0.78–0.85× on 28 modes.
- The flag-aware search wins at ΔE_tol 0 and 0.3 (−15 to −52 SUM against the C5w search). At ΔE_tol 1 the C5w search is 4–8 SUM cheaper and is used.

**Assembled order-2 step, δt = 0.1, walk kinetic** (NT SUM / FT T (MBU) / rotations; compiled circuit, prep included, vs `PairwiseProduct` over 3 steps: ≤ 3.3e-13, piece leak 0):

| grid | N | ΔE_tol = 0 | 0.3 | 1 |
|---|---|---|---|---|
| 11 flux (C5j) | 3 | 2884 / 720 / 1300 | 2519 / 620 / 1025 | 2474 / 620 / 1090 |
| **20 flux** | 3 | 8876 / 1150 / 4745 | **7391 / 910 / 4565** | 6466 / 750 / 4455 |
| **20 flux** | 4 | 17698 / 2300 / 9490 | **14728 / 1820 / 9130** | 12878 / 1500 / 8910 |
| 28 full | 3 | 11819 / 1090 / 6680 | 10754 / 1030 / 6890 | 10059 / 750 / 7100 |
| 28 full | 4 | 23562 / 2180 / 13360 | 21432 / 2060 / 13780 | 20042 / 1500 / 15208 † |

- 20 modes vs 11 at ΔE_tol 0.3: **2.9× NT SUM, 1.5× T, 4.5× rotations** (N = 3). C10f's rank-fit forecast was 3.0×.
- The walk kinetic grows from 13 to 108 SUM per register (20 modes) and 152 (28 modes); it is about 6% of the step.
- **The flagsq kinetic (L1c2) does not exist on these grids:** `kinetic.class_indicators` finds no rank ≤ 1 indicator for the |z| = 1 or √2 classes. Only the walk kinetic is costed.
- † 28 full, N = 4, ΔE_tol 1, FT: census 20622 SUM / 1500 T / 15208 rotations, taken from the run log. Its 3-step check against `PairwiseProduct` was still running at commit time; the NT step of the same window is checked (1.2e-13).

**Gate budget per unit time** (δt = 0.1, 10 steps; ΔE_tol 0.3):

| grid | N | NT SUM per unit t | FT T per unit t | to t = 6 (NT SUM) |
|---|---|---|---|---|
| 11 flux | 3 | 25k | 6.2k | 151k |
| 20 flux | 3 | 74k | 9.1k | 443k |
| 20 flux | 4 | 147k | 18k | 884k |
| 28 full | 4 | 214k | 21k | 1.29M |

## Physics (classical, exact sector evolution)

**Trotter error** err_A(6) = ‖P_A ψ(6) − ψ_exact,B(6)‖ (layers-cyclic; δt = 0.2 / 0.1 / 0.05; slope 2.00 unless noted):

| grid | N, states | ΔE_tol 0 | 0.3 | 1 |
|---|---|---|---|---|
| 11 flux | 3 | 2.5e-3 / 6.3e-4 / 1.6e-4 | 4.1e-3 / 1.0e-3 / 2.6e-4 | 2.0e-2 / 5.0e-3 / 1.2e-3 |
| 20 flux | 3 mid | 1.6e-4 / 3.9e-5 / 9.8e-6 | 2.9e-3 / 7.3e-4 / 1.8e-4 | 1.1e-2 / 2.6e-3 / 6.6e-4 |
| 20 flux | 4 | 3.5e-3 / 8.8e-4 / 2.2e-4 | 5.4e-3 / 1.3e-3 / 3.3e-4 | 2.7e-2 / 6.7e-3 / 1.7e-3 |
| 20 flux | 4 mid | – | 1.7e-2 / 4.1e-3 / 1.0e-3 | – |
| 28 full | 3 | 2.5e-3 / 6.3e-4 / 1.6e-4 | 4.1e-3 / 1.0e-3 / 2.6e-4 | **0.46 / 0.12 / 0.028** |
| 28 full | 4 | 3.5e-3 / 8.8e-4 / 2.2e-4 | 4.6e-3 / 1.2e-3 / 2.9e-4 | **0.45 / 0.19 / 0.050** (slope 1.6) |
| 28 full | 4 mid | – | 2.5e-2 / 6.1e-3 / 1.5e-3 | – |

- Max leak at δt = 0.1, ΔE_tol 0.3: 3.3e-5 (20 flux, N = 3 mid), 7.2e-5 (N = 4), 3.0e-4 (N = 4 mid): 2–7% of err_A. Without the relabeling schedule it is about 87% of err_A (N = 3).
- Entropy error max |ΔS| at δt = 0.1: ≤ 2.4e-4 (N = 3), ≤ 4.2e-4 (N = 4) on 20 modes at ΔE_tol 0.3.
- **28 full at ΔE_tol 1 is stiff.** The largest pair-Hamiltonian eigenvalue is 22.8 (back-to-back pairs in the Z = 0 block), against 3.9 on 20 flux, 3.2 on 11 flux, 9.6 on 28 full at ΔE_tol ≤ 0.3, and 33.6 for bare (A) on 28 modes. It needs δt ≲ 0.03 there.

**Window error: H_eff (B) against bare (A)**, exact, t ≤ 6, max over the three states:

| grid | N | ‖ψ_B − ψ_A‖ (0 / 0.3 / 1) | max_t \|S_B − S_A\| | ν_e population |
|---|---|---|---|---|
| 11 flux | 3 | 1.9 / 1.9 / 1.8 | 1.10 / 0.84 / 1.02 | ≤ 0.021 |
| 20 flux | 3 | 1.9 / 1.9 / 1.9 | 1.18 / 0.93 / 0.84 | ≤ 0.046 |
| 20 flux | 4 | 1.9 / 1.8 / 1.9 | 1.24 / 0.83 / 0.53 | ≤ 0.041 |
| 28 full | 4 | 1.8 / 1.8 / 1.4 | 1.23 / 0.91 / 0.30 | ≤ 0.034 |

- At μ = 0.3 the state under H_eff is nearly orthogonal to the bare (A) state by t = 6 on every grid and window. The one-body entropy differs by 0.3–1.3 nats; the flavor populations agree to a few 10⁻².
- (B) at ΔE_tol ≤ 0.3 builds entanglement much more slowly than (A) (Fig. (e), N = 4 eeee: S stays below about 1.9 under (B), against peaks of 2.2–2.6 under (A)).

**Truncation: the same state on 11 / 20 / 28 modes** (max_t |ΔS| between grids, exact):

| N, state | (A) | (B) 0.3 | (B) 1 |
|---|---|---|---|
| 3 eee | 0.40–0.54 | 0 | 0.05–1.00 |
| 3 mid | 0.37–0.53 | 0–0.65 | 0.31–0.69 |
| 3 edge | 0.74–0.85 | 0 | 0.70–1.57 |
| 4 eeee | 0.57–0.60 | 0–0.02 | 0.32–0.66 |
| 4 mid | 0.17–0.52 | 0.01–0.13 | 0.15–0.80 |
| 4 edge | 0.55–0.68 | 0 | 0.73–1.10 |

- ν_e populations move by ≤ 0.02 between grids in every case.
- **Grid-blind states.** Under (B) at ΔE_tol ≤ 0.3 most low-momentum Slater states never leave the 11-mode grid: their dynamics on 20 and 28 modes equals the 11-mode one to 1e-15. Every all-e Slater state in Z = (4,0) is grid-blind on 20 modes at ΔE_tol 0.3 (checked exhaustively). The `mid` states were added for this reason.

## Findings

- **(B) on 20 modes is built and verified.** Best pair term 1462 SUM / 182 T at ΔE_tol 0.3 (exact on all 3600 columns); N = 4 step 14728 SUM / 1820 T, matching the classical product to 2e-13 with no leak.
- **Cost against 11 modes: 2.9× SUM, 1.5× T, 4.5× rotations per step.** The C5j search gains (0.73× of C10f's rank fit) carry over to 20 modes.
- **δt = 0.1 is enough on 20 modes:** err_A(6) = 4e-5 to 4e-3 at ΔE_tol ≤ 0.3, the leak 2–7% of that, |ΔS| ≤ 4e-4. N = 4 to t = 6 then costs 0.88M SUM, 109k T.
- **Avoid ΔE_tol = 1 on the full grid** unless δt ≲ 0.03.
- **The window, not the Trotter step, dominates the (B) error against (A).** At μ = 0.3, H_eff and bare H give different states and entropies (0.3–1.3 nats) on every grid; only flavor populations agree (a few 10⁻²). (B) is a model of the on-shell physics, not an approximation to (A) at this μ.
- **Grid effects on the entropy are large:** 0.2–1.6 nats between the 11-, 20- and 28-mode grids, while flavor populations move by ≤ 0.02. The entropy is not converged in z_max at N = 3, 4. Many initial states are grid-blind under (B) at ΔE_tol ≤ 0.3, so test states for the 20-mode grid must reach |z| ≥ 2 (the `mid` set).

## Open items

- The C5j global z1 frame was not scanned on 20 / 28 modes (about 1 day per grid on the shared machine).
- The flagsq kinetic needs new class indicators on 20 and 28 modes (`kinetic.class_indicators` fails for |z| = 1, √2).
- Smaller μ, where H_eff should approach (A), was not run here (C7c covers the second-order terms).
