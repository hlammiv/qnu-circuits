# L4x: L4 production runs (cuts, long times, energy shell, 20 modes, random states, multi-angle forward)

![l4x](l4x.png)

*Exact evolution, μ = 0.3 unless noted, dm21 = 0.3, dm31 = 1.0, PDG-like angles (as l4). "Late" means the mean over t ∈ [500, 1000] for the t = 1000 runs and over t ∈ [100, 200] otherwise. S_mode is the fermionic mode-bipartition entropy of l4. Chain states are those of l4 (`ee`, `emu`, `coh`), plus `emt`, alternating e/μ/τ.*
- *(a) Late S_mode / Haar for the five named cuts, e/μ, 11 modes. Filled: (A) against the Haar-random sector state. Open: forward model against Haar in its forward space. Bars: range over 20 random balanced cuts on the saved t = 1000 state.*
- *(b) S_mode (solid) and S (dashed) vs log t to t = 1000, largest N, e/μ. Dotted: energy-shell value. Dash-dot: Haar.*
- *(c) Late S_mode / energy-shell value vs N: e/μ (solid), e/μ/τ (dash-dot), all e (dashed).*
- *(d) S_mode / Haar at t ∈ [100, 200] for the four chain states under (A). Solid: 11 modes; dashed: 20 modes (N = 6 without (e+μ)/√2).*
- *(e) 12 random mixed-flavor Slater states per N, late S_mode / Haar. Dash: median.*
- *(f) Forward spin models, μ = 1/N, half (initially e) | half (initially μ) entropy averaged over t ∈ [100, 200]: two beams, two beams with angular jitter, 3 beams, N distinct directions, and the grid chain geometry (= the forward model F).*

## Answer first

- **L4a (cut dependence): the L4 statement is cut-independent.** Under (A), e/μ, the late S_mode / Haar ratio is 0.84–0.98 for all five named cuts at every N = 4–8 (spread between cuts ≤ 0.07 at each N). The 20 random balanced cuts give 0.83–0.95 at N = 6 and 0.91–0.99 at N = 8 (medians 0.94 and 0.97, within 0.01–0.03 of the single-time l4-cut value).
  - The raw entropies differ by up to 1 nat between cuts (6.15–7.15 at N = 8), but so do the Haar values of those cuts (6.58–7.32).
  - Ratios to Haar are the cut-robust quantity; raw S_mode values are not.
- **L4b (long times and energy shell): mixed-flavor states thermalize, single-flavor states do not by t = 1000.**
  - e/μ and e/μ/τ have converged by t ≈ 200–300: their S_mode changes by ≤ 0.25 nats from [100, 200] to [500, 1000] (largest at N = 8, e/μ: 6.43 → 6.68).
  - They reach **0.95–1.01 of the energy-shell value** (Gaussian window σ = 0.1 at the state's energy) under (A) and 0.92–1.01 under F. The one-body S reaches 0.97–1.00 of its shell value.
  - The "86–92% of Haar" of l4 is therefore about 96–100% of the correct microcanonical reference.
  - All-e and (e+μ)/√2 are still rising at t = 1000 for N ≥ 6 and sit at 0.21–0.76 of the shell value (A, N = 4–8). Their late S_mode falls with N much less than at t ≤ 200: all e over [750, 1000] gives 2.44 / 2.36 / 2.50 / 2.17 / 1.55 at N = 4–8, against 2.30 / 2.01 / 1.86 / 1.43 / 0.87 over [100, 200] (`late_window.py` -> `late_window.json`; 0.66 / 0.54 / 0.45 / 0.36 / 0.22 of the shell over [750, 1000]). N = 8 is still rising at t = 1000 (1.42 → 1.55 between the last two windows).
  - The fall with N reported in l4 is therefore largely a **time-scale effect**: the approach slows with N. A residual fall remains at N = 8 by t = 1000, and the *fraction* of the shell value falls throughout (0.69 → 0.21).
- **L4c (20 modes, e/μ/τ).**
  - On 20 modes (N = 4–6, t ≤ 200) (A) reaches a *smaller* fraction of its larger Haar space than on 11 modes at N = 4, 5 (e/μ 0.73–0.77 against 0.88–0.92), rising to 0.86 at N = 6 (0.93 of the energy shell). The one-body S is larger (3.49 / 3.64 / 3.80 against 3.25–3.41). The ratios are not grid-converged at N ≤ 5 but approach the 11-mode ones at N = 6.
  - All-e under (A) is at 0.60 / 0.60 / 0.59 of Haar at N = 4 / 5 / 6 on 20 modes, against 0.62 / 0.45 / 0.33 on 11 modes (same t window): **the 11-mode fall with N at t ≤ 200 is largely Pauli blocking** (together with the slow approach of L4b).
  - e/μ/τ behaves like e/μ, slightly higher (0.92–0.97 of Haar at N = 6–8 under (A)). A third flavor does not change the picture.
- **L4d (random states, multi-angle forward).**
  - 12 random mixed-flavor Slater states per N (3 momentum sectors, Haar-random flavor per orbital) reach a median **0.91 / 0.93 / 0.95 / 0.95 of Haar** under (A) at N = 4 / 5 / 6 / 7 (range 0.80–0.98), i.e. 0.96–0.97 of the energy-shell value.
  - The forward model reaches 0.85–0.92 of its own forward-space Haar. (B) at ΔE_tol = 0.3 reaches 0.69–0.89.
  - The three l4 chain states are not special among mixed-flavor states. The single-flavor ones are the outliers.
  - **Forward spin models.** Two beams stay at ≈ log N (2.39 at N = 10, log N = 2.30). With N distinct directions the entropy is 0.98 of Haar (4.89 of 4.99 at N = 10). The grid chain geometry, which is F, is at 0.95 of Haar (3.71 of 3.91 at N = 8).
  - Jittering the two beams by ±0.2 rad barely moves the two-beam value (2.49 at N = 10 by t = 200; 2.20 vs 2.16 at N = 8 even at t = 2000). ±0.5 rad gives 3.17 at N = 10.
  - **The log N ceiling is a property of exact permutation symmetry within each beam, i.e. of the two-beam geometry, not of forward scattering.**

Scripts (from the `qnu-circuits` root; no change to `qnu/`; reuses `analysis/l4/l4lib.py`):
- `l4xlib.py` holds the helpers:
  - l4 observables for any flux grid and several cuts;
  - Slater states (chain, e/μ/τ, random);
  - forward-space isometry;
  - Gaussian energy filter (energy-shell reference);
  - Chebyshev steps sharing one spectral-bound computation;
  - a fast multi-angle spin Hamiltonian.
- `l4x.py` has these sections:
  - `run <grid> <H> <N> <mu> <tmax> <kind> [--save] [--shell]`;
  - `cuts …` (20 random balanced cuts on saved states);
  - `spin` and `spinlong` (jittered two beams to t = 2000);
  - `merge` (writes `l4x.json`).
- `plot.py` draws `l4x.png/.pdf`.
- State vectors (`--save`, at t ≈ 10, 100, 200, t_max) go to `$L4X_STATES`. They are not in the repo; `analysis/l4x/states/` is git-ignored.
- Runs used (11 modes = g11, 20 modes = g20):
  - chain states, t = 1000: N = 4–7 for A, F, B03 and B0; N = 8 for A (emu, emt; ee, coh) and F (ee, emu, emt);
  - g20 chain, t = 200: N = 4, 5 for A, F, B03; N = 6 for A and F;
  - random states, t = 200: N = 4–6 for A, F, B03 and N = 7 for A, F;
  - μ = 0.05 chain at t = 1000 for N = 4–6 and random states for N = 4–6.
- Cost, at 1 thread per job on a shared machine:
  - N = 8 (A), two states, t = 1000: 2.5 h.
  - g20 N = 6 (A), three states, t = 200: 4.6 h, of which 25 min is the build and about 1 h the energy-shell filter. F on the same sector: 1.2 h.
  - Everything with N ≤ 6 on 11 modes ran on a laptop in ≤ 30 min per job.
- `parts/` (7.7 MB, per-run time series) is small enough to commit, as for l4.

## Setup (what is new relative to l4)

- **Propagation:** the l4 Chebyshev propagator, with steps of 0.02 (early), 0.5 to t = 20, 2 to t = 100 and 5 beyond. Longer steps cost fewer matvecs per unit time: 124 terms per step of 5 against 10 × 32 for steps of 0.5 at N = 8.
  - Output is effectively log-spaced.
  - One-body observables and S_mode for all cuts are recorded at every late step.
- **Cuts** (11 modes, 5 | 6):
  - `x1` is the l4 cut (z_x = 1);
  - `lower`: z_y < 0 plus (3,0);
  - `checker`: z_x + z_y even;
  - `mixA` and `mixB`: two mixed sets chosen to split the 8 chain modes 4 | 4.
  - On 20 modes: `x1` (7 | 13), and `lower` and `checker` (10 | 10).
  - `cuts` adds 20 random balanced cuts.
- **Energy-shell (microcanonical) reference** (`--shell`): random vectors filtered by exp(−(H − E0)²/4σ²) through a Chebyshev expansion, with E0 = ⟨ψ0|H|ψ0⟩. This gives a state with energy spread σ, at fixed N and Z.
  - Two widths: σ = σ_E of the initial state (1.8–3.2 at μ = 0.3) and **σ = 0.1 ("narrow", used throughout)**. 2 samples each.
  - For F the random vectors are restricted to the forward space of the state (one neutrino per occupied mode, any flavors), the space F conserves.
  - The shell reference respects energy, N and Z only. It does not respect the flavor-SU(3) structure of the pair term or other conserved quantities.
- **Random states** (`rand:1:k`, `l4xlib.random_slater_specs`): N distinct modes with at least one |z| ≥ 2, Haar-random flavor vector per orbital, 4 states in each of 3 total-momentum sectors per N.
  - At N = 7 one sector (Z = (9, −3)) has a single admissible mode set, so its 4 states differ only in flavor.
  - Haar_fwd is computed per state (its own mode set).
- **Spin models** (`spin`): flavor qutrits, one neutrino per direction, μ = 1/N, energies 1 (first half, all e) and 2 (second half, all μ), evolution to t = 200 (`expm_multiply`).
  - beams-b: directions spread over [0, π/2] in b beams, the halves interleaved over beams.
  - spread-d: two beams 90° apart, each neutrino jittered by d·u with u uniform in [−1, 1].
  - chain: the directions and |z| of the chain modes (= F on the grid).

## Findings

### L4a: cut dependence

| (A), e/μ, late S_mode / Haar | N = 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| x1 (l4 cut) | 0.92 | 0.88 | 0.93 | 0.89 | 0.96 |
| other named cuts (range) | 0.85–0.88 | 0.84–0.88 | 0.93–0.94 | 0.90–0.91 | 0.94–0.98 |
| 20 random balanced cuts, t = 1000 (min / median / max) | 0.66 / 0.85 / 0.93 | 0.73 / 0.87 / 0.90 | 0.83 / 0.94 / 0.95 | 0.78 / 0.91 / 0.92 | 0.91 / 0.97 / 0.99 |

- The spread between named cuts is ≤ 0.07 at every N and ≤ 0.04 for N ≥ 6.
- The low random-cut values at N = 4, 5 (0.66–0.75) are cuts with 0 or 1 of the occupied chain modes on one side.
- **Forward model:** 0.88–0.98 of its forward-space Haar for every named cut (e/μ, N = 4–8). Random cuts that keep at least one occupied mode on each side give 0.86–1.00.
- **Single-flavor states:** they are below Haar for every cut, and the cuts agree on the ratio to within 0.1 (all e, (A), N = 6: 0.44–0.53).

### L4b: long times and energy shell

| late S_mode / energy-shell value | N = 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| (A), e/μ | 1.01 | 0.95 | 0.97 | 0.96 | 1.00 |
| (A), e/μ/τ | 0.98 | 0.97 | 1.00 | 0.99 | 1.00 |
| (A), all e | 0.69 | 0.55 | 0.45 | 0.36 | 0.21 |
| (A), (e+μ)/√2 | 0.76 | 0.70 | 0.58 | 0.51 | 0.34 |
| F, e/μ | 1.01 | 0.96 | 0.96 | 0.92 | 0.94 |
| F, all e | 0.49 | 0.46 | 0.32 | 0.30 | 0.15 |
| B03, e/μ | 0.97 | 0.93 | 0.88 | 0.82 | – |
| B0, e/μ | 0.82 | 0.65 | 0.59 | 0.64 | – |

- **Drift between windows** (S_mode, mean over [100, 200] → [250, 500] → [500, 750] → [750, 1000]):
  - (A) e/μ: ≤ 0.15 nats in total for N ≤ 7 (N = 7: 5.33 → 5.46 → 5.49 → 5.48), 0.25 at N = 8. e/μ/τ: ≤ 0.05.
  - (A) all e at N = 7: 1.43 → 1.93 → 2.16 → 2.17; at N = 8: 0.87 → 1.24 → 1.42 → 1.55. (e+μ)/√2 at N = 7: 2.08 → 2.79 → 3.05 → 3.09.
  - F all e keeps rising at N ≥ 5 (N = 6: 0.16 → 0.44 → 0.69 → 0.87).
- **Why single-flavor states are slow.** The pair term is flavor-SU(3) invariant, so only the vacuum term (dm²/2|z| ≈ 0.05–0.5) moves them out of the flavor-symmetric sector. Consistently, N_e of the all-e state is still changing between [100, 200] and [500, 1000] (0.48 → 0.55 at N = 6), while e/μ changes by ≤ 0.016.
- **One-body S** is at 0.97–1.00 of its shell value for e/μ under (A) and F. For all e it is at 0.78–0.84 (A) and 0.73–0.84 (F).
- **μ = 0.05** (chain, t = 1000):
  - (A) e/μ reaches 0.79–0.91 of the shell value, and S_mode still drifts by 0.1–0.2 nats between windows. Small μ thermalizes more slowly and less completely in this time.
  - B03 is within 0.0–0.35 nats of (A) in S_mode for every state (at μ = 0.3 the gap reaches 1.8 nats for single-flavor states at N = 6). This is consistent with L2e: (B) is closer at μ = 0.05, but not exact.

### L4c: 20 modes and the three-flavor state

| t ∈ [100, 200], (A) | 11 modes N = 4 | 5 | 20 modes N = 4 | 5 | 6 |
|---|---|---|---|---|---|
| S, e/μ | 3.25 | 3.26 | 3.49 | 3.64 | 3.80 |
| S_K, e/μ (log M = 2.40 / 3.00) | 2.19 | 2.21 | 2.47 | 2.59 | 2.72 |
| S_mode / Haar, e/μ | 0.92 | 0.88 | 0.73 | 0.77 | 0.86 |
| S_mode / Haar, e/μ/τ | 0.89 | 0.91 | 0.69 | 0.79 | 0.89 |
| S_mode / Haar, all e | 0.62 | 0.45 | 0.60 | 0.60 | 0.59 |
| S_mode / energy shell, e/μ | 0.92 | 0.89 | 0.86 | 0.88 | 0.93 |

- **The forward model is grid-independent for these states**, as it should be. On the chain modes it is the same spin model, and its 20-mode results equal the 11-mode ones to the stored precision (e.g. e/μ, N = 4: S = 2.39, S_mode = 1.62 on both grids). This is a cross-check of the grid code.
- **(B) at ΔE_tol = 0.3 on 20 modes** reaches 0.67–0.72 of Haar (e/μ, e/μ/τ), close to (A) (0.69–0.79). On 11 modes the same comparison is 0.77–0.82 against 0.88–0.92.

### L4d: random states and multi-angle forward models

| late S_mode / Haar (A, B03: sector; F: forward space), μ = 0.3 | N = 4 | 5 | 6 | 7 |
|---|---|---|---|---|
| (A), median [range] | 0.91 [0.80, 0.95] | 0.93 [0.87, 0.96] | 0.95 [0.85, 0.98] | 0.95 [0.87, 0.98] |
| (A) / energy shell, median | 0.97 | 0.96 | 0.97 | 0.96 |
| F, median [range] | 0.85 [0.53, 1.00] | 0.88 [0.76, 0.97] | 0.92 [0.85, 0.98] | 0.92 [0.83, 0.98] |
| B03, median [range] | 0.69 [0.49, 0.90] | 0.80 [0.71, 0.88] | 0.89 [0.68, 0.95] | – |
| (A), μ = 0.05 | 0.73 | 0.84 | 0.91 | – |
| F, μ = 0.05 | 0.84 | 0.92 | 0.93 | – |

- One-body S of the random states under (A): 3.11 / 3.20 / 3.34 / 3.35 (median) at N = 4–7, i.e. 0.88–0.95 of log 33.

| spin model, late half \| half entropy | N = 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|
| two beams | 0.69 | 1.30 | 1.76 | 2.10 | 2.39 |
| two beams ± 0.2 rad | 0.69 | 1.32 | 1.78 | 2.14 | 2.49 |
| two beams ± 0.5 rad | 0.69 | 1.37 | 1.97 | 2.50 | 3.17 |
| 3 beams | – | 1.68 | 2.57 | 3.36 | 4.00 |
| N directions | 0.69 | 1.61 | 2.69 | 3.80 | 4.89 |
| chain modes (= F) | 0.56 | 1.60 | 2.69 | 3.71 | – |
| log N | 0.69 | 1.39 | 1.79 | 2.08 | 2.30 |
| Haar | 0.6–0.8 | 1.7–1.8 | 2.8 | 3.9 | 5.0 |

- The 4-beam model with interleaved halves (each half on 2 beams) sits between 2 and 3 beams (2.93 at N = 8, 3.44 at N = 10). What controls the entropy is how much permutation symmetry each half retains.
- **Small jitter does not lift the ceiling even at long times** (`spinlong`, t to 2000). Mean over t ∈ [1500, 2000] at N = 8: 2.16 (no jitter), 2.16 (±0.05 rad), 2.20 (±0.2), 2.53 (±0.5), against log N = 2.08 and Haar 3.9. At N = 6 the values are 1.79 / 1.80 / 1.82 / 1.98. The ceiling is set by how close the geometry is to two exact beams, not by the time scale.

## Checks

- **Stepping.** Per state, the new step schedule (0.5 / 2 / 5) reproduces the stored l4 S(t) and S_mode(t) at common times to the stored 6 digits (A, N = 4, e/μ, t ≤ 200).
- **Propagator and norm.** The shared-bound Chebyshev steps agree with `expm_multiply` to 1.4e-14 (step 5) and 8e-16 (step 0.5). The norm drift is ≤ 7e-13 in every run.
- **Observables against l4.** `l4xlib.Obs` reproduces `l4lib.Obs` exactly (γ: 0, x1 mode entropy: 0, N = 5). The chain Slater states equal `l4lib.initial_state` up to a phase (≤ 2e-16). The complement of a cut gives the same entropy (0).
- **Energy filter.** At N = 5 the filtered state has ⟨H⟩ = E0 ± 0.01 and energy spread 0.199–0.202 for σ = 0.2.
- **Grid independence of F** (see L4c): identical to the stored precision on 11 and 20 modes.
- **Spin model.** `spin_H_fast` equals `l4lib.spin_H` (≤ 4e-15, N = 3, 5, random directions and energies), and l4 checked `spin_H` against F.

## Caveats

- **Energy-shell references** use 2 random samples and a Gaussian window of σ = 0.1. They respect N, Z and energy, but not the extra conservation laws:
  - flavor SU(3) up to the vacuum term;
  - for B0, conservation of Σ|z|.
  - Values slightly above 1 (up to 1.01) are within sample noise. The ratios for single-flavor states compare against a reference they may not be able to reach.
- **Plateaus** for all e and (e+μ)/√2 at N ≥ 6 are still drifting at t = 1000. Their late values are lower bounds.
- **20 modes** only to t = 200 (N = 4–6). Single-flavor states there are not converged in time either.
- **Random states** are at t = 200 only. Of the four L4 μ values only 0.3 and 0.05 were run.
- **Spin models**: μ = 1/N and one jitter realization; t ≤ 200 except the jittered two-beam runs (t ≤ 2000, N = 6, 8).
- **Not done:** L4e (N = 9–10, a separate method study); the flavor | momentum bipartition; B03 / B0 at N = 8.
