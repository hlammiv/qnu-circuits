# L4 (exploratory): entanglement beyond the forward model, kinetic vs flavor time scales

![l4](l4.png)

*11-mode flux grid, dm21 = 0.3, dm31 = 1.0, PDG-like angles (as l3e), exact evolution, t ≤ 200.*
- *(a) One-body entropy S (solid) and its kinetic part S_K (dashed) vs t, N = 8, alternating e/μ state, μ = 0.3. Forward and (B) at ΔE_tol = 0 lie on top of each other.*
- *(b) Late-time mean of S vs N, μ = 0.3. Markers: mean of the three states; bars: their range. Reference lines: log N (every initial state), log 3N (largest S the forward model can reach), the Haar-random sector value, and log 33 (the one-body ceiling).*
- *(c) Entanglement entropy between the modes z_x = 1 and the rest (fermionic mode bipartition), late-time mean, μ = 0.3. Filled markers: e/μ state; open markers: all-e state. Dotted lines: Haar-random states in the sector and in the forward-reachable space (fixed mode occupations). Crosses: max over t of beam|beam entropy in a two-beam forward spin model.*
- *(d) Half-rise times t₅₀ (median over states) of S_K, of S − S_K and of N_e. Filled: μ = 0.3; open: μ = 0.05.*
- *(e) Progress to the plateau, (y(t) − y(0)) / (late mean − y(0)), of S_K, S − S_K and N_e for (A), N = 8, e/μ.*
- *(f) Late-time S under each Hamiltonian minus S under the forward model vs μ, mean of 3 states. Solid: N = 4; dashed: N = 6.*

Scripts (from the `qnu-circuits` root; no change to `qnu/`):
- `l4lib.py` holds the helpers:
  - the forward-only Hamiltonian;
  - a Chebyshev propagator;
  - one-body and mode-bipartition observables with precomputed index maps;
  - the initial states;
  - a distinguishable forward spin model.
- `l4.py` has these sections:
  - `check N` writes `parts/check_N<N>.json`;
  - `run H N mu tmax nt every` writes `parts/<H>_N<N>_mu<mu>.json`;
  - `trajcheck H N mu state`;
  - `spin` (two-beam reference) writes `parts/spin.json`;
  - `merge` writes `l4.json` and prints the table in `merge.out`.
- `plot.py` draws `l4.png/.pdf`.
- Run used: `run H N mu 200 400 4` for every H in {A, B03, B0, F}, N = 2–8, μ ∈ {0.05, 0.3}, plus μ = 1.0 for N ≤ 6.
- Cost, 1 thread per job: N ≤ 6 takes 2–5 min per job. N = 7 takes 11–23 min. N = 8 takes 45–110 min (sector dim 328 206; nnz 8.4M for (F) and 22M for (A)). The whole set is about 34 CPU-hours, run on the shared run machine with 4 jobs at a time.

## Setup

**Hamiltonians** (one total-momentum sector, normal ordered, `nbody.sector_H`):
- **A**: H_kin + bare H_νν.
- **B0**: H_eff at ΔE_tol = 0, which is CSY's H^(K).
- **B03**: H_eff at ΔE_tol = 0.3.
- **F**, forward only: H_kin plus the pair terms A_{ij,kl} b†ᵢb†ⱼb_l b_k of H_νν with {mode(i), mode(j)} = {mode(k), mode(l)}.
  - These are the forward and exchange terms of CSY eq:Hfwd1, i.e. eq:Hfull1 restricted to k = i or l = i.
  - `qnu` has no such option. `l4lib.forward_only()` filters `nbody.pair_terms` while `sector_H` runs.
- By construction F ⊂ B0 ⊂ B03 ⊂ A in kept pair matrix elements.

**States.** Slater determinants on a nested mode chain (1,0), (2,1), (1,−1), (3,0), (2,−1), (1,1), (2,0), (1,2).
- Every N ≥ 2 includes modes with |z| ≥ 2. The N = 6–8 sectors are those of l3e.
- Flavor patterns:
  - `ee`: all e;
  - `emu`: e and μ alternating;
  - `coh`: every orbital is (e+μ)/√2.
- All three start at S = log N, with S − S_K = 0.

**Times.** Times are in units of L/2π. The grid has 100 fine steps to t = 0.6/μ, then 400 steps to t = 200. The plateau is the mean over t ∈ [100, 200]. t₅₀ and t₉₀ are the first times the quantity reaches 50% / 90% of the way from its t = 0 value to the plateau. Both are left empty when the total change is below 0.02.

**Observables.**
- One-body entropies, as in CSY and l2c:
  - S = S(ρ⁽¹⁾);
  - S_K, the mode-occupation entropy;
  - S − S_K (CSY S⁽¹⁾ᴬᶠ);
  - S_F, the momentum-traced flavor entropy.
- Flavor populations N_α, the |z|-shell occupations and ⟨Σ|z|⟩. All are stored per time in `parts/`.
- **Mode-bipartition entanglement entropy** between the 5 modes with z_x = 1 (low |z|) and the other 6, with fermionic signs (reordered to A-first JW order).
  - Why this measure: in the forward model each neutrino keeps its momentum, so a mode bipartition is the neutrino (spin-chain) bipartition of the forward literature. It is the direct analogue of the half-system entropy behind the "log N" statement.
  - Under (A) it also counts particle-number fluctuations between the halves.
  - The flavor|momentum bipartition of the first-quantized state was **not** computed. It needs a 3^N × (momentum tuples) matrix, about 10¹¹ entries at N = 8, and it has no forward-model analogue to compare against.
- **Reference values** (per sector):
  - one-body S and mode entropy of Haar-random states in the sector (mean of 2 samples);
  - the same in the forward-reachable space (fixed mode occupations, 3^N states);
  - one-body S of the infinite-temperature sector state (in `l4.json`).
- None of these references includes energy conservation, so they are upper references, not the true equilibrium values.

## Checks

- **Forward = distinguishable spin model** (`check`, N = 2–5). On the 3^N states with one neutrino per chain mode, W†H_F W equals H_spin = Σᵢ h₁(|zᵢ|) + Σ_{i<j} 2μ(1 − cos θᵢⱼ)(1 + Pᵢⱼ) to ≤ 7e-15.
  - H_F does not leave that space (0).
  - The evolved states agree to ≤ 7e-15.
  - This is the standard forward Hamiltonian with the (1 − p̂·q̂) factor of CSY eq:Hfwd1.
- **Conservation laws** (`check`):
  - F never connects different mode-occupation patterns (max hop 0) and conserves Σ|z|.
  - B0 conserves Σ|z| (max |ΔE_kin| per hop ≤ 2e-15).
  - B03 hops change Σ|z| by ≤ 0.2295, the class width of c7a.
  - A hops change it by up to 1.64.
  - F's entries equal B0's on same-pattern pairs (≤ 7e-15). All Hamiltonians are Hermitian to 1e-16.
  - In every run, S_K under F stays at log N for all t.
- **Observables:**
  - γ from the precomputed maps equals `qnu.observables.one_body_rdm_fock` (0 difference).
  - The mode-bipartition entropy equals the spin-model bipartition entropy for random forward-space states (≤ 4e-16).
  - An independent brute-force construction (explicit A-first reordering with permutation signs, no block structure) agrees for random sector states at N = 3, 4 (≤ 5e-16, run ad hoc).
- **Propagation:**
  - Chebyshev vs `expm_multiply`: ≤ 5e-15 per check.
  - `trajcheck`: stored S(t) vs fresh `expm_multiply` at times across the stage boundary and at t = 200 agree to ≤ 1.1e-14 (A, N = 5, μ = 0.3, emu; F, N = 5, μ = 0.05, coh).
  - The norm stays 1 to 1e-12 in every run.
- **Two-beam forward reference** (`spin`):
  - Qutrit flavor, two beams 90° apart with |z| = 1 and 2, beam 1 all e and beam 2 all μ, coupling μ = 1/N.
  - max_t S(beam|beam) = 0.71 / 1.23 / 1.70 / 2.04 / 2.32 at N = 2 / 4 / 6 / 8 / 10, against log N = 0.69 / 1.39 / 1.79 / 2.08 / 2.30.
  - The bound log dim Sym^{N/2}(C³) is 1.10 / 1.79 / 2.30 / 2.71 / 3.04.
  - This reproduces the log N behaviour of the two-beam forward model, which comes from the permutation symmetry within each beam.
- **Plateau convergence (caveat, not a check that passed).**
  - Mean minus earlier mean, [100, 200] vs [50, 100]: for S, median 0.08 and max 0.29 nats (the max is at N = 2, which oscillates). For the mode entropy at N ≥ 6, up to 0.66.
  - The e/μ state is still rising slowly at t = 200 under every Hamiltonian (Fig. (a)). Late-time values are therefore **lower bounds** at the 0.1–0.3 nat level, more for the mode entropy.

## Findings

**1. The full Hamiltonian builds more entanglement than the forward truncation, by a lot for the mode bipartition and modestly for the one-body entropy.**

| μ = 0.3, mean of 3 states | N = 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| S plateau, A | 1.60 | 2.64 | 2.92 | 2.88 | 2.92 | 2.89 | 2.78 |
| S plateau, B03 | 1.62 | 2.36 | 2.56 | 2.58 | 2.44 | 2.50 | 2.70 |
| S plateau, B0 | 1.19 | 2.11 | 2.34 | 2.24 | 2.29 | 2.43 | 2.48 |
| S plateau, F | 1.19 | 1.65 | 2.04 | 2.21 | 2.29 | 2.43 | 2.48 |
| S, Haar in sector | 2.73 | 3.26 | 3.46 | 3.45 | 3.49 | 3.49 | 3.48 |
| mode entropy, A, e/μ | 0.74 | 1.92 | 3.41 | 3.89 | 5.20 | 5.33 | 6.43 |
| mode entropy, F, e/μ | 0.51 | 0.90 | 1.61 | 1.81 | 2.54 | 2.74 | 3.37 |
| Haar in sector / fixed occupations | 2.03 / 0.72 | 2.57 / 0.90 | 3.72 / 1.76 | 4.43 / 2.06 | 5.67 / 2.80 | 6.18 / 3.13 | 6.96 / 3.89 |

- **One-body S.**
  - Under (A) S saturates at 2.8–2.9 nats from N = 4 on (log 33 = 3.50). It cannot grow with N, because ρ⁽¹⁾ lives on 33 orbitals.
  - Under the forward model S_K stays at log N, and S rises toward log 3N.
  - So the excess S_A − S_F shrinks with N: 0.41, 0.99, 0.88, 0.67, 0.63, 0.46, 0.30 nats for N = 2..8 at μ = 0.3.
  - The excess is almost all kinetic. S_K under (A) plateaus at 2.2–2.3, about 95% of log 11. The flavor part S − S_K is 0.5–0.75 under (A) against 0.40–0.65 under F.
  - **On 11 modes the one-body entropy is not a useful probe of N-scaling beyond N ≈ 4.**
- **Mode-bipartition entropy, e/μ state.**
  - (A) reaches 0.86–0.92 of the Haar-random sector value at every N ≥ 4: 6.43 of 6.96 at N = 8. It grows with N like the Haar value, i.e. roughly volume law in the accessible sector.
  - The forward model reaches 0.87–0.91 of the Haar value of its own, smaller space (fixed mode occupations): 3.37 of 3.89 at N = 8.
  - The gap A − F is 2.6–3.1 nats at N = 7–8.
  - **The grid forward model is not log N-limited.** With generic directions, three flavors and mixed initial flavors, F exceeds log N (3.37 vs 2.08 at N = 8) and the two-beam reference (2.04).
  - The log N ceiling is a property of the two-beam (permutation-symmetric) setting, not of forward scattering on a grid.
  - What (A) adds is a larger accessible space (momentum), which it then fills about as well as F fills its own.
- **All-e and (e+μ)/√2 states behave very differently (null / negative result at μ ≥ 0.3).**
  - Their mode entropy under (A) *falls* with N at μ = 0.3: ee 2.29 → 0.87 and coh 2.47 → 1.35 from N = 4 to 8. Under F it stays ≤ 0.82 and falls to 0.06 (ee) and 0.21 (coh).
  - Their flavor part S − S_K also shrinks: ee 0.56 → 0.13 at μ = 0.3, against 0.53 at μ = 0.05.
  - Interpretation, not verified: both are single-flavor states (coh in a rotated flavor basis). The SU(3)-invariant pair term ∝ Π_sym gaps out flavor-nonsymmetric states at large μN (synchronization). The state then stays close to a single-species Fermi sea on 11 modes, and that space is tiny in the chain sectors: 24, 18 and 7 states at N = 6, 7, 8.
  - This is a small-grid filling effect: 8 of 11 orbitals of one flavor are occupied.
  - At μ = 0.05 the effect is weaker (ee mode entropy under (A) 1.6–1.9 at N = 6–8).

**2. Kinetic randomization is fast and set by μ; flavor equilibration is slow and set by the vacuum term.**
- **t₅₀(S_K) under (A)**, median over states:
  - μ = 1.0: 0.06–0.14;
  - μ = 0.3: 0.16–0.44;
  - μ = 0.05: 0.7–1.8.
  - So t₅₀ ≈ (0.05–0.1)/μ, flat to slowly falling in N: at μ = 0.3 it goes 0.26 → 0.20 from N = 4 to 8.
  - t₉₀(S_K) is 0.3–1.5 at μ = 0.3 (21 at N = 8, μ = 0.05, where a slow tail remains).
- **t₅₀(N_e) = 8–12** for every Hamiltonian, μ and N up to 8 (16.6 for (A) at N = 6, μ = 1).
  - The pair interaction is flavor-SU(3) invariant, so total flavor numbers change only through the vacuum term (dm²/2|z| ≈ 0.05–0.5).
  - Late N_e under A and F agrees to ≤ 0.04, consistent with l2d.
- **t₅₀(S − S_K)** is 20–80 at μ = 0.3 and 25–35 at μ = 0.05. Under F it is the same or somewhat longer: at μ = 0.3, N = 3–7, F is 1.1–3x slower (e.g. 38 vs 21 at N = 4); at N = 8 the two are equal (75 vs 77).
  - CSY's "non-forward accelerates flavor evolution" is seen for N ≤ 7 in this one-body measure, but it is not large and not systematic in N.
- **Mode entropy follows the kinetic clock under (A)** (t₅₀ = 0.4–1.3 at μ = 0.3) and the flavor clock under F (t₅₀ = 40–73).
- **Separation.** At μ = 0.3 the kinetic and flavor clocks differ by a factor of 20–75 at every N (60–280 at μ = 1, 5–15 at μ = 0.05).
  - This is a separation of μ against vacuum frequencies. It is not the t_coh ∼ 1/(μN) vs t_inc ∼ 1/(μ√N) separation that CSY discuss.
  - The kinetic time shows at most a weak N dependence over N = 3–8 (0.24 → 0.20), too small and too noisy to fit a power.

**3. (B) sits between, and where depends on μ and the state.**
- **B0 = H^(K)** adds almost nothing to the forward model for these states.
  - For N ≥ 6 its one-body observables equal F's exactly (at N = 5 they differ by up to 0.12 nats) (S_K stays log N). Its on-shell non-forward hops are z_y-reflection pairs among already occupied modes.
  - Its mode entropy is only 0.1–0.5 nats above F's.
  - At N = 3, 4 it does move S_K (to 1.5–1.7).
  - This confirms on the dynamics the c7a census statement (0.17 non-forward partners per state).
- **B03** recovers part of the gap.
  - At μ = 0.05 it is close to (A): S within 0.02–0.11 at N = 6–8, and e/μ mode entropy 5.76 vs 6.12 at N = 8.
  - At μ = 0.3 and 1.0 it is well below (A) at N = 6, 7 (S 2.44 / 2.50 vs 2.92 / 2.89) and closer at N = 8 (2.70 vs 2.78).
  - The kinetic time under B03 is 10–100x longer than under (A) for N ≥ 5 (t₅₀(S_K) 4–22 vs 0.2).
  - Fig. (f): at N = 4–6 the excess of B03 over F is 0.1–0.6 nats, while that of (A) grows with μ (0.28–1.06). This is the expected picture: off-shell hops are suppressed as μ → 0, and (B) is a model of the small-μ limit.

## Caveats

- **Small grid.** On 11 modes with N ≤ 8:
  - the one-body entropy is ceiling-limited;
  - single-flavor states are Pauli-blocked;
  - momentum "thermalization" means filling 11 modes.
  - l2d showed entropies change by 0.2–1.6 nats between the 11-, 20- and 28-mode grids. None of the plateau numbers here is converged in z_max.
- **Three states per N, one chain of modes, one mode bipartition** (z_x = 1 | rest). State dependence is large (Finding 1), so the means over states in Fig. (b), (d) and (f) mix regimes.
- **Plateaus are not fully converged at t = 200.** Late-time values are lower bounds by about 0.1–0.3 nats for S and up to 0.6 nats for the mode entropy at N ≥ 6. The vacuum-driven tail is slow.
- **The Haar references ignore energy conservation**, so the "fraction of Haar" numbers are conservative. An energy-shell (microcanonical) reference, as CSY use, was not computed.
- **t₅₀ is a crude clock.**
  - It is ill-defined for oscillating quantities (N_e overshoots, Fig. (e)) and for small changes (reported as none below 0.02).
  - The early grid resolves 0.006/μ. The late grid has dt ≈ 0.5, so t₅₀ above about 2 is known to ±0.5.
- **The kinetic "randomization" here is coherent hopping in a finite box.** Its rate is the pair-hop rate 2μλ, not a golden-rule collision rate. The CSY plane-wave estimates t_coh ∼ 1/(μN), t_inc ∼ 1/(μ√N) are not tested at these N.
- **What was cut:**
  - μ = 1.0 only for N ≤ 6;
  - no second mode chain;
  - no flavor|momentum bipartition;
  - no 20-mode grid;
  - two Haar samples per reference (the sample spread is not recorded; Haar entropies concentrate, and the deviation is < 0.01 at these dimensions by Page).

## Proposed production runs

1. **Longer times and an energy-shell reference.**
   - Run t to 1000, with the late grid in log-spaced output to keep files small. N = 8 at 1 thread costs about 4–9 h per Hamiltonian at t = 1000; the Chebyshev cost is linear in t.
   - Add a microcanonical (energy-window) one-body S and mode entropy per sector, from a filtered random state (Chebyshev window around ⟨H⟩) instead of eigenvectors.
2. **Grid convergence and less Pauli blocking.**
   - The 20-mode flux grid (the (B) production grid, C10f) at N = 4–6, where sectors are 1e5–1e6. Add N = 7 if one A sector fits (estimate first with `nbody.estimate_sector_bytes`).
   - Same three flavor patterns plus a three-flavor e/μ/τ state, to probe the blocking of Finding 1.
3. **State ensemble.**
   - Run 10–15 random Slater determinants per N, as CSY do (all touching |z| ≥ 2, mixed flavors, several Z sectors). Report distributions of plateau / Haar and of t₅₀, not means of 3.
   - Keep the two-beam spin model as the forward baseline, and add a multi-angle forward spin model at the same N to separate "forward" from "two-beam".
4. **N-scaling of the kinetic clock.** On 11 modes N = 9–10 is the next step (sector of about 7e5–1.2e6; T9c says N ≈ 10 fits a big-memory node).
   - Fit t₅₀(S_K) μ vs N over N = 3–10 and check whether it follows 1/√N (incoherent) or stays flat (single-pair hop).
   - Repeat at μ = 0.1 and 0.3.
5. **(B) calibration.** For each (N, μ), report |S_B03 − S_A| and |S_mode,B03 − S_mode,A| on 20 modes at ΔE_tol 0.3 and 1, to decide the μ range in which the (B) circuits (18–42x cheaper than (A), L3/L3f) answer the L4 question.
6. **Optional:** the flavor|momentum bipartite entropy at N ≤ 5 via S_N-symmetry reduction, as a third measure if the mode bipartition turns out to be partition dependent. Check that dependence first: re-run the mode entropy for 3–4 other balanced bipartitions on the stored states. This is cheap; it needs the state vectors, so add an option to save a few.
