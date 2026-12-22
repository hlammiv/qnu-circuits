# L5: emulator runs of the assembled circuits (noiseless, noisy, hardware feasibility)

![l5](l5.png)

*(a)–(c) L5a: exact evolution (lines) against 1e3 sampled shots of the gate-level circuit output (points, 1σ shot error), δt = 0.4, order 2. (d)–(i) L5b: noisy trajectories of the N = 2 (B) circuit (dE_tol = None, i.e. the model-(A) Hamiltonian), state eμ, δt = 0.4, noise = representative current superconducting-qutrit numbers × s. (d) Circuit fidelity with the noiseless circuit. (e), (f) Errors after each mitigation pipeline at s = 1e-3. (g) Fidelity decay per Trotter step, split into gate errors and T1. (h), (i) Steps for which an observable stays within 0.05 (+ 2σ shot noise) of exact.*

## Answer

- **L5a (noiseless).** The shot-sampled gate-level circuits reproduce exact evolution at N = 2 and N = 4, for (A) and (B). At 1e4 shots the flavor fractions agree with exact to ≤ 0.006, which is the shot noise. All remaining deviations are Trotter error at δt = 0.4.
- **L5b (noisy).** One N = 2 Trotter step is 946 two-qutrit gates and 470 μs. The circuit fidelity decays per step as −d ln F/d(step) ≈ (112–133)·s, where s scales current superconducting-qutrit noise. At s = 1 that is **about e^-120 per step**. **T1 decay of the idle register qutrits** accounts for about 80% of it, gate errors for about 20%. A useful run needs about 1000× better hardware:
  - **s ≈ 1e-3** (p₂ ≈ 3e-5, T1 ≈ 60 ms, i.e. T1/t₂q ≈ 1e5): post-selected mode occupations stay within 0.05 + 2σ of exact through t = 6. F(15 steps) = 0.14 and only 11% of shots survive, so the run needs about 10× more shots. The echo works for only about 1 step.
  - **s ≈ 3e-4** (p₂ ≈ 1e-5, T1 ≈ 200 ms): every observable works through t = 6, the echo with DR. F(15) = 0.61.
- **Mitigation.** Post-selection on the physical-code flags does almost all of the work.
  - It acts as an error-detection code: momentum conservation, valid codes, clean ancillas and Pauli exclusion reject most corrupted shots.
  - It cuts the momentum-occupation error from 0.2–0.6 (raw) to 0.03–0.06 at s ≤ 1e-3, down to circuit fidelity ≈ 0.14. The price is acceptance, which roughly tracks F × 0.5 (readout).
  - Decoherence renormalization (DR, Turro et al.) recovers the persistence probability (echo).
  - Readout inversion removes the ~0.015 flavor bias.
  - Zero-noise extrapolation (λ = 1, 2, 3) does not help at these shot counts. It amplifies the shot noise by 2.2× (linear) or 4.4× (Richardson).
- **L5c.** No current qutrit device can run even one step of the smallest useful circuit. The N = 2, 11-mode circuit needs about 1100 entangling gates and about 520 μs for prep + 1 step on 18 qutrits. The qutrit circuit of Turro et al. used 4 entangling gates per two-neutrino step: momentum registers and the leak-free pair term make ours about 240× larger. No hardware was accessed.

## L5a: noiseless shot emulation

Setup:
- 11 modes, μ = 0.3, δm²₂₁ = 0.3, δm²₃₁ = 1, order 2, t ≤ 6.
- Antisymmetrized Slater determinants:
  - N = 2 on (1,−1), (1,1): ee and eμ;
  - N = 4: the L2a states eeee, eeμμ, coherent.
- Each circuit is simulated exactly at the gate level (prep, frames, steps). Then 1e3 and 1e4 shots of the register readout are drawn. Each shot gives the flavor and the mode code of every register. Persistence is drawn as a Bernoulli variable with p = |⟨ψ₀|ψ(t)⟩|².
- Simulators:
  - N = 2: (A) `qnu.assembly` run with `ProductSupportSim`; (B) `qnu.assembly_b` run with the compiled simulator.
  - N = 4: (A) uses the L2a machinery (C9d prep, C6c W with SUM fusion, flavor-split simulator), imported unchanged from `analysis/l2a/l2a.py`.

Circuit against exact (max over t ≤ 6; F(6) = fidelity at t = 6; register and prep leak 0 everywhere):

| N | circuit | δt | max \|Δn_α\| | max \|ΔN_m\| | max \|Δecho\| | F(6) | 1e4 shots: max \|n_α − exact\| |
|---|---|---|---|---|---|---|---|
| 2 | (A) collective | 0.4 / 0.2 | 2.1e-3 / 5.2e-4 | 0.12 / 0.030 | 0.096 / 0.024 | 0.979–0.990 / 0.999 | 0.004–0.006 |
| 2 | (B) dE = None | 0.4 / 0.2 | 2.1e-3 / 5.2e-4 | 0.11 / 0.027 | 0.089 / 0.022 | 0.983–0.992 / 0.999 | 0.003–0.006 |
| 2 | (B) dE = 0.3 | 0.4 / 0.2 | 7e-15 | 4e-16 | 6e-13 | 1.0000 | 0.002–0.006 |
| 4 | (A) collective | 0.4 | 2.1e-3 | 0.082 | 0.054 | 0.966–0.976 | 0.003–0.004 |
| 4 | (B) dE = None | 0.4 / 0.2 | 2.2e-3 / 5.3e-4 | 0.11 / 0.028 | 0.080 / 0.020 | 0.92–0.95 / 0.996 | 0.002–0.004 |
| 4 | (B) dE = 0.3 | 0.4 / 0.2 | 6e-5 / 1.5e-5 | 2.6e-3 / 6.5e-4 | 1.2e-3 / 3e-4 | 1.0000 | 0.002–0.004 |

What the table shows:
- **The shots are consistent with the circuit.** At 1e4 shots the shot means fall within 2σ of the noiseless circuit value in 73–100% of the (t, α) points (median about 93%). The low fractions come from points with n_α ≈ 0, where the sample σ is 0.
- **The flavor fractions are almost Trotter-free; the momentum-exchange signal is not.** Mode occupations and echo oscillate with amplitude ≈ 0.3–0.6 (panel b). At δt = 0.4 they carry Trotter errors up to 0.1 (0.03 at δt = 0.2).
- **(B) with dE_tol = 0.3 is exact at N = 2.** The windowed pair term only couples pair states of equal kinetic energy, so it commutes with K, and the Strang step has no Trotter error. At N = 4 its error is small but not zero.
- At N = 2 the pairwise circuit (one pair term) is the cheapest exact circuit for model (A). The collective (A) step costs 19 227 SUM versus 946.

## L5b: noise model and mitigation

### Noise model (`qnu/noise.py`, opt-in; tests `tests/test_noise.py`)

The emulator uses Monte Carlo trajectories on the sparse-row simulator. The schedule is ASAP: per-wire clocks, gates in program order.

| ingredient | model | current-hardware value (s = 1) | source |
|---|---|---|---|
| two-qutrit gate | Weyl-twirled depolarizing (80 non-identity X^aZ^b), process fidelity 1 − p₂ | p₂ = 2.7e-2, t₂q = 0.58 μs | transmon CZ† gate, process fidelity 97.3(1)% (CZ: 95.2%), 580 ns [Goss et al., Nat. Commun. 13, 7481 (2022), arXiv:2206.07216] |
| one-qutrit gate | depolarizing (8 Weyl), diagonal gates virtual (no error, no time) | p₁ = 1e-3, t₁q = 50 ns | representative transmon-qutrit RB; assumed |
| T1 | amplitude damping \|1⟩→\|0⟩ (T1₁₀) and \|2⟩→\|1⟩ (T1₂₁) on every wire, idle and in gates, quantum-jump unraveling | T1₁₀ = 60 μs, T1₂₁ = 30 μs | typical transmon qutrit; assumed |
| readout | 3×3 confusion, the same on all 18 qutrits | 2–3% assignment error, 6% for \|2⟩→\|1⟩ | representative; assumed |

Context for the "current hardware" values:
- Turro et al. (arXiv:2407.13914) ran their qutrit circuits only on qubit hardware (Quantinuum H1-1, ibm_torino). They give no qutrit noise parameters.
- Trapped-ion qudit processors (Ringbauer et al., Nat. Phys. 18, 1053 (2022); Hrmo et al., Nat. Commun. 14, 2242 (2023)) have long T1 but gates that are 100× slower. The requirement below is on T1/t₂q, so they face the same wall.

Simulation details:
- The noise scale s multiplies p₁ and p₂ and divides both T1 values. Readout is not scaled.
- Checks:
  - the trajectory average matches a dense density-matrix calculation on a 2-qutrit circuit (≤ 0.012 at 4e4 trajectories);
  - without noise the emulator equals `sim_sparse` to 1e-12.
- **Pruning.** The no-jump damping factor spoils the exact cancellations of uncomputation, which leaves a growing tail of tiny rows. Rows with |amp|² < 1e-8 (s ≤ 3e-4) or 1e-7 (s ≥ 1e-3) are dropped after every gate and the trajectory is renormalized.
  - The dropped weight is recorded per trajectory: ≤ 6e-3 wherever F > 0.1, and up to 6e-2 only at F < 0.02.
- **Runs.**
  - 200 trajectories × 10 shots (s ≤ 3e-4, and s = 1e-3 at λ = 1); 100 × 20 elsewhere.
  - Steps 1–15 at δt = 0.4, with the prefix shared and the tail (K/2 + U_PMNS) run at every readout.
  - A run stops when F < 0.005.
  - s = 1 itself was not simulated: by panel (g) its signal is about e^-120 per step, so there is nothing to recover.

### Mitigation (as in Turro et al., adapted to the qutrit code)

- **Post-selection (PS)** on four flags, all from the final readout:
  - shared ancilla block clean;
  - both mode codes valid (11 of 81);
  - total momentum Z conserved;
  - no doubly occupied (flavor, mode) orbital.

  This is the qutrit analogue of Turro's pHS post-selection, which discards the unphysical |11⟩ qubit states.
- **Readout inversion.** The per-register flavor histogram after PS is multiplied by A⁻¹, then clipped and renormalized. For the echo, it is divided by Π_q A[l_q, l_q].
- **Decoherence renormalization (DR)**, Turro et al. eq. (23):
  - The identity circuit is the same gate sequence with every δt-dependent gate set to 1. These are the 289 diagonal phase rotations per 3 steps; all SUMs, W and adder gates stay. It returns ψ₀ exactly when run without noise.
  - The decoherence values are d = 1/3 for n_α, uniform over the 42 post-selectable configurations for N_m, and 0 for the echo.
- **Zero-noise extrapolation (ZNE)**: λ = 1, 2, 3 (s·λ), linear (1, 2) and Richardson (1, 2, 3), on the PS + readout values.

### Results (state eμ; numbers from `l5.json` → `l5b`)

| s | p₂ | T1₁₀ | F, step 1 / 5 / 15 | PS acceptance, step 1 / 5 / 15 | momentum max\|ΔN_m\|, steps ≤ 7: raw / PS / PS+DR | echo error, steps ≤ 7: raw / RO / DR |
|---|---|---|---|---|---|---|
| 1e-4 | 2.7e-6 | 600 ms | 0.98 / 0.94 / 0.82 | 0.52 / 0.55 / 0.47 | 0.18 / 0.029 / 0.028 | 0.44 / 0.070 / 0.048 |
| 3e-4 | 8.1e-6 | 200 ms | 0.95 / 0.87 / 0.61 | 0.53 / 0.48 / 0.36 | 0.22 / 0.033 / 0.030 | 0.49 / 0.14 / 0.051 |
| 1e-3 | 2.7e-5 | 60 ms | 0.83 / 0.54 / 0.14 | 0.46 / 0.32 / 0.11 | 0.34 / 0.055 / 0.048 | 0.59 / 0.35 / 0.12 |
| 3e-3 | 8.1e-5 | 20 ms | 0.69 / 0.20 / < 0.005 | 0.40 / 0.14 / – | 0.53 / 0.085 / 0.17 | 0.73 / 0.62 / 0.17 |
| 1e-2 | 2.7e-4 | 6 ms | 0.24 / < 0.005 | 0.19 / – | 0.86 / 0.26 / 0.23 (4 steps) | 0.85 / 0.85 / 0.63 |

Over all 15 steps at s = 1e-3, the momentum error is 0.57 (raw), 0.099 (PS) and 0.063 (PS + DR). The noiseless-circuit Trotter error in N_m is ≤ 0.05.

**Error budget**, panel (g). The fidelity decay per Trotter step is linear in s:
- −d ln F/d(step) ≈ (112–133)·s in total (`decay_fit.py` -> `decay_fit.json`, the panel (g) fit);
- (67–111)·s from T1 alone;
- (21–29)·s from gate errors alone.

The gate part matches the count: 946·p₂ + (non-virtual 1q)·p₁ ≈ 26·s.

**T1 dominates** because a step lasts 470 μs (810 two-qutrit layers × 0.58 μs). Throughout that time the register trits sit in |1⟩ and |2⟩, while each is touched only a few times. So the requirement is on T1/t₂q, not on T1 alone:
- F ≥ 0.5 after n steps needs about 125·s·n ≤ 0.7;
- n = 5 (t = 2) needs s ≲ 1e-3: p₂ ≲ 3e-5 and T1/t₂q ≳ 1e5;
- n = 15 (t = 6) needs s ≲ 4e-4: p₂ ≲ 1e-5 and T1/t₂q ≳ 3e5.

With PS, the momentum observable tolerates F ≈ 0.1–0.2, so it reaches t = 6 already at s ≈ 1e-3 (panel i).

**Mitigation gains:**
- **PS is the essential step.** Raw mode occupations are wrong by 0.2–0.6 from step 1 at every s, because readout errors and leaked or garbage codes count as occupations. After PS:
  - they are within 0.05 + 2σ of exact for all 15 steps at s ≤ 1e-3, and for 8 steps at s = 3e-3 (panel i, which requires ≥ 100 accepted shots);
  - PS + DR is similar up to s = 1e-3 and worse beyond.
  - Acceptance is ≈ 0.5 even at s → 0, because readout alone rejects about 1 − 0.97¹⁸ of the shots. It then falls with F. The shot cost is therefore about 2/F.
- **DR fixes the echo.**
  - The readout-corrected echo is biased low by the same factor as the identity-circuit echo. Dividing by it brings the error from 0.07–0.14 to ≈ 0.05 at s ≤ 3e-4, for all 15 steps (panel h). At s = 1e-3 it brings 0.35 to 0.12.
  - For N_m, DR adds little on top of PS, and at s ≥ 3e-3 it is unstable once the identity-circuit signal is near d.
- **The flavor fractions are a weak fidelity witness.** For eμ they change slowly: n_τ goes from 0 to 0.28 by t = 6. Their error after PS + readout stays ≤ 0.044 even at s = 1e-3, where F falls to 0.14 (panel e). Readout inversion removes the ≈ 0.015 assignment bias at low s.
- **ZNE is worse than PS + readout here.** The extrapolation weights amplify the 1σ ≈ 0.005–0.02 shot noise by √19 ≈ 4.4× (Richardson 1, 2, 3) or √5 ≈ 2.2× (linear 1, 2). At s = 1e-4 the flavor error is 0.075 (linear) or 0.18 (Richardson), against 0.022 for PS + readout. At s ≥ 3e-3 the λ = 3 runs die before the λ = 1 signal does.

## L5c: hardware feasibility memo (no hardware or cloud access)

Smallest useful circuit: N = 2 on 11 modes, (B) pairwise with dE_tol = None (exact model-(A) Hamiltonian at N = 2), δt = 0.4, a few steps, on 18 qutrits. Census after `merge_1q` (`counts.json`):

| circuit | qutrits | SUM per step | depth₂ per step | duration per step (0.58 μs / 2q) | offset (prep + frames): SUM / duration |
|---|---|---|---|---|---|
| 11 modes, (B) dE = None | 18 | 946 | 810 | 472 μs | 162 / 47 μs |
| 11 modes, (B) dE = 0.3 | 18 | 1114 | 944 | 553 μs | 162 / 47 μs |
| 11 modes, (A) collective | 16 | 19 227 | 9092 | 5.45 ms | 310 / 91 μs |
| 4 modes, (B) | 18 | 292 | 200 | 119 μs | 146 / 44 μs |

- **Verdict: not feasible on current qutrit hardware**, not even 1 step.
  - Prep + 1 step is about 1100 two-qutrit gates and about 520 μs. At p₂ ≈ 3e-2 that is about 30 gate errors, and with T1 ≈ 60 μs about 100-150 decays (t1_jumps.json), per shot.
  - The surviving signal (about e^-120 per step) cannot be recovered by any mitigation: DR and PS need F ≳ 0.1, with shot cost ≈ 2/F.
  - The 4-mode grid (292 SUM per step, 119 μs) relaxes the requirement only by about 3×.
- **What would be needed** for N = 2, 11 modes, with PS mitigation and about 1e4 shots:
  - **Momentum occupations through t = 6:**
    - two-qutrit error p₂ ≲ 3e-5;
    - T1/t₂q ≳ 1e5 (e.g. T1 ≳ 60 ms at 0.58 μs gates);
    - single-qutrit error ≲ 1e-6 on non-virtual gates;
    - readout ≳ 97% per qutrit on all 18 measured qutrits (readout alone halves the acceptance).
  - **Echo with DR, or F ≥ 0.5 at t = 6:** p₂ ≲ 1e-5 and T1/t₂q ≳ 3e5.

  These are 3 orders of magnitude beyond today's qutrit devices: logical-qutrit (fault-tolerant) territory, consistent with the project's FT resource accounting.
- **Comparison with Turro et al.** Their flavor-only qutrit pair circuit uses 4 two-qutrit gates per step. It was demonstrated with qubit encodings on Quantinuum H1-1 and ibm_torino, with circuit depths of tens to about 300 entangling layers. The momentum-resolved, leak-free circuit here is about 240× larger per step.
- **A near-term demonstration would have to drop momentum**, i.e. the 1-mode flavor-only limit, where the pair term is a few gates. That is a different model and not the target here.

## Files and how to run

- `l5.py <section>`, run from the qnu-circuits root. Each section writes one file in `parts/` (not committed); `merge` writes `l5.json`.
  - `a2`, `a4b`, `a4a`: L5a. `a4a` takes about 32 min at 1 thread.
  - `b fam=all|gate|T1 scale=s lam=λ kind=phys|id [traj spt prune nsteps fmin]`: L5b.
  - `counts`: L5c.
  - `merge`: computes the mitigation pipelines (`summarize`).
- `plot.py` draws `l5.png/.pdf`.
- Library code:
  - `qnu/noise.py` (new, opt-in): `NoiseModel`, `TrajectorySim`, `readout_inverse`, `richardson`, `decoherence_renorm`;
  - `tests/test_noise.py`.
- Cost: about 9 CPU-hours (3 threads) for the L5b sweep, dominated by the high-noise runs, where noisy supports reach about 1e6 rows per 100 trajectories.

## T1 decays per shot (`t1_jumps.py`)

`t1_jumps.json` divides the stored mean T1 jump count of prep + 1 step (`l5b/<fam>/<s>/steps[j=1]/mean_jump`) by the noise scale s. T1-only runs: 150 / 133 / 117 / 104 at s = 1e-3 / 3e-3 / 1e-2 / 3e-2 (the ratio falls as excited levels deplete), so about 100-150 decays per shot at s = 1.
