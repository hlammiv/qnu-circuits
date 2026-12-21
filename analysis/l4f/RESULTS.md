# L4f: flavor | momentum entanglement, random states at four μ and N = 4–7, (B) at N = 8

![l4f](l4f.png)

*Exact evolution to t = 1000 on the 11-mode flux grid, dm21 = 0.3, dm31 = 1.0, PDG-like angles (as l4 / l4x). "Late" means the mean over t ∈ [500, 1000]. S_FK is the flavor | momentum entanglement entropy of the first-quantized state. S_mode is the l4 fermionic mode-bipartition entropy (cut x1). "Shell" is the l4x energy-shell reference (Gaussian window σ = 0.1 at the state's energy, 2 samples). For F the shell is taken in the forward space.*
- *(a) S_FK(t), N = 8, μ = 0.3. Solid: e/μ; dashed: all e. Lines: Haar in the sector, N log 3 (the ceiling), and the (A) energy shell for e/μ.*
- *(b) Late S_FK minus its t = 0 value vs N. Solid: e/μ; dashed: all e. Dotted: the room left below Haar.*
- *(c) Late S_FK / energy shell vs N for e/μ (solid), e/μ/τ (dash-dot) and all e (dashed).*
- *(a′) Part 1: 12 random mixed-flavor Slater states per (N, μ), N = 4–7, late S_mode / shell vs μ (median and range; markers by N, slightly offset in μ). Filled: (A); open: F. The F, N = 4, μ = 1 range runs off-scale to 8.1 (forward shell collapses, see Part 1).*
- *(b′) Part 1: S_mode / shell vs tμ for the 12 random states under (A), N = 7. Line: median; band: range.*
- *(c′) Part 2: N = 8 chain states. Bars: late S_mode / own shell. Ticks: the same over t ∈ [100, 200].*

## Answer first

- **S_FK is generated only by the vacuum term (part 3, structural result).**
  - H_kin and H_νν commute with flavor U(3), so on each Schur–Weyl block S_λ(flavor) ⊗ S_λ′(momentum) they act as 1 ⊗ (something). They cannot change ρ_F.
  - With dm² = 0, S_FK and the irrep weights p_λ stay at their t = 0 values to 1e-14 under (A), (B) and F (`check_frozen.json`). With the vacuum term on, S_FK moves by up to 1.6 nats by t = 30.
  - Consequences:
    - **S_FK runs on the flavor clock**, not the kinetic one. t₅₀(S_FK) is 12–40 for e/μ under (A), N = 2–8, against t₅₀(S_K) ≈ 0.2.
    - **Forward and non-forward differ only through how they let the vacuum term act.** At N = 8, e/μ, late S_FK is 8.43 (A), 8.30 (B03), 7.30 (B0) and 6.90 (F), with Haar 8.69 and ceiling N log 3 = 8.79.
- **Mixed-flavor states fill the flavor | momentum bipartition under (A) (part 3).**
  - e/μ and e/μ/τ reach 0.98–1.03 of the (A) energy shell at N = 3–8 (1.00 / 1.01 at N = 8).
  - Under F, e/μ stays at 0.84–0.88 of its forward-space Haar value for N ≥ 5. e/μ/τ under F is at 0.90–1.13.
  - The (A) − F gap for e/μ grows with N: 0.6 nats at N = 3, 1.5 at N = 6, 1.5 at N = 8.
- **Single-flavor states stay nearly unentangled across flavor | momentum (part 3).**
  - All e and (e+μ)/√2 start at S_FK = 0 (they sit entirely in the symmetric irrep λ = (N)). Under F and B0 (N ≥ 5) and B03 (N = 6, 7) they stay at ≤ 0.6 nats; the exception is B03 (e+μ)/√2 at N = 8 (1.56).
  - Under (A) they reach 1.25–2.3 nats at N = 4–7, falling to 0.9 / 1.5 at N = 8. The fraction of the shell falls from 0.47 to 0.10 (all e, N = 4 → 8). This is the l4x Pauli-blocking / flavor-symmetric bottleneck again, now in a measure that only the vacuum term can move.
- **Random mixed-flavor states thermalize at every μ for N ≥ 5 (part 1, N = 4–7, 12 states per (N, μ), t = 1000).**
  - (A): late S_mode / shell has median 0.93–1.00 at N = 5–7 over μ = 0.05–1.0. At N = 7 it is flat in μ (0.95–0.97) with the tightest spread (0.92–1.00).
  - N = 4 is the exception at small μ: 0.87 at μ = 0.05 and 0.91 at μ = 0.1 (0.75 / 0.86 of Haar). Its drift there is only 0.02 nats, so it has converged below the shell. This is a small-N effect, not slow dynamics.
  - Small μ is slower. The S_mode drift from [100, 200] to [500, 1000] is median 0.10–0.14 nats at μ = 0.05 for N = 5–7, against 0.02–0.10 at μ ≥ 0.1.
  - F: 0.95–1.00 of its forward-space shell at μ ≤ 0.3 for every N, and 0.94–0.95 of forward Haar at N = 5–7 for every μ. At μ = 1, small N, the forward shell is unreliable for S_mode as well (N = 4 median 1.32).
  - The approach collapses in tμ until tμ ≈ 1 (Fig. b′, N = 7); after that the vacuum-driven tail sets the pace.
  - S_FK: use Haar as the reference. Late S_FK / Haar is flat in μ: (A) 0.78–0.88 at N = 4, 0.89–0.91 at N = 5 and 0.95–0.96 at N = 6, 7; F 0.95–0.98. Against the shell, the ratio climbs to 1.64 (A) and 2.39 (F) at N = 4, μ = 1, which is the reference artifact.
- **(B) at N = 8 (part 2).**
  - **B03 recovers most of (A)** for mixed-flavor states: late S_mode is 5.99 vs 6.68 for e/μ and 6.09 vs 6.78 for e/μ/τ. That is 0.86–0.87 of Haar (0.91–0.92 of its own shell), against 0.96–0.97 for (A). One-body S is within 0.1 of (A).
  - **B0 is the forward model plus a little.** Its one-body observables equal F's exactly (S = 3.17, S_K = log 8 = 2.08). Its S_mode is 0.4–0.5 nats above F's for e/μ and e/μ/τ and identical to F's for the single-flavor states.
  - Single-flavor states: B03 and B0 are far below (A) (all e: 0.56 / 0.41 vs 1.48).
  - This extends the l4 statement "(B) close to (A) only at small μ" to N = 8: at μ = 0.3 the B03 gap is 0.7 nats for mixed-flavor states and 0.9 for all e.

## Scripts and runs

From the `qnu-circuits` root; there is no change to `qnu/`. The scripts reuse `../l4x/l4x.py`, `../l4x/l4xlib.py` and, through them, `../l4/l4lib.py`.
- `l4flib.py`: the flavor | momentum entropy.
  - `Schur(N)`: a real orthogonal Schur–Weyl basis of (C³)^⊗N. It is built from the Young-symmetrizer image of one tableau, transported by the permutations of the standard tableaux and orthonormalized in the Specht factor.
  - `FKMap(S)`: Fock sector → first-quantized columns Ψ(·, m) for each sorted momentum tuple m (506 columns at N = 8).
  - `fk_entropy`: S_FK and its decomposition (below).
  - `fk_entropy_bruteforce`: SVD of `qnu.nbody.first_quantized_isometry`, for checks.
- `l4f.py run <H> <N> <mu> <tmax> <kind> [--shell]`: the l4x observables (S, S_K, S_F, N_α, S_mode for the five l4x cuts) on the l4x time grid, plus S_FK.
  - S_FK is recorded every 10th early step, every 2 to t = 20 and every 10 after that (118 points at t = 1000).
  - The Haar and energy-shell references also get S_FK.
  - `merge` writes `l4f.json` and `merge.out`; `tables.py` writes `tables.out`; `plot.py` draws `l4f.png/.pdf`.
- `check_fk.py`: `check` (vs brute force), `frozen` (dm² = 0), `cost N`.
- `jobs.txt`: the planned queue, run as 3 single-thread jobs at a time. What ran:
  - chain states (ee, emu, coh, emt), μ = 0.3, t = 1000, N = 2–8, for A, B03, B0 and F (28 runs, all with the shell);
  - random states (l4x set `rand:1:k`, k = 0–2, 4 states each), N = 4–7, t = 1000, μ ∈ {0.05, 0.1, 0.3, 1.0}, (A) and F, all with the shell (96 runs).
  - The first queue was stopped externally after the N = 6 random runs, with two F sectors at μ = 0.05 missing. A second pass (L4f2, the last block of `jobs.txt`) ran those two, N = 4, 5, and N = 7 for (A) and F at all four μ (74 runs, all finished).
- **Cost** on the shared machine (load 15–22 during the N = 8 runs), 1 thread per job:
  - N = 8, four states, t = 1000, with shell: A 4.7 h, B03 3.6 h, F 2.4 h, B0 about 2.6 h.
  - N = 7: A 51 min (chain). N = 7 random (load 6–7): A 3–36 min, F 2–18 min per job; N ≤ 6 random: 1–10 min per job.
  - S_FK itself is cheap: Schur basis 4 s and about 2 s per state per time at N = 8 (7–8% of each run; ≤ 1.5 GB per job).

## Setup

**Bipartition.**
- N identical fermions live in ∧^N(C³_flavor ⊗ C^M_momentum) ⊂ (C³)^⊗N ⊗ (C^M)^⊗N, and S_FK is the entropy of ρ_F = Tr_momentum |Ψ⟩⟨Ψ|.
- By Schur–Weyl duality ∧^N(F ⊗ K) = ⊕_λ S_λ(F) ⊗ S_λ′(K), with λ ⊢ N having ≤ 3 rows. Each block carries a maximally entangled pair of Specht factors of dimension d_λ. Hence:
  - S_FK = H({p_λ}) + Σ p_λ log d_λ + Σ p_λ S(ρ_λ).
  - These are, in order, the irrep-mixing part, the "statistics" part and the in-irrep (genuine flavor–momentum correlation) part.
- A Slater determinant of N product orbitals on distinct modes has S_FK = log multinomial(N; n_e, n_μ, n_τ), for example log 70 = 4.25 for e/μ at N = 8 and 0 for all e. This is why mixed-flavor states start high.
- The ceiling is N log 3. Haar-random sector states give 0.90–0.99 of it for N ≥ 3 (8.69 of 8.79 at N = 8).
- No forward-model analogue: in F, S_FK is the entropy of the S_N-twirl of the distinguishable spin state. It is not a spin-chain bipartition.

**Why the l4 notes called it too expensive.** The flavor × momentum-tuple matrix is 3^N × 11^N. Here only the 506 sorted momentum tuples of the sector are kept (N = 8). The S_N symmetry is removed with the Schur basis, so no N! sum or 10¹¹-entry matrix is formed.

## Checks

- **Against brute force:** the fast S_FK equals the SVD of the explicit first-quantized state (`qnu.nbody.first_quantized_isometry`) to ≤ 1.1e-14. This holds at N = 2, 3, 4 for chain and random Slater states at t = 0 and t = 3 under (A), and for Haar states (36 cases, `parts/check_fk.json`).
  - The one-body γ from the first-quantized state equals `l4xlib.Obs.gamma` to 8e-16, so the sign conventions agree.
  - The Schur basis is orthogonal to 5e-13 at N = 8.
- **Closed forms:** at t = 0 every chain Slater state gives log multinomial exactly (e/μ: log C(N, N/2); e/μ/τ: log 560 = 6.33 at N = 8; all e and (e+μ)/√2: 0).
- **Frozen without the vacuum term** (`check_frozen.json`):
  - dm² = 0, N = 4, 5, A / B03 / F, t = 3 and 30: |ΔS_FK| ≤ 1e-14 and max |Δp_λ| ≤ 1.5e-14.
  - With dm² on, ΔS_FK is 0.07–1.6.
- **Consistency with l4 / l4x (same grid, states and step schedule):**
  - (A) e/μ at N = 8 gives S_mode 6.43 over [100, 200] and 6.68 over [500, 1000], the same as l4 and l4x.
  - F's one-body S stays at log N in S_K.
  - B0 equals F in every one-body quantity for N ≥ 6 (not at N = 5; l4.json).
  - The norm deviation is ≤ 1.1e-12 in every run (`merge.out`).

## Findings

### Part 3: S_FK vs N, t and Hamiltonian (μ = 0.3)

| e/μ | N = 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| S_FK(t = 0) = log C(N, N/2) | 0.69 | 1.10 | 1.79 | 2.30 | 3.00 | 3.56 | 4.25 |
| (A) late | 0.82 | 2.16 | 3.77 | 4.78 | 6.06 | 7.03 | 8.43 |
| B03 late | 0.88 | 2.03 | 3.57 | 4.56 | 5.64 | 6.52 | 8.30 |
| B0 late | 0.65 | 1.87 | 3.10 | 3.85 | 4.64 | 5.92 | 7.30 |
| F late | 0.65 | 1.54 | 2.58 | 3.54 | 4.55 | 5.71 | 6.90 |
| (A) / shell | 0.77 | 1.01 | 1.03 | 0.99 | 0.99 | 0.98 | 1.00 |
| F / Haar_fwd | 1.02 | 0.96 | 0.96 | 0.88 | 0.85 | 0.84 | 0.85 |
| Haar sector / Haar_fwd | 1.63 / 0.63 | 2.98 / 1.61 | 4.24 / 2.70 | 5.38 / 4.01 | 6.52 / 5.38 | 7.62 / 6.77 | 8.69 / 8.14 |
| t₅₀(S_FK), (A) / F | 12 / – | 14 / 14 | 18 / 8 | 20 / 10 | 30 / 12 | 30 / 16 | 40 / 30 |

| all e, late S_FK | N = 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| (A) | 0.64 | 1.44 | 1.71 | 1.40 | 1.46 | 1.25 | 0.88 |
| B03 | 0.71 | 1.10 | 1.33 | 0.82 | 0.18 | 0.19 | 0.24 |
| B0 / F (equal where one value) | 0.25 | 0.93 / 0.11 | 0.65 / 0.30 | 0.27 | 0.14 | 0.16 | 0.07 |
| (A) / shell | 0.55 | 0.71 | 0.47 | 0.29 | 0.23 | 0.17 | 0.10 |

- **Decomposition at N = 8** (late; H(p_λ) / statistics / in-irrep):
  - e/μ: t = 0 gives 1.34 / 2.91 / 0. Late values: (A) 1.97 / 3.70 / 2.76, B03 2.01 / 3.59 / 2.70, B0 1.92 / 3.28 / 2.10, F 1.86 / 3.20 / 1.84. The (A) shell gives 1.84 / 3.84 / 2.76.
  - So all three parts grow. The in-irrep part is what separates (A) and B03 (2.7–2.8, at the shell value) from B0 and F (1.8–2.1).
  - All e under (A): 0.29 / 0.14 / 0.45, against a shell value of 1.88 / 3.74 / 2.96. The state barely leaves λ = (N).
- **Time scale:** t₅₀(S_FK) under (A) grows with N for e/μ (12 → 40) and much more for single-flavor states (all e 10 → 100). The resolution is ±1 below t = 20 and ±5 above.
  - Under F and B, single-flavor states saturate early (t₅₀ ≈ 1.4–4) at a tiny value. That is a small fast wiggle, not thermalization.
- **(e+μ)/√2** behaves like all e (S_FK ≤ 2.3 under (A), ≤ 0.6 under F). B03 at N = 8 is an exception at 1.56, above (A)'s 1.45, from a slow late rise.

### Part 1: random mixed-flavor states, N = 4–7, t = 1000

Median [min, max] over 12 states per cell (`tables.out` has every table).

| (A): late S_mode / shell | N = 4 | 5 | 6 | 7 |
|---|---|---|---|---|
| μ = 0.05 | 0.87 [0.63, 1.05] | 0.93 [0.79, 0.96] | 0.97 [0.84, 1.00] | 0.95 [0.92, 1.00] |
| 0.1 | 0.91 [0.81, 1.00] | 0.96 [0.86, 0.99] | 0.98 [0.90, 1.02] | 0.96 [0.92, 1.00] |
| 0.3 | 0.97 [0.86, 1.00] | 0.98 [0.91, 0.99] | 0.99 [0.91, 1.01] | 0.97 [0.92, 1.00] |
| 1.0 | 1.03 [0.94, 1.19] | 1.00 [0.94, 1.02] | 0.99 [0.91, 1.02] | 0.97 [0.92, 1.00] |

| F: late S_mode / forward shell | N = 4 | 5 | 6 | 7 |
|---|---|---|---|---|
| μ = 0.05 | 0.95 [0.74, 1.09] | 0.97 [0.85, 1.00] | 0.97 [0.95, 1.03] | 0.96 [0.87, 1.01] |
| 0.1 | 0.95 [0.80, 1.06] | 0.97 [0.81, 1.00] | 0.96 [0.91, 1.02] | 0.96 [0.88, 1.00] |
| 0.3 | 1.00 [0.84, 1.20] | 0.99 [0.81, 1.05] | 0.98 [0.87, 1.04] | 0.96 [0.88, 1.01] |
| 1.0 | 1.32 [0.76, 8.06] | 1.07 [0.89, 1.32] | 1.00 [0.89, 1.20] | 0.98 [0.93, 1.06] |

| median over 12 states | N = 4 | 5 | 6 | 7 |
|---|---|---|---|---|
| (A) S_mode / Haar, μ = 0.05 → 1.0 | 0.75 → 0.93 | 0.86 → 0.95 | 0.93 → 0.97 | 0.94 → 0.96 |
| F S_mode / forward Haar, all μ | 0.89–0.93 | 0.93–0.94 | 0.94–0.95 | 0.94 |
| (A) S_mode drift (nats), μ = 0.05 / 0.1 / 0.3 / 1.0 | 0.02 / 0.02 / 0.02 / 0.03 | 0.10 / 0.03 / 0.07 / 0.08 | 0.14 / 0.05 / 0.05 / 0.08 | 0.11 / 0.04 / 0.07 / 0.10 |
| F S_mode drift (nats), all μ | 0.00–0.05 | 0.03–0.07 | 0.01–0.05 | 0.02–0.04 |
| (A) S_FK / Haar, all μ | 0.78–0.88 | 0.89–0.91 | 0.95–0.96 | 0.95 |
| F S_FK / forward Haar, all μ | 0.98 | 0.95–0.96 | 0.97–0.98 | 0.97–0.98 |
| (A) S_FK / shell, μ = 0.05 → 1.0 | 0.91 → 1.64 | 0.93 → 1.34 | 0.97 → 1.11 | 0.96 → 1.05 |
| (A) S_FK drift (nats), μ = 0.05 → 1.0 | 0.02 → 0.06 | 0.08 → 0.13 | 0.08 → 0.17 | 0.07 → 0.21 |

Drift is late minus the [100, 200] mean.

- The l4x result (median 0.96–0.97 of the shell at t = 200, μ = 0.3) holds to t = 1000 at μ = 0.05–1.0 and N = 5–7. Thermalization of mixed-flavor states is not specific to μ = 0.3 or to N = 6.
- **N = 4 at small μ falls short and stays short.** The median is 0.87 of the shell at μ = 0.05, with one state at 0.63, and the drift is ~0.02 nats. It looks like a finite-size limit of the small 4-particle sector, not slow dynamics. By N = 5 the shortfall is 0.93, and by N = 6, 7 it is gone.
- **The spread shrinks with N.** At N = 7 every (A) state is within 0.92–1.00 of the shell at every μ, and the median does not depend on μ (0.95–0.97). At N = 6 the lowest states (0.84 at μ = 0.05) are the same two states at every μ (r1_0 and r2_1), and their ratio rises with μ (0.84 → 0.91).
- **Small μ is slower.** At μ = 0.05 the S_mode drift past t = 200 is 0.10–0.14 nats for N = 5–7, against 0.03–0.10 at μ ≥ 0.1. Under F the drift is ≤ 0.07 at every μ and N.
- **S_FK / shell > 1 at large μ is a reference artifact, not over-thermalization.**
  - At large μ the narrow window (σ = 0.1) picks few eigenstates of the pair term inside each λ block, and the pair term acts on momentum only. So the shell's in-irrep S_FK collapses. At N = 6 the median shell value goes 2.57 → 1.90 from μ = 0.05 to 1.0, and 1.60 → 0.13 for the forward shell, while the evolved states keep 2.4–2.5.
  - The artifact is worse at small N (fewer eigenstates in the window): (A) S_FK / shell is 1.64 at N = 4, 1.34 at N = 5, 1.11 at N = 6 and 1.05 at N = 7 (μ = 1). Under F it is 1.35–2.39 at μ = 1.
  - At N = 4, 5 and μ = 1 the forward shell is unreliable for S_mode under F as well (median 1.32 and 1.07; one N = 4 state at 8.1).
  - Against Haar, late S_FK is flat in μ at every N (table). Haar is the bound to quote for S_FK at μ ≳ 0.3, and for F at small N.

### Part 2: (B) at N = 8, μ = 0.3, t = 1000

| state | H | S | S_mode, [100, 200] → late | / Haar | / own shell | S_FK |
|---|---|---|---|---|---|---|
| e/μ | A | 3.44 | 6.43 → 6.68 | 0.96 | 0.99 | 8.43 |
| | B03 | 3.34 | 5.76 → 5.99 | 0.86 | 0.91 | 8.30 |
| | B0 | 3.17 | 3.82 → 3.98 | 0.57 | 0.62 | 7.30 |
| | F | 3.17 | 3.37 → 3.51 | 0.90 (fwd) | 0.93 | 6.90 |
| e/μ/τ | A | 3.45 | 6.75 → 6.78 | 0.97 | 1.00 | 8.54 |
| | B03 | 3.35 | 6.03 → 6.09 | 0.87 | 0.92 | 8.48 |
| | B0 | 3.18 | 4.05 → 4.10 | 0.59 | 0.63 | 8.03 |
| | F | 3.18 | 3.68 → 3.73 | 0.96 (fwd) | 0.98 | 8.03 |
| (e+μ)/√2 | A / B03 / B0 = F | 2.96 / 2.96 / 2.68 | late 2.35 / 2.12 / 1.08 | 0.34 / 0.30 / 0.15 | – | 1.45 / 1.56 / 0.16 |
| all e | A / B03 / B0 = F | 2.70 / 2.35 / 2.30 | late 1.48 / 0.56 / 0.41 | 0.21 / 0.08 / 0.06 | – | 0.88 / 0.24 / 0.07 |

- S_K: (A) 2.35, B03 2.25, B0 = F = log 8 = 2.08 (B0 hops do not change the mode occupations at N = 8, as at N = 5–7 in l4).
- B03 mixed-flavor states have converged by t ≈ 200 (drift ≤ 0.23 nats). Single-flavor states are still rising at t = 1000 under every H, as in l4x.
- B0's "own shell" uses the full sector, but B0 conserves Σ|z|. So 0.62 understates how well B0 fills what it can reach; the l4x caveat applies.

## Caveats

- **Grid.** 11 modes only. Single-flavor results are Pauli-blocked as in l4x, and N = 8 fills 8 of 11 orbitals of one flavor.
- **Part 1** has 12 states per (N, μ) from one random set (`rand:1`). N = 8 random states were not run.
- **Energy shell.** 2 samples, σ = 0.1. It respects N, Z and E but not the extra conservation laws: flavor SU(3) up to the vacuum term, Σ|z| for B0, and the forward space only for F.
  - For S_FK the shell is unreliable at μ ≥ 0.3 under F and at μ = 1 under (A), and more so at small N (see Part 1). For S_mode under F it is unreliable at N = 4, 5, μ = 1. Use Haar as the bound there.
  - The F rows in Fig. (c) use the forward shell and are affected the same way at N = 3–5.
- **S_FK includes the statistics part.** Σ p_λ log d_λ (3.2–3.8 nats at N = 8) is not "physical" entanglement in the sense of mode entanglement. The in-irrep part is the cleaner measure of genuine flavor–momentum correlation, and it is stored separately (`fk_*` keys `H`, `stat`, `inn`).
- **t₅₀(S_FK)** comes from a grid of 2 (t ≤ 20) and 10 (t > 20), and is coarse.
- **One μ (0.3) for the chain S_FK scan.** μ-dependence of S_FK comes only from the random states (N = 4–7).
