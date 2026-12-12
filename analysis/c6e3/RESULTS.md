# C6e3: per-register synthesis errors in the leak-free collective step

![leak and synthesis error vs steps, eps, error source; required precision](c6e3.png)

*Treatment (A), 11 modes, μ = 0.3, dm21 = 0.3, dm31 = 1.0, t ≤ 6. The circuit is the M1/L2a circuit: ordering kg, C6c preset W (NT), orders 1 and 2. States are Slater determinants with flavor (e+μ)/√2 on orbitals 1, 3 (N = 2) and 1, 2, 3 (N = 3, the m1 state "coh").*
- *(a) Leak ‖(1 − P_A Π_phys)ψ‖ after each step, order 2, δt = 0.2, ε = 1e-5 per gate. Thick lines N = 3, thin lines N = 2. The dashed line is the pairwise product (A), which leaks without any synthesis error.*
- *(b) Leak and synthesis error at t = 6 vs ε. Synthesis error = phase-insensitive distance to the error-free circuit.*
- *(c) Leak per error source.*
- *(d) Per-gate ε for leak(6) = 1e-3, and for synthesis error = Trotter error.*

Directory `analysis/c6e3`. `analysis/c6e` already holds the group-ordering study, so this task gets its own directory.

Code (no library change):
- `model.py`: noise models and the register-product simulator, plus `perturbed_assembly` for the gate-level check;
- `c6e3.py`: runs, written to `c6e3.json`;
- `plot.py`: draws the figure and prints `tables.out`.

## Model and simulation level

**Perturbed gates.** Every single-qutrit gate that needs synthesis is perturbed. These are the non-Clifford, non-T, non-ζ9 gates (`twirl._nonexact`), counted after the `merge_1q` peephole of the cost census. They fall into four components:
- **W**: W and W†;
- **T**: T₁†;
- **U**: the fixed flag rotations U_g;
- **D**: the dt-dependent pair-phase layers.

K, the frames and the antisymmetrizer are kept exact. Their errors are common to (A) and (B).

Per register per step, the counts are:
- order 2: W 2420, T 216, U 166, D 223 (N = 2) or 390 (N = 3); 3025 / 3192 in total;
- order 1: 1540 / 1624 in total.

**Error models** for a gate U = e^{iA}:
- **angle**: U e^{iεξÂ} with ξ ~ N(0,1). This is an over-rotation along the gate's own generator.
- **nearby unitary**: U e^{−iεH} with H random traceless and ‖H‖ = 1, i.e. distance ε. It is used for W and T. Flag-qutrit gates (U, D) always get angle errors.

**Who shares an error:**
- **det**: deterministic compilation. The error is keyed by the gate matrix modulo global phase, so it is the same on every register, point and step.
- **reg**: static per qutrit (calibration). Each wire has its own fixed error.
- **fresh**: a new draw for every gate occurrence.

In det and reg, compile(U†) = compile(U)†.

**Simulation level: register-product, built from the perturbed gates.**
- Each register is the full [flavor] × [81 momentum codes] space, so amplitude on unphysical codes is tracked and counts as leak.
- Local maps come from the gates (`circuit_unitary`):
  - W, T: on the momentum wires;
  - U: conjugated by the exact flag circuit;
  - D: as the diagonal on the N flag wires.

**Gate-level cross-check (verified).** The same perturbed circuit was run through `assembly.ProductSupportSim` (`gate` in `c6e3.json`, ε = 1e-3):
- cases: N = 2 for 3 steps and N = 3 for 1 step; orders 1 and 2; angle and unitary errors (reg sharing), plus angle/det at N = 2;
- the states agree to ≤ 1.3e-12 and the leaks to ≤ 1e-11.

At ε = 0 the model reproduces `trotter_evolve_collective` to 5e-13.

## Findings

All numbers are at t = 6 with ε = 1e-5, reported as leak/ε (linear, see below). N = 2 values are rms over 3 seeds; N = 3 values are from one seed. At N = 2 the seed-to-seed spread is up to 3×.

- **Shared (deterministic) compilation stays leak-free.** With angle errors the leak is ≤ 2.6e-14 at N = 2 and 3. With nearby-unitary errors the leak is 2.4ε, and all of it is amplitude on unphysical codes:
  - it does not grow with the number of steps;
  - the antisymmetry itself is exact.
- **Deterministic compilation is not error-free.** The synthesis error is 80–170ε (order 2), mostly from the pair phases D.
- **Independent per-register errors leak, linearly in ε.** leak/ε is constant to 1% for ε = 1e-6 to 1e-4 and to 11% at 1e-3. It saturates only near ε = 1e-2.

| N | order | δt | static (reg), angle / unitary | fresh, angle / unitary |
|---|---|---|---|---|
| 2 | 2 | 0.2 | 27 / 14 | 284 / 251 |
| 2 | 2 | 0.1 | 27 / 14 | 387 / 379 |
| 3 | 2 | 0.2 | 145 / 147 (max over t: 173) | 346 / 352 |
| 3 | 2 | 0.1 | 513 (max 630) | — |
| 2 | 1 | 0.2 | 543 / 192 | 183 / 181 |
| 3 | 1 | 0.2 | 158 (max 293) | 288 |

- **Fresh errors are a random walk.**
  - Fitted exponent of leak vs steps: 0.43–0.58.
  - Across N and order: leak ≈ 0.65 ε √(total synthesized gates). This is 0.67 at N = 2 and 0.64 at N = 3 (order 2, δt = 0.2).
  - In this model about half of the fresh leak is amplitude on unphysical codes: 146ε of 284ε at N = 2.
- **Static errors are not coherent ∝ steps.** Their leak grows sub-linearly and then turns over.
  - Fitted exponents run from −0.2 to 0.74, mostly 0.4–0.5.
  - At N = 3, order 2, the leak peaks at step 21–22 and falls by 16% by step 30.
  - Halving δt leaves N = 2 unchanged (27). At N = 3 it raises leak(6) 3.5× (145 → 513), because the pair-phase errors (D) are per gate, not per unit time.
- **Order 2 cancels fixed-gate errors; order 1 does not.**
  - In order 1, T₁ errors dominate (N = 2: 544 of 543), because (T₁†)^L ≠ 1 is never undone.
  - In order 2, the backward sweep inverts W, T and U, which cuts the leak to 27 at N = 2.
- **Error sources, order 2 (static, angle):**
  - **N = 2:** T 27, U 4.1, D 0.47, W 0.02.
  - **N = 3:** D 142, T 39, W 10, U 7. Each register pair has its own pair-phase gates, so D becomes the leading term once N ≥ 3.
- **The synthesis error in the state is as large as the leak or larger.**
  - It is 220–560ε for N = 2, 3, order 2, in every non-det model.
  - It is dominated by D: N = 2 D alone 427ε of 422ε; N = 3 250ε of 282ε.
- **Comparison with the pairwise product** (N = 3, order 2, default cycle, no synthesis error):
  - Pairwise (A) leak(6) is 1.1e-2 at δt = 0.2 and 1.1e-4 (max over t 3.0e-4) at δt = 0.1.
  - The twirl's synthesis leak equals it at ε = 7.4e-5 (static) or 3.1e-5 (fresh) at δt = 0.2, and at ε = 2.1e-7 (static; 5.8e-7 against the max) at δt = 0.1.
  - Above these ε, the twirl loses its leak advantage.
  - For reference, (B) at dE_tol = 0.3: 2.2e-5 (δt = 0.2) and 1.4e-6 (δt = 0.1).
  - The pairwise circuit's own synthesis errors are not modelled, so these crossings favour the pairwise product.

## Required synthesis precision (per synthesized gate, order 2, 11 modes, t = 6)

- **Deterministic compilation (same compiled sequence for equal gates on every register):** there is no antisymmetry leak, and the unphysical-code leak is ≤ 2.4ε. The binding requirement is synthesis error ≤ Trotter error:
  - **ε ≲ 3e-4** at δt = 0.2 (Trotter error 0.029–0.033);
  - **ε ≲ 5e-5** at δt = 0.1 (N = 2; Trotter error 0.008).
- **Independent per-register errors, synthesis error ≤ Trotter error:** ε ≲ 1e-4 at δt = 0.2, and ε ≲ 1–3e-5 at δt = 0.1.
- **Independent per-register errors, N = 3, δt = 0.2, using the max over t ≤ 6:**
  - **leak < 1e-2:** ε ≲ 6e-5 (static) or 3e-5 (fresh);
  - **leak < 1e-3:** ε ≲ 6e-6 (static) or 3e-6 (fresh).
- **At δt = 0.1 (static):**
  - leak < 1e-3 needs ε ≲ 1.6e-6;
  - matching the pairwise (A) leak needs ε ≲ 2–6e-7.
- **Fresh errors in general:** ε ≲ target / (0.65 √(total synthesized gates)).

## Not verified / not done

- N = 4 is not run: the full-code register model needs 243⁴ amplitudes.
- N = 3 uses one seed, and has no δt = 0.1 fresh run.
- The FT gate set (its W uses ancillas) is not modelled.
- Off-diagonal (non-angle) errors on the flag-qutrit gates are not modelled.
- Errors in K, the frames and the antisymmetrizer are not modelled.
- Synthesis errors in the pairwise circuit are not modelled.
