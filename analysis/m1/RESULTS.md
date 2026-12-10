# M1: assembled leak-free Trotter circuit for (A), N = 3 on 11 modes (L1 + L2)

Code:
- `qnu/assembly.py`: the assembly, the fast exact simulator `ProductSupportSim`, and the censuses;
- `qnu/antisym.py` (additions only): `antisymmetrizer3`, `verify_antisym3`.

Tests: `tests/test_assembly.py`.

Scripts, run from the qnu-circuits root, one at a time:
- `antisym3.py`: the antisymmetrizer on all triples, three gate levels;
- `costs.py`: the L1 inventory, written to `costs.json`, `costs.csv` and `costs.out` (≈ 15 min);
- `validate.py`: L2, written to `validate.json`, `series.csv` and `exact.csv`;
- `plot.py`: draws the figure.

## L1: the circuit

Time order:
- **prep**: the N = 3 antisymmetrizer on a sorted basis triple, plus an optional fixed flavor gate per register;
- **frame_in**: U_PMNS† per register, then D_h† per register;
- **steps**;
- **frame_out**: D_h, then U_PMNS.

The two step orders:
- **Order 1:** each step is [K(dt), (T₁† W X(dt) W†)^28].
- **Order 2 (palindromic):** the circuit is K(dt/2), body, K(dt), body, …, K(dt/2).
  - The body is 27 forward points at dt/2, one merged middle point, and 27 backward points. The backward points are the inverse of the forward point at −dt/2.
  - At the junction, T₁†T₁, WW† and flags†·flags cancel, and the two D3 layers merge into one at dt. A second-order step therefore has **55 = 2L − 1 points**.
  - It equals the classical palindromic collective product.

K is the C2 mass-basis kinetic diagonal (design `walk`) on each register. Width: **24 qutrits** (3 × [5 register + 3 pool]). The antisymmetrizer reuses pool ancillas.

Counts per step and in total, measured on the built circuits. The settings:
- 11 modes, N = 3;
- census = `twirl.census` after `merge_1q`, which is the C5/C6 cost model.

Totals are measured for n = 1, 2, 3. They are exactly a + b·n for every metric (`costs.out`).

| target | order | per step: SUM | depth₂ | T | T-depth | units_ii | dt-dep. rot | offset (prep + frames): SUM | T |
|---|---|---|---|---|---|---|---|---|---|
| NT | 1 | 15075 | 5135 | — | — | — | 588 + 51 kin | 630 | — |
| NT | 2 | 29592 | 10094 | — | — | — | 1170 + 51 kin | 669 | — |
| FT | 1 | 32547 | 10119 | 26712 | 8624 | 9150 | 588 + 51 kin | 1935 | 1125 |
| FT | 2 | 63912 | 19884 | 52470 | 16940 | 17916 | 1170 + 51 kin | 1974 | 1125 |

How to read the table:
- The NT order-1 step is the C6 interaction (15036 SUM, identical to `analysis/c6`) plus 3 × 13 kinetic SUM.
- The FT T per step, 26712, equals C6.
- "dt-dep. rot" lists the pair-phase rotations (label `rot:`) plus the 51 kinetic walk diagonals (3 × 17 general diagonals), whose angles are also linear in dt.
- The offset consists of:
  - the antisymmetrizer: NT 408 SUM; FT 1125 T, one ζ9-class diag(1, −1, 1) and one rotation;
  - two frames of 111 SUM each (D_h walk, 37 SUM per register) with 108 general diagonals and 3 PMNS products.
- The kinetic layer in FT uses the walk (51 general diagonals per K). The C2 `flags` alternative (1002 T + 18 single-angle rotations per register) needs 5 ancillas per register and would not fit the 3-qutrit pool. It is not assembled.

Pairwise comparison, NT SUM per step from C5 (920 per pair term):
- order 1: 3 × 920 + 39 = 2799 SUM, so the collective step costs 5.39× as much;
- order 2: 5 × 920 + 39 = 4639 SUM, a ratio of 6.38×.

## N = 3 antisymmetrizer (C9d for N = 3)

The bubble network CAS(1,2), CAS(2,3), CAS(1,2) runs backwards on the sorted input, and its comparator record is prepared directly. The record of the six orderings is a product state:
- sign qutrit (|0⟩−|1⟩)/√2: `MINUS_PREP`, the only rotation;
- insertion qutrit (|0⟩−|1⟩+|2⟩)/√3: F, then diag(1, −1, 1), both exact Clifford+T.

Each controlled swap is erased by the comparator immediately after it. Cost: 81L + 3 = **408 SUM** (depth 189) native; **1125 T** (T-depth 630) in Clifford+P9; 3 ancillas.

**Exactly verified:** all C(33, 3) = 5456 sorted orbital triples on the 11-mode grid (every flavor combination), against (1/√6) Σ sgn(π)|π(abc)⟩. The global phase is included and the ancillas return clean. Max error by gate level:
- composite: 6e-17;
- native: 1.4e-14;
- p9: 5.8e-14.

The leak is 0 at every level. `antisym3.py` reproduces it.

## L2: validation

Setup:
- μ = 0.3, dm21 = 0.3, dm31 = 1.0, PDG angles and δ_CP = 195°;
- t ∈ [0, 6];
- three Slater determinants on the modes (1,−1), (1,0), (1,1): e e e, e e μ, and all three orbitals (e+μ)/√2. All three lie in sector Z = (3, 0), dim 73.

The exact dynamics is nontrivial in this window:
- in e e μ, N_μ falls from 1 to 0.45;
- the echo falls to ≈ 0.05;
- μ = 0.3 versus μ = 0 changes N_α by up to ≈ 0.04–0.1 and the echo by O(1) (scratch exploration; `exact.csv` holds both).

Checks completed:
- **Map:** the Fock-sector evolution mapped by `first_quantized_isometry` equals the first-quantized evolution.
  - 4-mode grid: all 16 sectors (220 states), 4.6e-15.
  - 11 modes: the three initial states, against expm_multiply on 35937 dims, 2.7e-15.
- **Simulator:** the plain gate-by-gate sparse simulation of the full 24-qutrit, one-step circuit matches `ProductSupportSim`:
  - order 1 (40523 ops): 4.5e-13;
  - order 2 (78302 ops): 1.5e-13.
- **FT circuit:** matches the NT circuit (2 steps, 3 states) to 2.2e-12 (order 1) and 4.2e-12 (order 2), with zero register leak.
- **Runs, circuit against exact at t = 6** (`validate_main.out`; figure `m1_validation.png`):

  | order | dt | err_A (e e e, e e μ, coh) | fidelity | max leak out of A | vs classical collective |
  |---|---|---|---|---|---|
  | 1 | 0.2 | 0.58, 0.48, 0.59 | 0.85, 0.83, 0.84 | 7.5e-15 | 1.7e-12 |
  | 1 | 0.1 | 0.32, 0.26, 0.32 | 0.96, 0.95, 0.96 | 1.9e-14 | 3.7e-12 |
  | 1 | 0.05 | 0.16, 0.13, 0.16 | 0.990, 0.988, 0.989 | 1.3e-14 | 8.0e-12 |
  | 1 | 0.025 | 0.082, 0.067, 0.083 | 0.9974, 0.9969, 0.9974 | 5.0e-14 | 1.5e-11 |
  | 2 | 0.4 | 0.17, 0.12, 0.16 | 0.985, 0.988, 0.985 | 9.4e-15 | 1.8e-12 |
  | 2 | 0.2 | 0.041, 0.030, 0.039 | 0.9992 | 1.6e-14 | 3.6e-12 |
  | 2 | 0.1 | 0.0101, 0.0074, 0.0096 | 0.99995 | 1.9e-14 | 7.5e-12 |
  | 2 | 0.05 | 0.0025, 0.0018, 0.0024 | 0.999997 | 3.3e-14 | 1.5e-11 |

  Register leak is 0 in every run. Fitted slopes of log err_A vs log dt: 0.94–0.96 (order 1), 2.02 (order 2).

Pairwise (leaky) product, classical only (no pairwise circuit was assembled for N = 3). Max over the three states, t = 6:

| order | collective dt | collective err_A | pairwise, equal dt: err / leak | pairwise, equal NT cost: err / leak |
|---|---|---|---|---|
| 1 | 0.2 | 0.59 | 0.117 / 0.095 | 0.019 / 0.017 |
| 1 | 0.1 | 0.32 | 0.053 / 0.047 | 0.0093 / 0.0086 |
| 1 | 0.05 | 0.16 | 0.025 / 0.023 | 0.0046 / 0.0043 |
| 1 | 0.025 | 0.083 | 0.013 / 0.012 | 0.0023 / 0.0021 |
| 2 | 0.4 | 0.17 | 0.20 / 0.027 | 0.0047 / 6.0e-4 |
| 2 | 0.2 | 0.041 | 0.049 / 0.0063 | 0.0012 / 1.5e-4 |
| 2 | 0.1 | 0.0101 | 0.012 / 0.0015 | 2.9e-4 / 3.8e-5 |
| 2 | 0.05 | 0.0025 | 0.0030 / 3.9e-4 | 7.4e-5 / 9e-6 |

Equal NT cost means pairwise dt = collective dt / 5.39 (order 1) or / 6.38 (order 2).

**Findings.**
- **Leak-free, as designed.** The assembled circuit stays in the antisymmetric subspace to round-off (≤ 5e-14) at every step and order, and agrees with the classical collective product to ≤ 1.5e-11.
- **Order 1: the collective split is less accurate.** At equal dt its error is ≈ 5–7× the pairwise total error (leak included). The circuit matches the classical collective product, so this is a property of the 3L-group splitting, not a circuit bug. The C6 short-time comparison (t = 0.8) did not see it; the discrepancy grows with t.
- **Order 2: the difference goes away.** At equal dt the collective error is ≈ 15–20% *below* the pairwise total error, and the pairwise leak is ≈ 13% of its error. So the collective step is run at order 2.
- **At N = 3 the pairwise product is cheaper at equal accuracy.** At equal NT cost the pairwise product takes 6.4× more steps and is ≈ 35× more accurate (order 2), with leak ≈ 1e-5–1e-4. The collective step costs O(N) per step vs O(N²) for pairwise and breaks even at N ≈ 16 on 11 modes (C6), so N = 3 is a correctness demonstration, not the regime where it pays.
- **Observables.** At order 2, dt = 0.1, N_α(t) and the Loschmidt echo are indistinguishable from exact on the plot; the μ = 0.3 vs μ = 0 difference (up to ≈ 0.1 in N_α) is resolved.

Outputs: `validate.json`, `validate.out` (map / simulator / FT checks), `validate_main.out` (the runs), `series.csv`, `exact.csv`, `m1_validation.png/.pdf`.
