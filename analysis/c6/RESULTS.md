# C6: the collective-twirl Trotter step (route R1)

![cost of one Trotter step vs N, and Trotter error/leak at N = 3](c6_costs.png)

*Cost of the interaction part of one first-order Trotter step on the 11-mode grid, as a function of the number of neutrinos N.*
- *(a) Near-term SUM count: collective twirl (blue) vs the pairwise product (orange, 920 SUM per pair term, C5 mux + fit).*
- *(b) Fault-tolerant T count and (c) number of synthesized single-qutrit rotations (single = 1, general or non-diagonal = 2, ζ9-class excluded, as in `../c5/recount_by_type.py`). Pairwise: both C5 FT variants.*
- *Dots are steps that were built and counted gate by gate (N = 2, 3, 4). Lines are the exact per-point formula a N + b C(N,2) times L = 28.*
- *(d) N = 3 on 11 modes, μ = 0.3, t = 0.8: state error vs the exact evolution for both products at orders 1 and 2, and the leak out of the antisymmetric space of the pairwise product. The collective leak is at round-off and is not drawn.*

Code:
- `qnu/twirl.py`: labels, twirl, groups, the basis change W, all circuits, verification and counting;
- `qnu/evolution.py` (additions only): `trotter_U_collective`, `trotter_evolve_collective`, `collective_leak_error`, `pairwise_terms_N`, `antisym_isometry_N`, `apply_antisymmetrizer`.

Tests: `tests/test_twirl.py`. The default set takes under 10 s on an idle machine (about 2 min under heavy load); the all-input point checks on 11 modes are marked `slow`.

Scripts, run from the qnu-circuits root, one at a time:
- `verify.py` writes `verify.json` and `verify.out` (about 1–2 h on a loaded machine; pass section names `labels recon W point step` to run a subset);
- `costs.py` writes `costs.json`, `costs.csv` and `costs.out` (about 30 min);
- `trotter.py` writes `trotter.csv` and `trotter.out` (a few minutes);
- `plot.py` draws the figure.

```
bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 10800 python3 analysis/c6/verify.py > analysis/c6/verify.out'
bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 3600 python3 analysis/c6/costs.py > analysis/c6/costs.out'
bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 7200 python3 analysis/c6/trotter.py > analysis/c6/trotter.out'
python3 analysis/c6/plot.py
```

## Summary

The collective step is exactly leak-free for any dt and any N, and it is now built and verified end to end. On 11 modes, one first-order step costs **4760 N + 252 C(N,2) SUM** near term. The pairwise step costs 920 C(N,2) SUM, but it leaks for N ≥ 3. At N = 3 the collective step is 5.4× the pairwise SUM count, not the 10–50× estimated earlier. It is cheaper from **N = 16** on.

Fault tolerant, the step costs **8904 N T gates** plus 28 (103 N + 6 C(N,2)) synthesized rotations. Which pairwise variant it beats depends on the T cost c of one synthesized rotation:
- with c = 10–100 T per rotation, the collective step is cheaper than both C5 FT pairwise variants from **N ≈ 7–13**;
- at N = 3 it costs 2.5–4.5× as much.

The two-qutrit depth of the collective step grows slowly with N, because all particles are processed in parallel. It is 4620 / 5124 / 5379 at N = 2 / 3 / 4, against 800 C(N,2) for the pairwise terms in sequence.

Accuracy per step is a separate question from leak-freeness (N = 3, 11 modes, section below):
- the pairwise leak is itself an O(dt) or O(dt²) Trotter error;
- at equal step count the collective product is only 0–25% more accurate.

At small N, then, the case for the collective step is exact symmetry, not accuracy per gate.

## Construction (what the circuits implement)

- **Collective form of the interaction.**
  - On the antisymmetric space A, h = 2μ G ⊗ Π_sym equals 2μ G ⊗ 1_flavor, so the interaction never touches the flavor qutrits.
  - G = Σ_Z Π_Z |F⟩⟨F| Π_Z, where F = (u ⊗ 1 − 1 ⊗ u)/√2 and u_p = e^{iφ_p}.
- **Twirl.**
  - An additive label l(p) = a·p mod L that is injective on the non-null Z gives G = (det Gram / L) Σ_k |s_k⟩⟨s_k|, where |s_k⟩ is the singlet of (T_k 1, T_k u) and T_k = e^{2πi k l(p)/L}.
  - The singlet projector splits into 3 commuting S_N-invariant groups (QQ − σzσz, σxσx, σyσy on the two-dimensional span), giving **3L groups**.
  - Each group is one-body-diagonalizable: a basis change W per particle, followed by a diagonal on the 2-level "special" subspace of every particle and every pair.
- **Half-angle frame.**
  - span(1, u) = D_h span(ĉ, ŝ), with D_h = diag(e^{iφ/2}) and ĉ, ŝ real.
  - D_h commutes with T_k and with the kinetic term, so it is applied once per whole evolution, not per step.
- **Telescoping.**
  - Within a step, the interaction is (T_1† W X W†)^L. X is the same 3-group layer for every k, and only X depends on dt.
  - T_1 is a product of single-trit phases with fixed angles.
- **One twirl point, per particle and in time order.**
  - W†, then flag compute (zero-flag tree on 3 trits plus a "move" of the special states onto a flag qutrit f ∈ {1, 2}).
  - Then D1 · U2† · D2 · U3† U2 · D3 · U3. Here D_g is the pair-phase layer (`bc.diagonal_2q` on the f qutrits of each pair, at most 3 SUM, with one-body phases merged per wire), and U_g is the group basis on f.
  - Then flag uncompute, W, and T_1†.
- **W.**
  - Givens elimination with SUM ladders and pruned controls (the exhaustive minimal control subset per step).
  - On zy-symmetric grids (11, 35 modes), a reflection split puts ĉ on the even and ŝ on the odd part. The 28-mode grid falls back to the generic synthesis, because its mode (−z, 0) is its own mirror.
  - ĉ and ŝ are real, so every Householder phase is π (ζ9 class). Codes outside the two special columns are don't-cares; ancillas return clean.
- **Full step.**
  - The kinetic term is the C2 `walk` design. Because the interaction is the identity on flavor, the step runs in the mass basis, where the kinetic factor is a diagonal only.
  - The step circuit is kinetic, D_h†, L points, D_h. The D_h pair cancels between consecutive steps.

## Twirl length

| grid | non-null Z | L (cyclic, exhaustive) | smallest sublattice index (Hermite normal forms) | smallest power of 3 |
|---|---|---|---|---|
| 11 | 27 | **28** | 28 | 81 |
| 28 | 93 | **105** | 105 | 243 |
| 35 | 113 | **125** | 125 | 243 |

The exhaustive lattice search shows that the cyclic labels are optimal over all additive twirls. The smallest index is attained only by cyclic quotients, and it is close to the rank bound (the number of non-null Z).

A power-of-3 L (Z_81 on 11 modes) would make all T_1 phases exact Clifford+T or ζ9-class gates, but it needs 2.9× as many points. That trade is not worth it: T_1 contributes only 4 general rotations per particle per point.

Treatment (B) with dE_tol = 0 works, through a label on (Z, squarefree coordinates of |p|).
- On 11 modes there are 48 non-null classes. A random search finds L = 80 / 90 / 81 for seeds 0 / 1 / 2 (20000 tries each); these are not proven optimal.
- The reconstruction is exact (below).
- Its T_1 also carries an energy diagonal that is not a product of single-trit phases, so the circuits implement (A) only.
- Gap-clustered classes (dE_tol > 0) admit no additive label, and `find_label` raises.

## Verification (all exact checks; numbers from `verify.out`)

| check | size | max error | leak |
|---|---|---|---|
| G = (det/L) Σ_k \|s_k⟩⟨s_k\|, (A) | 11 / 28 / 35 modes | 2.4e-15 / 1.3e-14 / 9.5e-15 | — |
| H_νν on A, (A), 11 modes | 2-particle space | 2.9e-15 (full-space difference 0.48, as expected) | — |
| H_νν on A, (B0), 11 modes, L = 80 | 2-particle space | 2.0e-14 (G: 1.7e-14) | — |
| W columns, 11 modes NT / FT | 2 columns | 6.5e-16 / 8.0e-15 | 0 |
| W columns, 28 modes NT / FT | 2 columns | 3.0e-14 / 2.6e-14 | 0 |
| W columns, 35 modes NT / FT | 2 columns | 6.9e-16 / 1.9e-14 | 0 |
| one point vs exact group exponentials, N = 2, 11 modes, dt = 2.1, NT / FT | all 1089 inputs | 7.8e-15 / 8.3e-14 | 0 |
| one point, N = 3, 11 modes, dt = 0.9, NT / FT | all 1331 momentum triples, random flavors | 1.2e-14 / 1.3e-13 | 0 |
| one point, N = 3, 4-mode grid, NT / FT | all 1728 inputs | 1.2e-14 / 3.2e-14 | 0 |
| full step circuit (mass-basis kinetic, D_h, L points), N = 3, 4-mode grid, NT and FT | 40 antisymmetric inputs | ≤ 7.2e-14 vs classical collective product | register 0, A 2e-15 |
| full step circuit, N = 3, 11 modes, dt = 0.4, NT / FT (39588 / 146772 ops, 24 qutrits) | 4 random antisymmetric basis states | 8.6e-14 / 1.3e-12 vs classical collective product | register 0, A 5e-15 / 8e-15 |

How the checks are set up:
- "Vs exact group exponentials" means the circuit output is compared with Π_g exp(−i dt 2μ w P_g) applied to the same input, followed by T_1†, in the real frame. The comparison runs on every input column, including the global phase.
- "Leak" is the amplitude left on non-physical register codes or dirty ancillas.
- The classical collective product (`trotter_evolve_collective`) is itself checked against the exact evolution:
  - leak below 2e-14 at every dt (N = 2 on 11 modes, dense; N = 3 on 4 modes);
  - first-order errors 0.481 / 0.242 / 0.122 at 2 / 4 / 8 steps;
  - second-order errors 0.123 / 0.0297 / 0.00736 (N = 2, 11 modes, μ = 0.3, t = 0.8).

## Costs

Per point and per step on 11 modes (dt = 0.37, μ = 0.3, L = 28). "Step" is the interaction part of one first-order step: L points concatenated and merged (single-qutrit merges between non-exact gates only). It is measured, not extrapolated. The kinetic diagonal (13 SUM) and D_h are not included.

**Near term** (`mode="nt"`):

| N | point SUM | point depth₂ | step SUM | step depth₂ | pairwise step SUM (920 C(N,2)) | ratio |
|---|---|---|---|---|---|---|
| 2 | 349 | 165 | 9772 | 4620 | 920 | 10.6 |
| 3 | 537 | 183 | 15036 | 5124 | 2760 | 5.4 |
| 4 | 734 | 195 | 20552 | 5379 | 5520 | 3.7 |

- **Formula.**
  - Per point: SUM = 170 N + 9 C(N,2), exact for N = 2, 3, 4 and asserted in `test_cost_structure`.
  - Per particle and point: W† 65, flags 20, flags† 20, W 65.
  - Per pair and point: 3 groups × 3 SUM (`diagonal_2q`).
  - Per step: 4760 N + 252 C(N,2).
- **Break-even with pairwise (920 per pair term):** N = 16.
- **Other grids (step = L × point):**
  - 28 modes (L = 105): 820 N + 9 C(N,2) per point, against 4900 per pair term, so break-even N = 45;
  - 35 modes (L = 125): 552 N + 9 C(N,2) per point, against 6526, so break-even N = 27.
- **Width (11 modes):** 8 qutrits per particle: 5 register, the flag f, and 2 flag-tree ancillas. N = 3 uses 24 qutrits.

**Fault tolerant** (`mode="ft"`, counts by type with `resources.classify_1q`):

| N | point T | T depth | ζ9 | single | general | nondiag | step T | step units_ii | step rot (dt-dependent) |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 636 | 308 | 44 | 8 | 8 | 94 | 17808 | 5880 | 224 |
| 3 | 954 | 308 | 66 | 21 | 12 | 141 | 26712 | 9072 | 588 |
| 4 | 1272 | 308 | 88 | 40 | 16 | 188 | 35616 | 12432 | 1120 |

- **Formula per point (11 modes):**
  - T = 318 N (W 132 + flags 27, each twice per particle; the pair layer has no T);
  - ζ9 = 22 N;
  - single = N + 6 C(N,2);
  - general = 4 N (the T_1 phases);
  - nondiag = 47 N (frames V of W, U_g);
  - units_ii = 103 N + 6 C(N,2).
  - Per step, multiply by 28. The merged step is slightly lower in units (9072 vs 9156 at N = 3).
- **Other grids, per point:**
  - 28 modes: T 1518 N, units_ii 343 N + 6 C(N,2);
  - 35 modes: T 1158 N, units_ii 275 N + 6 C(N,2).
- **Pairwise reference (C5 recount, per pair term, 11 modes):**
  - M/fit: T 336, units_ii 1275;
  - G/interleaved: T 5454, units_ii 641.

Break-even N by FT metric (from `costs.out`, 11 / 28 / 35 modes):

| metric | vs M/fit | vs G/interleaved |
|---|---|---|
| T alone | 54 / 907 / 806 | 5 / 9 / 6 |
| units_ii alone | 7 / 12 / 8 | 14 / 17 / 10 |
| T + c · units_ii, c = 10 | 8 / 17 / 10 | 9 / 14 / 8 |
| T + c · units_ii, c = 30 | 7 / 14 / 9 | 11 / 15 / 9 |
| T + c · units_ii, c = 100 | 7 / 13 / 8 | 13 / 16 / 10 |

Neither FT metric alone decides the comparison, because M/fit is cheap in T but rotation-heavy, while the collective step is the opposite. With any realistic synthesis cost c, the collective step wins on 11 modes from N ≈ 7–13. At N = 3 the T-equivalent ratio is 2.5–4.5×.

**Fixed vs dt-dependent angles.**
- **Fixed (synthesized once, reused in every step and point):**
  - all W angles: Householder phases π (ζ9 class), frames V, control phases;
  - the flag circuits;
  - the group bases U_g;
  - the T_1 phases 2π a_c 3^j b / 28 (4 general rotations per particle per point).
- **dt-dependent:** only the pair-phase layer and its merged one-body phases. That is N + 6 C(N,2) single-level phases per point, all with the same three angles per group, so 3 distinct values per dt.

## Trotter error and leak, N = 3 on 11 modes

Setup (`trotter.py`, `trotter.csv`):
- N = 3 on 11 modes (product space 35937, statevectors), 4 random antisymmetric basis states, t = 0.8.
- Collective vs pairwise product, at the same number of steps.
- "Error" is the largest state error vs the exact evolution (`nbody.first_quantized_H`). "Leak" is the norm of the part outside A.

| μ | order | steps | pairwise error | pairwise error in A | pairwise leak | collective error | collective leak |
|---|---|---|---|---|---|---|---|
| 0.05 | 1 | 1 / 16 | 0.0865 / 0.00524 | 0.0854 / 0.00516 | 0.0142 / 8.8e-4 | 0.0865 / 0.00527 | ≤ 1e-14 |
| 0.05 | 2 | 1 / 16 | 0.0124 / 4.65e-5 | 0.0124 / 4.64e-5 | 6.8e-4 / 2.7e-6 | 0.0123 / 4.61e-5 | ≤ 1e-14 |
| 0.3 | 1 | 1 / 16 | 0.759 / 0.0411 | 0.643 / 0.0192 | 0.404 / 0.0363 | 0.550 / 0.0352 | ≤ 1e-14 |
| 0.3 | 2 | 1 / 16 | 0.267 / 8.87e-4 | 0.234 / 7.26e-4 | 0.127 / 5.1e-4 | 0.229 / 7.91e-4 | ≤ 1e-14 |

The collective product stays in A to round-off at every dt, and its error converges at orders 1 and 2.

The pairwise leak is a Trotter error of the same order as the rest:
- it falls as dt at order 1 and as dt² at order 2;
- at μ = 0.3 it is most of the pairwise error (0.036 of 0.041 at 16 first-order steps);
- at μ = 0.05 it is a small part.

At the same number of steps, the collective error is only 0–25% smaller than the pairwise error. At μ = 0.3 order 1, the pairwise error restricted to A (0.019) is even below the collective error (0.035).

So at N = 3 the collective step does not buy state accuracy per step. It costs about 5× more NT, and the pairwise product with 5× more steps is far more accurate. What it buys is exact antisymmetry: no leaked component, so no post-selection or symmetry-verification loss. It also removes the incentive to project out a leaked part whose size is set by dt.

## Pair layer with counters (not implemented)

A counter version would replace the C(N,2) pairwise diagonals by a collective count of the f states. Per particle and point, the pairwise layer costs 9 (N − 1)/2 SUM, while a counter costs about 120 SUM (increment and decrement of a log₃ N-trit counter plus the phase on it). The counter only pays off for N ≳ 30, and at that N the 170 N term dominates the step anyway.

## Differences from the earlier estimate

- **Overhead at N = 3:** the earlier estimate was 10–50× the pairwise step. The measured value is 5.4× NT (15036 vs 2760 SUM) and 2.5–4.5× in FT T-equivalents.
- **NT break-even:** the earlier estimate was N ≈ 40 or 50–70. The measured value is N = 16 on 11 modes; the larger grids give 45 (28 modes) and 27 (35 modes).
- **B0 twirl length:** the earlier estimate was L ≈ 87–91. This search finds L = 80 (seed 0), 90, 81; it remains a random search.
- **What drives the cost:** the per-particle basis change W (65 SUM, 132 T on 11 modes), applied twice per point. It is not the pair layer, which is only 9 SUM per pair.

## Open issues

- **T_1 for (B0)** needs an extra energy diagonal per particle and point. It is not built.
- **The pair-layer counter version** is not built; it is only estimated above.
- **Second-order circuits** are not built. The classical second-order product (palindromic) is implemented and verified. A second-order circuit is two half-steps, so the point count doubles minus one merged layer.
- **28-mode W** uses the generic synthesis: 390 SUM NT, against the reflection split's 65 / 244 on 11 / 35 modes. A modified reflection that treats the self-mirror mode separately would likely help.
- **Breaking the W cost:** a power-of-3 L or a different label could make consecutive points share W. Since only X depends on dt, W† T_1 W between points is a fixed unitary that might be cheaper than W + W† (not explored).
