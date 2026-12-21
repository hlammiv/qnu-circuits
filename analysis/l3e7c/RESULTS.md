# L3e7c: treatment (A) on the 28-mode full grid, per-step census and totals

![l3e7c](l3e7c.png)

*(a) Two-qutrit SUM gates per order-2 Trotter step vs N. Solid: 28 modes; dashed: 11 modes. Dots: assembled-circuit census of (A) 28 (N = 2-6, 8, 16). (b) T-equivalents to t = 6 at ε = 1e-3 (Clifford+D measured, phase-fixed max-over-states K, compiled-census ratios), same cases; (A) with the shared W of L3i (since L3i2).*

> **Update (C5k adoption):** the FT prices of (B) 28 in `analysis/l3cd` (the (B) 28 side of `A28`, and panel (b) of the figure) now use the C5k pair term of `analysis/c5ki` (per pair term +236 T, +12 ζ₉, +20 single, −184 general, −32 non-diagonal; × 0.86 on the totals). `l3e7c.json` and the NT numbers are unchanged. N = 4, ε = 1e-3, Clifford+D measured: (B) 28 **6.78e9** (was 7.88e9), (A) 28 / (B) 28 **12.7x** (was 10.9x with the shared W); 103, 32, 12.7, 11.0, 9.1, 8.4, 4.9, 4.0, 3.2, 2.85 at N = 2, 3, 4, 5, 6, 8, 12, 16, 24, 32 and 2.32 / 2.06 / 1.94 / 1.90 at N = 64 / 128 / 256 / 400; still no crossing to N = 400; per step (δ = 1e-10) from N = 16 (was 13). Clifford+R measured ratio at N = 4: 11.7.

> **Update (L3i2):** the FT prices of (A) 28 in `analysis/l3cd` (`A28` key, and panel (b) of the figure) now use the shared W of `analysis/l3i` (per step + 55248 N T, − 2076 N ζ₉, − 624 N general diagonals, − 3826 N non-diagonal gates; l3j (A) 11 compiled-census ratios applied to the junctions too). The census law, the NT numbers and (B) 28 below do not change; `l3e7c.json` is unchanged. New FT numbers: N = 4, ε = 1e-3, Clifford+D measured **8.61e10 T-eq = 10.9x (B) 28** (was 1.08e11, 13.7x); (A)/(B) 89, 28, 10.9, 9.4, 7.8, 7.2, 4.2, 3.4, 2.8, 2.45 at N = 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, and 2.0 / 1.78 / 1.67 / 1.63 at N = 64 / 128 / 256 / 400; still no crossing to N = 400; per step (δ = 1e-10) from N = 13 (was 16). Clifford+R measured ratio at N = 4: 10.0. The FT tables below are the C6c-W values (kept in `l3cd.json` under `A_FT_C6cW`).

## Answer

- **(A) 28 is never cheaper than (B) 28 to t = 6.** No crossing for N ≤ 400, for NT SUM or any FT model, at ε = 1e-2 and 1e-3, phase-fixed or raw K.
  - At N = 4, ε = 1e-3, (A) 28 costs **1.08e11 T-eq** (Clifford+D measured). That is 13.7x (B) 28 (7.9e9).
  - The gap shrinks with N: 35x at N = 3, 8.8x at N = 8, 4.0x at N = 16, 2.7x at N = 32. It levels off at about 1.65x (N = 400).
- **Why (A) loses on 28 modes:**
  - (A) needs 3.3x more Trotter steps: K = 1163 against 105 at N = 4.
  - Its per-step cost is also higher: 16x the NT SUM of (B) 28 at N = 4.
  - Per step, (A) 28 becomes cheaper than (B) 28 only from N = 74 (NT SUM) or N = 16 (FT, Clifford+D measured, δ = 1e-10). The step-count penalty never closes: K grows as K11_A(N), and (B)'s per-step lead shrinks only slowly.
- **The per-step census is an exact law** in N, from the assembled circuit (all coefficients integer, fit residual < 1e-9 on N = 2-8, reproduced at N = 16):

| per order-2 step | NT | FT |
|---|---|---|
| SUM | 84892 N + 1887 C(N,2) | 165148 N + 1887 C(N,2) |
| T | 10032 N | 146718 N |
| ζ₉-type phases | 73150 N | 9196 N |
| single-level phases | 14 N + 1258 C(N,2) | 14 N + 1258 C(N,2) |
| general diagonals | 444 N | 652 N |
| non-diagonal gates | 22366 N | 17976 N |
| rotation units (L3 model ii) | 45634 N + 1258 C(N,2) | 37270 N + 1258 C(N,2) |
| two-qutrit depth (N ≥ 3) | 78186 + 1893 N | 157186 + 1893 N |
| T-depth | – | 141284 |

- The step has 8N qutrits: 5 register and 3 pool per neutrino. The twirl length is L = 105, so a step has 209 twirl points.
- **Against 11 modes:** (A) 28 is 13.1x the 11-mode SUM per neutrino (84892 vs 6503) and 11.4x the FT T (146718 vs 12870). The C(N,2) term is 3.8x (1887 vs 501).

## Totals to t = 6, ε = 1e-3 (T-equivalents; phase-fixed K, compiled census)

| N | steps (A) 28 / (B) 28 | NT SUM (A) 28 / (B) 28 | CD meas | CD unit | CR meas | CR unit | (A)/(B), CD meas | raw K |
|---|---|---|---|---|---|---|---|---|
| 2 | 6410 / 1109 | 1.10e9 / 2.44e6 | 4.78e10 / 4.19e8 | 7.24e10 / 6.38e8 | 1.41e11 / 1.33e9 | 2.46e11 / 2.33e9 | 114 | 105 |
| 3 | 6410 / 1109 | 1.67e9 / 1.19e7 | 7.61e10 / 2.15e9 | 1.15e11 / 3.28e9 | 2.26e11 / 6.86e9 | 3.94e11 / 1.20e10 | 35 | 32 |
| **4** | 6471 / 1942 | 2.27e9 / 4.16e7 | **1.08e11 / 7.88e9** | 1.64e11 / 1.20e10 | 3.23e11 / 2.51e10 | 5.62e11 / 4.40e10 | **13.7** | 13.5 |
| 5 | 7356 / 1858 | 3.26e9 / 7.15e7 | 1.62e11 / 1.38e10 | 2.46e11 / 2.10e10 | 4.86e11 / 4.40e10 | 8.46e11 / 7.71e10 | 11.7 | 9.2 |
| 6 | 7627 / 1935 | 4.10e9 / 1.12e8 | 2.12e11 / 2.19e10 | 3.21e11 / 3.34e10 | 6.36e11 / 6.99e10 | 1.11e12 / 1.22e11 | 9.7 | 6.1 |
| 8 | 9305 / 1929 | 6.81e9 / 2.14e8 | 3.77e11 / 4.30e10 | 5.72e11 / 6.55e10 | 1.14e12 / 1.37e11 | 1.99e12 / 2.40e11 | 8.8 | 4.2 |
| 12 | 11396 / 2916 | 1.30e10 / 7.83e8 | 8.12e11 / 1.65e11 | 1.23e12 / 2.51e11 | 2.48e12 / 5.26e11 | 4.32e12 / 9.20e11 | 4.9 | 3.1 |
| 16 | 13159 / 3367 | 2.09e10 / 1.66e9 | 1.43e12 / 3.59e11 | 2.17e12 / 5.47e11 | 4.40e12 / 1.15e12 | 7.67e12 / 2.01e12 | 4.0 | 2.5 |
| 24 | 16117 / 4123 | 4.12e10 / 4.74e9 | 3.30e12 / 1.06e12 | 5.01e12 / 1.61e12 | 1.02e13 / 3.38e12 | 1.79e13 / 5.92e12 | 3.1 | 1.9 |
| 32 | 18610 / 4761 | 6.80e10 / 9.89e9 | 6.12e12 / 2.26e12 | 9.30e12 / 3.45e12 | 1.91e13 / 7.23e12 | 3.33e13 / 1.27e13 | 2.7 | 1.7 |

- **Near term, ε = 1e-2:** NT SUM ratios are the same as at 1e-3, because the step counts scale alike. At N = 4: (A) 28 7.2e8 SUM against (B) 28 1.3e7 (55x).
- **Clifford+R tracks Clifford+D:** the (A)/(B) ratio under Clifford+R measured is within 8% of the Clifford+D one (12.8x at N = 4).
- **Raw K** (last column) narrows the gap faster at large N, to 1.7x at N = 32, but it still does not cross by N = 400.
- **Large N** (Clifford+D measured, pf): (A)/(B) is 2.1, 1.8, 1.7, 1.65 at N = 64, 128, 256, 400. NT SUM: 4.2, 3.0, 2.3, 2.1.

## Verification

- **The assembled circuit is the classical product.** The full circuit (`qnu.assembly.build_assembly`) includes:
  - the antisymmetrizer;
  - the frames;
  - the walk kinetic;
  - two order-2 steps at δt = 0.2, with the same C6c preset W and SUM fusion.

  It was simulated with `run_evolution` from three Slater states and compared with `qnu.evolution.trotter_evolve_collective`:
  - NT, N = 2: max error 3.8e-12. Register leak 0, prep leak 0.
  - NT, N = 3: max error 2.9e-12. Register leak 0, prep leak 0. This run took 38 min and 3.1 GB.
  - FT, N = 2: max error 5.4e-11. Register leak 0, prep leak 0. This is 14x the NT error, but still at rounding level; the cause was not checked.
- **The census matches the assembled circuit.** The per-step census of each assembled circuit (`census_parts` "step") equals the census section, gate kind by gate kind, at both δt = 0.1 and 0.2.
- **N = 3 reproduces the c10f `stepa` z3-full numbers exactly** (NT and FT).
- **The law holds at N = 16.** It was fitted on N = 2-6 and 8 and predicts the measured N = 16 census exactly for every gate kind. This covers NT and FT. The two-qutrit depth follows its linear law at N = 16 exactly.

## Assumptions

- **K.** At N = 4, K = 1163 phase-fixed and 1276 raw, from l3e7: 8 states, converged in δt, flat over states. At N ≠ 4, K = 1.1 × K28(4) × K11_A(N)/K11_A(4), the same rule as for the other 20- and 28-mode cases. l3e7 found this scaling holds to ±25% on 20 modes, but it is not a bound.
- **Compiled-census correction.** (A) 28 uses the (A) 11 l3j ratios, the same assumption L3cd makes for (A) 20:
  - R_Z per diagonal: 0.851;
  - reflections per non-diagonal gate: 0.357;
  - leftover ζ₉ phases per diagonal: 0.297.

  The 28-mode W frames were not compiled.
  - With the model census instead (2 R_Z per diagonal, 3 reflections per non-diagonal gate), (A) 28 at N = 4 is 2.7e11 T-eq, against (B) 28 at 9.0e9 (30x).
  - Under the model census the ratio vs N is 266, 80, 30, 26, 21, 18, 9.5, 7.3, 5.2, 4.3 at N = 2, 3, 4, 5, 6, 8, 12, 16, 24, 32.
  - Either way, (A) does not overtake (B).
- **(B) 28.** It uses the L3 per-pair / per-register law (L2d, dE_tol 0.3, walk kinetic) and the L3cd treatment unchanged: K = 105 at N = 4 and the (B) 20 compiled ratios.
- **State preparation** (the C9d antisymmetrizer) is the same as in L3. It is negligible at this scale.

## Files and how to run

Run from the `qnu-circuits` root:
- `l3e7c.py census --N=... --modes=nt,ft`: the step census. It takes 1.5-25 min per N on one thread, and under 0.5 GB.
- `l3e7c.py verify --N=... --modes=...`: the assembled circuit against the classical product.
- `l3e7c.py fit`: writes `l3e7c.json` (the census, the laws and the checks). Per-job jsons are in `parts/`.
- `analysis/l3cd/l3cd.py`: now also reads `l3e7c.json`. It writes the "(A) 28" rows, the comparison with (B) 28 and the crossings into the `A28` key of `l3cd.json`. Every other key of `l3cd.json` is unchanged; this was checked against the previous file.
- `plot.py`: draws `l3e7c.png/pdf`.
