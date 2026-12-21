# C6h: count-register pair layer for (A), and (B) at ΔE_tol = 0 as a collective step

![c6h](c6h.png)

## Answer

- **Count-register pair layer (A).**
  - FT: it wins from **N = 3** on all three grids (11, 20, 28 modes), at fixed δ = 1e-10 per step.
    - At N = 3 it is break-even (ratio 0.98–0.99).
    - At N = 32 the step costs 0.17× (11 modes), 0.25× (20) and 0.34× (28) of the pairwise shared-W step.
    - At N = 256 the ratio is 0.02–0.06.
  - Totals to t = 6 (ε = 1e-3), 11 modes:
    - N = 4: 3.63e8 → 2.91e8 T-eq.
    - N = 32: 4.18e10 → 6.63e9 T-eq.
    - (A) now beats (B, ΔE_tol = 0.3) from N = 6, where it previously needed N = 12. The same holds on 20 modes.
  - NT (SUM): it loses until **N ≈ 80** on all grids. The ratio is 1.4–1.7 (11 modes) up to N = 32, 1.12 at N = 64, 0.74 at N = 128. Keep the pairwise layer for NT.
- **(B) at ΔE_tol = 0 as a collective step.**
  - It exists and is leak-free. It is the same twirl construction as (A) with a bigger label: the energy coordinates join the label, and T becomes a general diagonal walk.
  - It is verified to round-off.
  - It is **not competitive** with pairwise (B) at 0 (the C5k2 pair terms):
    - 11 modes, FT per step: 10× (N = 3), 8× (N = 4), crossing near N ≈ 20 only with count layers.
    - 20 modes, FT per step: 34× (N = 3), still 1.7× at N = 32 with count layers.
    - The cause is the twirl length: L = 80 on 11 modes (A: 28) and **L = 683** on 20 modes (A: 66). The label has 48 and 173 classes respectively.
    - The collective K is smaller, but that does not rescue it. On 11 modes, N = 3, ε = 1e-3, totals are 4.26e7 (pairwise) vs 4.15e8 (collective).

## 1. Count-register pair layer

### Design
- **Pair phase from counts.** Per point there are two pair layers of type g = 0 and four of type g = 1, 2 (D1, D1', D2, D3). Each phase depends only on two occupation counts:
  - g = 0: Σφ = (m² − d²)/8, with m = #{f ≠ 0} and d = Σ bal(f).
  - g = 1, 2: Σφ = (m − d²)/8, with d taken in the group's own basis. The linear m/8 is a one-body flag phase, absorbed into the U frames.
- **Registers.**
  - Balanced-ternary counters of width w, where (3^w − 1)/2 ≥ N.
  - Wires: 2w + max(w − 2, 0) + 2 per layout (m, d, carries, square temp, adder ancilla).
- **Accumulate.**
  - Add f to d with single-trit increments.
  - Add f² to m through the square temp.
  - Increment j touches only count_width(j) low trits.
  - NT uses the half-cell ripple adder (`qnu/arith`). FT uses the MBU adder component (`qnu/ftmbu`).
- **Phase.**
  - exp(i c v²) on a w-trit counter costs w one-trit diagonals plus C(w, 2) two-trit diagonals.
  - All rotations act on the counters. So in FT the layer has w² (g = 1, 2) or 2w² (g = 0) synthesized angles, **independent of N** apart from w, against 2·C(N, 2) for the pairwise layer.
  - Rotation-synthesis error stays symmetric because it acts only on symmetric functions.
- **Uncompute** in reverse. The register returns to |0⟩ exactly (leak 0 checked everywhere).
- **Code** (opt-in, defaults unchanged): `qnu/countpair.py`.
  - `point_pieces(..., pairs='count')` swaps D1/D2/D3 into count layers.
  - `b0=True` builds the (B, ΔE_tol = 0) point.
  - Tests: `tests/test_countpair.py`, 16 passed.

### Verification (all leak 0)
| check | inputs | max error |
|---|---|---|
| one layer vs target phase, all g, NT N ≤ 60, FT N ≤ 41 | all flag inputs (N ≤ 5), random otherwise | 8.3e-13 |
| one (A) point, 11 modes, NT N = 2 / 3 | all 1089 / 1331 columns | 7.2e-15 / 1.1e-14 |
| one (A) point, 11 modes, FT N = 2 (unfused, realized MBU) | 1089 | 7.8e-14 |
| full (A) steps, 4-mode grid N = 3, 3 steps, order 1/2, NT/FT vs dense collective product | all physical columns | ≤ 4.1e-13 |
| census law: full 11-mode step (count) = pairwise − pair layers + count layers, N = 2, 3, 4 | priced kinds | exact |

### Cost of one layer (group 1, 2; g = 0 is about 2× the count side)
| N | w | NT SUM pairwise → count | FT rotations pairwise → count (+ T) |
|---|---|---|---|
| 4 | 2 | 18 → 53 | 12 → 4 (+54 T) |
| 8 | 3 | 84 → 243 | 56 → 9 (+222 T) |
| 16 | 4 | 360 → 710 | 240 → 16 (+630 T) |
| 32 | 4 | 1488 → 1926 | 992 → 16 (+1686 T) |
| 64 | 5 | 6048 → 5090 | 4032 → 25 (+4374 T) |
| 128 | 6 | 24384 → 12099 | 16256 → 36 (+10302 T) |

### (A) step, count / pairwise (shared W)
| N | FT 11 | FT 20 | FT 28 | NT 11 | NT 20 | NT 28 |
|---|---|---|---|---|---|---|
| 2 | 1.28 | 1.18 | 1.11 | | | |
| 3 | 0.98 | 0.99 | 0.99 | | | |
| 4 | 0.81 | 0.87 | 0.91 | 1.40 | 1.19 | 1.12 |
| 8 | 0.56 | 0.66 | 0.75 | 1.69 | 1.36 | 1.23 |
| 16 | 0.34 | 0.44 | 0.54 | 1.66 | 1.38 | 1.26 |
| 32 | 0.17 | 0.25 | 0.34 | 1.44 | 1.29 | 1.21 |
| 64 | 0.09 | 0.14 | 0.20 | 1.12 | 1.09 | 1.07 |
| 128 | 0.05 | 0.07 | 0.11 | 0.74 | 0.78 | 0.81 |

- Absolute FT T-eq per step (11 modes): 1.30e6 → 1.05e6 at N = 4, and 4.57e7 → 7.83e6 at N = 32.
- The FT crossover is at N = 3; the NT crossover is at N = 80.

### (A) totals to t = 6, ε = 1e-3 (T-eq, CD measured, max-state K)
| N | 11 pairwise | 11 count | 20 pairwise | 20 count |
|---|---|---|---|---|
| 4 | 3.63e8 | 2.91e8 | 2.82e9 | 2.42e9 |
| 8 | 1.56e9 | 8.61e8 | 1.14e10 | 7.40e9 |
| 16 | 7.78e9 | 2.49e9 | 5.14e10 | 2.14e10 |
| 32 | 4.18e10 | 6.63e9 | 2.57e11 | 5.88e10 |

- **Side finding:** the 20-mode pairwise numbers here use the measured shared-W step censuses at N = 2 and 3 (law a N + b C(N, 2) for every kind). l3cd's (A) 20 rows split the units by the N = 3 kind ratios, so they agree only at N = 3. They were low by 7% at N = 4 and by 2.3× at N = 32. **Fixed in l3cd** (`A20_census_fix`); `Teq_pairwise_l3cd` in `c6h.json` now equals `Teq_pairwise` on 20 modes too.
- **Adopted in l3cd:** the count layer is l3cd's headline FT (A) on 11 / 20 / 28 modes (the pairwise values are kept there under `A_FT_pairwise_L3i2`; NT stays pairwise). `totals.py` reads the pairwise (A) from that key and asserts its count totals equal to the l3cd headline. With count layers, (A) 28 beats (B) 28 from N = 29 (ε = 1e-3, Clifford+D measured; see `analysis/l3cd/RESULTS.md`).

## 2. (B) at ΔE_tol = 0 as a collective step

### Construction
- **Label.** Add the square-free energy coordinates to the (A) label. The pair Hamiltonian is then again a sum of class-pair products, so the (A) twirl applies with the new label. G is reconstructed to 1.7e-14 (11 modes) and 1.8e-13 (20 modes).
- **Twirl.**
  - 11 modes: 48 classes, L = 80 points (A: 27 Z, L = 28).
  - 20 modes: 173 classes, L = 683 (A: 57 Z, L = 66).
- **Point.**
  - W, flags and pair layers are identical to (A), with the twirl's weight.
  - T_1 becomes a general diagonal walk per register.
  - In FT the shared-W junctions absorb T. All 79 junctions on 11 modes price at 8216 T-eq, the same as (A).
- **Verification** (leak 0, antisymmetry deviation ≤ 2e-15):
  - Single point, 11 modes, all columns: pairwise layers ≤ 9.7e-14; count layers ≤ 7.7e-14 (NT N = 2, 3; FT N = 2).
  - Collective step vs dense H_eff, 4-mode grid, N = 3, order 1/2, NT/FT: ≤ 5.7e-13.
  - 11 modes NT, 2 steps vs classical collective product: 2.0e-13 (N = 2), 7.5e-14 (N = 3).
  - FT shared-W assembly: 1.4e-11 (N = 2).

### Per step and totals vs pairwise (B) at 0 (C5k2 pair terms)
| grid, N | FT pairwise | FT collective shared W | + count layers | NT pairwise | NT collective |
|---|---|---|---|---|---|
| 11, 3 | 2.29e5 | 2.42e6 | 2.37e6 | 2.45e3 | 7.96e4 |
| 11, 4 | 4.49e5 | 3.68e6 | 2.97e6 | 4.88e3 | 1.09e5 |
| 11, 16 | 1.01e7 | 3.64e7 | 1.21e7 | 1.12e5 | 5.74e5 |
| 11, 32 | 4.24e7 | 1.31e8 | 2.21e7 | 4.72e5 | 1.52e6 |
| 20, 3 | 9.28e5 | 3.14e7* | 3.09e7* | 8.62e3 | — |
| 20, 32 | 1.77e8 | 1.23e9* | 3.03e8* | 1.67e6 | — |

*20 modes: the (A) 20 shared-W step scaled by the point ratio (2·683 − 1)/(2·66 − 1). The junction price is taken equal to (A), as measured on 11 modes. A reduced search (4 seeds) on the first 20-mode (B0) junction gives 15176 T-eq against (A)'s 14706, 3% higher.

- **K (max phase-fixed, dt = 0.2):**
  - 11 modes, N = 3: 1.29 pairwise vs 0.90 collective.
  - 11 modes, N = 4: 4.79 pairwise vs 1.77 collective.
  - 20 modes, N = 3: 2.80 pairwise.
- **Totals, 11 modes, ε = 1e-3:**
  - N = 3: 216 / 180 steps; FT 4.26e7 vs 4.15e8; NT 5.3e5 vs 1.43e7.
  - N = 4: 416 / 253 steps; FT 1.71e8 vs 9.14e8.

## Reproduce
- `python3 analysis/c6h/c6h.py <section>`, with sections layer, point, small, census, b0label, b0point, b0asm, b0sweep, b0step, b0verify, kb0, totals. Then run `analysis/c6h/plot.py`.
- Inputs: `parts/*.json`. Summary: `c6h.json`, `c6h.out`.
