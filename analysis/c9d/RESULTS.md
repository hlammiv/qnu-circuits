# C9d: general-N antisymmetrizer

Code: `qnu/antisym.py` (`antisymmetrizer_n`, `record_prep`, `verify_antisym_n`, `antisym_n_sector_isometry`, `antisym_n_formula`; additive, existing functions unchanged). Tests: `tests/test_antisym_n.py` (45 tests, ≈15 s, all in the default run). Script: `antisym_n.py` (output `antisym_n.out`, `antisym_n.json`; ≈13 min, mostly the p9 sweep).

## Result in one paragraph

The map |o₁>…|o_N> (o₁ < … < o_N in key order) → (1/√N!) Σ_π sgn(π)|o_π(1)…o_π(N)> is built for any N. It is the **insertion-sort network run backwards**, with its comparator record prepared directly:
- The insertion depths r_j ∈ {0..j−1}, j = 2..N, are the Lehmer code of the permutation. Each permutation has exactly one record and sgn = (−1)^{Σ r_j}.
- So the record state is a **product over j** of (1/√j) Σ_r (−1)^r |r>. This is Fisher–Yates; there is no seed and no collision measurement (cf. Berry et al.).
- For N = 2 this is the sign step and for N = 3 it is `antisymmetrizer3`: same SUM count, depth and T. N = 3 now needs 2 ancillas instead of 3, because the two records share one qutrit.

Output: exactly the `nbody.first_quantized_isometry` / `evolution.antisym_isometry_N` column, global phase included, ancillas clean, no sign map (`key='s'`).

## Construction

- **Record code.** Stage j uses ⌈(j−1)/2⌉ qutrits in a thermometer code, t_k = clamp(r − 2(k−1), 0, 2). Each qutrit carries two units of r.
- **Record prep** (`record_prep`):
  - t₁ from |0> by one gate;
  - t_k (k ≥ 2) by C₂(G) on t_{k−1}, at 3 SUM (`controlled_u_native`).
  - Signs are folded in through (−1)^{t_k}.
  - The gate G is chosen per case: (1,−1,0)/√2 is `MINUS_PREP`; (1,−1,1)/√3 is F then diag(1,−1,1) (exact up to the ζ9-class diag); any other vector is one real rotation.
- **Stages j = N, …, 2.** For i = 1..j−1, take unit u = j − i, qutrit t_⌈u/2⌉ and value v = 2 (u even) or 1 (u odd):
  - swap(reg_i, reg_{i+1}) iff t = v;
  - then t −= [reg_i > reg_{i+1}].
  - The moving element sits at position j − r. The swap fires exactly when it is at i, and the comparator returns 1 exactly then, because all other prefix pairs are sorted. Each cell walks the element one step right and decrements r.
- **Cells.** A cell is the C9 sign-step cell: controlled swap (7L SUM) + BCRS comparator (20L+1 SUM). There are N(N−1)/2 cells.
- **Layouts.**
  - `compact` (default): stage records are reused, giving ⌈(N−1)/2⌉ + 1 ancillas, run sequentially.
  - `pipelined`: separate records and scratch per stage, all prepared first, giving Σ_j⌈(j−1)/2⌉ + N − 1 ancillas. Stage j−1 starts while stage j is still running, which lowers the ASAP depth by 12–36%.

## Cost formulas (asserted against built circuits for N = 2..6, L = 3, 5, 7)

With L = 1 + 2n qutrits per register:

- **SUM** = N(N−1)/2 · (27L + 1) + 3·⌊(N−2)²/4⌋. The second term counts the controlled record preps.
- **T (P9)** = 75L · N(N−1)/2. All of it is in the cells; the record preps contain no T gates.
- **Ancillas** = ⌈(N−1)/2⌉ + 1 (compact).
- **Non-Clifford+T single-qutrit gates** (FT census of the p9 build) are O(N). They come from:
  - the record rotations (`MINUS_PREP`, the t₁ rotations);
  - the C₂(G) preps (V, V† and 3 line phases each);
  - diag(1,−1,1), which is ζ9 class: exact with a borrowed ancilla at 39 T (see C9b).
- **Exactness.** 1/√N! with N ≥ 2 is not in Z[1/3, ζ9] (for N = 4 the 1/2 factor), so some synthesised rotations are unavoidable for a unitary circuit.

## Cost table (`antisym_n.out`)

Columns:
- **SUM pp**: SUM count after the exact peephole.
- **ζ9 / approx / other**: counts from `resources.ft_counts` on the p9 build.

| N | L | SUM | SUM pp | SUM depth (compact / pipelined) | T | T-depth (compact / pipelined) | ζ9 / approx / other | ancillas (compact / pipelined) |
|---|---|---|---|---|---|---|---|---|
| 2 | 5 | 136 | 126 | 69 / 69 | 375 | 240 / 240 | 0 / 0 / 1 | 2 / 2 |
| 3 | 5 | 408 | 378 | 189 / 189 | 1125 | 630 / 630 | 1 / 0 / 1 | 2 / 4 |
| **4** | **3** | **495** | 459 | 257 / 227 | **1350** | 810 / 705 | 1 / 3 / 4 | 3 / 7 |
| **4** | **5** | **819** | 759 | 351 / 310 | **2250** | 1170 / 1020 | 1 / 3 / 4 | 3 / 7 |
| **4** | **7** | **1143** | 1059 | 450 / 393 | **3150** | 1545 / 1335 | 1 / 3 / 4 | 3 / 7 |
| 5 | 5 | 1366 | 1266 | 575 / 430 | 3750 | 1905 / 1410 | 1 / 7 / 7 | 3 / 10 |
| 6 | 5 | 2052 | 1902 | 862 / 553 | 5625 | 2835 / 1800 | 2 / 13 / 12 | 4 / 14 |

L = 3 and L = 7 rows for N = 2, 3, 5, 6 are in `antisym_n.out`.

**Against the C9 seed-route estimate** (Berry et al. with odd-even mergesort, `analysis/c9`):
- At N = 4, L = 5 the estimate was ≈1189 SUM / 3276 T. The built circuit is **819 SUM / 2250 T** (−31%), with no measurement and no postselection. It needs a few synthesised rotations, where the seed route is exact plus measurement.
- The insertion network is O(N²L) against O(N log²N · L) for mergesort. At L = 5 the two cross at N ≈ 30 (SUM and T).
- Only insertion-type networks have a product-state record. Faster networks need the seed.

## Verification (`antisym_n.out`; exact amplitude comparison, no phase fit)

All runs are on the 11-mode grid (33 orbitals), sparse simulation, `key='s'`.

| N | gate level | layout | tuples | max error | leak (dirty ancilla / unphysical code) |
|---|---|---|---|---|---|
| 2 | composite / native | compact | all 528 | 0 / 8.6e-15 | 0 |
| 3 | composite / native | compact | all 5456 | 5.6e-17 / 1.4e-14 | 0 |
| **4** | composite | compact | **all 40920** | 5.6e-17 | 0 |
| **4** | composite | pipelined | **all 40920** | 5.6e-17 | 0 |
| **4** | native | compact | **all 40920** | 1.35e-14 | 0 |
| **4** | Clifford+P9 | compact | **all 40920** | 5.8e-14 | 0 |
| 5 | composite / native | compact | 2985 / 300 random | 2.8e-17 / 9.3e-15 | 0 |
| 6 | composite | compact | 300 random | 2.1e-17 | 0 |

Each output has exactly N! terms.

- **Fock basis (`qnu.nbody`).** For **every one of the 108 (N = 4, Z) sectors** (40920 states), the circuit image W of `sector_basis(m11, 4, Z)` equals `first_quantized_isometry(S)` column by column: max |W − F| = 5.6e-17, zero leak. The test runs sector Z = (7, 1) (1626 states) and spot-checks against `evolution.antisym_isometry_N`.
- **Small registers.**
  - Flavor-only registers, N = 2, 3: dense check at all three gate levels.
  - Flavor + 1 trit (9 codes, unphysical z = 0 included): every sorted tuple for N = 2, 3, 4 in both layouts.
- **Record state.** Checked for j = 2..7 (composite and native).
- **Reductions.** N = 2 and N = 3 reproduce `sign_step` and `antisymmetrizer3`: identical SUM, SUM depth and FT census.

## Open

- **Promise.** The input must be strictly sorted, as for N = 2, 3. Behaviour on repeated or unsorted inputs was not characterised.
- **Synthesised gates.** The non-Clifford+T record-prep gates are not synthesised. C₂(G) could be cheaper as a controlled Givens rotation (2 half-angle rotations plus a Clifford-controlled reflection). This was not done.
- **Depth.** Pipelining is limited by the shared registers. Odd-even transposition order or control fan-out (as in C9) would cut it further. Not built.
- **Cheaper cell.** Comparator improvements (C9c / C1f) carry over directly: 80% of the T count sits in the comparators.
