# C7b: the first-order (B) pair term with a class register

**Bottom line.**
- The class-register pair term is built for (B) at dE_tol = 0, 0.3 and 1 on 11 modes: A, lookup, W†, flavor, W, lookup†, A†.
- It matches exp(−iτ H_nunu(dE_tol)) on all 1089 physical columns. Max error is 1.7e-12 and leakage is exactly 0, so the label register always returns to |0⟩.
- **It costs more than C5's mux-layering on the grids we measured:**
  - NT: 2393 / 1458 / 1254 SUM, against 1424 / 1088 / 1142 for mux-layered.
  - FT (mux): 1770 / 828 / 554 T, against 484 / 386 / 386.
- The register makes the flavor stage 2–3× cheaper and leaves W about the same size, but the lookup (and its uncompute) costs more than that saving.
- On 28 modes (dE_tol = 0, 0.3) the gap grows to 4×: 40691 / 31646 SUM against 9399 / 8022.
- One pairwise Strang step for N = 3 in (B) is built from these gates and matches `PairwiseProduct.apply_seq` to ≤ 4.5e-13 with zero leakage. On 11 modes it costs 12043 / 7368 / 6348 SUM per step.

Code:
- `qnu/classreg.py` (new; no other package file was changed):
  - class table: `class_table`, `assign_labels`, `optimize_labels`;
  - lookup: `cube_cover`, `lookup_circuit`, `check_lookup`;
  - pair term: `classreg_pair_term`, `verify_columns`;
  - N-register step: `pairwise_step`, `nreg_rows`, `nreg_vector`.
- Tests: `tests/test_classreg.py`. The default set has 10 tests and takes about 11 s. The slow set covers 9 more pair-term variants and the N = 3 step.

Scripts, run from the qnu-circuits root with `bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 7200 python3 <script>'`:
- `c7b.py` has four stages:
  - `labels` (about 1 min) writes `labels.json`;
  - `table` writes `class_table_{0,0.3,1}.csv`;
  - `lookup` (about 10 min) writes `lookup.csv`;
  - `pair` (about 30 min) writes `pair_costs.csv` and `pair_verify.csv`.
  - Logs: `c7b_tables.out` (labels, table, lookup) and `c7b_pair.out`.
- `step_n3.py` (about 2 min) writes `step_verify.csv`, `step_costs.csv` and `step_n3.out`.
- `scale28.py` writes `scale28.csv` and `scale28.out`.

Settings: μ = 0.3 and PDG-like parameters (`HM.Params(mu=0.3)`). Costs are taken at τ = 0.9. Metrics as in C5:
- NT = SUM count (`nearterm_counts`);
- FT = T count (`ft_counts`) plus the number of non-Clifford+T single-qutrit gates ("1q" = n_rot + n_fixed).

## How the register is used

Rule:
- Labels must differ between the non-null classes of one Z. Nothing else is constrained.
- Care points are the pairs with f(z1, z2) ≠ 0 inside a non-null class. That is 100 points on 11 modes, the same Σs as C4.
- Every other input is a don't-care: null classes, null Z, pairs with f = 0, and unphysical codes. In the sector (Z, l), W M W† = 1 + |f̂_{Z,l}⟩⟨f̂_{Z,l}| ⊗ (U_F − 1), and f̂_{Z,l} has no support on these inputs.

How the rule is used:
- The class with the most support in each Z gets label 0, which needs no gate. On 11 modes this leaves 44 / 32 / 12 care points with a nonzero label at dE_tol = 0 / 0.3 / 1.
- Sectors (Z, l) that a physical input can reach but that carry no term get flavor angle 0. Every other sector is a don't-care for W and for the flavor fit.

Building blocks:
- **W.** `stateprep.build_W_mux` (or `build_W_givens`), with the label wires appended to the Z control register. Every term uses reference z1 = 0, so no layering is needed.
- **Flavor.** `pairterm.flavor_stage`, with the label appended to its label register.

**Lookup.**
- It is a product of multi-controlled X^s gates (`stateprep._ctrl_shift`), so it is a permutation of every basis state.
- The cubes come from a greedy cover per label trit. Each cube fixes some input trits, and every care point inside it must still need the same shift s.
- Mode `nt` uses native gates; mode `ft` uses exact Clifford+T.
- The free choice of labels is then improved by coordinate descent over relabelings per Z (`optimize_labels`), using the z1, z2 inputs.

## C7b.1 class table (11 modes)

`class_table_*.csv` has one row per ordered pair (121 rows). The columns are z1, z2, Z, E, the class index (`weights.energy_classes` order), the class λ, |f̂| on the pair, whether the pair is a care point, and the label used.

| dE_tol | non-null (Z, c) | Z with 1 / 2 / 3 / 4 non-null classes | care points by label (0/1/2/3) | label trits |
|---|---|---|---|---|
| 0 | 48 | 14 / 7 / 4 / 2 | 56 / 28 / 12 / 4 | 2 |
| 0.3 | 40 | 14 / 13 / – / – | 68 / 32 | 1 |
| 1 | 32 | 22 / 5 / – / – | 88 / 12 | 1 |

## C7b.2 / C7b.3 lookup (`lookup.csv`; cost of ONE lookup, the pair term pays it twice)

Verification is an exact sparse simulation of the truth table |x⟩|a⟩|0⟩ → |x⟩|a + lab(x)⟩|0⟩:
- every input code x and every initial label a (3^m × 3^r rows);
- the input trits must be unchanged and every ancilla clean;
- lab must be right on every care point.

All rows pass. On 11 modes, the z1,Z-input rows with greedy labels were checked on the care points only.

C7b.2: 1 trit per component. The grid is the 8 modes in {−1,0,1}² \ 0, with 4 input trits (z1, z2) and 56 care points:

| dE_tol | labels | cubes | SUM | T (ft) |
|---|---|---|---|---|
| 0, 0.3 (same classes) | greedy | 4 (4 literals each) | 132 | 156 |
| 0, 0.3 | optimised | 2 (2 literals each) | **18** | **30** |
| 1 | – | 0 (one class per Z) | 0 | 0 |

C7b.3: n = 2, 11 modes, 100 care points.

| dE_tol | label trits | inputs | labels | cubes | mean literals | SUM | T (ft) |
|---|---|---|---|---|---|---|---|
| 0 | 2 | z1,z2 (8 trits) | greedy | 26 | 3.85 | 810 | 966 |
| 0 | 2 | z1,z2 | **optimised** | 19 | 3.89 | **603** | **717** |
| 0 | 2 | z1,Z (10 trits) | optimised | 21 | 3.90 | 669 | 795 |
| 0.3 | 1 | z1,z2 | greedy | 10 | 3.20 | 234 | 294 |
| 0.3 | 1 | z1,z2 | **optimised** | 10 | 2.80 | **186** | **246** |
| 0.3 | 1 | z1,Z | optimised | 10 | 3.40 | 258 | 318 |
| 1 | 1 | z1,z2 | either | 4 | 3.00 | **84** | **108** |

- **Inputs.** Doing the lookup before the adder, on (z1, z2), is cheaper than doing it on (z1, Z) by 10–20%. It is equivalent, because the adder does not touch the label.
- **Label search.** It saves 26% at dE_tol = 0 and 21% at 0.3.
- **Ancillas.** 3–4 for the flag trees.

## C7b.4 / C7b.5 pair term vs C5 (11 modes; `pair_costs.csv`, `pair_verify.csv`)

**Verification.**
- 28 variant × treatment combinations, each at τ = 0.37, 0.9 and 2.1 (84 runs).
- Every run checks all 1089 physical columns against `evolution.U_pair` (block-wise expm of `H_nunu(dE_tol)`), with the global phase included.
- Max error is 1.7e-12. Max leakage (unphysical codes, dirty ancillas or a dirty label register) is exactly 0 in every run.
- This is the C7b.5 uncompute check on all inputs: the label returns to |0⟩.

**Totals.**

| treatment | variant | layers / label trits | SUM | T | 1q non-Cl.+T |
|---|---|---|---|---|---|
| A | NT: mux + fit (C5) | 1 / – | **920** | 48 | 778 |
| A | FT: mux + fit (C5) | 1 / – | 1100 | **336** | 698 |
| B0 | NT: C5 mux-layered + fit | 4 / – | **1424** | 196 | 1196 |
| B0 | NT: classreg mux + fit | 1 / 2 | 2393 | 912 | 1343 |
| B0 | NT: classreg, lookup on z1,Z | 1 / 2 | 2525 | 1008 | 1378 |
| B0 | FT: C5 mux-layered + fit | 4 / – | 1604 | **484** | 1116 |
| B0 | FT: classreg mux + fit | 1 / 2 | 2801 | 1770 | 921 |
| B0 | FT: C5 givens + C3 / interleaved | – | 11682 / 7614 | 11142 / 7074 | 380 / 416 |
| B0 | FT: classreg givens + C3 | 1 / 2 | 12942 | 12438 | 326 |
| B0.3 | NT: C5 mux-layered + fit | 2 / – | **1088** | 98 | 898 |
| B0.3 | NT: classreg mux + fit | 1 / 1 | 1458 | 240 | 1108 |
| B0.3 | FT: C5 mux-layered + fit | 2 / – | 1268 | **386** | 818 |
| B0.3 | FT: classreg mux + fit | 1 / 1 | 1758 | 828 | 848 |
| B0.3 | FT: C5 givens + C3 / interleaved | – | 9830 / 7166 | 9354 / 6690 | 407 / 432 |
| B0.3 | FT: classreg givens + C3 | 1 / 1 | 10112 | 9648 | 377 |
| B1 | NT: C5 mux-layered + fit | 2 / – | **1142** | 98 | 962 |
| B1 | NT: classreg mux + fit | 1 / 1 | 1254 | 146 | 967 |
| B1 | FT: C5 mux-layered + fit | 2 / – | 1322 | **386** | 882 |
| B1 | FT: classreg mux + fit | 1 / 1 | 1482 | 554 | 815 |
| B1 | FT: C5 givens + C3 / interleaved | – | 8578 / 6250 | 8154 / 5826 | 431 / 448 |
| B1 | FT: classreg givens + C3 | 1 / 1 | 8748 | 8316 | 425 |

**By piece** (NT, mux + fit; SUM, with T in brackets for the FT build of the same piece):

| dE_tol | C5 layered: W+W† / flavor | classreg: lookup+lookup† / W+W† / flavor |
|---|---|---|
| 0 | 904 / 400 (192 T) | 1206 (1434 T) / 918 / 149 (48 T) |
| 0.3 | 752 / 216 (96 T) | 372 (492 T) / 838 / 128 (48 T) |
| 1 | 806 / 216 (96 T) | 168 (216 T) / 842 / 124 (48 T) |

- **W does not get cheaper.**
  - The register removes the layers but not the specified points: there are 100 amplitudes and the same (Z, prefix) tree points either way.
  - The Fourier fit of the mux tree on (Z, label, prefix) is 2% (dE_tol = 0) to 11% (0.3) more expensive than the sum of the per-layer fits on Z alone. At dE_tol = 1 it is 4% more expensive.
- **The flavor stage is the only saving.** It becomes one stage (124–149 SUM, 48 T) instead of one per layer (108 SUM, 48 T each).
- **The lookup is the overhead.**
  - It costs more than the saved flavor stages at every dE_tol: 1206 vs 251 SUM at dE_tol = 0, 372 vs 88 at 0.3, 168 vs 92 at 1.
  - In FT (mux) it dominates the T count: 1434 of 1770 T at dE_tol = 0.
- **Givens + C3 with a class register** is 3–12% worse in T than C5's Givens W, which already handles all classes with per-class unphysical references and no lookup. The interleaved C5 Givens assembly stays the best Givens variant.
- **(B) vs (A).** The cheapest (B) circuit (C5 mux-layered) costs 1.2–1.55× the (A) pair term in SUM, and 1.15–1.45× in T.

## 28 modes (`scale28.csv`, NT, greedy labels, 300 sampled columns)

| dE_tol | variant | layers / label trits | lookup | W+W† | flavor | total SUM | check |
|---|---|---|---|---|---|---|---|
| 0 | C5 mux-layered + fit | 7 / – | – | 7956 | 1323 | 9399 | 7.5e-14, leak 0 |
| 0 | classreg mux + fit | 1 / 2 | 31572 (330 cubes) | 8452 | 547 | 40691 | 3.4e-12, leak 0 |
| 0.3 | C5 mux-layered + fit | 6 / – | – | 6774 | 1128 | 8022 | 8.6e-14, leak 0 |
| 0.3 | classreg mux + fit | 1 / 2 | 23814 (255 cubes) | 7262 | 450 | 31646 | 2.6e-12, leak 0 |

- **The gap widens on 28 modes; no crossover is in sight.** The class register costs 4× layering here.
  - The lookup grows to 255–330 cubes for 724 care points, about 95 SUM per cube for both lookups together.
  - W on (Z, label) is still 6–7% more expensive than the layered W.
  - The flavor saving (about 800 SUM) is small next to the lookup.
- In FT the classreg totals are 25680 / 19272 T, against 340 / 288 T for mux-layered.
- The label search was not run here. Even the 26% it saved on 11 modes would not close a 4× gap.

## L1c (part): one pairwise Strang step, N = 3, (B) (`step_n3.py`)

The step is K(½) P01(½) P02(½) P12(1) P02(½) P01(½) K(½), in the order of `pairwise.step_sequence(order=2)`, with no relabeling.
- Each P is a class-register pair term (NT: mux + fit; FT: mux + fit with the Clifford+T adder and lookup). It is remapped onto registers (i, j), and all pair terms share one ancilla block.
- K is the C2 mass-basis kinetic walk on each register. The step runs in the mass basis, inside U_PMNS^† / U_PMNS frames on each flavor qutrit. This is exact because H_nunu is U⊗U invariant.
- The circuit has 31 qutrits: 3 × 5 register wires plus 16 shared ancillas.

Verification.
- Sector Z_tot = (4, 0), with modes (1,−1), (1,1), (2,0). Three inputs: Slater (e, μ, τ), Slater (e, e, μ), and Slater (e, e, e) with a random flavor rotation of each orbital.
- τ = 0.9. Each run is compared with `PairwiseProduct(..., dE_tol).apply_seq` for one step.
- Max error ≤ 4.5e-13 and leakage exactly 0 for every (dE_tol, NT/FT, input).
- **The windows are distinguished.** For the three inputs, ‖U(0)ψ − U(0.3)ψ‖ = 0.19 / 0.19 / 0.27 and ‖U(0.3)ψ − U(1)ψ‖ = 0.65 / 0.60 / 0.73.
- The step itself leaks out of the antisymmetric space by 0.007–0.11 (column `antisym_leak`). This is the known pairwise-product leak of L1f; the circuit reproduces it exactly.

Cost per step (`step_costs.csv`). The step has 5 pair terms and 2 K layers; the K layers cost 78 SUM in total.

| dE_tol | NT: SUM (depth) | NT: T | FT: SUM | FT: T (T-depth) | 1q non-Cl.+T (FT) |
|---|---|---|---|---|---|
| 0 | **12043** (8892) | 4560 | 14083 | **8850** (5200) | 4707 |
| 0.3 | **7368** (6404) | 1200 | 8868 | **4140** (2470) | 4342 |
| 1 | **6348** (5162) | 730 | 7488 | **2770** (1400) | 4177 |

- The pair terms carry 99% of the SUM count.
- The same step with the C5 mux-layered pair terms would cost 5 × (pair term) + 78 = 7198 / 5518 / 5788 SUM in NT and 2420 / 1930 / 1930 T in FT. This is computed from the measured pair terms; that step was not built.
- The FT column uses the walk design of K, so it is not exact Clifford+T. Its 102 fixed angles are in the 1q column. The FT choice for K in C2 is the `flags` design; it was not swapped in here.

## Findings
- **Built, not adopted.**
  - The class register works and is exact, but on 11 and 28 modes it is the more expensive way to do (B) with the mux W in both metrics.
  - On 28 modes it costs 4× more, because the lookup grows faster than the layers it replaces.
  - Recommendation: keep C5 mux-layering for (B) in NT. In FT, keep mux-layering for the T count, or the C5 Givens W (interleaved) under per-phase costing.
  - The notes' plan "C5e: (B) without layering via a class register shared with C7b" does not pay off with a truth-table lookup.
- **What would make it win.**
  - The lookup is 19–26 multi-controlled shifts at dE_tol = 0, about 31 SUM each in NT and 38 T each in FT, paid twice.
  - Options not built:
    - share the flag trees between cubes (most cubes repeat 2–3 Z or z2 literals);
    - an ESOP-style cover that allows corrections;
    - in FT, uncompute the lookup by measurement and phase fix-up (Gidney-style), which would halve its T count.
  - Even at half price the lookup does not beat layering on 11 modes at dE_tol = 0: 603 SUM against 251 saved.
- **Label freedom matters.**
  - Choosing which class gets which label changes the lookup by up to 26% on 11 modes. On the 1-trit grid it drops from 132 to 18 SUM.
  - The search optimises the lookup only. Its effect on the W fit was not optimised.
- **dE_tol = 1 needs one label trit on 11 modes,** and only 5 Z have two classes. There the register is within 10% of layering in NT.
- **No bugs were found in the existing modules.**
  - `pairterm.flavor_stage` with the C3 multiplexer needs ≥ 3 free pool ancillas after the label. With r = 2 the default pool of 12 is too small (`ValueError` in `flavor.multiplexed_flavor_gate`), so the Givens/C3 variant uses `n_pool = 16`.

## Open
- Cheaper lookup: shared flags, a better cover, and measurement-based uncompute in FT.
- 35 modes (15 layers in C5): not built. On 28 modes the lookup grows faster than the layers it replaces, so a crossover there is unlikely.
- An FT step with the `flags` kinetic layer and the C5 Givens pair terms; the relabeling twirl over several steps (L1c); N = 4 (needs C9d).
