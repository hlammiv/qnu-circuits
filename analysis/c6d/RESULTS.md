# C6d: cheaper collective-step groups for treatment (A)

![c6d](c6d.png)

*(a) Cost of one order-2 (A) step on 11 modes at N = 4, the Z₉×Z₉ twirl divided by the cyclic Z₂₈ twirl, by gate kind. The dotted line is the point ratio 161/55. (b) Trotter constant K = err(6)/δt² (phase-fixed) per all-e Slater state at δt = 0.2, Z₉×Z₉ against cyclic; every state at N = 3 (165) and N = 4 (330). (c) T-equivalents to t = 6 at ε = 1e-3 (Clifford+D measured, (A) 11 compiled-census ratios, as L3cd). (d) Cost per special column of a rank-r basis change on the 11-mode register (generic Givens synthesis, random complex columns).*

## Answer

- **Neither idea pays. Keep the cyclic L = 28 twirl with 3 groups per point.**
- **(1) A power-of-3 twirl is 4.0–4.6x more expensive to t = 6.**
  - The only exact power-of-3 twirl on 11 modes is Z₉×Z₉ (81 points). With it every T phase is Clifford or one T gate, which removes 216 of the 233 N general diagonals per step.
  - Everything else scales with the point count (161 instead of 55 per order-2 step), so the step costs **2.9x** more:

    | quantity | cyclic Z₂₈ | Z₉×Z₉ |
    |---|---|---|
    | NT SUM | 6503 N + 501 C(N,2) | 19011 N + 1455 C(N,2) |
    | FT T | 12870 N | 37850 N |
    | non-diagonal rotations | 2366 N | 6924 N |
    | single-level phases | 334 C(N,2) | 970 C(N,2) |
    | general diagonals | 233 N | 17 N |

  - The Trotter constant also grows. The max-over-states phase-fixed K is 2.1x / 2.3x / 2.4x the cyclic value at N = 3 / 4 / 5, so a run needs 1.5x more steps.
  - **Totals to t = 6, ε = 1e-3 (Clifford+D measured):**
    - N = 4: 6.4e8 → 2.7e9 T-eq (4.2x);
    - N = 32: 4.9e10 → 2.2e11 (4.6x);
    - NT SUM is 4.3–4.5x higher at every N.
  - **No other grid has an exact power-of-3 twirl, apart from two small ones.** An exponent-9 quotient exists only on z₂-flux (4 modes: Z₃×Z₃, 9 points instead of 6, all phases Clifford) and z₂-full (12 modes: Z₉×Z₉, 81 instead of 35). The 20-, 28-, 35-, 48- and 80-mode grids need exponent ≥ 27, so the phases are 2π/27 or finer and still need synthesis.
- **(2) Larger-rank commuting groups cannot beat the cyclic twirl by more than about 1.2x, and no construction found reaches that.**
  - **Lower bound.** The operator Schmidt rank of G across the particle cut is 89 on 11 modes. A frame with r special columns contributes Schmidt rank ≤ r² (all its groups together), and one group contributes ≤ r.
    - With rank-2 frames, at least 23 frames are needed; the twirl uses 28 (factor 1.22).
    - Every rank-2 decomposition needs at least 45 groups; the twirl uses 84.
    - With full-rank (11-column) groups, at least 9 groups are needed, and each needs its own full-register basis change.
  - **Merging two twirl points into one rank-4 frame with the same 3 group types is impossible.** It needs V_k ⊥ T_δ V_k. Minimized over every character of Z² (a 721² grid of the torus), the largest overlap stays ≥ 0.072 (11 modes) and ≥ 0.053 (28 modes). Over the actual twirl characters it stays ≥ 0.10 / 0.065.
  - **Packing m twirl points into one frame of rank 2m is always exact, but it is not cheaper.**
    - A basis change costs about 50–65 SUM per special column up to r = 8 (40 at r = 11), so W per point barely changes.
    - Inside the frame, each point then needs a unitary on a 2-qutrit flag register (8-column: 63 SUM, 30 non-diagonal rotations).
    - Example, m = 4 on 11 modes, per particle and point: about 271 SUM and 76 non-diagonal rotations. Today: 98 SUM and 44 rotations (C6c W), or 242 / 72 with the same generic synthesizer.
  - **Full-rank frames lose on the pair term.** A generic symmetric 11×11 pair phase has 55 free cross terms against 3 per group now, so its rotation count per pair grows several-fold.
  - **The regime not excluded by the bounds:** a few rank ≤ 8 frames, each carrying many cheap flag-register groups. No exact decomposition of that form is known.

## What was built

- **`qnu.twirl` (opt-in; defaults unchanged).**
  - `build_twirl(..., product=(L1, L2))` twirls over Z_L1×Z_L2, using `find_label_product` (exhaustive search over (a1, a2)).
  - Point k is the character (k mod L1, k // L1). The inner generator T_1 follows every point, and the outer one (`T_layer_outer`) follows every L1-th point (`outer_after`).
  - `Twirl.T`, `point_target_apply`, `collective_step_circuit` and `count_point` handle the product twirl. `Twirl` gained the fields `a_out`, `L_in`, `ell_out` and the properties `L_inner`, `L_outer`.
- **`qnu.assembly`.** In ordering kg, `build_assembly` with a product twirl adds the outer-generator layers. In the order-2 step they sit after every L1-th forward point and, mirrored, before the matching backward point. Ordering gk raises NotImplementedError.
- **`tests/test_twirl.py`**, four new tests:
  - Z₉×Z₉ reconstruction of G and H on A (11 modes);
  - every Z₉×Z₉ T phase is Clifford or T (the cyclic one has synthesized phases);
  - Z₃×Z₃ on the 4-mode grid: the step circuit and the assembled circuit at orders 1 and 2 equal the classical product, and gk raises;
  - one Z₉×Z₉ point on 11 modes against the exact group exponentials (FT).

## Verification

- **The assembled Z₉×Z₉ circuit equals the classical collective product of the same twirl.** It was run with the C6c preset W, fusion, antisymmetrizer, frames and walk kinetic, for 2 order-2 steps at δt = 0.2 from three Slater states:
  - NT, N = 2: max error 1.6e-13;
  - NT, N = 3: 4.0e-14;
  - FT, N = 2: 1.4e-11.

  Register leak is 0, prep leak 0, and the output stays antisymmetric to 5e-15.
- **The census laws are exact** on N = 2–5 (residual 0). The cyclic census reproduces `analysis/l3` `census_A11` gate kind by gate kind at N = 2–5, NT and FT.
- **The cyclic Trotter runs reproduce `analysis/l3e6`**, every state rerun identical. The cyclic totals reproduce `l3cd.json` exactly (ratio 1.0000).
- **Every rank-r W was checked on its r columns**: error ≤ 8e-14, ancillas clean.
- **Tests on the server:** the full default suite passes (911 passed, 2 skipped, 71 slow deselected), including the new tests.

## Trotter constant (11 modes, t = 6, order 2, μ = 0.3)

| N | states | δt | max K_pf cyclic | max K_pf Z₉×Z₉ | ratio | median per-state ratio |
|---|---|---|---|---|---|---|
| 3 | all 165 | 0.2 | 2.15 | 4.49 | 2.09 | 1.79 |
| 3 | top 3 (of cyclic) | 0.05 | 2.14 | 4.56 | 2.13 | 1.92 |
| 4 | all 330 | 0.2 | 2.41 | 5.41 | 2.24 | 1.91 |
| 4 | top 5 (of cyclic) | 0.05 | 2.40 | 5.56 | 2.31 | 2.11 |
| 5 | top 10 + 10 (18) | 0.2 | 2.83 (all 462) | 6.71 | 2.37 | 1.99 |

- **The per-state ratio spreads widely.** It runs from 0.08x to 13x (raw K), but the maximizers are the same corner-family states.
- **The totals use** K_p99(N) = (largest Z₉×Z₉ K_pf of any run at N) / (L3cd K_max at N). Beyond N = 5 they use the N = 5 ratio of 2.37.
- **Grouping is the reason the Trotter error changes.** The same G is split into 243 factors instead of 84, in a different order, and the second-order error is larger, not smaller.

## Costs in detail

- **Twirl lengths by grid** (`parts/labels.json`):
  - cyclic L: z₂…z₅ flux 6 / 28 / 66 / 125; full 35 / 105 / 183 / 323;
  - smallest index-3^m sublattice avoiding all Z differences: 9 / 81 / 81 / 243 and 81 / 243 / 243 / 729.
  - Exponent ≤ 9 exists only on z₂-flux and z₂-full and z₃-flux. z₄-flux has index-81 lattices, but only Z₈₁ and Z₃×Z₂₇.
- **Rank-r basis change on 11 modes** (`parts/rank.json`; generic synthesis, mean of 2 random draws):

| r | NT SUM | FT T | FT non-diag. rotations |
|---|---|---|---|
| 2 | 121 | 252 | 36 |
| 4 | 265 | 552 | 64 |
| 8 | 417 | 828 | 92 |
| 11 | 445 | 876 | 98 |

  - Reference two-column W:
    - C6 generic: 104 / 216 / 30;
    - C6c preset: 49 / 96 / 22. The C6c preset uses the real ĉ, ŝ structure.
  - Flag-register unitaries on 2 qutrits:
    - 2 columns: 28 SUM, 15 rotations;
    - 8 columns: 63 SUM, 30 rotations.
- **Operator Schmidt rank of G:**

| grid | modes | Schmidt rank | cyclic L | groups |
|---|---|---|---|---|
| z₃-flux | 11 | 89 | 28 | 84 |
| z₄-flux | 20 | 213 | 66 | 198 |
| z₃-full | 28 | 327 | 105 | 315 |

  - The rank-2 frame bound ⌈SR/4⌉ is 23 / 54 / 82, so the twirl is within 1.22x / 1.22x / 1.28x of it on these three grids.

## Files and how to run

Run everything from the `qnu-circuits` root. Each job writes its own json to `parts/`.
- `c6d.py labels | census | verify | trotter | rank | fit`. The script header documents the options.
- `run_all.sh` runs everything with two single-threaded lanes, in about 75 min. `run_dt.sh` runs the δt-convergence checks, in about 10 min.
- `fit` writes `c6d.json`:
  - the laws;
  - the Trotter ratios;
  - the totals, priced with `analysis/l3cd` `price()` on the model census and on the (A) 11 compiled ratios;
  - the rank data.
- `plot.py` draws `c6d.png` and `c6d.pdf`.
