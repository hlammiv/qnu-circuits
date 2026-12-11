# C5w: a cheaper state preparation W (pair term, treatment (B))

Code:
- `qnu/muxw.py` (new): half-line Möttönen trees, value-aware line fits, tree-order search, the pair term `pair_term_mux2` with a shared Φ, a shared flavor frame, label offsets, and the reflection canonicalization S.
- `qnu/assembly_b.py`: new option `pair_design="mux2"` (with `pair_opts`). The default is unchanged.
- tests: `tests/test_muxw.py`.

Scripts (from the `qnu-circuits` root):
- `c5w.py [w] [pair] [ablate] [ft] [step] [depth] [g28]`: writes `c5w.json`. Sections with `order="search"` take about 2 min per pair term. `step` takes about 1 h; wrap it in the shared `flock`.
- `plot.py`: writes `c5w.png/.pdf`.

Setup: 11-mode grid `grid.modes(3, True)`, `Params(mu=0.3, dm21=0.3, dm31=1.0)`, `n_pool=4`, our adder. "Old" is the committed C5 mux-layered pair term (`pair_term_circuit(design="mux", flavor="fit")`). "New" is `pair_term_mux2(sym="y", fit="best", order="search")`. SUM counts are after `merge_1q`, except the W-alone and FT rows, which are unmerged (the same convention as c5).

![C5w](c5w.png)

## Headline

- **Pair term, (B), 11 modes:** 1424 / 1088 / 1142 → **681 / 548 / 543 SUM** at ΔE_tol = 0 / 0.3 / 1 (0.48–0.50×). Two-qutrit depth drops from 1183 / 933 / 980 to 520 / 409 / 411, and rotations from 980 / 750 / 812 to 276 / 213 / 231. Exact on all 1089 columns.
- **Assembled (B) step, 11 modes:** 7159 / 5479 / 5749 → **3444 / 2779 / 2754 NT SUM** at N = 3 and 14292 / 10932 / 11472 → **6862 / 5532 / 5482** at N = 4 (0.48–0.51×). Checked against `PairwiseProduct`.
- **FT:** the T count per step barely moves (N = 3: 2420 / 1930 / 1930 → 2310 / 1900 / 1900), because the adder and the controls set it. Rotations per step drop about 3.5× (4900 → 1380 at N = 3, ΔE_tol = 0).
- **C5g, mux vs Givens.** The new mux (A) pair term (T 336, 563 model-(ii) units) now uses fewer rotation units *and* about 20× fewer T than the Givens W (G/C3: T 6888, 627 units). **Mux wins for any per-rotation cost at 11 modes.** This reverses the c5 conclusion, which favored Givens under model (ii).
- **(A) W alone:** 346 → 152 SUM. **(A) pair term:** 920 → 479 SUM.
- **28 modes (A), without `fit="best"`:** W 2282 → 1354 and pair term 4900 → **1985 SUM (0.41×)**.

## C5w.1 What changed in W

The pair term is A† W M W† A. With the new pieces it becomes

A† Φ S† [F_head (Π_j T_j M_j T_j†) F_tail] S Φ† A.

- **Half lines.** Each uniformly controlled R01/R12 in the tree is Vt† D Vt, where D is a diagonal walked over Fourier lines. Only the difference F(c,1) − F(c,0) = θ(c) matters, because the mean goes into a branch phase and F(c,2) acts on an unoccupied eigenvector. One line with an arbitrary level vector then carries 2 constraints, so the walk needs half the lines. The junk phases are absorbed by Φ.
- **Shared Φ.** Φ is diagonal in Z and commutes with every M_j, so one Φ serves all layers. Φ is fitted to arg f̂ minus the simulated leaf phases.
- **Shared flavor frame.** The flavor basis change (relmap, B12, and the b part of h) is done once, outside the layer loop.
- **Label offsets.** The label diagonal D_j(label, h) may carry a free α_j(label). The closing Φ compensates for it, which lets the label fit use half lines too.
- **Reflection S.** S sets a flag f = [Z_y < 0] (a shift lookup into an adder ancilla) and negates Z_y and z1_y under control of f. |f̂| is invariant under the reflection, so the trees and the flavor stages see only Z_y ≥ 0. The conjugated phases stay in Φ, which sits outside S. S costs 17 SUM per side.
- **Value-aware fits (`fit="best"`).** The tree angles take only 2–3 distinct values. An orthogonal matching pursuit over lines (weights by Hamming weight, capped at weight 1..m) finds much sparser exact fits than the rank-greedy fit, and the cheapest walk is kept.
- **Order search (`order="search"`).** The six best tree orders by rank-fit cost are rebuilt with `fit="best"`, and the one with the fewest SUM is kept.

## C5w.2 W alone, treatment (A), 11 modes

`check_W` passes on every block of every variant (err ≤ 1e-13, leak 0). Counts are unmerged.

| variant | SUM | two-qutrit depth | rotations | single | general | units (ii) |
|---|---|---|---|---|---|---|
| old mux | 346 | 341 | 307 | 35 | 261 | 589 |
| half | 213 | 207 | 179 | 21 | 158 | 369 |
| half+search | 195 | 190 | 164 | 24 | 139 | 334 |
| half+best | 162 | 156 | 121 | 8 | 110 | 260 |
| half+best+search | 152 | 147 | 118 | 9 | 100 | 241 |
| single-level | 236 | 228 | 212 | 170 | 39 | 280 |
| single-level+best | 217 | 211 | 189 | 148 | 38 | 256 |
| half+best, 3 pivots | 220 | 130 | 121 | 8 | 110 | 260 |

- The half-line tree alone takes W from 346 to 213 SUM. Value-aware fits and the order search bring it to **152 SUM (0.44×)** and cut model-(ii) units from 589 to 241.
- Single-level lines (C5g) cost more SUM (217–236) for about the same units (256–280). A general diagonal on one line equals two single-level gates in model (ii), so this is as expected.

## C5w.3 One pair term, 11 modes

Every new circuit was checked on all 1089 physical columns at t = 0.37 and 2.1. The max error was ≤ 6e-14 (global phase included), with 0 leak and clean ancillas.

| term | ΔE_tol | SUM old → new | depth old → new | rotations old → new | units (ii) old → new |
|---|---|---|---|---|---|
| (A) | – | 920 → **479** (0.52×) | 800 → 365 | 664 → 226 | 1223 → 527 |
| (B) | 0 | 1424 → **681** (0.48×) | 1183 → 520 | 980 → 276 | 1728 → 614 |
| (B) | 0.3 | 1088 → **548** (0.50×) | 933 → 409 | 750 → 213 | 1380 → 503 |
| (B) | 1 | 1142 → **543** (0.48×) | 980 → 411 | 812 → 231 | 1534 → 547 |

New SUM by piece (old: adder / W / flavor):

| term | adder | Φ + Φ† | S + S† | trees T, T† | flavor | old W | old flavor |
|---|---|---|---|---|---|---|---|
| (A) – | 120 | 108 | 34 | 144 | 73 | 692 | 108 |
| (B) 0 | 120 | 84 | 34 | 196 | 247 | 904 | 400 |
| (B) 0.3 | 120 | 94 | 34 | 164 | 136 | 752 | 216 |
| (B) 1 | 120 | 104 | 34 | 150 | 135 | 806 | 216 |

- W proper (Φ + S + trees) is now 40–46% of the pair term (it was 64–75%).
- At ΔE_tol = 0 the flavor stage is the largest single piece: flag tree on z1 = 0 at 36 SUM per layer, plus h.

Ablation (each row adds one option, (B), sampled columns every 5th, all exact):

| step | ΔE_tol = 0 | 0.3 | 1 |
|---|---|---|---|
| old (C5 mux-layered) | 1424 | 1088 | 1142 |
| + half lines | 1060 | 800 | 826 |
| + shared Phi | 1056 | 792 | 824 |
| + shared flavor frame | 1026 | 782 | 814 |
| + label offsets | 980 | 760 | 792 |
| + reflection S | 805 | 662 | 695 |
| + value-aware fits | 709 | 574 | 619 |
| + order search | 681 | 548 | 543 |

## C5w.4 Per Trotter step, assembled (B), 11 modes

`build_assembly_b(..., pair_design="mux2", pair_opts=NEW)`, order 2, layers-cyclic. Per-step counts exclude the one-time offset, which is unchanged. Checks: 3 compiled steps vs `PairwiseProduct` classical states (≤ 2e-13, 0 leak) for every NT case and for N = 3 FT. N = 3 NT is also checked with 1 step on the plain simulator.

| N | ΔE_tol | NT SUM old → new | depth old → new | FT SUM old → new | FT T old → new | rotations old → new | check |
|---|---|---|---|---|---|---|---|
| 3 | 0 | 7159 → **3444** (0.48×) | 5923 → 2609 | 8059 → 4344 | 2420 → 2310 | 4900 → 1380 | 2e-13, direct 5e-14; FT 4e-13 |
| 3 | 0.3 | 5479 → **2779** (0.51×) | 4667 → 2054 | 6379 → 3679 | 1930 → 1900 | 3750 → 1065 | 9e-14, direct 2e-14; FT 3e-13 |
| 3 | 1 | 5749 → **2754** (0.48×) | 4908 → 2064 | 6649 → 3654 | 1930 → 1900 | 4060 → 1155 | 9e-14, direct 1e-13; FT 3e-13 |
| 4 | 0 | 14292 → **6862** (0.48×) | 11839 → 5210 | 16092 → 8662 | 4840 → 4620 | 9800 → 2760 | 2e-13 |
| 4 | 0.3 | 10932 → **5532** (0.51×) | 9323 → 4100 | 12732 → 7332 | 3860 → 3800 | 7500 → 2130 | 8e-14 |
| 4 | 1 | 11472 → **5482** (0.48×) | 9809 → 4120 | 13272 → 7282 | 3860 → 3800 | 8120 → 2310 | 8e-14 |

- The T count hardly moves, because T comes from the adder and the Clifford+T controls, not from W. The rotation count drops by about 3.5×.

## C5w.5 FT (C5g): mux vs Givens, (A) pair term, 11 modes

Clifford+T adder, no 1q merging, gate-type census as in `analysis/c5/recount_by_type.py`. Givens rows are from c5. Model (i) counts every non-Clifford+T gate as 1 unit. Model (ii) counts single-level = 1, general diagonal = 2, two-level = 2, and excludes the ζ9 class.

| variant | T | ζ9 | single | general | nondiag | units (i) | units (ii) |
|---|---|---|---|---|---|---|---|
| Givens G/C3 | 6888 | 120 | 39 | 0 | 294 | 453 | 627 |
| Givens G/interleaved | 5454 | 120 | 53 | 0 | 294 | 467 | 641 |
| (A) old M/fit | 336 | 22 | 77 | 565 | 34 | 698 | 1275 |
| (A) new | 336 | 20 | 17 | 223 | 50 | 310 | 563 |
| (A) new single-level | 338 | 26 | 203 | 103 | 50 | 382 | 509 |
| (B) 0: old M/fit | 484 | 24 | 251 | 705 | 136 | 1116 | 1933 |
| (B) 0: new | 462 | 54 | 44 | 212 | 146 | 456 | 760 |
| (B) 0: new single-level | 462 | 90 | 204 | 87 | 146 | 527 | 670 |

- **(A), 11 modes: new mux dominates Givens.** It has fewer T (336 vs 5454–6888) and fewer units in both models: (i) 310 vs 453–467, and (ii) 563 vs 627–641. No break-even point remains, because new mux is cheaper at any T-per-unit cost. (c5 found Givens better under model (ii) once a rotation cost more than about 10 T.)
- **Single-level lines (C5g)** trade SUM for units. In (A), SUM goes 659 → 737 and model-(ii) units 563 → 509. In (B) 0, SUM goes 861 → 940 and units 760 → 670. So single-level is the FT choice under model (ii), and general lines are the NT choice.
- The (B) T count (462 at ΔE_tol = 0) comes from the flavor-stage controls and the adder, not from W. Per step, T moves only from 2420 to 2310 (N = 3).
- Phase-gradient synthesis of the single-level phases was not built. Every line phase here is one rotation.
- Givens has not been redone with the new ideas (S, shared Φ). Its counts are from c5.

## C5w.6 Depth (C5d)

- **Walk pivots don't pay in the pair term** ((B) 0.3, sampled columns, all exact):

  | pivots r | 1 | 2 | 3 | 4 | 5 |
  |---|---|---|---|---|---|
  | SUM | 548 | 622 | 676 | 724 | 728 |
  | depth | 409 | 409 | 435 | 442 | 443 |
  | tree depths | 51, 23 | 54, 27 | 61, 30 | 64, 33 | 64, 33 |

  - After the value-aware fits the walks are short (a few lines per node), so copying the target costs more than the parallelism saves.
  - For W alone the trade still works: half + best goes from 162 SUM / depth 156 to 220 SUM / depth 130 with 3 pivots.
- **What depth is left is serial.** Depth/SUM is about 0.75: adder → Φ → S → flavor → trees, with each layer depending on the one before. The new design cuts depth by the same factor as SUM, 0.43–0.44× per pair term and 0.42–0.45× per step.
- Ancilla-for-depth across pieces was not tried. One example would be running Φ alongside the adder of the next pair, as a cross-pair merge.

## C5w.7 28 modes, treatment (A)

Rank fits only. `fit="best"` (OMP over all lines) took more than 15 min for W alone and was dropped at this size. W is checked with `check_W` on every block; the pair term on 400 random columns (err ≤ 4e-13, leak 0).

| circuit | SUM | depth | rotations | units (ii) |
|---|---|---|---|---|
| W old | 2282 | 2282 | 2121 | 3609 |
| W half | 1378 | 1376 | 1243 | 2222 |
| W half+search | 1354 | 1354 | 1229 | 2287 |
| pair old | 4900 | 4781 | 4399 | 7327 |
| pair half | 3092 | 2984 | 2643 | 4569 |
| pair sym y | 2315 | 2201 | 1888 | 3735 |
| pair sym xy | 1985 | 1831 | 1537 | 3129 |

- Reflection canonicalization pays more at 28 modes, because both axes have a nonzero orbit. The pair term goes 4900 → 1985 (0.41×), and model-(ii) units go 7327 → 3129.

## Verification

- `tests/test_muxw.py`: line fits and walks exact for the rank, OMP, best, and single-level methods. Shift lookup and controlled negation. W_mux2 `check_W` for 4 variants, with clean ancillas on random inputs. The pair term on sampled columns for 8 option combinations, including single-level (B). All options off reproduces 1424 SUM. All-columns test (slow). Assembled (B) step on a small grid (N = 3, 4) and on 11 modes (N = 3).
- The existing `test_stateprep.py`, `test_pairterm.py`, and `test_assembly_b.py` still pass, and the defaults reproduce the committed numbers.

## Open items

- **The flavor stage is the largest piece of the new (B) pair term at ΔE_tol = 0** (247 of 681 SUM). Its flag tree on z1 = 0 costs 36 SUM per layer.
  - A native AND node can't be made cheaper with Clifford phases over Z_3 (checked).
  - Next options: share the flag across layers, or fold it into the tree's last level.
- **Not built:**
  - Junction merges between adjacent pieces (Φ† with S, T_j with T_{j+1}†).
  - Phase-gradient synthesis for the single-level line phases.
  - Pivots for the Φ and label walks (only the tree walks have them).
- The Z_y = 0 self-symmetry is not exploited. S maps that line to itself.
- **Build time.** `order="search"` with `fit="best"` takes about 2 min per pair term. At 28 modes `fit="best"` is too slow; it needs a faster OMP, for example one restricted to low-weight lines.
- `fit_lines(line_gate="single")` now falls back to adding the second level of a line when one level per line can't reach full rank. That line then becomes a general phase, at the same model-(ii) cost. Without the fallback, the (B) single-level FT row failed.
- FT rows are for one pair term only. The per-step FT census uses general lines (`NEW`); a single-level step was not assembled.
