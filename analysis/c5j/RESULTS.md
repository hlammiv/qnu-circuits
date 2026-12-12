# C5j: flag-aware trees, free inactive labels, one global z1 frame

![C5j](c5j.png)

Code:
- `qnu/muxw.py` (additive). New `pair_term_mux2` options:
  - `inactive="auto"` relaxes the label diagonal D_j.
  - `order="flag"` runs the flag-aware tree search.
  - `tree_spec=[(order, fit), ...]` replays a searched tree choice per layer.
  - `z1_frame=[(i, j, s)]` applies one global linear change of z1.
  - `inactive="free"` exists as a negative result.
- New helpers: `flag_tree_search`, `inactive_ok`, `prune_label_free`, `inert_terms`, `frame_map`, `frame_circuit`, `framed_terms`.
- Defaults (`inactive="fixed"`, no frame, no spec) give the C5h circuit op for op. All options pass through `assembly_b.build_assembly_b(..., pair_opts=...)`.
- Tests: additions to `tests/test_muxw.py`.

Scripts (from the `qnu-circuits` root):
- `search.py order|frames --dE x [--inactive auto] [--fits best] [--reverse]`: the searches. They write `search_order_<dE>_<inactive>.json` and `search_frames_<dE>_auto_best.json`.
  - An order search takes 4–12 min per window.
  - A frame scan takes 27 × 4–9 min per window, and was run as two workers per window.
- `c5j.py pair step --dE x --out c5j_<part>.json`: verification and census of every variant. `merge.py` merges the parts into `c5j.json`. This takes about 30–45 min per window.
- `plot.py` writes `c5j.png/.pdf`. `tables.py` prints the tables below from `c5j.json` and the search files.

Setup: as C5h. 11 modes, `Params(mu=0.3, dm21=0.3, dm31=1.0)`, `sym="y", fit="best"`, `flag="support", junction=True`.
- NT counts are after `merge_1q`.
- FT counts use the Clifford+T adder with `ft_opt="mbu"`, on the executed branch. Both branches are equal.

Variants:

| name | trees | labels | frame |
|---|---|---|---|
| **c5h** | C5w `order="search"` | fixed | – |
| **order** | flag-aware search (`search_order_<dE>_fixed`) | fixed | – |
| **auto** | C5h trees | `inactive="auto"` | – |
| **both** | flag-aware search with D_j in the objective (`search_order_<dE>_auto`) | `inactive="auto"` | – |
| **c5j** | the cheapest NT choice of the frame scan (`search_frames_<dE>_auto_best`) | `inactive="auto"` | best frame |

**Which numbers are which.** Every number in the "Verified" tables comes from `c5j.json`. Each of those circuits was checked on all 1089 physical columns of the pair term: NT at t = 0.37 and 2.1, FT at t = 0.37, global phase included, leak 0. The assembled steps were checked against `PairwiseProduct` over 3 compiled steps, and for N = 3 also over 1 step on the plain simulator of the whole circuit. Numbers marked "search" come from `search_*.json`: they are pair-term NT SUM without the junction merge and were not simulated on every column. Only the chosen configurations were verified.

## Headline

- **Pair term, NT:** 597 / 508 / 509 → **569 / 496 / 487 SUM** at ΔE_tol = 0 / 0.3 / 1 (−5%, −2%, −4%).
  - Two-qutrit depth: 454 / 377 / 383 → 432 / 369 / 375.
  - Rotations: 276 / 213 / 231 → 260 / 205 / 218.
- **Pair term, FT (MBU):** 144 / 122 / 128 → **144 / 124 / 124 T** with the c5j choice. The "both" variant (no frame) gives **144 / 122 / 126**.
  - So the best FT choice per window is 144 / 122 / 124: c5j at ΔE_tol = 0 and 1, "both" at ΔE_tol = 0.3.
  - FT SUM: 659 / 582 / 577 → 631 / 570 / 561.
- **Assembled step (c5j):**
  - NT SUM: 0.95 / 0.98 / 0.96× (N = 3: 3024 / 2579 / 2584 → 2884 / 2519 / 2474).
  - FT T: 1.00 / 1.02 / 0.97× (N = 3: 720 / 610 / 640 → 720 / 620 / 620).
  - Rotations per step: −4% to −6%.
- **Where the gain comes from:**
  - The D_j relaxation (`inactive="auto"`) is the largest single piece: −8 to −10 SUM and −5 to −8 rotations per pair term, free of trees and T.
  - The flag-aware order gives −12 / 0 / −4 SUM.
  - A frame gives −4 / −4 / −10 SUM.
  - The global frame does **not** give the ≈ 16 SUM the C5h notes hoped for.

## Verified: one pair term (11 modes, all 1089 columns)

| ΔE_tol | variant | NT SUM | NT depth | D_j SUM | FT SUM | FT T | rotations | max err |
|---|---|---|---|---|---|---|---|---|
| 0 | c5h | 597 | 454 | 69 | 659 | 144 | 276 | 5.3e-14 |
| 0 | order | 585 | 436 | 69 | 647 | 144 | 276 | 3.2e-14 |
| 0 | auto | 587 | 444 | 59 | 649 | 144 | 268 | 4.9e-14 |
| 0 | both | 573 | 424 | 57 | 635 | 144 | 266 | 3.2e-14 |
| 0 | **c5j** | **569** | 432 | 57 | 631 | 144 | 260 | 3.3e-14 |
| 0 | free (negative) | 758 | 580 | 34 | – | – | 326 | 3.1e-14 |
| 0.3 | c5h | 508 | 377 | 42 | 582 | 122 | 213 | 4.0e-14 |
| 0.3 | order | 508 | 377 | 42 | 582 | 122 | 213 | 3.6e-14 |
| 0.3 | auto | 500 | 369 | 34 | 574 | 122 | 205 | 4.0e-14 |
| 0.3 | both | 500 | 369 | 34 | 574 | **122** | 205 | 3.5e-14 |
| 0.3 | **c5j** | **496** | 369 | 34 | 570 | 124 | 205 | 3.8e-14 |
| 0.3 | free (negative) | 564 | 437 | 28 | – | – | 251 | 3.1e-14 |
| 1 | c5h | 509 | 383 | 41 | 577 | 128 | 231 | 2.5e-14 |
| 1 | order | 505 | 377 | 41 | 579 | 126 | 231 | 2.5e-14 |
| 1 | auto | 501 | 375 | 33 | 569 | 128 | 226 | 2.5e-14 |
| 1 | both | 497 | 369 | 33 | 571 | 126 | 226 | 2.5e-14 |
| 1 | **c5j** | **487** | 375 | 33 | 561 | **124** | 218 | 2.9e-14 |
| 1 | free (negative) | 585 | 441 | 25 | – | – | 275 | 2.7e-14 |

Leak is 0 everywhere, and FT T is equal on both measurement branches. The `free` variant was checked NT only. "D_j SUM" is the total over all layers of the label-diagonal walks.

Per-layer structure (NT; flags and D_j lines per layer; tree order as z1-trit sequence):

| ΔE_tol | variant | flag SUM per side | D_j lines | labels (free) | trees | frame |
|---|---|---|---|---|---|---|
| 0 | c5h | 8/8/8/7 | 19/19/15/12 | 19/19/15/15 | 0123; 0231; 0123; 2013 | – |
| 0 | both | 8/8/7/7 | 17/13/13/12 | 19(2)/15(2)/15(3)/15(2) | 0213; 0231; 3012; 0123 | – |
| 0 | c5j | 9/8/7/7 | 17/13/13/12 | 19(2)/15(2)/15(3)/15(2) | 1203; 2013; 0312; 0123 | z1[0] −= z1[1] |
| 0.3 | c5h | 8/8 | 19/19 | 19/19 | 0231; 0213 | – |
| 0.3 | both | 8/8 | 17/13 | 19(2)/15(2) | 0213; 0213 | – |
| 0.3 | c5j | 7/8 | 17/13 | 19(2)/15(1) | 0213; 0321 | z1[3] += z1[2] |
| 1 | c5h | 12/7 | 19/17 | 19/19 | 0213; 0123 | – |
| 1 | both | 9/7 | 19/12 | 19(0)/15(0) | 2103; 2013 | – |
| 1 | c5j | 8/7 | 19/12 | 19(0)/15(0) | 2013; 2013 | z1[0] += z1[1] |

All searched trees use `fit="best"`.

## Verified: per Trotter step

Order 2, layers-cyclic, δt = 0.1, walk kinetic, after `merge_1q`. Old = C5h, new = c5j.

| N | ΔE_tol | NT SUM | NT depth | FT SUM | FT T | rotations | max err (3 steps) |
|---|---|---|---|---|---|---|---|
| 3 | 0 | 3024 → **2884** (0.95×) | 2279 → 2169 | 3334 → 3194 | 720 → **720** | 1380 → 1300 | 2.2e-13 |
| 3 | 0.3 | 2579 → **2519** (0.98×) | 1894 → 1854 | 2949 → 2889 | 610 → **620** (1.02×) | 1065 → 1025 | 1.9e-13 |
| 3 | 1 | 2584 → **2474** (0.96×) | 1924 → 1884 | 2924 → 2844 | 640 → **620** (0.97×) | 1155 → 1090 | 1.8e-13 |
| 4 | 0 | 6022 → **5742** (0.95×) | 4550 → 4330 | 6642 → 6362 | 1440 → **1440** | 2760 → 2600 | 2.1e-13 |
| 4 | 0.3 | 5132 → **5012** (0.98×) | 3780 → 3700 | 5872 → 5752 | 1220 → **1240** (1.02×) | 2130 → 2050 | 1.7e-13 |
| 4 | 1 | 5142 → **4922** (0.96×) | 3840 → 3760 | 5822 → 5662 | 1280 → **1240** (0.97×) | 2310 → 2180 | 1.6e-13 |

Piece leak is 0 for every step. For N = 3, one step on the plain simulator of the whole circuit agrees to ≤ 1.1e-13, with leak 0. The C5h rows reproduce `analysis/c5h` exactly. For FT at ΔE_tol = 0.3, the step with the "both" pair term (no frame) would keep C5h's 610 / 1220 T. That follows from the pair-term table above but was not assembled.

## Search (pair-term NT SUM without junction; not verified column by column)

| ΔE_tol | flag-aware order | + auto, D_j in objective | best frame (auto) | frames tried |
|---|---|---|---|---|
| 0 | 585 | 573 | 569 (z1[0] −= z1[1]; ties: z1[1] −= z1[0], z1[2] += z1[3]) | 27 (569–641) |
| 0.3 | 508 | 500 | 496 (z1[3] += z1[2]) | 27 (496–560) |
| 1 | 505 | 497 | 487 (z1[0] += z1[1]) | 27 (487–565) |

- The C5h trees without junction cost 599 / 508 / 509 SUM in the same measure.
- The order search tries all 24 orders × fits ('best', 'rank') per layer, a full search rather than C5h's 6-order prefilter.
- The objective is 2 SUM(T) + 2 flag SUM per side, plus D_j SUM in auto mode.
- The frame scan tries the identity, all 24 single moves z1[i] += ±z1[j], and the two two-move frames given by the C5h flag forms. Each frame gets a full order search ('best' fits only).

## Findings

- **D_j: inactive labels need only one constraint, not two (`inactive="auto"`).**
  - In layer j, a Z with no class in that layer only needs D_j(l, 1) = D_j(l, 0).
  - Its h = 2 value is a don't-care whenever h = 2 cannot occur for that Z. That is the case when T_j† never reaches z1 = 0 from its physical inputs, and the layer's flag forms are nonzero on every code it does reach. `inactive_ok` checks this by simulation.
  - Such Z also become wildcards in the label pruning. That is where most of the gain comes from: labels drop from 19 to 15 in the later layers.
  - Result: D_j goes from 69 / 42 / 41 to 57 / 34 / 33 SUM, saving about the same number of rotations, with no tree or flag changes and no T cost.
- **Flag-aware order: small, and the flag is not the reason.**
  - No layer admits a flag cheaper than 7 SUM per side under any of the 48 tree choices. The search never finds a single-form (no-node) flag.
  - The −12 SUM at ΔE_tol = 0 comes from the full order search finding cheaper trees, which C5h's 6-order prefilter missed. The flag only changes 8 → 7 in one layer.
  - At ΔE_tol = 1, layer 0, the flag drops from 2 nodes to 1 (12 → 9 SUM per side). That is −6 flavor T, but the new trees make the phase Φ land 4 more single-level phases on T-type angles, so the pair term shows 128 → 126 T.
- **A global z1 frame does not pay as hoped.**
  - The C5h idea was to apply the shared two forms once, so that every flag becomes a unit-form node, saving about 16 SUM at ΔE_tol = 0. That frame (z1[2] += z1[3], z1[0] −= z1[3]) does make layer 3's flag a 6-SUM unit node. But the refit trees cost much more: 599 SUM against 573 without a frame (search).
  - Its mirror (z1[2] −= z1[3], z1[0] += z1[3]) gives 641.
  - Among the 27 frames, the best helps by 4 / 4 / 10 SUM, almost all through cheaper trees rather than cheaper flags.
  - At ΔE_tol = 0.3 the chosen frame costs 2 FT T (Φ lands 2 more T-type phases). So the frame is a near-term option only there.
- **FT T is set by the flags and the adder.** In the pair term, T = adder (96) + flags (24–48) + accidental T-type phases in Φ (0–6). With one node per layer already reached in C5h at ΔE_tol = 0 and 0.3, the T count cannot drop further without removing nodes. Rotations go down 3–6%.
- **What did not pay:**
  - **`inactive="free"`** (pin every tree to |Z, 0> → |Z, 0> on inactive Z, so every inactive label is free): exact but **758 / 564 / 585 SUM**. D_j shrinks to 34 / 28 / 25 SUM, but the pinned trees grow by about 80 SUM per side at ΔE_tol = 0, and the flags, now built on the codes of every Z, grow to 8–13 SUM per side.
  - **Other label wires for D_j:** every wire subset that separates the labels gives the same D_j SUM (21 / 21 / 15 / 12 at ΔE_tol = 0). D_j costs about one line per distinct label, whatever the coordinates.
  - **Dropping the last constraint on free inactive labels:** this would let the h = 1 phase be compensated once on (Z, b). With `inactive="auto"`, only 0–3 labels per layer are free (table above), so this would save at most about 1–2 lines per layer, against a compensating (Z, b) diagonal of about 19 lines. Not built.
  - **Single-form (no-node) flag:** never found, as noted above (minimum 7 SUM per side over all 24 orders × 2 fits, every layer and window).
  - **Most frames:** in each window, 22–23 of the 26 non-identity frames raise SUM, by up to 60–68. Only 2–3 lower it, by at most 4 / 4 / 10 (search).

## Verification

- `tests/test_muxw.py`, new fast tests:
  - `test_frame_map_and_circuit` (all 81 codes)
  - `test_prune_label_free`
  - `test_pair_term_c5j_sampled`: auto, auto + junction, free, frame, and `tree_spec`, on 120 sampled columns; auto is checked to cost fewer SUM than its base
  - `test_pair_term_c5j_ft_mbu` (exact, equal T on both branches, same T as C5h)
  - `test_c5j_bad_options`
  - `test_assembly_b_c5j_small_grid`: 4 modes, N = 3, auto + frame + junction, against `PairwiseProduct` and the plain simulator
- New slow tests:
  - `test_order_flag_small_grid`: the full flag-aware search; its choice is the minimum of its table
  - `test_pair_term_c5j_all_columns`: the C5j configuration of each window on all 1089 columns, NT at two times and FT MBU
- The existing `test_muxw.py`, `test_assembly_b.py`, `test_ftmbu.py` and `test_pairterm.py` pass (non-slow: 109 passed with the new fast tests).
- The whole `c5j.py` run asserts error < 1e-11 and leak < 1e-24 for every row in the tables above.

## Open items

- The searches optimise NT SUM. A search that minimises FT T (flag nodes plus T-type phases in Φ) would pick "both" at ΔE_tol = 0.3.
- Rotations now dominate the FT cost. Per N = 3 step there are 1025–1300 rotations against 620–720 T. The D_j relaxation is the only C5j piece that removes rotations.
- The frame scan tried weight-1 frames only (plus two weight-2 frames). Deeper frames were not tried; the search costs about 6 min per frame per window.
