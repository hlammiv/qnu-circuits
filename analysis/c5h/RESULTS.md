# C5h: a cheaper flavor stage for the (B) pair term

![C5h](c5h.png)

Code:
- `qnu/muxw.py` (additive): `pair_term_mux2(..., flag="support", junction=True)`, with the helpers `flag_support`, `flag_forms`, `support_flag` and `junction_merge`. `build_tree` now records its rotation blocks in `TreeInfo.extra["blocks"]`. The defaults (`flag="tree"`, `junction=False`) give the C5w / L1c2 circuit op for op.
- Both options pass through `assembly_b.build_assembly_b(..., pair_opts=...)` unchanged.
- tests: additions to `tests/test_muxw.py`.

Scripts (from the `qnu-circuits` root):
- `c5h.py [pair] [ideas] [step]`: writes `c5h.json`. The whole run takes about 40 min (3 tree builds of about 2 min each, then 24 assembled steps).
- `plot.py`: writes `c5h.png/.pdf`.

Setup: as C5w and L1c2. 11 modes, `Params(mu=0.3, dm21=0.3, dm31=1.0)`, trees `sym="y", fit="best", order="search"`. "Old" is the C5w pair term (near-term, NT) and the L1c2 `ft_opt="mbu"` pair term (fault-tolerant, FT). "New" is the same plus `flag="support", junction=True`. NT counts are after `merge_1q`. FT pair-term counts are unmerged on the executed MBU branch, as in L1c2. Per-step counts are after `merge_1q` with the walk kinetic.

## Headline

- **Pair term, NT:** 681 / 548 / 543 → **597 / 508 / 509 SUM** at ΔE_tol = 0 / 0.3 / 1. The flavor stage drops from 247 / 136 / 135 to 165 / 96 / 101 SUM. Two-qutrit depth drops from 520 / 409 / 411 to 454 / 377 / 383.
- **Pair term, FT (MBU):** 192 / 146 / 146 → **144 / 122 / 128 T**. The flavor T drops from 96 / 48 / 48 to 48 / 24 / 30. Rotations do not change.
- **Assembled step:** NT SUM goes down by 0.88–0.94×. FT T goes down by 0.75–0.88× (N = 3, ΔE_tol = 0: 960 → 720 T).
- **Recommended:** `flag="support"`. It gives all of the gain except 2 SUM. `junction=True` is exact but saves only 2 SUM, and only at ΔE_tol = 0.
- Every circuit is exact. Each pair term was checked on all 1089 columns, and the N = 3 and N = 4 steps were checked against `PairwiseProduct`.

## What changed: the zero flag only has to be right where states can be

In layer j the flavor stage applies D_j only when z1 = 0 after T_j†. C5w computes the flag [z1 = 0] with a tree of 3 zero-flag nodes on the 4 z1 trits. That costs 18 SUM to compute and 18 SUM to uncompute, plus 3 + 3 SUM for h += y².

The flag does not have to be right on all 81 z1 codes:
- The pair term acts on physical columns only. For each Z, the layers keep the state inside the span of its physical z1 codes, because each T_j M_j T_j† changes only the leaf vector w_j.
- So after T_j† the state lies in T_j† (span of physical codes). We find the z1 codes that subspace reaches by simulating T_j† on the physical (Z, z1) inputs. There are 11–21 such codes, against 80 nonzero codes.
- Only the Z that have a class in layer j matter. For any other Z, θ_j = 0, so D_j does not depend on h, and any flag value gives the same result.

On that set of codes, two linear forms of z1 usually separate c = 0 from every other code. Each form is computed in place on one trit, at w − 1 SUM for a form of weight w. One zero-flag node then joins the two pivots. Example at ΔE_tol = 0: z1[2] += z1[3] and z1[0] −= z1[3], then one node on (z1[0], z1[2]).

`flag_forms` searches every set of forms and keeps the cheapest. The cost per side is Σ(w_i − 1) + 6(k − 1), where k is the number of forms. The plain 4-trit tree (18 SUM) is the fallback, so the option never costs more than C5w.

Flag cost per side (C5w: 18 SUM for every layer):

| ΔE_tol | layer 0 | layer 1 | layer 2 | layer 3 | support codes per layer |
|---|---|---|---|---|---|
| 0 | 8 | 8 | 8 | 7 | 17, 15, 13, 11 |
| 0.3 | 8 | 8 | – | – | 17, 13 |
| 1 | 12 (3 unit forms, 2 nodes) | 7 | – | – | 21, 11 |

- The z1[1] trit (the high x trit) is never needed. Its value is 0 on every reachable code.
- At ΔE_tol = 1, layer 0, no pair of forms works, so 3 trits and 2 nodes are used.
- With MBU the node uncompute is already 0 T and 0 SUM. The new flag therefore saves its compute side only: 18 → 6 T per layer when one node is used.

## Tables

One pair term, 11 modes (all 1089 columns; NT at t = 0.37 and 2.1, FT at t = 0.37; max error ≤ 6e-14, leak 0, clean ancillas):

| ΔE_tol | layers | NT SUM old → new | NT depth old → new | flavor SUM old → new | FT SUM old → new | FT T old → new | flavor T old → new | rotations |
|---|---|---|---|---|---|---|---|---|
| 0 | 4 | 681 → **597** | 520 → 454 | 247 → 165 | 695 → 659 | 192 → **144** | 96 → 48 | 276 (same) |
| 0.3 | 2 | 548 → **508** | 409 → 377 | 136 → 96 | 598 → 582 | 146 → **122** | 48 → 24 | 213 (same) |
| 1 | 2 | 543 → **509** | 411 → 383 | 135 → 101 | 593 → 577 | 146 → **128** | 48 → 30 | 231 (same) |

Each option alone (NT SUM): `flag="support"` gives 599 / 508 / 509, and `junction=True` gives 679 / 548 / 543.

Per Trotter step (order 2, layers-cyclic, δt = 0.1, walk kinetic). The check is 3 compiled steps against `PairwiseProduct` (error ≤ 2.6e-13, leak 0). For N = 3 there is also 1 step on the plain simulator of the whole circuit (≤ 1.2e-13).

| N | ΔE_tol | NT SUM old → new | NT depth old → new | FT SUM old → new | FT T old → new | rotations |
|---|---|---|---|---|---|---|
| 3 | 0 | 3444 → **3024** (0.88×) | 2609 → 2279 | 3514 → 3334 | 960 → **720** (0.75×) | 1380 |
| 3 | 0.3 | 2779 → **2579** (0.93×) | 2054 → 1894 | 3029 → 2949 | 730 → **610** (0.84×) | 1065 |
| 3 | 1 | 2754 → **2584** (0.94×) | 2064 → 1924 | 3004 → 2924 | 730 → **640** (0.88×) | 1155 |
| 4 | 0 | 6862 → **6022** (0.88×) | 5210 → 4550 | 7002 → 6642 | 1920 → **1440** (0.75×) | 2760 |
| 4 | 0.3 | 5532 → **5132** (0.93×) | 4100 → 3780 | 6032 → 5872 | 1460 → **1220** (0.84×) | 2130 |
| 4 | 1 | 5482 → **5142** (0.94×) | 4120 → 3840 | 5982 → 5822 | 1460 → **1280** (0.88×) | 2310 |

The old rows reproduce C5w (NT) and L1c2 "MBU + walk" (FT) exactly. With the flagsq kinetic, the FT step T would drop by the same amounts (the kinetic piece is unchanged).

## Findings

- **The flag is now cheap; D_j and the shared parts are what is left.** Per layer, the flavor stage goes from 42 + D_j to about 22 + D_j SUM. At ΔE_tol = 0 the flavor stage (165 SUM) is now smaller than the trees (196 SUM). With one node, a flag cannot cost less than 6 + 3 SUM per side.
- **Sharing one flag across all layers is impossible in this structure.** Between layer j and layer j + 1 sit T_j and T_{j+1}†, and every level of those trees rewrites a z1 trit. A level does commute with a node whose inputs are only its controls. But each trit is also the target of one level in each tree, so no node commutes through the junction.
- **One flag for all layers through a class-index register does not pay.** The idea: compute ℓ = κ(Z, z1), the layer of each leaf, then use one tree T_ℓ multiplexed on ℓ and a single flag. It is exact if κ is exact on all 58 canonical leaves with a phase that is constant on each leaf set. A linear κ does not exist (searched up to weight 4). The cheapest fitted lookup walk costs **47 / 73 / 52 SUM per side** at ΔE_tol = 0 / 0.3 / 1. That is more than the 2 × 22 SUM per extra layer it would save.
- **Folding the top node into h does not pay.** A single lookup h += [a1, a2 not both 0] costs 9 SUM. That equals the node (6) plus the square (3). This is consistent with the L1c2 node search.
- **A flag without any node (k = 1) does not exist.** No single linear form of (Z, z1) is nonzero on every reachable nonzero code and constant on z1 = 0. This was searched exhaustively over all 3^10 forms.
- **Junction merges barely pay.**
  - T_j's last rotation block and T_{j+1}†'s first block merge only when both act on the same trit. Their walks then become one walk, and blocks that cancel are skipped. This happens at one junction at ΔE_tol = 0 and at one at ΔE_tol = 1. It saves 2 SUM at ΔE_tol = 0 and 0 SUM at ΔE_tol = 1, because the last-level walks are tiny (0–4 lines).
  - Φ† and S cannot merge. Φ† is a walk on (Z, z1) pivots. S's lookup walks onto the flag in the Fourier basis of the flag, and its negations are not diagonal.
- **FT:** the gain is all in T (−24 to −48 per pair term), because the in-place forms are Clifford. The rotation count is unchanged. Rotations (1065–1380 per N = 3 step) now outnumber T (610–720) by about 2×, so angle synthesis is even more clearly the leading FT cost.

## Verification

- `tests/test_muxw.py` (new tests):
  - `flag_forms` and `support_flag` on random code sets. Coverage, the pivot rules, and the flag value are checked on all 81 codes, and compute + uncompute is the identity.
  - The pair term with 7 option sets on sampled columns, each with fewer SUM than its base.
  - Defaults are op-for-op identical to C5w (805 SUM for `sym="y"` rank fits).
  - FT MBU at ΔE_tol = 0 and 1: exact, equal T on both branches, and fewer T than L1c2.
  - Slow: all 1089 columns at three windows and two times; the assembled N = 3 step on 11 modes (NT at ΔE_tol = 0, FT MBU at ΔE_tol = 0.3).
  - Small grid: N = 3 step.
- Existing `test_muxw.py`, `test_assembly_b.py`, `test_ftmbu.py` and `test_pairterm.py` pass (99 passed, non-slow). The 4 new slow tests pass.

## Open items

- **Flag-aware tree order.** `order="search"` picks the tree by its own SUM. At ΔE_tol = 1, layer 0, another order could allow a one-node flag (12 → 8 SUM per side, 6 fewer T).
- **Global z1 frame.** Layers 0–2 at ΔE_tol = 0 use the same two forms. Applying that linear change of z1 once, and building the trees in the new frame, would remove 2 SUM per side per layer (about 16 SUM at ΔE_tol = 0). The trees and supports would have to be refit.
- **D_j** (12–21 SUM per layer) is now the largest per-layer flavor cost. It was not touched.
- The support is computed from the built trees. The option is exact by construction on physical inputs (and verified), but the circuit is not a valid unitary extension off the physical subspace. This is the same assumption the rest of the pair term already makes.
