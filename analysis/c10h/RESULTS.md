# C10h: the flag-aware tree search rerun with the wrapped Z label

Code:
- No library changes. `qnu/muxw.py` already runs the whole search on the wrapped codes when `z_label="wrapped"` (checked below).
- `c10h.py` (from the `qnu-circuits` root):
  - `search --grid=g --dE=x [--frame=c5j]`: `pair_term_mux2(order="flag", z_label="wrapped")` with the C5j / L2d options (`sym="y"`, `fit="best"`, `flag="support"`, `junction=True`, `inactive="auto"`). It writes `search_<g>_<dE>_<tag>.json` here and the per-layer search tables to `parts/`.
  - `refine --K=k|all`: coordinate descent on the **whole** pair-term NT SUM. For each layer it tries the top-K entries of that layer's search table as complete pair terms, with the other layers fixed, and repeats sweeps until nothing changes. It writes `search_<g>_<dE>_<tag>_refined.json`.
  - `pair`: census (NT, and FT with `adder="ours_ft"`, `ft_opt="mbu"` on both branches) of C10g's wrapped choices, which reproduce C10g exactly, and of every new spec. Specs that beat C10g on NT SUM or FT T are checked on all columns.
  - `step [--verify=N,dE]`: the assembled step for the windows with a new winner.
  - `merge` writes `c10h.json`: the summary and the slimmed parts. The search tables and refine evaluations stay in `parts/`, which is not committed.
- Timings (remote, one thread each):
  - `search`: 1.5–4 min per window on 11 modes, 10–16 min on 20 modes.
  - `refine`: 15–70 min (11 modes, `--K=all`) and 30–120 min (20 modes, `--K=4`).
  - `pair` / `step`: as C10g.

## Does the search see the wrapped label?

Yes. With `z_label="wrapped"` every label-keyed piece of the searched objective runs on the wrapped codes:
- the trees are multiplexed on `PrepTerm.zcode`;
- the flag-support rows set Z to `zc(Z)`;
- D_j, its pruning and the inactive-label test run on the wrapped `phys_c` / `prow`.

This was checked with a spy on `flag_tree_search` (11 modes, ΔE_tol 1): 4 Z wires instead of 6, and every row and term code is a wrapped physical code.

The label moves the objective only a little, and **never the argmin**:
- 11 modes, compared candidate by candidate with C5j's balanced tables:
  - ΔE_tol 0: 24 of 192 candidates differ.
  - ΔE_tol 0.3: 20 of 96 differ.
  - ΔE_tol 1: none differ.
  - Where they differ, the tree SUM drops by 1–4 and D_j by 0–2, so the objective drops by 2–8. The wrapped label never raises it.
- The chosen spec is C5j's balanced one in all three windows.
- 20 modes: the ΔE_tol 0 spec is L2d's `flag` spec. At 0.3 and 1 the spec differs from L2d's `flag` spec, but has equal or higher whole-term SUM.

## Searched minima (pair-term NT SUM, after `merge_1q`)

| grid | ΔE_tol | C10g (wrapped) | search, no frame | search in C5j frame | refined (best) |
|---|---|---|---|---|---|
| 11 flux | 0 | 485 | 489 | 487 (frame (0,1,2)) | **479** (no frame) |
| 11 flux | 0.3 | 410 | 414 | 410 (frame (3,2,1)) | **406** (frame (3,2,1)) |
| 11 flux | 1 | 401 | 411 | 401 (frame (0,1,1)) | 401 (depth₂ 326 → 322) |
| 20 flux | 0 | 1713 | 1713 | – | **1704** |
| 20 flux | 0.3 | 1420 | 1424 | – | **1416** |
| 20 flux | 1 | 1231 | 1231 | – | 1231 (depth₂ 1136 → 1126) |

- **The searched objective alone does not beat C10g.** The wrapped search reproduces the C5j / L2d choice, or a different spec at equal or higher whole-term SUM.
- **The full pair-term objective does change the choice:** −4 to −9 SUM in 4 of 6 windows.
  - The adder is tree-independent, so including it changes nothing.
  - The gain comes from what the searched objective leaves out: the junction merges, the shared Φ, and the label-offset compensation. All of these depend on the trees of every layer.
  - The refined specs are mostly **ties** of the searched objective: equal in every window except 20 modes at ΔE_tol 0, where it is +4. The search breaks ties by flag nodes, tree depth and order, which ignores the junction merges and Φ. The whole-term build breaks them by the true cost.
- **FT T does not improve anywhere.** Across all candidates the FT T is equal to C10g's or up to 2 T higher (e.g. 202 vs 200 on 20 modes at ΔE_tol 0).
  - 11 modes, ΔE_tol 0.3: the refined spec ties C10g's FT T (62) with fewer FT SUM (424 vs 432). It was not taken, because only strict wins were checked.

## Before → after (C10g wrapped → C10h)

Conventions as C10g:
- NT is after `merge_1q`.
- FT uses `adder="ours_ft"`, `ft_opt="mbu"`, on the executed branch.
- NT and FT each take the cheapest checked spec. FT stays C10g's choice everywhere.
- Rotations are the `rot` count of the NT circuit. C10g's FT rotations are unchanged.

**Pair term:**

| grid | ΔE_tol | NT SUM | NT depth₂ | FT T (MBU) | rotations (NT) | max err (all columns) |
|---|---|---|---|---|---|---|
| 11 flux | 0 | 485 → **479** | 394 → 384 | 84 → 84 | 260 → 260 | 3.3e-14 (1089) |
| 11 flux | 0.3 | 410 → **406** | 333 → 333 | 62 → 62 | 205 → 215 | 3.0e-14 (1089) |
| 11 flux | 1 | 401 (no change) | 326 | 64 | 218 | – |
| 20 flux | 0 | 1713 → **1704** | 1547 → 1539 | 200 → 200 | 949 → 958 | 3.3e-13 (3600) |
| 20 flux | 0.3 | 1420 → **1416** | 1284 → 1276 | 152 → 152 | 913 → 909 | 2.8e-13 (3600) |
| 20 flux | 1 | 1231 (no change) | 1136 | 120 | 891 | – |

**Order-2 step** (δt = 0.1, layers-cyclic, walk kinetic; per step):

| grid | N | ΔE_tol | NT SUM | NT depth₂ | FT T (MBU) | rotations (NT) | max err (3 steps) |
|---|---|---|---|---|---|---|---|
| 11 flux | 3 | 0 | 2464 → **2434** | 1981 → 1931 | 420 | 1300 → 1300 | 8.1e-14 |
| 11 flux | 3 | 0.3 | 2089 → **2069** | 1676 → 1676 | 310 | 1025 → 1075 | 5.3e-14 |
| 11 flux | 4 | 0 | 4902 → **4842** | 3574 → 3474 | 840 | 2600 → 2600 | census only |
| 11 flux | 4 | 0.3 | 4152 → **4112** | 2844 → 2884 | 620 | 2050 → 2150 | census only |
| 20 flux | 3 | 0 | 8646 → **8601** | 7760 → 7720 | 1000 | 4745 → 4790 | census only |
| 20 flux | 3 | 0.3 | 7181 → **7161** | 6445 → 6405 | 760 | 4565 → 4545 | 1.6e-13 |
| 20 flux | 4 | 0 | 17238 → **17148** | 15496 → 15416 | 2000 | 9490 → 9580 | census only |
| 20 flux | 4 | 0.3 | 14308 → **14268** | 12866 → 12786 | 1520 | 9130 → 9090 | census only |
| both | 3, 4 | 1 | unchanged (C10g) | | | | |

## Verification

- **Pair terms:** every new spec that beats C10g was checked against `U_pair_rank1`, global phase included, on **all** physical columns (1089 / 3600), NT at t = 0.37 and 2.1. Leak was 0 everywhere. The errors are in the table above.
- **C10g replay:** C10g's wrapped specs, rebuilt here, reproduce C10g's census exactly (asserted).
- **Assembled steps:** compiled circuit, prep included, vs `PairwiseProduct` over 3 steps, two Slater states, piece leak 0.
  - 11 modes: N = 3 at ΔE_tol 0 and 0.3.
  - 20 modes: N = 3 at ΔE_tol 0.3.
  - The other steps are census only. Their pair terms are checked column by column.

## Findings

- **Rerunning the search with the wrapped label gains nothing.** The wrapped codes lower a few candidates' tree / D_j cost by 2–8, but never move the argmin. C10g's guess ("a new search would most likely pick the same trees") holds.
- **The whole pair-term cost as the objective gains a little.**
  - NT: −4 to −9 SUM per pair term (≤ 1.2%), and −20 to −90 SUM per step (−0.3 to −1.2%).
  - FT T: no change.
  - Cost of the refinement: 11–330 whole-term builds per window. On 20 modes, K = 4 per layer was used, so better choices may exist.
- **Trade-offs:**
  - 11 modes, ΔE_tol 0.3: −4 SUM costs +10 rotations per pair term (+50 per N = 3 step).
  - 20 modes, ΔE_tol 0: −9 SUM costs +9 rotations (+45 per N = 3 step), and its FT build has 202 T (C10g: 200).
  - 11 modes, N = 4, ΔE_tol 0.3: depth₂ goes up by 40.
  - For FT estimates, keep C10g's specs: equal T and fewer rotations.
- **Recommendation:**
  - NT: use the refined specs (`search_*_refined.json`, replayed with `tree_spec` / `z1_frame`).
  - FT: C10g's choices stand.
  - Further tuning of the per-layer (order, fit) choice looks worth little: the full-cost descent found ≤ 9 SUM (≤ 0.6%) on 20 modes.
