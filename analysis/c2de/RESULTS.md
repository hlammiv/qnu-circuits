# C2d / C2e: cheaper kinetic diagonals, and merging them into the pair terms

![c2de](c2de.png)

*(a) SUM gates of one mass-basis kinetic diagonal D(t) (one register, no ancillas). Blue: the C2 walk, whose forms span every function on the physical codes. Orange / green: C2d walks that only span D's phase space, for every t and Params (V4) or for one Params set. Dashed: lower bound for all-function walks. (b) Saving per order-2 (B) Trotter step when every kinetic diagonal is merged into a neighbouring pair term (C2e, V4 walk + Phi's free forms), against the C10g production step; NT = SUM count, FT = rotation units (single = 1, general diagonal = 2). dE_tol = 0.3, layers-cyclic, dt = 0.1.*

**Answer.**
- **C2d.** Cheaper walks exist on the production grids, not on 11 modes. D(t) only needs the 4-dim span V4 = {|z|, 1/|z|, [i=1]/|z|, [i=2]/|z|}. A walk spanning V4 costs **23 / 35 SUM on 20 / 28 modes**, against 27 / 38 for the C2 walk; the all-function bound is 26 / 38, so these walks beat every all-function walk. On 11 modes 13 SUM stays the best found for every span. Dropping m2_shift (V3) or fixing the Params gives ≤ 32 on 28 modes and nothing more elsewhere.
- **C2e.** Every kinetic diagonal of the bulk can be merged into the boundary phase Phi^dag / Phi of a neighbouring pair term; the merge is exact and leak-free. The saving is small: **0.1-0.4 % of the NT SUM (3-4 / 24-32 / 33 SUM per step on 11 / 20 / 28 modes) and 0.4-1.0 % of the FT rotation units per step**; FT T is unchanged (the walk has no T). The kinetic layers are only 1-2 % of the SUM and 1-4 % of the units of a (B) step (11 modes, N = 3: 39 SUM / 102 units of 2089 / 2537), so no merge can save much more. Per merged diagonal: 1 / 8 / 11 SUM and 8 / 23 / 20 units on 11 / 20 / 28 modes.
- **(A).** Nothing to merge. In the production (A) circuit (kg ordering, order 2) every kinetic layer sits between W and W^dag of the collective points; no uncontrolled diagonal of the body can be reached from K (checked op by op for the C6 and C6c W). In order 1 the only neighbour is T_1^dag (single-trit phases), which the census already fuses with the walk's single-wire phases (`merge_1q`).

Scripts (from the `qnu-circuits` root):
- `c2d.py exhaust` (all sets of ≤ 4 multi-trit forms, 116 on W = 5) and `c2d.py walk` (annealing) write `c2d.json`.
- `c2e.py boundary` and `c2e.py step` write `parts/*.json`; `c2e_common.py` holds the production pair-term options (C10g / L2d tree specs, wrapped Z label, replayed, not re-searched).
- `c2e_probe.py`: first look (the merged diagonal synthesized from scratch by `diagonal_walk`; worse, see below).
- `report.py` collects everything into `c2de.json`, prints the tables below and draws `c2de.png/pdf`.

Code (opt-in; all defaults unchanged):
- `qnu/kinetic.py`: `span_targets`, `search_walk` (C2d annealer), `KineticWalk.free`, `walk_angles_free`.
- `qnu/kinmerge.py` (new, C2e): `track_forms`, `free_forms`, `merge_boundary`, `merge_plan`, `MergedB`, `build_merged_b`, `run_merged`, `census_merged`.
- `qnu/assembly_b.py`: `build_assembly_b(kinetic_opts={'span': 'V4'})` uses the C2d walk for the kinetic layers.

Tests: `tests/test_kinmerge.py` (12 tests, ~50 s): span targets; C2d walks exact against exp(i phi) on all physical codes for three Params sets (11 modes and a 12-mode grid) and never longer than C2; form tracking; merged (B) steps against `PairwiseProduct` for N = 2, 3, 4 on a 4-mode grid (NT, 3 steps; FT, 2 steps) and N = 3 on 11 modes (2 steps), leak 0; merged census ≤ base; defaults unchanged. `tests/test_kinetic.py` and `tests/test_assembly_b.py` still pass (50 tests).

## C2d: walks that only span D's phase space

phi(i, z) = −t(|z| + m̃_i²/2|z|) on the 3M physical codes. For every t and Params it lies in V4; with m2_shift = 0 in V3 = {|z|, [i=1]/|z|, [i=2]/|z|}; for one Params set in the 1-dim span of phi(t = 1), since every angle of a fixed structure is linear in t.

A {SUM, single-qutrit diagonal} circuit realizes exp(i Σ g_f(f·x)) over the linear forms f its wires pass through. With the 2n + 1 single-wire forms it realizes a span V iff V lies, on the physical rows, in the span of the single-wire and multi-trit form indicators. Each SUM creates at most one new form and the circuit ends at the identity, so L SUMs visit at most L − 1 multi-trit forms.

| modes | C2 walk (all functions) | bound (all functions) | annealed, all functions | V4 (all t, Params) | V3 (m2_shift = 0) | one Params set | k_min forms (exhaustive) |
|---|---|---|---|---|---|---|---|
| 11 | 13 | 12 | 13 | **13** | 13 | 13 | >4 |
| 20 | 27 | 26 | 26 | **23** | 23 | 23 | >4 |
| 28 | 38 | 38 | 38 | **35** | 32 | 32 | >4 |

- **Search.** Annealing over sets of closed single-pivot walks (delete / insert / mutate a point, reverse a segment), started from the C2 walk; feasibility is exact span membership on the physical rows. 40000 iterations × 6 restarts per (grid, span). `qnu.kinetic.search_walk` is the same annealer (default 20000 × 4).
- **All-function control.** For span "all" the annealer reproduces the bound on 20 modes (26, one below the C2 walk's 27) and stays at 38 = bound on 28 modes and 13 on 11 modes, so the V4 gains are not search noise.
- **Exhaustive.** No set of ≤ 4 multi-trit forms spans any of the targets on any grid, so every circuit needs ≥ 6 SUM. This bound is far from the walks; a counting argument suggests why: the mass-dependent part needs a complex function of z on M codes, i.e. ≈ M − 1 forms with a mass coefficient, unless the grid gives dependencies.
- **Where the gain comes from.** On 11 modes the V4 target already needs about as many forms as all functions (3M − 11 = 22 dims, 11 forms), so nothing is saved. On 20 / 28 modes the physical rows give room: the V4 walks carry 22 / 33 multi-trit forms against 25 / 37 needed for all functions (3M minus the 10 / 11 dims of the single-wire forms, two per form).
- **One Params set** helps only on 28 modes. Its structure depends on the Params, so V4 (one structure for every run) is the recommended C2d walk.

## C2e: merging D into the pair term

The (B) pair term is A, Phi^dag, [S, frame, flavor head, layers, flavor tail, S^dag], Phi, A^dag (`pair_term_mux2`, `phase='union'`). Phi^dag and Phi are diagonals on (Z, z1), synthesized as SUM walks.
- D_r commutes with every pair term that does not touch register r, and with the adder of a pair term whose z1 slot is r (the adder only writes the z2 register). So D_r can sit next to Phi^dag (start of the first pair term touching r after the kinetic layer) or next to Phi (end of the last one before it), with r in the z1 slot. P_ij is symmetric, so the slot is free per instance.
- **Merged diagonal** (`merge_boundary`):
  - *free forms*: every z1-only form that Phi's walk visits carries part of D at no SUM cost; where Phi has a phase gate at that point the two rotations fuse;
  - D's single-wire phases on the z1 trits fuse with Phi's single-wire phases;
  - the rest of D is a C2d walk on (mass, z1) that spans V4 on top of the single-wire and free forms.
- **Placement** (`merge_plan`): given the z1 register of each instance, D_r of a kinetic layer is absorbed iff the last instance touching r before the layer, or the first one after it, has z1 = r. The z1 choices maximize the number absorbed. In the bulk every kinetic layer is absorbed; only part of the first K(dt/2) and the last K(dt/2) of a run stays standalone.
- **First attempt (not used).** Adding D's grid function to Phi's and resynthesizing the sum with `diagonal_walk` costs more SUM than the two apart (11 modes: 57 vs 53, `c2e_probe.json`): the joint tour loses the tuned C2 walk. Merging at the gate level, as above, keeps both walks.

One boundary (dE_tol = 0.3, NT census after `merge_1q`; separate = Phi piece + C2 walk). "all" uses the C2 condition for the extra walk, "V4" the C2d one:

| modes | side | separate SUM / units | merged all / V4 (no free) | merged all / V4 (free forms) | free forms | extra walk SUM (V4, free) |
|---|---|---|---|---|---|---|
| 11 | Phi^dag | 53 / 95 | 53 / 89 ; 53 / 89 | 52 / 87 ; **52 / 87** | 3 | 12 |
| 11 | Phi | 71 / 127 | 71 / 121 ; 71 / 121 | 70 / 119 ; **70 / 119** | 3 | 12 |
| 20 | Phi^dag | 175 / 318 | 174 / 310 ; 171 / 305 | 168 / 299 ; **167 / 295** | 7 | 19 |
| 20 | Phi | 209 / 379 | 208 / 371 ; 205 / 366 | 202 / 360 ; **201 / 356** | 7 | 19 |
| 28 | Phi^dag | 337 / 588 | 337 / 584 ; 336 / 583 | 327 / 572 ; **326 / 568** | 11 | 27 |
| 28 | Phi | 395 / 642 | 395 / 638 ; 394 / 637 | 385 / 626 ; **384 / 622** | 11 | 27 |

- Every merged boundary is checked: its phase on every physical (mass, Z, z1) equals Phi's phase plus phi_kin, global phase included (≤ 3e-14).
- Free forms: 3 / 7 / 11 z1-only forms visited by Phi on 11 / 20 / 28 modes.

### Per Trotter step

Order 2, layers-cyclic, dt = 0.1, Params(mu = 0.3, dm21 = 0.3, dm31 = 1.0), C10g production pair terms (NT: fewest SUM, FT: fewest T with MBU). Per step = (c(2R) − c(R)) / R over one relabeling cycle. Variants:
- **base**: the C10g step (C2 walk);
- **c2d**: standalone kinetic layers with the V4 walk;
- **c2e**: kinetic merged into the pair terms (V4 extra walk);
- **c2e-p**: as c2e with the one-Params span.

| modes | N | dE_tol | mode | base SUM / T / units | c2d | c2e | c2e-p | saving c2e | verified (max err) |
|---|---|---|---|---|---|---|---|---|---|
| 11 | 3 | 0 | NT | 2464 / 390 / 2872 | 2464 / 390 / 2872 | 2461 / 390 / 2846 | 2461 / 390 / 2846 | 3 SUM (0.1%), 26 units (0.9%) | 9.9e-14 |
| 11 | 3 | 0 | FT | 2494 / 420 / 2872 | 2494 / 420 / 2872 | 2491 / 420 / 2846 | 2491 / 420 / 2846 | 3 SUM (0.1%), 26 units (0.9%) | 1.1e-13 |
| 11 | 3 | 0.3 | NT | 2089 / 230 / 2537 | 2089 / 230 / 2537 | 2086 / 230 / 2513 | 2086 / 230 / 2513 | 3 SUM (0.1%), 24 units (0.9%) | 6.2e-14 |
| 11 | 3 | 0.3 | FT | 2199 / 310 / 2517 | 2199 / 310 / 2517 | 2196 / 310 / 2493 | 2196 / 310 / 2493 | 3 SUM (0.1%), 24 units (1.0%) | 7.7e-14 |
| 11 | 3 | 1 | NT | 2044 / 230 / 2507 | 2044 / 230 / 2507 | 2041 / 230 / 2481 | 2041 / 230 / 2481 | 3 SUM (0.1%), 26 units (1.0%) | 4.9e-14 |
| 11 | 3 | 1 | FT | 2134 / 320 / 2507 | 2134 / 320 / 2507 | 2131 / 320 / 2481 | 2131 / 320 / 2481 | 3 SUM (0.1%), 26 units (1.0%) | 7.1e-14 |
| 11 | 4 | 0 | NT | 4902 / 780 / 5676 | 4902 / 780 / 5676 | 4898 / 780 / 5644 | 4898 / 780 / 5644 | 4 SUM (0.1%), 32 units (0.6%) | census only |
| 11 | 4 | 0 | FT | 4962 / 840 / 5676 | 4962 / 840 / 5676 | 4958 / 840 / 5644 | 4958 / 840 / 5644 | 4 SUM (0.1%), 32 units (0.6%) | census only |
| 11 | 4 | 0.3 | NT | 4152 / 460 / 5006 | 4152 / 460 / 5006 | 4148 / 460 / 4978 | 4148 / 460 / 4978 | 4 SUM (0.1%), 28 units (0.6%) | 5.4e-14 |
| 11 | 4 | 0.3 | FT | 4372 / 620 / 4966 | 4372 / 620 / 4966 | 4368 / 620 / 4938 | 4368 / 620 / 4938 | 4 SUM (0.1%), 28 units (0.6%) | 6.7e-14 |
| 11 | 4 | 1 | NT | 4062 / 460 / 4946 | 4062 / 460 / 4946 | 4058 / 460 / 4914 | 4058 / 460 / 4914 | 4 SUM (0.1%), 32 units (0.6%) | census only |
| 11 | 4 | 1 | FT | 4242 / 640 / 4946 | 4242 / 640 / 4946 | 4238 / 640 / 4914 | 4238 / 640 / 4914 | 4 SUM (0.1%), 32 units (0.6%) | census only |
| 20 | 3 | 0 | NT | 8646 / 1120 / 9222 | 8634 / 1120 / 9207 | 8622 / 1120 / 9157 | 8622 / 1120 / 9157 | 24 SUM (0.3%), 65 units (0.7%) | census only |
| 20 | 3 | 0 | FT | 8516 / 1000 / 9222 | 8504 / 1000 / 9207 | 8492 / 1000 / 9157 | 8492 / 1000 / 9157 | 24 SUM (0.3%), 65 units (0.7%) | census only |
| 20 | 3 | 0.3 | NT | 7181 / 730 / 9657 | 7169 / 730 / 9642 | 7157 / 730 / 9592 | 7157 / 730 / 9592 | 24 SUM (0.3%), 65 units (0.7%) | 1.8e-13 |
| 20 | 3 | 0.3 | FT | 7201 / 760 / 9657 | 7189 / 760 / 9642 | 7177 / 760 / 9592 | 7177 / 760 / 9592 | 24 SUM (0.3%), 65 units (0.7%) | 2.0e-13 |
| 20 | 3 | 1 | NT | 6236 / 480 / 9427 | 6224 / 480 / 9412 | 6212 / 480 / 9362 | 6212 / 480 / 9362 | 24 SUM (0.4%), 65 units (0.7%) | census only |
| 20 | 3 | 1 | FT | 6346 / 600 / 9427 | 6334 / 600 / 9412 | 6322 / 600 / 9362 | 6322 / 600 / 9362 | 24 SUM (0.4%), 65 units (0.7%) | census only |
| 20 | 4 | 0.3 | NT | 14308 / 1460 / 19196 | - | 14276 / 1460 / 19112 | - | 32 SUM (0.2%), 84 units (0.4%) | census only |
| 20 | 4 | 0.3 | FT | 14348 / 1520 / 19196 | - | 14316 / 1520 / 19112 | - | 32 SUM (0.2%), 84 units (0.4%) | census only |
| 28 | 3 | 0.3 | NT | 10754 / 940 / 14115 | 10751 / 940 / 14112 | 10721 / 940 / 14063 | 10721 / 940 / 14063 | 33 SUM (0.3%), 52 units (0.4%) | 2.5e-13 |
| 28 | 3 | 0.3 | FT | 10824 / 1030 / 14115 | - | 10791 / 1030 / 14063 | - | 33 SUM (0.3%), 52 units (0.4%) | census only |

- **Verification.** Every verified variant runs its own gates (every piece compiled on all physical rows, frames included) for 1, 2 and 3 steps on two Slater states and is compared with `PairwiseProduct`. The error is ≤ 2.5e-13 with zero piece leakage. On 28 modes only base and c2e (NT, N = 3) were simulated (55 / 47 min each); the other 28-mode rows are census only. FT steps give the same T on both MBU branches. Rows marked "census only" were not simulated (11 modes N = 4 at dE_tol 0 / 1, 20 modes N = 4 and dE_tol 0 / 1, 28 modes FT).
- **FT.** The T count does not change, since neither the walk nor Phi has T. Rotation units fall by the same few tens per step as in NT. For the FT kinetic layer the alternative remains flagsq (K20: +36 T, −16 units per register on 11 modes), which has no Phi-mergeable rotations.
- c2e-p = c2e on every grid: the one-Params span does not shorten the extra walk once the free forms are used.
- **Placement.** Over 2R steps all bulk kinetic layers are absorbed (N = 3: 19 of 21 diagonals, N = 4: 24 of 28); the standalone ones are part of the first and last K(dt/2), which the per-step difference c(2R) − c(R) removes.
- **Search budget.** The step runs use `search_walk` with 8000 iterations × 3 restarts. On 28 modes that finds 37 SUM for V4 (c2d row: −1 SUM per register), not the 35 of `c2d.json` (40000 × 6); with the longer search the c2d row would save 9 SUM per step at N = 3.

## Open

- A joint search over Phi's walk and D's walk (re-tour Phi with D's forms as extra targets) could make more z1-only forms free; the current merge takes Phi as built.
- The same free-form merge applies to any other diagonal next to a kinetic layer (e.g. the label diagonal of a (Z, class) register in C7b); not pursued.
