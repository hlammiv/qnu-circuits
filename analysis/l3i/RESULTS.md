# L3i: share W between adjacent twirl points of the (A) step (fault tolerant)

![l3i](l3i.png)

*(a) FT price of one junction per register (T-eq, Clifford+D measured, δ = 1e-10, model census: 2 R_Z per diagonal, 3 reflections per non-diagonal gate) for every junction of the forward sweep. Solid: shared W (physical-code frames). Dashed: the block W, T†, W† it replaces, with the default W. Dotted: the C6c-style two-row junction in the W frame (11 modes). (b) Total T-eq to t = 6 at ε = 1e-3, shared W over default, against N. Same step counts (phase-fixed K_max), prep and pricing as `analysis/l3cd`. Solid: compiled-census ratios of (A) 11 (l3j); dashed: model census.*

> **Adopted (L3i2):** the shared W is now the headline FT pricing of (A) 11 / 20 / 28 in `analysis/l3cd` (`l3cd.json`; the C6c-W values are kept under `A_FT_C6cW`). Near term keeps the C6c W. `l3i_totals.py` now reads the C6c-W default from `A_FT_C6cW` and also asserts that l3cd's headline equals the shared-W totals here; its outputs are unchanged. Since the C5k adoption l3cd's (B) FT values are C5k's; the (A)/(B) ratios here use the pre-C5k (B) values (`B_FT_preC5k`), so `l3i.json` is unchanged.

## Answer

- **Sharing W pays in the FT circuit.** Each block W, T†, W† between two twirl points becomes one junction G_k. FT cost per order-2 step, Clifford+D measured at δ = 1e-10:

  | grid | price per step | non-diagonal rotations / register | general diagonals / register | exact T / register |
  |---|---|---|---|---|
  | 11 modes | **0.65x** | 2366 → 1530 | 233 → 17 | 12870 → 17382 |
  | 20 modes | **0.59x** | 10220 → 5860 | 419 → 29 | 76242 → 83310 |
  | 28 modes | **0.79x** | 17976 → 14150 | 652 → 28 | 146718 → 201966 |

  The price ratios are for N = 3. The changes per register are exact and linear in N (N = 2 and 3 agree). The C(N,2) pair terms do not change.
- **Totals to t = 6** (ε = 1e-3, Clifford+D measured, compiled census, same step counts as l3cd):

  | grid | N = 2 | 3 | 4 | 8 | 16 | 32 |
  |---|---|---|---|---|---|---|
  | (A) 11 | 0.62 | 0.65 | **0.67** | 0.74 | 0.82 | 0.89 |
  | (A) 20 | 0.59 | 0.60 | **0.60** | 0.62 | 0.65 | 0.70 |
  | (A) 28 | 0.78 | 0.79 | **0.80** | 0.83 | 0.86 | 0.91 |

  - N = 4, eps = 1e-3: (A) 11 goes from 6.4e8 to 4.3e8 T-eq, (A) 20 from 5.3e9 to 3.2e9, and (A) 28 from 1.08e11 to 8.6e10.
  - The model census (no l3j ratios) gives the same picture: 0.65 / 0.58 / 0.79 at N = 4.
  - The gain shrinks with N on 11 modes because the C(N,2) pair diagonals, which do not change, take a growing share.
- **(A)/(B) at N = 4** (Clifford+D measured):
  - 11 modes: 2.2 → 1.47; the crossing stays between N = 8 and 12.
  - 20 modes: 2.2 → 1.33; the crossing moves from N = 8–12 to N = 5–6.
  - 28 modes: 13.7 → 10.9; still no crossing up to N = 32 (2.7 → 2.45 there).
- **What it costs:**
  - Exact T goes up per register: +35% (11), +9% (20), +38% (28).
  - The FT-circuit SUM count goes up too: +19% (11), +3% (20), +32% (28).
  - T-depth per step goes up: +4402 (11, from 12540 at N = 3), +4996 (20), +42246 (28).
  - The rotations dominate the price, so the price still falls.
- **Why C6c did not adopt it, and what changed.** C6c (`analysis/c6c/junction.py`) priced the merged junction by the near-term SUM count, in the frame of the C6c W.
  - That W spreads the 11-dim physical span over 36 codes (FT), so the two prescribed rows of every junction are dense over 36 codes. A junction then needs 42–43 Givens steps.
  - In FT terms that is 32.9k–34.7k T-eq against 19.0k for the block it replaces (dotted line in (a); re-run here with the FT price, `parts/sweep_11_C6c.json`). So in that frame it does not pay in FT either.
  - The fix is to keep every frame on the M physical codes.
    - The first W is built confined (W† maps the physical span onto the physical codes).
    - Every junction is a Givens elimination whose lines stay inside the physical codes, with the other physical codes protected.
    - The support never grows, and a junction is a two-row isometry on M codes: 13, 23 and 34 steps on 11, 20 and 28 modes.
    - Per junction this is 11.1k / 19.0k / 29.5k T-eq, against the default block's 19.0k / 34.6k / 38.3k.
  - Near term, a junction has more SUMs than the block (290 vs 238 on 11 modes), so the C6c verdict for NT stands.

## Construction

- **Frames.** Point k of a sweep needs a frame R'_k with only two prescribed columns, R'_k|c_i⟩ = e^{iβ_{k,i}} T^k E_i, where E = (ĉ, ŝ). The collective layer X sees only the flag levels of c1 and c2.
- **Junctions.** G_k = R'_{k+1}^{-1} R'_k needs only the two rows that send v_i = Φ_k T^{k+1} E_i to |c_i⟩, where Φ_k = R'_k^{-1} on the physical codes.
  - G_k is synthesized by the ladder-aware Givens elimination (`qnu.twirl_opt.synth_isometry_fused`). It uses the new opt-in `confine`: a step is allowed only if its whole line lies in the physical codes. `keep` is set to the physical codes as well.
  - For each junction we keep the best of the deterministic greedy and 8 seeded runs (3 on 28 modes), ranked by FT price, and track the frame forward.
- **Column phases.** The leftover phases β_k go into the fixed U_g frames of X at point k (`qnu.twirl._ug(β_k, g)`). They cost no extra gate. The T_1† layers are absorbed in G_k, so their general diagonals disappear.
- **Step.** In time order:

  W'†, [F X_0 F†] G_0 … G_{L−2} [F X_mid F†] G_{L−2}^{-1} … G_0^{-1} [F X_0 F†], W'

  - The backward sweep reuses G_k^{-1} and the same β_k.
  - The flag test F keeps its own circuit. Its controls come from `flag_controls` on the union of all frame supports, which is the physical codes.
  - W' is the confined W. It is used only twice per step.
- **Special codes.** c1 and c2 are a pair of physical codes that differ in one trit. They were picked by screening the first 4 junctions over every pair (`parts/pairs_*.json`; the 28-mode screen was stopped after 26 of its pairs). The spread is ±5%.
- **Classical cost.** L − 1 distinct junctions (27 / 65 / 104) are synthesized once and reused in every step: 1 / 7 / 16 min on one thread.

## Verification

- **The assembled circuit matches the classical collective product.** The circuit includes the antisymmetrizer, frames, walk kinetic and two order-2 steps at δt = 0.2, simulated gate by gate (`qnu.assembly.run_evolution`). It is compared with `qnu.evolution.trotter_evolve_collective`. Results:
  - 11 modes, N = 2: max error 6.2e-12; register leak 0.
  - 11 modes, N = 3: max error 5.4e-12; register leak 0.
  - 20 modes, N = 2: max error 3.0e-11; register leak 0.
  - 28 modes, N = 2: max error 7.4e-11; register leak 0.

  The error grows with L: each frame carries about 1e-15 of synthesis round-off per junction.
- **Every frame was checked during the sweep:**
  - the X columns sit exactly on c1 and c2 (to 1e-9);
  - the frame stays unitary on the physical span (to 1e-10);
  - the support stays the M physical codes.
- **The step census changes are exactly linear in N** (N = 2, 3).
- **The default step is the analysis/c6c `step_census`:** the C6c preset W on 11 and 28 modes, the searched c10f W on 20 modes, with SUM fusion.
- **`tests/test_twirl_opt.py::test_confine_keeps_physical_support`:** the confined W has exact columns and support equal to the physical codes, and one confined junction keeps the support and lands the X columns. The default set of the test file passes on the server (18 tests).

## Caveats

- The compiled-census ratios of l3j ((A) 11, N = 4) are applied to both circuits.
  - The junction gates are the same kind as W's: controlled phase-reflection steps with V frames. Their reflection count was not compiled.
  - The model census gives ratios within 0.06 of the compiled ones.
- The frames are found greedily, one junction at a time. A search over whole sweeps, or a better W' start, may do better. This is especially true on 28 modes, which ran only 3 seeds and where junctions cost 34 steps against 23 on 20 modes.
- Only FT was built. The NT version would use the same frames, but the junction already costs more SUMs than the block.
- T-depth per step grows by 35% and two-qutrit depth by 18% on 11 modes (N = 3). This matters only if depth rather than T-count limits the run.

## Files

- `l3i.py`: sections
  - `sweep`: the junctions of one grid / W / variant;
  - `pairs`: special-pair screen;
  - `blocks`: the default block;
  - `step`: step census, shared vs default;
  - `verify`: the assembled circuit vs the classical product.

  Run from the qnu-circuits root, e.g. `python3 analysis/l3i/l3i.py sweep --grid=11 --W=conf7 --kinds=conf --seeds=8`, then `step --grid=11 --W=conf7 --N=2,3` and `verify --grid=11 --W=conf7 --N=2,3`. The W used per grid: `conf7` (11 modes), `conf8` (20), `conf1` (28). Junction pickles go to `scratch/`, which is not kept.
- `l3i_totals.py`: totals with l3cd's `price()`. It asserts that it reproduces l3cd's numbers. Writes `l3i.json` and `l3i_totals.out`.
- `plot.py`: draws `l3i.png` / `l3i.pdf`.
- `parts/`: one json per job.
- `qnu/twirl_opt.py`: the `confine=` option of `synth_isometry_fused` (opt-in; the default is unchanged).
