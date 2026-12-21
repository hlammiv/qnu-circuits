# L3i: share W between adjacent twirl points of the (A) step (fault tolerant)

![l3i](l3i.png)

*(a) FT price of one junction per register (T-eq, Clifford+D measured, δ = 1e-10, model census: 2 R_Z per diagonal, 3 reflections per non-diagonal gate) for every junction of the forward sweep. Solid: shared W (physical-code frames). Dashed: the block W, T†, W† it replaces, with the default W. Dotted: the C6c-style two-row junction in the W frame (11 modes). (b) Total T-eq to t = 6 at ε = 1e-3, shared W over default, against N. Same step counts (phase-fixed K_max), prep and pricing as `analysis/l3cd`. Solid: compiled-census ratios of (A) 11 (l3j); dashed: model census.*

> **Adopted (L3i2):** the shared W is now the headline FT pricing of (A) 11 / 20 / 28 in `analysis/l3cd` (`l3cd.json`; the C6c-W values are kept under `A_FT_C6cW`). Near term keeps the C6c W. `l3i_totals.py` now reads the C6c-W default from `A_FT_C6cW` and also asserts that l3cd's l3i shared-W values (headline until the L3i2 adoption, now kept under `A_FT_L3i`) equal the shared-W totals here; its outputs are unchanged. Since the C5k adoption l3cd's (B) FT values are C5k's; the (A)/(B) ratios here use the pre-C5k (B) values (`B_FT_preC5k`), so `l3i.json` is unchanged.

> **L3i2 adopted in l3cd:** the beam-search junctions (conf10 / conf12 / conf1, [L3i2](#l3i2-better-junction-search)) are now l3cd's headline FT (A) pricing, ×0.84 / 0.83 / 0.88 on the (A) totals at N = 4 (11 / 20 / 28); l3i's values are kept there under `A_FT_L3i`. The numbers in "Answer" below are the l3i search.

## Answer

- **Sharing W pays in the FT circuit.** Each block W, T†, W† between two twirl points becomes one junction G_k. FT cost per order-2 step, Clifford+D measured at δ = 1e-10:

  | grid | price per step | non-diagonal rotations / register | general diagonals / register | exact T / register |
  |---|---|---|---|---|
  | 11 modes | **0.65x** | 2366 → 1530 | 233 → 17 | 12870 → 17382 |
  | 20 modes | **0.59x** | 10220 → 5860 | 419 → 29 | 76242 → 83310 |
  | 28 modes | **0.79x** | 17976 → 14150 | 652 → 28 | 146718 → 201966 |

  The price ratios are for N = 3. The changes per register are exact and linear in N (N = 2 and 3 agree). The C(N,2) pair terms do not change.
> **Superseded:** these totals were a projection before adoption; current totals are in `analysis/l3cd` (FT (A) now also uses the C6h count layers, FT (B) the C5k2 pair term). The 20-mode values at N ≠ 3 here also use the N = 3 gate-kind split that l3cd has since replaced by the exact per-kind law (pairwise (A) 20 is 7 % higher at N = 4, 2.3× at N = 32). The junction circuits and per-register changes above are correct and remain l3cd inputs.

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

## L3i2: better junction search

- **What was wrong with the l3i search.** The greedy key of `synth_isometry_fused` is (control cost) / (amplitudes removed). An uncontrolled step costs 0 there, so the greedy often takes a step that removes one amplitude. The FT price of a junction is almost all per step, though: each step costs about two non-diagonal gates (≈ 880 T-eq), and the controls cost only ≈ 12 T each.
- **The new search** (`l3i2.py`), per junction:
  - A beam search over the same eliminations (same moves, confined to the physical codes, physical codes protected). The step key gets a per-step term (`STEP_K` = 880 in the control-cost units). States are ranked by cost so far + STEP_K × (amplitudes left) / 2.
  - 4 beam runs (both column orders, with and without key noise). Width × moves per state: 128 × 8 on 11 modes, 64 × 8 on 20, 40 × 6 on 28.
  - 16 (11, 20) or 8 (28) seeded greedy runs as well. Every finished state is priced by the census, and the cheapest is kept.
  - A two-column elimination on M codes must remove 2M − 3 amplitudes, and a step removes at most 2. So a junction needs at least 10 / 19 / 27 steps.
  - The special pair was re-screened over every physical pair with the new search (first 3 / 3 / 2 junctions, `parts/pairs2_*.json`). The confined W' is the best of 16 seeded greedy runs.
- **Junction price per register** (T-eq, Clifford+D measured, δ = 1e-10, model census):

  | grid | pair (c1, c2) | steps / junction | l3i | **L3i2** | block W T† W† (default W) |
  |---|---|---|---|---|---|
  | 11 modes | 10: (2,1,0,0), (0,1,0,0) | 11 (bound 10) | 11.1k | **8.2k** | 19.0k |
  | 20 modes | 12: (2,1,0,2), (2,1,0,0) | 20 (bound 19) | 19.0k | **14.7k** | 34.6k |
  | 28 modes | 1: (0,2,0,0), (0,1,0,0) (as l3i) | 28–30 (bound 27) | 29.5k | **25.0k** | 38.3k |

  - The beam won every junction on every grid.
  - Every junction on 11 and 20 modes reaches the same price (8216 / 14706).
  - W' costs 9.6k / 17.8k / 28.4k. The seeds did not improve W' on 28 modes.
- **Step price ratio** (shared over default, N = 3, δ = 1e-10, model census): 11 modes 0.65 → **0.52**, 20 modes 0.59 → **0.48**, 28 modes 0.79 → **0.68**.
- **Per-register change per order-2 step**, shared minus default (exact; N = 2 and 3 agree):

  | grid | T | zeta9 | general | nondiag | SUM |
  |---|---|---|---|---|---|
  | 11, l3i → L3i2 | +4512 → **+1290** | −480 → **−588** | −216 → −216 | −836 → **−1186** | +3136 → **−772** |
  | 20, l3i → L3i2 | +7068 → **−4998** | −2178 → **−2598** | −390 → −390 | −4360 → **−5588** | +2942 → **−10722** |
  | 28, l3i → L3i2 | +55248 → **+30120** | −2076 → **−2954** | −624 → −624 | −3826 → **−5884** | +52654 → **+24670** |

> **Superseded:** as for the l3i totals above; current totals are in `analysis/l3cd`, and the 20-mode values at N ≠ 3 here use the old N = 3 gate-kind split. The L3i2 junctions and per-register changes are correct and are l3cd's input.

- **Totals to t = 6** (ε = 1e-3, Clifford+D measured, compiled census, l3cd's `price()` with the same step counts; ratio to the C6c W, l3i → L3i2):

  | grid | N = 2 | 4 | 8 | 16 | 32 |
  |---|---|---|---|---|---|
  | (A) 11 | 0.62 → 0.49 | 0.67 → **0.56** | 0.74 → 0.66 | 0.82 → 0.76 | 0.89 → 0.85 |
  | (A) 20 | 0.59 → 0.49 | 0.60 → **0.50** | 0.62 → 0.52 | 0.65 → 0.56 | 0.70 → 0.62 |
  | (A) 28 | 0.78 → 0.67 | 0.80 → **0.70** | 0.83 → 0.74 | 0.86 → 0.80 | 0.91 → 0.86 |

  - At N = 4, L3i2 over l3i: 0.84 (11), 0.83 (20), 0.88 (28). At N = 32: 0.96 / 0.89 / 0.95.
  - N = 4: (A) 11 goes from 4.3e8 to 3.6e8 T-eq, (A) 20 from 3.2e9 to 2.6e9, and (A) 28 from 8.6e10 to 7.5e10.
  - (A)/(B) at N = 4 against l3cd's current (C5k) (B): 1.84 → 1.55 (11), 1.72 → 1.42 (20), 12.7 → 11.1 (28). The 20-mode crossing moves from N = 8–12 to N = 5–6; the 11-mode one stays between N = 8 and 12.
  - The model census gives the same picture: 0.53 / 0.47 / 0.68 at N = 4.
- **Depth.** T-depth per step (N = 3) is 13940 / 69148 / 164792, against 12540 / 74932 / 141284 with the default and 16942 / 79928 / 183530 with l3i. On 20 modes it is now below the default.
- **What did not help:**
  - *Lookahead over frames.* The free frame columns could matter for the next junction. On 11 modes (pair 7), keeping 3 candidates per junction and probing the next junction with 8 runs each gave 10.7k, against 10.5k for 48 greedy runs without lookahead (`parts/sweep2_11_conf7_{A,B}.json`). Junction prices are quantized in units of one non-diagonal gate, so the probes mostly tie.
  - *More greedy seeds* help slowly: 48 runs give 10.5k and 200 runs give 10.0k (`..._C`). The beam gives 8.2k.
  - *`rot_weight`* (the L3h per-step rotation term) did not lower the greedy price of the first junction on 11 or 28 modes (weights 10–300).
- **Verification.** The assembled circuit was compared with the classical collective product, as in l3i (two order-2 steps at δt = 0.2, `qnu.evolution.trotter_evolve_collective`):
  - 11 modes, N = 2: max error 5.0e-12; register leak 0.
  - 11 modes, N = 3: max error 4.4e-12; register leak 0.
  - 20 modes, N = 2: max error 2.6e-11; register leak 0.
  - 28 modes, N = 2: max error 6.5e-11; register leak 0.

  Every frame was checked during the sweep: the X columns sit on c1 and c2, the frame is unitary, and the support stays the M physical codes.
- **Classical cost** (2 processes): 4 min (11), 46 min (20), 2.8 h (28) per sweep, plus the pair screens (2 / 19 / 41 min).
- **Files:**
  - `l3i2.py`: sections `pairs`, `sweep`, `step`, `verify`, `totals`. It reuses l3i's pricing, body and verifier, and `qnu/` is not changed.
  - `parts/pairs2_*.json`, `parts/sweep2_*.json`, `parts/step2_*.json`, `parts/verify2_*.json`.
  - `l3i2.json` and `l3i2_totals.out`, from `python3 analysis/l3i/l3i2.py totals --use='{"11": "conf10", "20": "conf12", "28": "conf1"}'`. It reads l3cd and does not change it, and it asserts that l3cd's `A_FT_L3i` values equal the l3i totals (rerun after the adoption: outputs byte-identical).
  - Run as in the `l3i2.py` docstring, e.g. `sweep --grid=28 --pair=auto --runs=8 --beams=4 --width=40 --expand=6 --wseeds=16`. Junction pickles go to `scratch/`, which is not kept.
  - Folded into `analysis/l3cd`: its `shared_w_change()` reads `parts/step2_*` (pairs `SW2_USE`); see the L3i2 block of `analysis/l3cd/RESULTS.md`.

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
