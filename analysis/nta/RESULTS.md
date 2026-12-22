# NTA: near-term (SUM-count) savings for the (A) step

![nta](nta.png)

*(a) NT SUM per register and twirl point before fusion, W + W† (solid) and flags + flags† (light). Bars: the default W (C6c preset, or c10f on 20 modes), the NT beam W, and the NT shared W (cheapest junction found, which replaces the whole W T† W† block). (b) NT SUM per order-2 step, beam W over default W, against N. (c) NT SUM to t = 6 at ε = 1e-2, (A) / (B), with the beam W (solid) and the default W (dashed). (B) is the C10h pair term. Step counts and prep are l3cd's.*

## Answer

- **One change pays in NT: an NT beam search for the W of the (A) step.** It keeps the C6c structure: the zy split Y, the same two columns, pruned flags and pairwise layers. Only the Givens elimination of P is chosen by a beam search, scored by NT SUM; the greedy keeps one state, the beam keeps 32. It is not shared.
  - NT SUM per register and point (2 W + 2 flags, fused):

    | grid | default | beam W |
    |---|---|---|
    | 4 modes (test) | 26 | **22** |
    | 11 modes | 116 | **106** |
    | 20 modes | 254 | **220** |
    | 28 modes | 404 | **336** |

  - Per step that is −(2L − 1) × Δpoint per register. The C(N, 2) pair term does not change.
    - 11 modes: a N + b C(N, 2) goes from 6503 N + 501 C(N, 2) to **5953 N + 501 C(N, 2)**.
    - 20 modes: from 33563 N + 1185 C(N, 2) to **29109 N + 1185 C(N, 2)**.
    - 28 modes: from 84892 N + 1887 C(N, 2) to **70680 N + 1887 C(N, 2)**.
    - The 11- and 20-mode laws are measured at N = 2, 3 and checked at N = 4. The 28-mode law is measured at N = 2 only: 171671 → 143247, which is exactly 209 points × 68 SUM saved per register, and b is taken as unchanged.
- **NT per step** (order 2, SUM):

  | grid | N = 2 | 4 | 8 | 32 |
  |---|---|---|---|---|
  | 11 modes | 13507 → 12407 (0.92) | 29018 → 26818 (**0.92**) | 66052 → 61652 (0.93) | 456592 → 438992 (0.96) |
  | 20 modes | 68311 → 59403 (0.87) | 141362 → 123546 (**0.87**) | 301684 → 266052 (0.88) | 1661776 → 1519248 (0.91) |

  - The per-step NT crossing with (B) (C10h) moves from N = 45 to **41** on 11 modes and from 43 to **38** on 20 modes.
  - 28 modes: ×0.834 at N = 2, ×0.838 at N = 4 (350890 → 294042), ×0.875 at N = 32. The per-step crossing moves from 74 to **62**.
- **NT totals to t = 6, ε = 1e-2** (l3cd conventions: phase-fixed K_max step counts, l3cd prep, (B) from `analysis/l3cd/derived.json` `NT_totals_C10h`):

  | grid | N | (A) default | (A) beam W | (B) | (A)/(B) |
  |---|---|---|---|---|---|
  | 11 | 4 | 2.73e6 | **2.52e6** | 6.42e5 | 4.25 → **3.93** |
  | 11 | 8 | 8.46e6 | **7.90e6** | 3.14e6 | 2.69 → **2.51** |
  | 11 | 32 | 1.17e8 | **1.12e8** | 1.44e8 | 0.81 → **0.78** |
  | 20 | 4 | 2.81e7 | **2.46e7** | 4.18e6 | 6.73 → **5.88** |
  | 20 | 8 | 8.63e7 | **7.61e7** | 2.15e7 | 4.01 → **3.54** |
  | 20 | 32 | 9.49e8 | **8.68e8** | 9.92e8 | 0.96 → **0.87** |
  | 28 | 4 | 7.18e8 | **6.02e8** | 1.32e7 | 54.6 → **45.7** |
  | 28 | 32 | 2.15e10 | **1.88e10** | 3.13e9 | 6.87 → **6.01** |

  - The totals fall ×0.92–0.96 (11), ×0.87–0.91 (20) and ×0.84–0.88 (28). ε = 1e-3 gives the same ratios, because only the per-step law changes.
  - (A) is still 3.9× (11) and 5.9× (20) more than (B) at N = 4. NT does not change the small-N picture.
  - **Correction to the brief.** (A) is already cheaper than (B) in the NT totals at large N with the default W, because (A) needs fewer steps (256 vs 364 at N = 32 on 11 modes). On the l3 grid of N this first happens at N = 24 (11) and 32 (20). Log-interpolated, the crossing is N ≈ 21.9 → **20.3** (11) and 30.1 → **26.4** (20) with the beam W. On 28 modes there is still no crossing up to N = 32.
- **Verified exactly** with the beam W on 4, 11, 20 and 28 modes:
  - One point against the exact group exponentials, leak 0 everywhere.
    - Every input: 4 modes N = 2, 3 (tests); 11 modes N = 2 (1089 inputs); 20 modes N = 2 (3600); 28 modes N = 2 (7056).
    - 11 modes N = 3: 1331 sampled inputs.
    - Max error 2.3e-14.
  - Assembled NT circuit (frames, kinetic, two order-2 steps at δt = 0.2) against the dense classical collective product, leak 0 on the registers:
    - 4 modes, N = 3, every physical product column (1728): max error 4.8e-14.
    - 11 modes, N = 2, every physical product column (1089): 6.8e-13.
    - 20 modes, N = 2, every physical product column (3600): 2.0e-12 (2.6 h on one core).
    - 28 modes, N = 2, every 20th physical product column (353 of 7056): 9.2e-12 (21 min). The full set was stopped after 2 h.
  - Not done: assembled N = 3 on 11 modes. A batch of 10 antisymmetric states did not finish in 15 min on the simulator, so all 5456 would take days. The N = 3 structure (three registers, every pair layer) is covered by the 4-mode N = 3 check on every column.
- **What did not pay:**
  - **Shared W with NT junctions** (the L3i frames, with every choice made by NT SUM: an NT beam over the eliminations, NT seeded greedy runs, an NT confined W′ and an NT special-pair screen). A junction G_k replaces W T† W†, but it costs more SUM than the block:
    - 11 modes: junction mean 123 SUM (min 113) against 90 for the fused block. The step goes ×**1.29** (N = 2) and ×1.28 (N = 3). It was verified exactly anyway (N = 2, every column, 5e-13, leak 0).
    - 20 modes: the first two junctions of all 33 special pairs, ≥ 302 SUM against 2 W = 216.
    - 28 modes: the screen was stopped after the first pair and a half (577, 579, 538 SUM) against 2 W = 366.
    - These gaps are too large to close, so no full sweep was run on 20 or 28 modes.
    - FT likes the junction because it trades non-Clifford rotations for SUMs. NT pays for exactly those SUMs.
  - **Merging W†W of adjacent points.** The fused W T† W† block on 11 modes costs exactly 2 W (90 = 2 × 45). No SUM cancels across T†. The only way to merge is a junction, which is the shared-W row above.
  - **Wider or broader W search.** These give the same 106 on 11 modes:
    - width 96 / expand 8;
    - every one of the 3⁴ code pairs as (c1, c2), not only the physical special pairs.
    The beam result is converged for this move set. Without the zy split (`--reflect=0`), the best is 154.
  - **Flags.** The search scores 2 W + 2 flags, so the flag pruning is included. The best W keeps 14 SUM of flags on 11 modes (20 on 20 modes). On 11 modes the best (c1, c2) with a one-control flag (8 SUM) gives 112, because its W costs more.
- **Not attacked:**
  - The pair layers (3 SUM per layer, 9 per pair and point; the b term). Each layer is a general two-qutrit diagonal, which costs 3 SUM (two Z₃ lines and the restore), and single-flag gates sit between the layers. C6h's count layers pay in NT only from N ≈ 80 (l3cd).
  - Order 1 against order 2. There is no order-1 phase-fixed K to price it.

## Use

`qnu/ntbeam.py` (opt-in; nothing in `qnu.twirl`, `qnu.twirl_opt` or `qnu.assembly` changes):

- `build_W_beam(tw, c1, c2, col_order, width, expand, noise, seed)` returns a WData. Pass it as `Wd` wherever the C6c W goes (`build_assembly(..., Wd=Wd)`, `register_cost`, `verify_point_opt`).
- `beam_W(tw)` rebuilds the preset of `NT_BEAM_PRESETS` (4, 11, 20, 28 modes; point SUM in `NT_BEAM_POINT`). It is deterministic.
- Tests: `tests/test_ntbeam.py` (default set ~2 min; `-m slow` adds the 11-mode preset and point). The defaults (`preset_W`, 26 / 116 point SUM) are unchanged. These pass on the server, together with `test_twirl_opt.py`, `test_twirl.py` and `test_assembly.py`.

## Files

- `nta.py`: sections (run from the `qnu-circuits` root; one json per job in `parts/`).
  - `breakdown`: NT census of the default step by piece.
  - `pairs`, `sweep`, `step`, `verify`: the NT shared W.
  - `wbeam`, `wstep`, `wverify`: the NT beam W.
  - `totals` writes `nta.json`.
  - The `scratch/` pickles (beam W, shared-W junctions) are not kept. `wbeam` / `wstep` / `wverify` rebuild the W from its plan in `parts/wbeam_*.json`; `step` / `verify` need `sweep` rerun first.
- `plot.py` draws `nta.png` / `nta.pdf` from `parts/` and `nta.json`.
- `nta.json`: laws, per-N rows (ε = 1e-2, 1e-3), crossings.
- `*.out`: the logs. `wbeam_11_wide`, `_all` and `_norefl` are the search variants.
- Server time: the beam takes 26 min on 2 cores for 20 modes and 53 min for 28 modes; the 11-mode all-pairs beam takes 17 min on 1 core.
