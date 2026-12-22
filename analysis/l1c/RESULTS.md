# L1c: assembled treatment-(B) Trotter circuit (pairwise product), N = 3 and 4 on 11 modes

![circuit vs exact, leak, and cost per step](l1c.png)

*μ = 0.3, dm21 = 0.3, dm31 = 1.0, order 2, cycle `layers-cyclic`. Every curve is the gate-level circuit (compiled simulator, below).*
- *(a) Error in A at t = 6 (solid) and max leak over t ∈ [0, 6] (dashed), against exact Fock-sector evolution. N = 3: the three L1f states, max over states. N = 4: e e e e, ΔE_tol = 0.3.*
- *(b) Leak ‖(1 − P_A)ψ‖ of the circuit output after every step, δt = 0.1. It does not accumulate.*
- *(c) NT SUM per order-2 step: (B) at the three windows, and the (A) collective step of M1 in both group orderings.*

Code:
- `qnu/assembly_b.py` (new): `build_assembly_b`, `step_pair_items`, `run_compiled`, `run_direct`, `classical_states`, `count_b`, `census_per_step`;
- tests: `tests/test_assembly_b.py`.

Scripts, run from the qnu-circuits root:
- `l1c.py [verify] [runs] [n4run] [costs] [gk]` writes `l1c.json`. Logs: `verify.out`, `runs.out`, `costs.out`. Total ≈ 20 min;
- `plot.py` draws the figure.

## The circuit

Time order. It mirrors M1 (`qnu/assembly.py`):
- **prep**: the C9d antisymmetrizer `antisymmetrizer_n` (N = 3 and 4), with its ancillas taken from the shared block. An optional fixed flavor gate per register gives rotated orbitals;
- **frame_in**: U_PMNS† per flavor qutrit. The run stays in the mass basis, because H_nunu is U⊗U invariant;
- **steps**: step j uses the pair order w_j = `pair_order_cycle(N, cycle)[(j−1) mod R]`.
  - Order 2: K(δt/2), then the Strang palindrome of w_j, then K(δt/2). The K halves of adjacent steps merge into K(δt).
  - Order 1: K(δt), then the pairs.
- **frame_out**: U_PMNS.

Pieces:
- **Pair factor**: the C5 pair term A† W M W† A, with:
  - the mux-layered W (one W layer per class index);
  - the fitted flavor stage;
  - adder `ours` (NT) or `ours_ft` (FT).

  It is not the C7b class register, which costs more. All pair terms share one ancilla block of 8 qutrits:
  - 2 Z pads;
  - 2 adder ancillas;
  - 4 pool.

  The block is clean between factors.
- **Kinetic**: the C2 mass-basis diagonal, design `walk`, as in `assembly.py`. It needs no ancillas. C2's FT choice `flags` (5 ancillas) is not assembled. Since (B) already has a shared clean block, `flags` could run there register by register; it was not built.
- **Relabeling**: `layers-cyclic` (3-step cycle) for N = 3 and 4. N = 3 was also run with `alt`, the L1f C3 palindrome. Relabeling changes only which registers a pair term addresses.
- **Pair merging**: within a step, a pair factor merges with a later factor of the same pair when everything between them acts on disjoint registers. At N = 4 in the layered order this gives P03/2 P12 P03/2 = P03 P12, so a step has **10 pair terms instead of 11**. At N = 3 nothing merges, so a step has 5.
- **Width**: N × 5 + 8 in this (L1c-era) layout, 8 ancillas, so **23 qutrits (N = 3) and 28 (N = 4)** (`l1c.json` costs/*/qutrits). Every one is touched.
  - The later C10h (B) step needs N × 5 + 6: 21 / 26 qutrits at N = 3 / 4 on 11 modes (`analysis/c10h/c10h.json` summary/step/z3-flux/N{3,4}/*/qutrits).

**Simulation.**
- `run_compiled` compiles every distinct piece once into its matrix, by running its actual gates with `sim_sparse`:
  - pair term: on all 1089 physical two-register rows with clean ancillas;
  - kinetic layer and PMNS frame: on all 33 one-register rows.

  Any amplitude that leaves the physical, clean-ancilla subspace counts as leak; it was 0 in every compile. The state is then a (33,)^N tensor.
- `run_direct` runs the whole assembled circuit, gate by gate, with `sim_sparse` on the global rows (23 or 28 qutrits).

## Verification (`verify.out`, `runs.out`)

**Circuit = classical product.**
- **N = 3, 11 modes.** Setup: the L1f states e e e, e e μ, and (e+μ)/√2 orbitals on (1,−1), (1,1), (2,0); Z = (4,0); δt = 0.1; 3 steps.
  - The whole circuit through `run_direct` (prep, frames, steps) matches `PairwiseProduct.run(..., cycle="layers-cyclic")`:
    - NT: ≤ 2.0e-13;
    - FT: ≤ 4.5e-13;
    - at every window ΔE_tol = 0, 0.3 and 1.
  - Compiled vs direct: ≤ 9.5e-14.
  - Leak (unphysical codes or dirty ancillas): exactly 0.
  - Prep vs the Slater state: 1.1e-14 (NT), 5.1e-14 (FT).
- **N = 4, 11 modes.** Setup: e e e e on (1,−1), (1,0), (1,1), (3,0); Z = (6,0); dim 1776.
  - One step through `run_direct` (28 qutrits, ≈ 15 s) vs classical: 1.2e-13, leak 0 (ΔE_tol = 0.3).
  - 3 steps compiled vs classical: ≤ 2.0e-13 at all three windows.
  - So N = 4 was checked on the full 11-mode grid; no small grid was needed. A 4-mode N = 4 check is also in the tests.
- **Full runs, t ∈ [0, 6].** The circuit vs the classical product at every step: ≤ 6.9e-12 for N = 3 (up to 120 steps) and ≤ 8.9e-13 for N = 4.

**Against exact evolution.** The max leak is over all steps; err_A = ‖P_A ψ(6) − ψ_exact(6)‖, max over states.

| N | ΔE_tol | cycle | δt = 0.2: leak / err_A | 0.1 | 0.05 |
|---|---|---|---|---|---|
| 3 | 0 | layers-cyclic | 1.3e-4 / 2.5e-3 | 1.7e-5 / 6.3e-4 | 2.1e-6 / 1.6e-4 |
| 3 | 0 | alt (C3) | 1.4e-4 / 2.5e-3 | 1.6e-5 / 6.3e-4 | 1.9e-6 / 1.6e-4 |
| 3 | 0.3 | layers-cyclic | 2.5e-4 / 4.1e-3 | 3.1e-5 / 1.0e-3 | 3.8e-6 / 2.6e-4 |
| 3 | 0.3 | alt (C3) | 2.9e-4 / 4.1e-3 | 3.3e-5 / 1.0e-3 | 4.0e-6 / 2.6e-4 |
| 3 | 1 | layers-cyclic | 1.5e-3 / 2.0e-2 | 1.9e-4 / 5.0e-3 | 2.4e-5 / 1.3e-3 |
| 3 | 1 | alt (C3) | 2.2e-3 / 2.0e-2 | 2.0e-4 / 5.0e-3 | 2.4e-5 / 1.3e-3 |
| 4 | 0.3 | layers-cyclic | 4.1e-4 / 4.5e-3 | 5.2e-5 / 1.1e-3 | — |

- **Reproduction.**
  - The `alt` rows reproduce L1f's "order 2 + twirl" column to 2 digits at every window and δt.
  - The N = 3 layers-cyclic row at 0.3 reproduces L1h: 2.5e-4, 3.1e-5, 3.8e-6.
  - The N = 4 row reproduces L1h's layers-cyclic (B) 0.3 row: 4.1e-4 / 4.5e-3 and 5.2e-5 / 1.1e-3.
- **Leak size.** It is 2.6–4.6% of err_A at δt ≤ 0.1 (all N = 3 windows; N = 4 at 0.3) and flat in t (Fig. (b)).
- **Schedules at N = 3.** err_A is identical for both. layers-cyclic leaks up to 1.45× less than C3 at ΔE_tol = 0.3 and 1, but 1.06–1.09× more at ΔE_tol = 0 (δt ≤ 0.1).

## Cost per Trotter step (`costs.out`)

Order 2, 11 modes. The census (`twirl.census` after `merge_1q`, the M1 cost model) is measured on the R- and 2R-step circuits, R = 3. Per step = (c(2R) − c(R)) / R, i.e. averaged over the relabeling cycle; every step in a cycle has the same gates.
- NT = native adder and native antisymmetrizer.
- FT = Clifford+T adder and Clifford+P9 antisymmetrizer. In both, the W and the flavor fit carry arbitrary rotations ("rot", dt-dependent), and K is the walk.

| N | ΔE_tol | pair terms / step | NT SUM | NT depth₂ | FT SUM | FT T | FT T-depth | rot / step | units_ii | offset NT SUM / FT T | qutrits (anc.) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0 | 5 | **7159** | 5923 | 8059 | **2420** | 1170 | 4900 | 8742 | 447 / 1125 | 23 (8) |
| 3 | 0.3 | 5 | **5479** | 4667 | 6379 | **1930** | 810 | 3750 | 7002 | 447 / 1125 | 23 (8) |
| 3 | 1 | 5 | **5749** | 4908 | 6649 | **1930** | 800 | 4060 | 7772 | 447 / 1125 | 23 (8) |
| 4 | 0 | 10 | **14292** | 11839 | 16092 | **4840** | 2310 | 9800 | 17416 | 871 / 2250 | 28 (8) |
| 4 | 0.3 | 10 | **10932** | 9323 | 12732 | **3860** | 1590 | 7500 | 13936 | 871 / 2250 | 28 (8) |
| 4 | 1 | 10 | **11472** | 9809 | 13272 | **3860** | 1570 | 8120 | 15476 | 871 / 2250 | 28 (8) |

How to read the table:
- **Per step.** NT SUM = (pair terms) × (C5 pair term: 1424 / 1088 / 1142) + N × 13 (kinetic walk), exactly. The pair terms carry > 99%.
- **Rotations.** "rot" counts the dt-dependent arbitrary rotations. In addition, 17 general kinetic diagonals per register per step are counted under "fix" in NT.
- **Offset.** It is the antisymmetrizer (N = 3: 408 SUM / 1125 T; N = 4: 816 SUM / 2250 T), plus the extra K(δt/2) and the PMNS frames (no SUM).
- **Width.** Pair terms run serially on one shared block. Parallel layers at N = 4 (two disjoint pairs) would need a second 8-qutrit block, i.e. 36 qutrits.

**Against the (A) collective step of M1** (N = 3, order 2; `gk` section):

| step | NT SUM | FT T | rot | qutrits |
|---|---|---|---|---|
| (A) collective, kg (M1) | 29592 | 52470 | 1170 | 24 |
| (A) collective, gk | 86712 | 159318 | 1170 | 24 |
| (A) pairwise (C5, 5 × 920 + 39) | 4639 | — | — | — |
| (B) pairwise, ΔE_tol = 0 / 0.3 / 1 | 7159 / 5479 / 5749 | 2420 / 1930 / 1930 | 4900 / 3750 / 4060 | 23 |

- **NT.** The (B) step costs 4.1–5.4× less than the M1 (A) collective step, but it leaks: 2.6–4.6% of err_A at δt = 0.1.
- **FT.** In T it costs 22–27× less, because the collective W uses Clifford+P9 Givens steps. It has 3–4× **more** dt-dependent rotations: the mux W is rotation-heavy (C5), and the collective step's rotations are only the pair phases.
- **(B) vs (A), pairwise product.** (B) costs 1.18–1.54× the (A) pairwise step, as C7b found for one pair term.

## Collective group ordering (C6e follow-up, `qnu/evolution.py`, `qnu/assembly.py`)

- **Option.** `trotter_evolve_collective`, `trotter_U_collective`, `collective_leak_error` and `_Collective` take `ordering=`:
  - `"gk"`: all L points of group type 0, then type 1, then type 2, with the kinetic halves outermost;
  - `"kg"` (default): the order of C6 and M1;
  - an explicit permutation (`collective_group_order`).
- **Circuit.** `build_assembly(..., ordering=)` (default `"kg"`). A gk point carries one group: [W†, flags, U_g†, D_g, U_g, flags†, W, T₁†]. The order-2 junction merges as in kg: T†T, WW†, flags†flags and U₃U₃† cancel, leaving one D₃ at δt.
- **Checks.**
  - The gk circuit equals the classical gk product: 4-mode grid, N = 3, 3 steps, orders 1 and 2, NT and FT, ≤ 1.3e-12, leak 0. (`tests/test_assembly.py::test_assembly_gk_ordering_small_grid`).
  - The kg census reproduces M1 exactly (15075 / 29592 SUM; 26712 / 52470 T).
- **Cost.** The gk circuit costs **2.93×** kg per step (NT 43635 vs 15075 at order 1; 86712 vs 29592 at order 2; FT T 159318 vs 52470).
  - C6e's "costs the same" holds for the classical product, not for the circuit. In kg one W/flag pair serves the three groups of a point; in gk each group needs its own, so there are 3L instead of L W pairs per step. W and the flags carry the cost (C6: 170 of 179 SUM per particle-point).
  - C6e's accuracy gain at N = 3 (gk error 0.81× kg) is worth 1.11× fewer order-2 steps, against 2.93× cost per step. **For the circuit, kg is ≈ 2.6× cheaper at equal accuracy at N = 3.** At N = 4 (11 modes, gk 0.60× kg error) it is ≈ 2.3× cheaper.
  - **Decision: the default stays `"kg"` everywhere** (classical product and circuit), so classical and circuit runs agree and the C6, C6e and M1 scripts reproduce their committed numbers unchanged. Use `ordering="gk"` for classical-only studies where accuracy per step matters.
- **M1 scripts.** `analysis/m1/costs.py` and `validate.py` pass `ordering="kg"` explicitly (not rerun; same as the default).

## Open
- A FT step with the `flags` kinetic layer in the shared block, and the Givens (interleaved) pair term under per-phase costing (C5).
- A second ancilla block for parallel layers at N = 4 (depth vs width).
- N ≥ 5: there is no short relabeling schedule (L1h).
