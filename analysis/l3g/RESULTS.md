# L3g: (B) pair terms in parallel layers, depth vs. width

![l3g](l3g.png)

*(a) Two-qutrit depth per (B) step vs N: serial (as built, one shared ancilla block) and fully parallel layers (⌊N/2⌋ blocks), 11 and 20 modes. (b) Fault-tolerant T-depth to t = 6 at ε = 1e-3, synthesized rotations included (Clifford+D, measured gadgets). (c) 11 modes: T-depth to t = 6 against fault-tolerant width as the number of blocks B goes 1, 2, 4, …, N/2.*

Scripts (from the `qnu-circuits` root):
- `l3g.py build check model` (about 7 min, almost all of it building the 20-mode pair terms) writes `parts/` (the pieces as compact op lists), `l3g.json` and `l3g.out`.
- `plot.py` draws the figure.

No new circuit designs. The pieces are the C10g wrapped-label pair terms and the walk kinetic, as built by `qnu.assembly_b` (dE_tol = 0.3, dt = 0.1, layers-cyclic).

## Method

- **Pieces.** Each pair term (dt/2 and dt) and kinetic diagonal is the circuit the C10g step uses: the best variant per mode (11 modes: `c5j` NT, `both` FT; 20 modes: `flag`), FT on the executed MBU branch, with `merge_1q` applied per piece.
- **Transfer matrices.** Each piece becomes a max-plus matrix L[p, q], the longest weighted path from local wire p to local wire q (ASAP; any multi-wire gate synchronizes its wires). Composing these matrices over the step gives the exact ASAP depth of the global circuit.
- **Schedule.** Pairs go in C10g's order. Each pair term takes the ancilla block that frees up earliest, so B = 1 is the circuit as built. Pair terms on disjoint registers overlap whenever their registers and a block are free; nothing else is reordered.
- **Per-step depth.** (D(2R) − D(R)) / R over the relabeling cycle R, the same convention as `census_per_step`.
- **Metrics.**
  - NT: depth₂ (ASAP over entanglers, SWAP = 3).
  - FT, exact T-depth: T gates only.
  - FT, T-depth with synthesis: T = 1, ζ₉ (D₄) = 4, single or general diagonal = 2 T_RZ, non-diagonal = 3 T_refl.
  - T_RZ and T_refl are l3cd's Clifford+D (measured) values at l3cd's δ for each (N, ε), from its `B_FT_preC5k` values: the pieces here are the pre-C5k pair terms (l3cd's headline: (B) with C5k2, (A) with L3i2). Parallel and serial use the same δ, because the rotation count does not change.
  - Each synthesized gate's T-depth is taken equal to its T count (a serial sequence on one qutrit).
- **Width.**
  - NT: 5N + max(B · n_sh, antisymmetrizer ancillas), with n_sh = 6 (11 modes) or 7 (20 modes) per block.
  - FT adds B · c_pair gadget ancillas. c_pair is the pair term's peak number of concurrently active synthesized gates in its own ASAP schedule: 4 on 11 modes, 5 on 20.
  - The N kinetic diagonals reuse those gadget ancillas. The extra depth this could cost, N × (kinetic synthesized work) / (B c_pair), is added to the T-depth as a bound. It is 4% at N = 2 and below 0.1% for N ≥ 8.
- **Totals.** Per-step T-depth × n_steps from `analysis/l3/l3.json`, which already use the measured Trotter constants.

## Checks against built circuits

- **Serial schedule vs. the C10g censuses** (`c10g.json`, N = 3, 4, 11 and 20 modes, NT and FT). depth₂ and exact T-depth agree exactly in all 8 cases, e.g. 11 modes NT N = 4: 2843.67 / 380; 20 modes FT N = 4: 12859 / 1170.
- **Max-plus vs. explicit global circuits** (11 modes, NT and FT pieces, N = 4, 5, 6, B = 1 and ⌊N/2⌋, 1 and 2 steps). These circuits were remapped onto separate blocks. Agreement is exact in all 24 cases:
  - against an op-level ASAP, for both depth₂ and the weighted FT depth;
  - against `qnu.resources.nearterm_counts` depth₂.

  The parallel circuits were scheduled but not simulated. Correctness rests on the pair terms in a layer commuting, since they act on disjoint registers with clean, separate ancillas.

## Results (per step; totals to t = 6)

| modes | N | depth₂ serial | depth₂ parallel | gain | NT width s / p | T-depth/step serial (1e-3) | parallel | gain | FT width s / p | n_steps | T-depth to t=6, 1e-3, s / p | 1e-2, s / p | T per T-layer s / p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 11 | 2 | 346 | 346 | 1.00 | 16 / 16 | 5.06e4 | 5.06e4 | 1.00 | 20 / 20 | 61 | 3.1e6 / 3.1e6 | 8.2e5 / 8.2e5 | 1.3 / 1.3 |
| 11 | 3 | 1676 | 1676 | 1.00 | 21 / 21 | 2.55e5 | 2.55e5 | 1.00 | 25 / 25 | 61 | 1.6e7 / 1.6e7 | 4.2e6 / 4.2e6 | 1.3 / 1.3 |
| 11 | 4 | 2844 | 1678 | 1.69 | 26 / 32 | 5.24e5 | 2.64e5 | 1.99 | 30 / 40 | 65 | 3.4e7 / 1.7e7 | 9.2e6 / 4.6e6 | 1.3 / 2.6 |
| 11 | 5 | 4815 | 3009 | 1.60 | 31 / 37 | 1.00e6 | 5.03e5 | 1.99 | 35 / 45 | 154 | 1.6e8 / 7.8e7 | 4.2e7 / 2.1e7 | 1.3 / 2.6 |
| 11 | 6 | 6940 | 3010 | 2.31 | 36 / 48 | 1.54e6 | 5.14e5 | 2.99 | 40 / 60 | 172 | 2.6e8 / 8.9e7 | 7.2e7 / 2.4e7 | 1.3 / 3.9 |
| 11 | 8 | 12840 | 4342 | 2.96 | 46 / 64 | 3.05e6 | 7.66e5 | 3.99 | 50 / 80 | 197 | 6.0e8 / 1.5e8 | 1.6e8 / 4.1e7 | 1.3 / 5.2 |
| 11 | 12 | 30202 | 7006 | 4.31 | 67 / 96 | 7.73e6 | 1.29e6 | 5.99 | 71 / 120 | 242 | 1.9e9 / 3.1e8 | 5.1e8 / 8.6e7 | 1.3 / 7.8 |
| 11 | 16 | 55028 | 9670 | 5.69 | 89 / 128 | 1.47e7 | 1.83e6 | 7.99 | 93 / 160 | 279 | 4.1e9 / 5.1e8 | 1.1e9 / 1.4e8 | 1.3 / 10.4 |
| 11 | 24 | 127120 | 14998 | 8.48 | 133 / 192 | 3.55e7 | 2.96e6 | 11.99 | 137 / 240 | 341 | 1.2e10 / 1.0e9 | 3.3e9 / 2.8e8 | 1.3 / 15.6 |
| 11 | 32 | 229154 | 20326 | 11.27 | 177 / 256 | 6.59e7 | 4.12e6 | 15.99 | 181 / 320 | 394 | 2.6e10 / 1.6e9 | 7.2e9 / 4.5e8 | 1.3 / 20.9 |
| 20 | 2 | 1310 | 1310 | 1.00 | 17 / 17 | 2.11e5 | 2.11e5 | 1.00 | 22 / 22 | 61 | 1.3e7 / 1.3e7 | 3.5e6 / 3.5e6 | 1.2 / 1.2 |
| 20 | 3 | 6445 | 6445 | 1.00 | 22 / 22 | 1.10e6 | 1.10e6 | 1.00 | 27 / 27 | 61 | 6.7e7 / 6.7e7 | 1.9e7 / 1.9e7 | 1.2 / 1.2 |
| 20 | 4 | 12866 | 6446 | 2.00 | 27 / 34 | 2.28e6 | 1.14e6 | 1.99 | 32 / 44 | 70 | 1.6e8 / 8.0e7 | 4.2e7 / 2.1e7 | 1.2 / 2.3 |
| 20 | 8 | 66794 | 16718 | 4.00 | 47 / 68 | 1.33e7 | 3.33e6 | 3.99 | 52 / 88 | 212 | 2.8e9 / 7.1e8 | 7.7e8 / 1.9e8 | 1.2 / 4.6 |
| 20 | 16 | 297914 | 37262 | 8.00 | 89 / 136 | 6.36e7 | 7.96e6 | 7.99 | 94 / 176 | 300 | 1.9e10 / 2.4e9 | 5.3e9 / 6.6e8 | 1.2 / 9.2 |
| 20 | 32 | 1253210 | 78350 | 16.00 | 177 / 272 | 2.85e8 | 1.78e7 | 15.99 | 182 / 352 | 424 | 1.2e11 / 7.6e9 | 3.4e10 / 2.1e9 | 1.2 / 18.4 |

All N on L3's grid (5, 6, 12, 24 on 20 modes too) and the intermediate B = 2, 4, 8 rows are in `l3g.json` (`model.rows`).

- **Parallel depth law.** (2n_L − 1) layers × one pair term, plus a small constant. n_L = N − 1 for even N and N for odd N.
  - 11 modes: depth₂ = 333 (2n_L − 1) + 13; the T-depth per layer is about 5.2e4 at 1e-3.
  - So odd N costs the same as N + 1: (N = 5, 6) and (N = 3, 4 on 11 modes) have equal parallel depths.
- **Gain vs. N.**
  - FT T-depth gains ⌊N/2⌋ almost exactly (1.99, 2.99, …, 15.99), for both mode sets.
  - NT depth₂ gains ⌊N/2⌋ on 20 modes.
  - NT depth₂ gains less on 11 modes: 1.69 at N = 4, 2.96 at N = 8, 11.3 at N = 32. The serial NT circuit already overlaps the register-only ends of consecutive pair terms (A†W / W†A), which the shared block does not block; serial depth₂ is 0.85 × (pairs × 333) at N = 4.
- **Intermediate B.** Depth falls roughly as 1/B up to B = ⌊N/2⌋ (panel c). For example, 11 modes, N = 32, 1e-3:
  - B = 1, 2, 4, 8, 16 give 2.6e10, 1.3e10, 6.5e9, 3.2e9, 1.6e9;
  - the widths are 181, 185, 200, 240, 320 FT qutrits.
- **Width cost.** Each extra block costs n_sh + c_pair = 10 (11 modes) or 12 (20 modes) FT qutrits, or n_sh = 6 / 7 NT qutrits.
  - Full parallelism at N = 32 costs +79 (NT) and +139 (FT) qutrits on 11 modes, +95 / +170 on 20 modes.
  - For N ≤ 3 there is no gain, because each layer holds one pair.
- **Magic-state rate.** The T count is unchanged, so the T consumed per T-depth layer rises from about 1.3 (serial) to about 1.3 ⌊N/2⌋ (21 at N = 32). The factories have to supply about ⌊N/2⌋ times more throughput.
- **Synthesis dominates the FT depth.** Exact Clifford+T gates are 0.1% of the T-depth with synthesis.
  - One pair term has a critical path of 5.2e4 T (11 modes, 1e-3) against 6.8e4 T of synthesized and exact work. That is a ratio of 0.77; it is 0.87 on 20 modes.
  - So little parallelism inside a pair term goes unused, and c_pair = 4–5 gadget ancillas per block reach it.

## Relation to L3's earlier model

- `analysis/l3/l3.json` L3b `B11_depth2_parallel_model` = (2n_L − 1) × 183 + 254 used the cycle-averaged per-pair depth₂ split, which L3 itself flags as not meaningful. It underestimates the measured parallel depth₂ by 1.8× (11407 vs. 20326 at N = 32). The real per-pair depth₂ is 333.
- L3's serial depth₂ law for (B) 11, fitted on N = 3, 4, is 5–19% below the schedule at N ≥ 5 (186568 vs. 229154 at N = 32). The schedule reproduces the built circuits exactly at N = 3–6.
- `qutrits_B_parallel` = 5N + 6⌊N/2⌋ is confirmed for NT at even N. FT adds 4 gadget ancillas per block.

## Conclusion

Running each relabeling layer's ⌊N/2⌋ commuting pair terms on separate ancilla blocks turns the (B) step depth from O(N²) into O(N): 2n_L − 1 pair-term depths per step.
- **Fault tolerant.** Synthesized rotations make up essentially all of the T-depth, and the serial step has almost no overlap. The T-depth gain is therefore ⌊N/2⌋ almost exactly. On 11 modes at ε = 1e-3:
  - N = 8: 6.0e8 → 1.5e8;
  - N = 16: 4.1e9 → 5.1e8;
  - N = 32: 2.6e10 → 1.6e9.
- **Width cost.** 10 FT qutrits per extra block (6 workspace + 4 gadget ancillas). At N = 32 this is 181 → 320 qutrits (1.8×), and the magic-state throughput rises by the same ⌊N/2⌋.
- **Near term.** The depth₂ gain is ⌊N/2⌋ on 20 modes. On 11 modes it is about 0.7⌊N/2⌋ (11.3× at N = 32), because the serial circuit already overlaps the register-only ends of neighboring pair terms. The NT width grows from 5N + 6 to 5N + 6⌊N/2⌋ (177 → 256 at N = 32).
- **Intermediate B.** B blocks give about a 1/B depth reduction for 10B extra FT qutrits, so the trade-off can be tuned anywhere along the curve.
- **Odd N.** Odd N gains nothing over N + 1, since it has the same number of layers.

## Assumptions

- **Schedule.**
  - The schedule is C10g's layers-cyclic order with an earliest-free-block rule. No reordering beyond ASAP, and no relabeling-cycle redesign.
  - A block is reused as soon as its pair term ends, which requires its ancillas to return clean; the C10g pair terms do.
- **Synthesis.**
  - Each synthesized gate's T-depth equals its T count. Real gadgets could pipeline but are not assumed to.
  - ζ₉ gadgets have T-depth 4.
  - δ is l3cd's δ (the error budget is unchanged by parallelism).
- **Gadget ancillas.** One per concurrently active synthesized gate, c_pair per block. The kinetic diagonals share them, with an additive depth bound. Magic-state factories and routing are not counted in the width.
- **Connectivity.** All-to-all, with no routing cost for bringing a block next to its pair of registers.
- **Conventions.** Per-step depth is the cycle average. The prep, frames and final K(dt/2) are excluded, as in L3's per-step convention.
