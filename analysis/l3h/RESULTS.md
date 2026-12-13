# L3h: the (A) step without non-diagonal rotations

![(A) step and totals](l3h.png)

**Headline (11 modes, N = 4, ε = 1e-3, L3f's PGb/kind5 pricing):**
- Per (A) step: 2.42e7 → **7.99e6 T-equivalents (÷3.0)**. Rotation equivalents 50 256 → 17 144.
- Non-diagonal rotations per step: 9 464 → **0**.
- Total to t = 6: 5.30e9 → **1.75e9**.
- (A)/(B): 42.0 → **13.8**. (B) is still ahead.
- Exact gates go up: T 51 480 → 219 120 and FT SUM 65 538 → 274 098. They are about 3 % of the new total.
- NT circuits are unchanged.

Under the L3f phase-gradient (PG) synthesis, a diagonal rotation costs one PG rotation and a non-diagonal one about five. In L3, the fixed frames V of W and of U_g made up 9 464 of the 12 400 rotation gates per step, and 94 % of the rotation cost.

## Code (all opt-in, defaults unchanged)

- `qnu/phasegrad.py`, Clifford + diagonal words:
  - `df_gate(U)` writes a 3×3 unitary exactly, global phase included, as D·C·D·C·…·D (Cliffords C, diagonals D).
  - `df_column(v)` gives a word A with A|0⟩ ∝ v.
  - `word_matrix`, `word_counts`, `word_emit` support these words.
  - `axis_frames`, `axis_solve` build Givens steps from rotations about Clifford axes, C·diag(1, e^{it1}, e^{it2})·C†.
- `qnu/twirl.py`:
  - `W_circuit(..., frames="pg")` and `point_pieces(..., frames="pg")` emit:
    - an uncontrolled Givens step as one `df_gate` word;
    - a controlled step as A† · (controlled phase on level 0) · A, using `df_column` (the step depends only on V|lvl⟩);
    - the U_g frames as `df_gate` words.
  - Axis steps (`_emit_axis`, FT only):
    - per rotation: C†, then the phase on the product register g = ind·t with ind = 1 − (y − y_v)², computed with SUM/C′(X) (9 T), then C;
    - one PG rotation per axis rotation, controlled or not.
  - `sink_diagonals(C)`, an exact peephole:
    - It carries every non-exact diagonal forward past controls and monomial gates, and merges it into the next diagonal.
    - It absorbs exact diagonals (T, ζ9) on the way.
- `qnu/twirl_opt.py`:
  - `build_W_opt(..., steps="axis", rot_weight=...)` builds W from axis steps:
    - 2 rotations per Givens step when the third level is free, 3 when it must stay fixed;
    - a mirror split Y, also from axis steps.
  - `register_cost`, `point_circuit_opt` and `verify_point_opt` gain `frames=` and `sink=`.
  - `pg_rot_estimate` and `pg_W_estimate` are screening helpers.
- `qnu/assembly.py`: `build_assembly(..., frames="pg", sink=True)` and `point_bodies(..., frames=)`.
- Not touched: `muxw.py`, `pairterm.py`, `ftmbu.py`.
- Tests: `tests/test_pgframes.py`, 10 tests, about 1.5 min.

## Words: what a fixed frame costs in diagonals

| frame (11-mode C6c FT W, U_g) | diagonals per word (interior + boundary) |
|---|---|
| uncontrolled 2-level Givens step (4 of 11) | 3 + 2 |
| controlled step, column word A (7 of 11; A and A† both emitted) | 2 + 0 or 2 + 1 |
| U2†, U3†U2, U3 (each twirl point) | 3 + 2 |

- Interior diagonals are the cost.
  - Boundary diagonals usually merge into neighbours, or `sink_diagonals` pushes them into the next diagonal.
  - Real 2-level gates (Hadamard-like) need 3 interior diagonals. No 2-interior word was found in the 36 Clifford pairs × LM search.
- The axis form avoids word interiors altogether. Each Givens step becomes 2–3 rotations about Clifford axes. Its control costs only exact gates: the indicator product, 3 C′(X) = 9 T per rotation.

## Per-register cost of one twirl point (W†, flags, flags†, W, T†)

| grid | variant | T | ζ9 | single | general | nondiag | kind5 rotations | FT SUM |
|---|---|---|---|---|---|---|---|---|
| 11 | C6c | 234 | 22 | 0 | 4 | 40 | 204 | 282 |
| 11 | pg | 234 | 14 | 16 | 93 | 0 | 109 | 282 |
| 11 | axis | 996 | 0 | 0 | 54 | 0 | **54** | 1230 |
| 20 | C10f | 582 | 40 | 0 | 3 | 76 | 383 | 642 |
| 20 | axis | 2226 | 0 | 2 | 94 | 0 | **96** | 2660 |

- The axis W comes from `search.py`:
  - six code pairs (c1, c2) from the C6c FT search × 9 greedy seeds × rot_weight ∈ {0, 20}, scored at 477 T per rotation;
  - 11 modes: best c1 = (2,1,2,1), c2 = (2,1,2,0), seed 0, rot_weight 20, giving 25 rotations in W (99 built);
  - 20 modes: best is the C10f pair, seed 0, rot_weight 20, giving 47 rotations (13 built).

## The order-2 (A) step (kg, walk kinetic, M1 parameters, after sink + merge_1q)

| grid, N | variant | T | ζ9 | single | general | nondiag | rotation gates | kind5 rotations | FT SUM | T-depth | qutrits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 11, 2 | C6c (= L3) | 25 740 | 2 420 | 334 | 466 | 4 732 | 5 532 | 24 460 | 31 767 | 12 540 | 16 |
| 11, 2 | pg | 25 740 | 1 540 | 2 094 | 11 696 | 0 | 13 790 | 13 790 | 31 767 | 12 540 | 16 |
| 11, 2 | axis | 109 560 | 0 | 334 | 7 514 | 0 | 7 848 | **7 848** | 136 047 | 52 250 | 16 |
| 11, 3 | C6c (= L3) | 38 610 | 3 630 | 1 002 | 699 | 7 098 | 8 799 | 37 191 | 48 402 | 12 540 | 24 |
| 11, 3 | pg | 38 610 | 2 310 | 3 642 | 17 600 | 0 | 21 242 | 21 242 | 48 402 | 12 540 | 24 |
| 11, 3 | axis | 164 340 | 0 | 1 002 | 11 327 | 0 | 12 329 | **12 329** | 204 822 | 52 250 | 24 |
| 11, 4 | C6c (= L3) | 51 480 | 4 840 | 2 004 | 932 | 9 464 | 12 400 | 50 256 | 65 538 | 12 540 | 32 |
| 11, 4 | pg | 51 480 | 3 080 | 5 524 | 23 504 | 0 | 29 028 | 29 028 | 65 538 | 12 540 | 32 |
| 11, 4 | axis | 219 120 | 0 | 2 004 | 15 140 | 0 | 17 144 | **17 144** | 274 098 | 52 250 | 32 |
| 20, 3 | C10f (= L3) | 228 726 | 15 720 | 2 373 | 1 257 | 30 660 | 34 290 | 156 930 | 257 514 | 74 932 | 24 |
| 20, 3 | pg | 228 726 | 13 362 | 13 377 | 67 035 | 0 | 80 412 | 80 412 | 257 514 | 74 932 | 24 |
| 20, 3 | axis | 874 818 | 0 | 3 159 | 42 663 | 0 | 45 822 | **45 822** | 1 050 588 | 278 244 | 27 |

- The C6c / C10f rows reproduce L3's step census exactly (asserted).
- Each variant trades differently:
  - **pg** keeps the gates of L3 (same T, SUM, T-depth) and replaces each non-diagonal rotation by its word.
  - **axis** costs about 4× in T, FT SUM and T-depth, from the products g = ind·t. It cuts rotations a further 1.7×.
- Width: 11 modes unchanged; 20 modes +3 qutrits (the axis W needs 4 ancillas; the pool had 3).

## Totals (PGb/kind5, ζ9 = 39 T assumed, to t = 6 with L3's step counts)

| grid, N | ε | n steps | C6c T-eq | pg T-eq (gain) | axis T-eq (gain) | (B) T-eq | (A)/(B): C6c → pg → axis |
|---|---|---|---|---|---|---|---|
| 11, 2 | 1e-3 | 173 | 1.94e9 | 1.10e9 (1.77) | **6.02e8 (3.22)** | 1.61e7 | 120 → 68 → **37** |
| 11, 3 | 1e-3 | 191 | 3.42e9 | 1.86e9 (1.84) | **1.10e9 (3.12)** | 5.63e7 | 61 → 33 → **20** |
| 11, 4 | 1e-3 | 219 | 5.30e9 | 3.04e9 (1.74) | **1.75e9 (3.03)** | 1.26e8 | 42 → 24 → **14** |
| 20, 3 | 1e-3 | 191 | 1.52e10 | 7.78e9 (1.95) | **4.34e9 (3.50)** | 1.78e8 | 85 → 44 → **24** |
| 11, 4 | 1e-2 | 70 | 1.44e9 | 8.26e8 (1.75) | **4.73e8 (3.05)** | 3.37e7 | 43 → 25 → **14** |
| 20, 3 | 1e-2 | 61 | 4.16e9 | 2.03e9 (2.05) | **1.19e9 (3.51)** | 4.80e7 | 87 → 42 → **25** |

- How the totals are computed:
  - The C6c / C10f totals reproduce L3f's PGb/kind5 rows (asserted).
  - (B) is L3f's (B) 11 walk / (B) 20.
  - δ = ε / (n·rotations + 40), with fewer rotations giving a larger δ. On 11 modes at N = 4, T_gen goes 477 → 453 (b 22 → 21).
- **ζ9 = 39 T is an assumption** (L3's ζ9 price). The pg variant still has ζ9 gates; the axis variant has none.
- Rotations are 97–99 % of every (A) T-eq, so the gain is essentially the kind5 rotation ratio: ÷1.7–2.0 for pg, ÷2.9–3.4 for axis.

**Width (qutrits; PG register 3b + 1 at ε = 1e-3):**

| case | N = 2 | N = 3 | N = 4 |
|---|---|---|---|
| (A) 11 C6c: register + PG | 16 + 64 = 80 | 24 + 67 = 91 | 32 + 67 = 99 |
| (A) 11 axis | 16 + 61 = 77 | 24 + 64 = 88 | 32 + 64 = 96 |
| (A) 20 C10f / axis | – | 24 + 70 = 94 / 27 + 67 = 94 | – |
| (B) 11 walk (serial) + PG | – | 23 + 55 = 78 | 28 + 58 = 86 |

## Verification (`verify.py`, `verify.json`)

- **W columns** (gate level, sparse simulator; W|c1⟩ = e^{iα1} ĉ, W|c2⟩ = e^{iα2} ŝ, ancillas clean, no non-diagonal rotation):

  | variant | 11 modes | 20 modes |
  |---|---|---|
  | pg | 3.1e-14 | 1.8e-14 |
  | axis | 2.6e-14 | 4.6e-14 |

- **One twirl point**, frames = 'pg' with sink, against the exact group exponentials, global phase included:

  | inputs | pg | axis |
  |---|---|---|
  | 11 modes, N = 2, all 1 089 | 9.3e-14 | 2.4e-13 |
  | 11 modes, N = 3, all 1 331 momentum triples | 1.4e-13 | 3.6e-13 |

  Leak is 0 in every case.
- **Assembled 4-mode N = 3 FT circuit** (3 steps, vs the classical collective product):

  | order | pg | axis |
  |---|---|---|
  | 1 | 8.1e-13 | 7.7e-13 |
  | 2 | 4.2e-13 | 1.2e-12 |

  Register leak is 0, antisymmetry holds to 5e-15, and nondiag = 0.
- **Assembled 11-mode FT circuit, N = 2** (16 qutrits, 2 steps, three initial states, one with rotated flavors), against the classical collective product:

  | order | pg | axis |
  |---|---|---|
  | 2 | 6.1e-12 | 1.8e-11 |
  | 1 | 3.5e-12 | 9.1e-12 |

  Register leak is 0, antisymmetry holds to 1e-14, and nondiag = 0.
  - N = 3 (24 qutrits) did not fit. The pg run did not finish one order in 2 h, and the axis run needs a 13 GB register state in `assembly.run_evolution`.
  - The N = 3 point checks above, plus the exact 4-mode N = 3 assembly, cover N = 3.
- `tests/test_pgframes.py` checks the following:
  - words are exact;
  - `sink_diagonals` is exact on random circuits;
  - the pg W is the C6c W (81×81);
  - defaults are unchanged;
  - pg and axis points match the exact exponentials on 150 inputs;
  - the 4-mode assembly with pg + sink is exact;
  - the axis W columns are correct, and axis steps refuse non-pg emission.

## Notes

- The two options are:
  - `frames="pg"` + `sink=True`, the safe one: same gates and T as L3, ÷1.7–2.0 in T-eq;
  - `steps="axis"`, the stronger one: ÷3.0–3.5 in T-eq at about 4× in T, FT SUM and T-depth.
- Even with the axis option, (A) stays 14× (N = 4, 11 modes) to 24× (N = 3, 20 modes) above (B).
- The remaining (A) rotations are as follows:
  - per point, the axis W (2 × 25 rotations on 11 modes) and the dt-dependent group exponentials;
  - the U_g frames, still pg words: 3 × 3 interior diagonals per point.
  - Next candidates: axis-form U_g, and sharing W between points.
- `search.py` ran on a remote machine (2 workers, about 30 min for 11 modes). `l3h.py` runs locally in about 20 min. `verify.py` takes about 25 min locally without `point3`. `point3` ran remotely: 1.6 h for pg, and 17 h of CPU for axis, split into two halves.
