# C10i: the circuit builders on 3D grids

![c10i](c10i.png)

*(a) Near-term SUM per order-2 Trotter step, (A) collective twirl and (B) pairwise product, N = 3 and 4, on the 3D z_max = 2 flux grid (10 modes) and the 2D z_max = 3 flux grid (11 modes). (b) Fault-tolerant T-equivalents per step (l3cd pricing: Clifford+D, measured gadgets, model census, delta = 1e-10 per factor). (c) 3D z_max = 2 flux, N = 3, mu = 0.3: c10's exact curve, the classical (A) product at dt = 0.125, and the gate-level (A) circuit (8 steps).*

**Answer.** Stateprep, the (B) pair term (mux2, C5k2 options included) and the (A) twirl step now build on 3D grids. All of them are exact on every physical column, with zero leak.
- **Flux grids, similar mode count** (3D z_max = 2, 10 modes, vs 2D z_max = 3, 11 modes): a 3D step costs about the same as a 2D one.
  - (A): +9 % NT SUM, 1.0x FT T-eq.
  - (B): -13 % NT SUM, -20 % FT T-eq.
- **Full grids, (A) only** (32 vs 28 modes): 3D costs 3.6x NT SUM and 2.7x FT T-eq, from L = 189 vs 105 points and a W twice as expensive.
- **Twirl search:** the 3D flux twirl needs L = 32 points (2D: 28). 32 is the exhaustive minimum, and the minimal lattices give the groups Z_32 or Z_4 x Z_8.

## Code (all opt-in by the dimension of the modes; 2D is unchanged)

- `qnu/stateprep.py`: `z1_code`, `Z_code` and `unphysical_codes` encode every component, so a 3-vector gives 3n trits. `Layout.standalone(d=3)`.
- `qnu/pairterm.py`: `PairLayout.Zz` (empty in 2D) with `d` and `Zc`. `make_layout(..., d=3)` gives [a1, z1 (3n), a2, Zx, Zy, Zz, 3 adder ancillas, pool]. `zcode_fn` takes a 3-component wrapped label, and `wrapped_z_trits` and `adder_circuit` work on three components.
- `qnu/ftmbu.py`: `adder_pair` on three components.
- `qnu/muxw.py`:
  - `pair_term_mux2` on 3D modes. It raises the pool to 3n for the z1 = 0 flag tree.
  - `reflection_circuit` accepts the axis `'z'`.
  - New check: the sign lookup of S raises if the sign of Z_a is not a function of its (wrapped) code. A wrapped label that aliases a reflected axis used to give a silently wrong S. This is never the case on the 2D grids in use; it happens on the 6-mode 3D grid.
- `qnu/twirl.py`:
  - `min_lattice_index_3d`, `lattices_3d`: exhaustive Hermite-normal-form search in Z^3.
  - `lattice_invariants`: the Smith invariants of Z^3/K.
  - `find_label_3d`: exhaustive cyclic label over Z_L^3. `find_label_product` now also takes 3D labels.
  - `_basis_3d`: the twirl basis for 3D modes. F = sqrt2 (a (x) b - b (x) a) with a = conj chi_0, b = conj chi_1 (qnu.weights.spinor), and det = ||F||^2. There is no half-angle frame. e1 = b/|b| is real and e2 is complex.
  - `RegLayout.d`, `make_layout(..., d=3)`, and d-aware W, flags, T_1 and D_h.
  - On 3D grids, `build_W` uses the generic elimination; the mirror split needs a real basis. The default special codes there are (1, 1, 0), (1, -1, 0).
- `qnu/twirl_opt.py`: `build_W_opt`, `search_W`, `register_cost`, `W_support` and `flag_controls` work on d n trits. 3D has no mirror split.
- `qnu/assembly.py`, `qnu/assembly_b.py`: registers of 1 + d n qutrits, `RegSpec(n, d)`, `AssemblyB.d`.
- `qnu/kinetic.py`: `KineticWalk.width`, used for 3D registers only. The walk angles now use the true trits per component (3D was broken there).
- `tests/test_c10i_3d.py` (12 tests on the 6-mode 3D grid, about 2 min) covers:
  - the codes and the layout;
  - the label and lattice;
  - G and H on the antisymmetric space;
  - twirl points, NT and FT, on all inputs;
  - the assembled (A) step vs the classical product;
  - mux2 with sym '', 'z' and 'xyz', NT and FT, on all 324 columns;
  - the refused alias;
  - the compiled (B) step vs PairwiseProduct.

**2D bit-for-bit.** The 2D circuits were compared op for op with the HEAD modules: 19 signatures, every one identical. They cover:
- `pair_term_mux2` NT/FT (C5k2 options), balanced and wrapped, 11 modes, and `sym='xy'` on 28;
- the `design='mux'` pair term;
- twirl points (C6 and preset W, NT/FT, 11 and 28 modes) and `register_cost`;
- the assembled (A) step;
- the assembled (B) circuit and its per-step census.

Test suite on the server, with all changes: default set 974 passed, 2 skipped (25 min); slow set 70 passed, 1 skipped (53 min).

Script (from the `qnu-circuits` root): `c10i.py twirl | wsearch | stepA | pairB | stepB | ref | merge` (see its docstring), then `plot.py`.
- Timings, one thread: twirl seconds (3D z2 full label: 10 min); wsearch 6 / 7 min on 10 modes and about 35 min per mode on 32; pairB 2-4 min per variant; stepA / stepB 1-4 min per (N, mode); ref 1 min.
- `parts/` is not committed.

## Twirl search (A)

| grid | modes | non-null Z | cyclic L (label a) | min index (exhaustive) | groups at min index | 3-power |
|---|---|---|---|---|---|---|
| 2D z3 flux | 11 | 27 | 28 (7, 2) | 28 | Z_28 | (C6d: Z_9 x Z_9) |
| 2D z3 full | 28 | 93 | 105 (1, 11) | 105 | Z_105 | |
| 3D z1 full | 6 | 13 | 13 (1, 3, 4) | 13 | Z_13 | |
| **3D z2 flux** | **10** | **29** | **32 (16, 1, 12)** | **32** (5 lattices) | **Z_32, Z_4 x Z_8** | none at 27; index 81: Z_81, Z_3 x Z_27, Z_9 x Z_9 |
| 3D z2 full | 32 | 165 | 189 (1, 37, 46) | not searched | | |

- The G reconstruction holds to 3e-15 (3D z2 flux) and 1.7e-14 (3D z2 full). H on the antisymmetric two-neutrino space holds to 4e-15 (10 modes).
- The extra dimension costs little: L / (non-null Z) is 1.10 (3D flux) vs 1.04 (2D flux), and 1.15 (3D full) vs 1.13 (2D full).
- The Z_9 x Z_9 product twirl (81 points, every T_k phase exact Clifford+T) exists in 3D as in 2D. It is not built here.

**W (one point per register).**

| grid | mode | search | cost (one point per register) | default |
|---|---|---|---|---|
| 3D z2 flux | NT | 525 runs | 110 SUM | 142 |
| 2D 11 flux | NT | C6c preset | 116 SUM | |
| 3D z2 flux | FT | 534 runs | 438 (T + 2 units_ii) | 502 |
| 2D 11 flux | FT | C6c preset | 410 | |
| 3D z2 full | NT | 384 runs (deterministic greedy only) | 822 SUM | 876 |
| 2D 28 full | NT | C6c preset | 404 SUM | |
| 3D z2 full | FT | 384 runs | 2006 | 2014 |
| 2D 28 full | FT | C6c preset | 1050 | |

## Per-step cost, 3D vs 2D (order 2, dt = 0.1)

(A): C6c-style W from wsearch, fuse, walk kinetic, 2L - 1 points. (B): mux2 at dE_tol = 0.3 with:
- sym = y (2D) / yz (3D);
- fit 'best', flag 'support', junction, inactive 'auto', wrapped Z label;
- tree order None or 'search', the cheaper kept;
- FT: + ours_ft, mbu, ft_negate, ft_lookup, tree_classical.

FT T-eq: l3cd per-step pricing.

| step | grid | N | NT SUM | NT depth2 | FT T | FT rotations | FT T-eq | qutrits |
|---|---|---|---|---|---|---|---|---|
| (A) | 3D z2 flux | 3 | 22926 | 8032 | 53298 | 8574 | 3.63e6 | 36 |
| (A) | 2D 11 flux | 3 | 21012 | 7456 | 38610 | 8799 | 3.65e6 | 24 |
| (A) | 3D z2 flux | 4 | 31714 | 8611 | 71064 | 12196 | 5.04e6 | 48 |
| (A) | 2D 11 flux | 4 | 29018 | 7963 | 51480 | 12400 | 5.06e6 | 32 |
| (B) | 3D z2 flux | 3 | 1834 | 1295 | 1410 | 939 | 2.83e5 | 30 |
| (B) | 2D 11 flux | 3 | 2109 | 1676 | 820 | 1171 | 3.55e5 | 21 |
| (B) | 3D z2 flux | 4 | 3642 | 2120 | 2820 | 1842 | 5.57e5 | 37 |
| (B) | 2D 11 flux | 4 | 4192 | 2884 | 1640 | 2308 | 7.00e5 | 26 |

**Full grids, (A) only** (the same pipeline; W from wsearch above):

| step | grid | N | NT SUM | NT depth2 | FT T | FT rotations | FT T-eq | qutrits |
|---|---|---|---|---|---|---|---|---|
| (A) | 3D z2 full (32 modes, L = 189) | 3 | 942279 | 296008 | 1662570 | 161865 | 7.12e7 | 36 |
| (A) | 2D z3 full (28 modes, L = 105) | 3 | 260337 | 83865 | 440154 | 59700 | 2.59e7 | 24 |
| (A) | 2D z3 full | 4 | 350890 | 85758 | 586872 | 82116 | 3.53e7 | 32 |

- On the full grids 3D costs 3.6x the NT SUM of 2D (2.7x FT T-eq) at 32 vs 28 modes.
- Two factors drive it: 1.8x more twirl points (L = 189 vs 105) and 2.0x more W per point. The 3D W has complex columns on 32 codes of 6 trits and no mirror split.
- The 3D full N = 4 run was stopped (about 1 h); per-N growth is as in 2D (W, flags and T are per register; pair layers C(N, 2)).

**(B) pair term alone** (checked on all (3M)^2 columns: 900 / 1089):

| grid | NT SUM | depth2 | FT T | FT rotations | FT T-eq | qutrits | max err |
|---|---|---|---|---|---|---|---|
| 3D z2 flux | 359 | 257 | 282 | 177 | 5.37e4 | 23 | 5e-14 |
| 2D 11 flux | 414 | 333 | 164 | 224 | 6.81e4 | 16 | 4e-14 |

What drives the 3D/2D ratios:
- **(A)** scales with L × the per-register point:
  - 32 vs 28 points;
  - per point 110 vs 116 SUM;
  - 3 more trits, so the T phase layer and the flags grow.
- **(A) FT, T vs T-eq.** T grows 1.38x: the 3D FT W needs 120 T vs 96 T, and the flag tree has more nodes. T-eq is flat because the rotations dominate it (nondiag frames 36-40 per point in both cases).
- **(B)** costs less in 3D at this size:
  - The 3D flux grid has a larger symmetry group (8 signed permutations of (y, z), against 2 in 2D; c10). sym 'yz' keeps a quarter of the Z blocks, against half for sym 'y' in 2D.
- **(B) FT, T vs T-eq.** T goes up (282 vs 164 T per pair term: a third adder component, a second sign lookup and more negations in S), but rotations go down (177 vs 224), so T-eq drops.
- **Qutrits.** A 3D register has 7 qutrits instead of 5, so a 3D step uses 36 / 48 qutrits ((A), N = 3 / 4) against 24 / 32.

## Verification

- **(A) step (3D z2 flux, N = 3).** Gate-level prep (antisymmetrizer), frames and 2 order-2 steps against `trotter_evolve_collective` on two Slater states:
  - NT: max err 1.0e-13, FT 5.2e-12;
  - leak 0;
  - output antisymmetric to 4e-15.
- **(B) step (3D z2 flux, N = 3).** Compiled circuit vs PairwiseProduct over 3 steps: NT 4.8e-14, FT 3.0e-13, piece leak 0.
- **(B) pair term.** Every one of the 900 physical columns vs `U_pair_rank1`: NT at t = 0.37 and 2.1, FT at 0.37. Max err 5e-14, leak 0.
- **Twirl points.** 3D N = 2, all 900 inputs: 1.6e-14. N = 3 (W_opt), 200 inputs: 1.1e-14. Leak 0.
- **Against c10's exact 3D N = 3 reference** (3D z2 flux, mu = 0.3, c10's initial state ν_e (1,0,0), ν_μ (1,1,0), ν_τ (1,−1,0), observable ⟨n_{e,z_a}⟩, panel c):
  - Classical (A) product on [0, 10]: max |O - O_exact| = 2.8e-3 at dt = 0.125 and 7.0e-4 at dt = 0.0625. That is the second-order ratio of 4.
  - The gate-level (A) circuit (8 steps of 0.125) equals the classical product to 4e-13, leak 0. It is within 1.6e-3 of the exact curve over t ≤ 1, which is the Trotter error.

## Not done / caveats

- (B) on the 32-mode 3D full grid was not built (165 non-null Z; expect hours per pair term). There, only the twirl label and the (A) step census at N = 3 are given.
- The 3D W on full grids is the main (A) lever left. A 3D mirror split would need a real basis; the 2D half-angle trick has no 3D analogue for span(a, b).
- A wrapped Z label must not wrap a reflected axis (now refused). On 3D full grids use the balanced label with sym, as `c10i.py` does.
- The (B) tree choice uses order None/'search', not C5k2's FT-priced per-layer descent. 2D and 3D use the same pipeline, so the ratios are like for like; the absolute (B) FT numbers sit above the C5k2 headline.
- `kinetic.search_walk` (C2d spans) and the BCRS adder are still 2D only.
