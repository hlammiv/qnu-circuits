# qnu-circuits

Circuit development and classical reference code for qutrit simulations of neutrino dynamics.
Companion to the Overleaf notes repo `Q_Nu_simulations`.

## Purpose

`qnu` is the **classical reference** for the circuit chunks C1-C10 of the qutrit neutrino project. The project follows Cirigliano-Sen-Yamauchi (arXiv:2404.16690), extended to three flavors and a qutrit register. Every circuit chunk is validated against an exact target from this package:

- a Hamiltonian;
- an exact (or Trotter-product) unitary;
- an embedded physical state.

All validation uses `embedding.compare_on_physical` and `embedding.leakage`. The code is pure numpy/scipy, with no qiskit or cirq.

All conventions (units, the CSY mapping, phase conventions, register encoding, basis orderings, the `H_nunu` normalisation and the one-body-term decision) are in **[CONVENTIONS.md](CONVENTIONS.md)**.

## Layers

| layer | module | contents |
|---|---|---|
| grid and weights | `qnu.grid`, `qnu.weights` | 2D Cartesian modes (11/28/35-mode grids); balanced-ternary register layout; `f`, `g`; total-momentum blocks (rank one); gap-based energy classes |
| Hamiltonians | `qnu.hamiltonians` | `Params` (PMNS, `Params.csy` mapping); `h_kin_1`, `H_kin`, `H_nunu` (bare / `dE_tol`), `H_full`, `H_eff1`; symmetry operators; antisymmetric isometry; independent Fock-space `fock_H` (cross-check) |
| exact unitaries | `qnu.evolution` | `exact_U` (guarded dense); `evolve`/`evolve_times` (expm_multiply, or `method="blocks"`); `BlockEvolver` and `block_structure` (one eigh per total-momentum block, reused for all times); `blockwise_expm`; per-term targets `U_kin_1`, `U_kin`, `U_pair`, `U_pair_rank1` (notes eq:pair-evolution, Householder `W`; `blocks=` selects Z / (Z, class) terms); single-term chunk target `pair_term_target(modes, params, t, Z, cls)` |
| Trotter reference | `qnu.evolution` | `trotter_U` (dense; order 1 or 2 Strang), `trotter_evolve` (statevector), `trotter_error` |
| register embedding | `qnu.qutrit_sim`, `qnu.embedding` | statevector qutrit simulator (gates, controlled gates, permutations, `Circuit`); sparse isometries `V1`, `V2`; `leakage`; `compare_on_physical` (streams test states: one register vector alive at a time) |
| N neutrinos | `qnu.nbody` | Fock-basis sector Hamiltonians for any N: `sector_sizes` (exact counts, no enumeration), `sector_basis`, `sector_H` (one total-momentum sector, sparse, chunked build, memory guard), `estimate_sector_bytes`; first-quantized references for checks |
| arithmetic circuits | `qnu.arith` | balanced-ternary adders (task C1a) and native doubly-controlled shifts (C1c); see `analysis/c1a/RESULTS.md` |
| adder comparison | `qnu.arith_bcrs`, `qnu.resources` | the 1-ancilla unsigned adder of Bocharov et al. (arXiv:1512.03824) on balanced registers via the free per-trit relabel; an exact Clifford+T version of our adder; cost counters for near-term (SUM count, depth) and fault-tolerant (T-count, T-depth) hardware. Results: `analysis/c1a/RESOURCES.md`; literature and referee reports in `analysis/c1a/` |
| flavor pair gate | `qnu.flavor` | C3: `pair_flavor_gate` (4 SUM), controlled (square-sum flag tree) and multiplexed versions, n-qutrit diagonal synthesis, Turro et al. comparison; costs in `analysis/c3/RESULTS.md` |
| N=2 antisymmetrizer | `qnu.antisym` | C9: one-comparator preparation of (|ab>-|ba>)/sqrt2 on two registers (lexicographic ternary comparator + sign); costs in `analysis/c9/RESULTS.md` |
| kinetic step | `qnu.kinetic` | C2: U_kin = U_PMNS D(t) U_PMNS^dag; PMNS as three Givens rotations; designs for the diagonal D: `identity`, `walk` (one closed SUM walk, no ancillas: 13/38/50 SUM on 11/28/35 modes), `flags` (exact Clifford+T plus one angle per distinct phase); costs in `analysis/c2/RESULTS.md` |
| pair-term state prep | `qnu.stateprep`, `qnu.pairterm` | C5: W preparing the block vectors f_B on the z1 register (`build_W_mux`: multiplexed tree, no ancillas; `build_W_givens`: flags + Givens), and the full pair term A^dag W M W^dag A (adder, W, flavor stage), verified against `U_pair_rank1`; costs in `analysis/c5/RESULTS.md` |
| collective twirl step | `qnu.twirl`, `qnu.evolution` | C6: exactly leak-free Trotter step for N >= 3 (route R1): additive label + cyclic twirl (L = 28/105/125 on 11/28/35 modes, lattice-optimal), 3L S_N-invariant groups, reconstruction of `H_nunu` on the antisymmetric space ((A); (B) with `dE_tol=0`); `trotter_U_collective` / `trotter_evolve_collective` (order 1, 2), `collective_leak_error`, `pairwise_terms_N`; circuits for one twirl point (basis change W, flags, pair-phase layer, T_1) and a full step, verified against the exact group exponentials; costs in `analysis/c6/RESULTS.md` |
| N = 3 antisymmetrizer | `qnu.antisym` | C9d for N = 3: `antisymmetrizer3`, the bubble sorting network (3 compare-and-swap cells) run backwards with its record prepared directly (one rotation, 81L + 3 SUM); exact on all 5456 sorted orbital triples of the 11-mode grid; `analysis/m1/RESULTS.md` |
| assembled circuit (M1) | `qnu.assembly` | L1/L2: the full leak-free Trotter circuit for (A), orders 1 and 2 (palindromic, 2L - 1 points per second-order step): antisymmetrizer, PMNS mass-basis frame, D_h frame, kinetic diagonals (C2), collective points (C6); `ProductSupportSim` (exact gate-level simulation on per-register supports); censuses; validated against exact Fock-sector evolution for N = 3 on 11 modes in `analysis/m1/RESULTS.md` |
| assembled (B) circuit (L1c) | `qnu.assembly_b` | the full treatment-(B) Trotter circuit: C9d antisymmetrizer, PMNS frames, C2 kinetic walk, C5 mux-layered (B) pair terms in the relabeling schedule of `qnu.pairwise` (layers-cyclic), Strang order 2; compiled and gate-by-gate simulators; verified against `PairwiseProduct` and exact Fock-sector evolution for N = 3, 4 on 11 modes; N = 3 order-2 step 5479 SUM / 1930 T at dE_tol = 0.3; `analysis/l1c/RESULTS.md` |
| cheaper pair-term W (C5w) | `qnu.muxw` | `pair_term_mux2`: half-line trees, one shared closing phase layer, shared flavor frame, label offsets, grid-reflection canonicalization, value-aware fits; every option switchable (all off = C5); exact on all 1089 columns; (B) step on 11 modes 0.48-0.51x the C5 SUM (N=3, dE_tol 0.3: 5479 -> 2779); also cheaper than Givens W in FT (336 vs 5454 T for an (A) pair term); `build_assembly_b(pair_design="mux2")`; `analysis/c5w/RESULTS.md` |
| cheaper collective W (C6c) | `qnu.twirl_opt` | exact SUM fusion (`fuse_sums`), pruned flag controls (`flag_controls`), ladder-aware W search (`build_W_opt`, `search_W`); opt-in via `build_assembly(Wd=..., fuse=True)`, defaults unchanged; (A) order-2 step on 11 modes 1.4x cheaper (N=3: 29592 -> 21012 SUM, FT 52470 -> 38610 T), 2x per point on 28 modes; still leak-free; merged junction W^dag T^dag W does not pay; `analysis/c6c/RESULTS.md` |
| cheaper flavor stage (C5h) | `qnu.muxw(pair_opts=flag="support", junction=True)` | z1 = 0 flag built only on the codes each layer reaches from physical inputs (`flag_support`, `flag_forms`: in-place linear forms + fewest zero-flag nodes), plus the T_j T_{j+1}^dag junction merge; defaults unchanged; (B) pair term 681/548/543 -> 597/508/509 SUM, FT 192/146/146 -> 144/122/128 T; N=3 step 0.88-0.94x SUM, 0.75-0.88x T; exact on all 1089 columns and against `PairwiseProduct`; `analysis/c5h/RESULTS.md` |
| label diagonal + tree / frame search (C5j) | `qnu.muxw(pair_opts=inactive="auto", tree_spec=..., z1_frame=...)`, `order="flag"` | D_j imposes only D(l,1)=D(l,0) on labels of Z without a class in the layer when the tree and flag already exclude h = 2 there (`inactive_ok`, wildcard label pruning); flag-aware tree search over all orders x fits (`flag_tree_search`); one global in-place z1 frame (`frame_circuit`); defaults unchanged; (B) pair term 597/508/509 -> 569/496/487 SUM, FT 144/122/128 -> 144/124/124 T (144/122/126 without frame); N=3 step 0.95-0.98x SUM, 0.97-1.02x T, rotations -4 to -6%; a global frame and `inactive="free"` did not pay; exact on all 1089 columns and against `PairwiseProduct`; `analysis/c5j/RESULTS.md` |
| z_max = 4 cost vs accuracy (C10f) | `analysis/c10f` | (A) and (B) order-2 step costs at N = 3 on 2D flux and full grids, z_max = 2..5 (every costed circuit checked), against c10 truncation errors; twirl length L = 6/28/66/125 (flux), 35/105/183/323 (full); recommendation: (B) on 20-mode flux (z_max = 4, 3x SUM, 1.5x T, error 1.8-3x lower) with the full grid as control, (A) stays on 11 modes; also the missing 3D N = 3 references of c10; `analysis/c10f/RESULTS.md` |
| wrapped Z label in (B) (C10g) | `qnu.muxw(pair_opts=z_label="wrapped")`, `qnu.pairterm.wrapped_z_trits`, `analysis/c10g` | the adder computes Z mod 3^nZ per component with the fewest alias-free trits (all blocks, null included): (2,2) on 11 modes, (2,3) on 20, (3,3) = unchanged on 28; every Z consumer (trees, S, D_j, Phi) is a lookup or commutes with the wrap; exact on all 1089 / 3600 columns, steps match `PairwiseProduct` to 2e-13; 11 modes: pair term -84..-86 SUM, -60 T, 2 fewer qutrits, N = 3 step 2519 -> 2089 SUM, 610 -> 310 T (dE_tol 0.3); 20 modes: N = 4 step 14728 -> 14308 SUM, 1820 -> 1520 T; default off (circuits identical op for op); `analysis/c10g/RESULTS.md` |
| tree search rerun with the wrapped label (C10h) | `analysis/c10h` (no library change) | the flag-aware search on wrapped codes reproduces the C5j / L2d trees (label never moves the argmin); a coordinate descent on the whole pair-term SUM beats C10g in 4 of 6 windows: pair term -4..-9 SUM (11 modes 485 -> 479, 410 -> 406; 20 modes 1713 -> 1704, 1420 -> 1416), step -0.3..-1.2% (20 modes N = 4, dE_tol 0.3: 14308 -> 14268); FT T unchanged, so C10g's FT specs stand; winners exact on all 1089 / 3600 columns (<= 3.3e-13), N = 3 steps match `PairwiseProduct` to <= 1.6e-13; `analysis/c10h/RESULTS.md` |
| FT (B) step (L1c2) | `qnu.ftmbu`, `qnu.muxw(ft_opt=)`, `qnu.kinetic('flagsq')`, `qnu.assembly_b(kinetic_design=)` | measurement-based uncomputation for the FT pair term (11 modes: 380 -> 146 T at dE_tol 0.3) and the flagsq kinetic layer (36 T per register vs 1002); assembled (B) step N=3 1900 -> 730-838 T, N=4 3800 -> 1460-1604 T, checked against `PairwiseProduct` to 1e-12, leak 0; rotations now the leading FT cost; `analysis/l1c2/RESULTS.md` |
| N = 4 (A) validation (L2a) | `analysis/l2a` | assembled collective (A) circuit, 32 qutrits, C6c W, prep by the C9d antisymmetrizer, three initial states to t = 6 at dt = 0.2/0.1; circuit = classical product to 2e-13, leak <= 2e-14, register leak 0; err_A(6) vs exact 0.054/0.013/0.0033 at dt = 0.2/0.1/0.05 (slope 2.01), 1.5x below the pairwise ordering (L1f); `analysis/l2a/RESULTS.md` |
| one-body entropy (L2c) | `qnu.observables`, `analysis/l2c` | CSY one-body density matrix rho1 = <b+_j b_i>/N (first-quantized and Fock routes, agree to 9e-16) and entropies S, S_K, S_AF, S_F, per-mode Sbar; N = 4 (A) runs of L2a: S grows from log 4 to 2.26/2.98/2.26 (eeee/eemumu/coh); max_t abs(S_circuit - S_exact) 8.7e-3 / 2.2e-3 / 5.7e-4 at dt = 0.2/0.1/0.05 (slope 1.97-2.00); collective step leaves the total-momentum sector at O(dt^2) amplitude (weight 1.9e-4 at dt = 0.2); `analysis/l2c/RESULTS.md` |
| (B) on the production grids (L2d) | `analysis/l2d` | C10f choice: (B) on 20-mode flux (z_max = 4) with 28-mode full as control; best pair term (C5w/C5h/C5j options + flag-aware search) 1759/1462/1277 SUM at dE_tol 0/0.3/1 on 20 modes (0.73-0.76x the C10f rank fit), exact on all 3600 / 7056 columns; N = 4 step 14728 SUM / 1820 T (dE_tol 0.3), 2.9x SUM and 1.5x T of the 11-mode step, matches `PairwiseProduct` to 3e-13, leak 0; dt = 0.1 gives err_A(6) <= 4e-3 with leak 2-7% of it; 28-full at dE_tol 1 needs dt <~ 0.03; H_eff vs bare (A) differ by 0.3-1.3 nats in entropy at mu = 0.3 (flavor populations agree to a few 1e-2); many states are grid-blind under (B); flagsq kinetic not available on these grids; `analysis/l2d/RESULTS.md` |
| flagsq kinetic on the production grids (K20) | `qnu.kinetic(design="flagsq", indicators=)`, `analysis/k20` | where no rank-1 class indicator exists (20-mode flux, 28-mode full), shared square features L_k(z)^2 (3 T each) make every class indicator affine; exact (all physical inputs, NT and MBU, clean ancillas); per register with MBU 42 T / 172 SUM (20 modes) and 36 T / 126 SUM (28 modes), against 1776 / 2328 T for C2 flags and 0 T / 27 / 38 SUM (general rotations) for the walk; 20-mode FT step N = 3 / 4 (dE_tol 0.3): +126 / +168 T, -87 / -116 general rotations vs the L2d walk step; 11 modes unchanged (opt-in features: 36 -> 24 T); see `analysis/k20/RESULTS.md` |
| resource estimates (L3) | `analysis/l3` | per-step primitives for (A) (C6c, 11/20 modes) and (B) (C5j/L2d, 11/20/28 modes); new (A) census to N = 16 confirms NT SUM 6503N + 501C(N,2), FT T 12870N, units 5198N + 334C(N,2), depth2 5935 + 507N exactly; (B) = (2C(N,2) - floor(N/2)) pair terms + N kinetic; empirical Trotter constants (err ~ K dt^2, K = 1.0-1.4 (A), 0.10-0.22 (B)) vs a Childs/Amitrano commutator bound (40-560x loose); FT model T + 39 zeta9 + c(delta) units with c = LB/PG/MP: rotations are > 98% of the cost, (B) 18x cheaper than (A) to t = 6 at N = 4 (eps 1e-3), (A) cheaper per step only from N ~ 18 (FT) / 29 (NT); flagsq beats walk above 2.25 T per rotation; 104-174x (N = 32-3) the qutrit CX of the forward baseline of Turro et al. per step (11 modes); `analysis/l3/RESULTS.md` |
| phase-gradient rotations (L3f) | `qnu.phasegrad`, `analysis/l3f` | the PG synthesis assumed by L3, built: b-trit qutrit phase gradient (product state, b - 2 one-time rotations, virtual top trit), a(x) loaded with Clifford gates from x and s = x^2 (3 T), added with the MBU ripple adder; exact Clifford+T, simulated exactly to b = 7 (phase exact, Phi kept, ancillas clean), **24b - 51 T** per diagonal rotation (L3 assumed 72b - 144), delta <= 2pi/3^(b+1), i.e. ~24 log3(1/delta) - 35 T (477 T at 1e-10); a general diagonal costs one rotation (not 2 units), a non-diagonal gate needs 5 (D F D F D F D F D, numerical); L3 totals at N = 4, eps 1e-3: (B) 3-4x lower, (A) only 1.2-1.3x lower (non-diagonal frames), (B)/(A) gap 18x -> 42x; `analysis/l3f/RESULTS.md` |
| (A) without non-diagonal rotations (L3h) | `qnu.twirl.W_circuit(frames="pg")`, `qnu.twirl.sink_diagonals`, `qnu.twirl_opt.build_W_opt(steps="axis")`, `qnu.assembly.build_assembly(frames=, sink=)`, `qnu.phasegrad.df_gate` / `df_column` / `axis_solve`, `analysis/l3h` | FT-only options: `pg` writes every fixed frame (W Givens steps, U_g) as Clifford + diagonal words with the same gates and T (T-eq /1.7-2.0); `axis` rebuilds W from rotations about Clifford axes (T-eq /3.0-3.5, at ~4x T, FT SUM, T-depth); 11 modes N = 4, eps 1e-3: (A) step 2.42e7 -> 7.99e6 T-eq, non-diagonal rotations 9464 -> 0, (A)/(B) 42 -> 14; widths incl. the 3b+1 PG register; exact (points <= 3.6e-13 on all N = 2, 3 inputs; assembled 4-mode N = 3 and 11-mode N = 2 <= 1.8e-11, leak 0); NT circuits and defaults unchanged; `analysis/l3h/RESULTS.md` |
| published-synthesis pricing (L3cd) | `analysis/l3cd` | L3 totals re-priced with Clifford+D (R_Z 4.5 + 6.36 log3(1/eps) T measured / 6.4 + 9.70 unitary; arbitrary gate = 3 Householder reflections, 460 / 706 T at 1e-10; zeta9 phase 4 / 7 T) and Clifford+R Householder (3.20 + 10.77 log10(1/eps) R x 4 / 7 T); single-level and general diagonals = 2 R_Z; N = 4, eps 1e-3: (B) 11 4.5e7, (A) 11 1.09e9 T-eq (built PG: 1.23e8, 5.3e9), (A)/(B) 24x under both compilers (10.5x with the max-over-states Trotter constant, now used: (B) 11 1.04e8); axis W gives no gain under Clifford+D; no new circuits; `analysis/l3cd/RESULTS.md` |
| parallel pair layers (L3g) | `analysis/l3g` | depth/width model for (B) pair terms in parallel layers, scheduled from the built C10g pieces (max-plus ASAP; matches all 8 C10g censuses and 24 explicit circuits); depth O(N^2) -> O(N): FT T-depth gain floor(N/2), NT gain ~0.7 floor(N/2) (11 modes) / floor(N/2) (20); 11 modes N = 32: T-depth to t = 6 at 1e-3 2.6e10 -> 1.6e9 for width 181 -> 320 qutrits (10 FT qutrits per extra block); factories must supply ~floor(N/2)x the T rate; `analysis/l3g/RESULTS.md` |
| entanglement / thermalization, first pass (L4) | `analysis/l4` | exact evolution to t = 200 on 11 modes, N = 2-8, (A), (B) at dE_tol 0 / 0.3 and a forward-only truncation (= distinguishable spin model to 7e-15); one-body S, S_K, mode-bipartition entropy: (A) 6.4 vs forward 3.4 nats at N = 8 (e/mu, mu = 0.3), but forward exceeds log N from N = 4 (the log N ceiling is a two-beam property); kinetic clock ~0.05-0.1/mu, flavor clock 8-12 (vacuum term); single-flavor states Pauli-blocked on 11 modes; (B) 0.3 close to (A) only at mu = 0.05; `analysis/l4/RESULTS.md` |
| (B) Trotter constant at N = 7 (L3e2) | `analysis/l3e2` | lean in-place product-space kernel (block-sparse pair factors, on-the-fly indices, numba), reproduces l3e to 1e-11; N = 7 (~1e9 amplitudes, complex128, 15 GB): K = 0.99 (chain) and 6.2 (second state), both clean dt^2; the 7.7x jump of the second state is not yet understood and not yet in L3's totals; `analysis/l3e2/RESULTS.md` |
| qubit-compiled (B) step (Q1) | `analysis/q1` | one (B) step, N = 3, 11 modes, translated gate by gate to qubits (qutrit in 2 qubits, |11> unused), verified end to end in NT (2.4e-13) and FT (1.9e-12, 40 MBU measurements, no leak); NT 27,846 CNOT vs 2089 SUM (13x; SUM = 13 CNOT / 12 T via 3 relative-phase Toffolis); FT at eps 1e-3: 3.0e5 (Ross-Selinger) / 1.6e5 (RUS) vs 3.4e5 Clifford+D T-eq per step (parity); upper bound for qubits (no qubit-native design); `analysis/q1/RESULTS.md` |
| Trotter constants at N = 6-8 (L3e) | `analysis/l3e` (no library change; lean Fock (A) and block (B) products), `analysis/l3` refreshed | K = err_A(6)/dt^2, 11 modes, two all-e states per N: (A) 2.36 / 2.97 / 3.11 / 1.89 at N = 5-8, (B) 0.657 / 0.820 at N = 5-6 ((B) N >= 7 does not fit: product-space sector 1e9-3e10); clean dt^2 (slopes 1.99-2.01); K varies 1.1-3.1x between states at fixed N; L3 now uses max over states and K = bN beyond (b = 0.38 (A), 0.13 (B)) plus C10g's wrapped (B) costs: (A)/(B) to t = 6 is 18x at N = 4, 1.8x at N = 16, crossover N ~ 23-48 (was ~190 with K flat; uncertain); (A) error at N = 8 is mostly outside the Z sector; `analysis/l3e/RESULTS.md` |
| truncation and 3+1d (C10) | `qnu.truncation`, `qnu.grid(d=3, cutoff=)`, `qnu.weights` | register size vs z_max (5 qutrits per neutrino up to z_max = 4 in 2D, 7 in 3D), Z-label aliasing check (`aliased_blocks`; 11 modes may wrap mod 9: adder 60 -> 18 SUM for lookup-only consumers), ball cutoff with partners dropped not wrapped, net-flux vs full grids, 3D spinor f (3D at z_z = 0 reproduces 2D bit for bit), W cost ~2.3-3.3 M^2 SUM in any d, convergence in z_max; `analysis/c10/RESULTS.md` |
| collective group ordering | `qnu.evolution`, `qnu.assembly` | `ordering="kg"` (default; cheapest circuit) or `"gk"` (more accurate classical product per step, 2.9x the circuit cost) or an explicit permutation; `analysis/c6e`, `analysis/l1c` |
| pairwise product + relabeling schedules (L1f, L1h, L1i) | `qnu.pairwise` | the leaky pairwise product used for (B) (gap-clustered windows have no collective step): Strang plus a zero-gate relabeling schedule, `cycle=` in `run`: the A_N palindrome (default), or for N = 4 the recommended `"layers-cyclic"` (1-factorization of K_4, layer order rotated, 3-step cycle; cancels the dt^3 leak exactly), for N = 5 `"a4"` (A_4 relabelings of one base order, 12 steps, cancels dt^3 exactly; pays only for 12 dt W < 2 pi, i.e. dt <= 0.05 on 11 modes) and `"a4-pal"`, for N = 6 `"psl25"` (60 steps, theory only); leak measured against exact evolution for N = 3, 4, 5 on 11 modes in `analysis/l1f`, `analysis/l1h`, `analysis/l1i` |
| shortest cancelling cycle at N = 5 (L1i2) | `analysis/l1i2` | is there a pair-order cycle shorter than `"a4"` (12) that cancels the dt^3 leak? The condition is a zero sum of K of the 542880 exact leak-visible vectors (one per commutation class, 4524 S_5 orbits); K = 3: none (exhaustive); K = 6: none (per-orbit integer region relaxation leaves 22 of 4524 orbits, exact integer program closes them; HiGHS, relaxation cross-checked with GLPK); K = 9: no symmetric cycle and no cycle built from one order's relabelings (and reverses), general case open (exact search out of reach); no library change; `analysis/l1i2/RESULTS.md` |
| collective vs pairwise at N = 4, 5 (C6e2) | `analysis/c6e2` | compact Slater-determinant (collective) and momentum-sector (pairwise) products validated against `qnu` to 1e-13; collective gk / pairwise error ratio 1.01, 0.62, 0.39, 0.27 for N = 2..5 (A); all four orderings; (B) at dE_tol = 0 and 0.3 for N = 3..5; `analysis/c6e2/RESULTS.md` |
| synthesis-error robustness of the twirl step (C6e3) | `analysis/c6e3` | per-gate angle / nearby-unitary errors on W, T_1, U_g, pair phases; register-product model from the perturbed gates (all 81 codes), equal to `ProductSupportSim` to 1.3e-12; deterministic (shared) compilation leak-free, per-register errors leak linearly in eps (N = 3, order 2, dt 0.2, t = 6: 145 eps static, 346 eps fresh ~ 0.65 eps sqrt(gates)); leak < 1e-3 needs eps <~ 6e-6 static / 3e-6 fresh per gate, synthesis error <= Trotter error needs <~ 1e-4 (3e-4 shared); `analysis/c6e3/RESULTS.md` |
| general-N antisymmetrizer (C9d) | `qnu.antisym` | insertion sorting network run backwards with a Lehmer-code record; exact for N = 4 on all 40920 sorted quadruples (11 modes); SUM = C(N,2)(27L+1) + 3 floor((N-2)^2/4), ceil((N-1)/2)+1 ancillas; `analysis/c9d/RESULTS.md` |
| doubly controlled qutrit gate (C0a.1) | `qnu.ccu` | CC_{v1 v2}(U) for any U in U(3) without ancilla: 9 SUM-type gates if det U = 1, 12 otherwise; `analysis/c0a/RESULTS.md` |
| second-order H_eff (C7c) | `qnu.heff2` | Schrieffer-Wolff second-order term of notes eq:Heff per sector (bare or dressed denominators, pair or total-energy model space), linked-cluster check, closed-form two-body term, three-body flavor-cycle circuit; `analysis/c7c/RESULTS.md` |
| dressed classes, three-body term (C7c.6-8) | `qnu.heff2_dressed` | energy classes from mass-dressed pair energies (rank one per (Z, mass pair, class); removes the near resonance), group-commutator construction of the second-order term from pair stages, cheaper 3-cycle circuit (38 SUM, 90 T); `analysis/c7c2/RESULTS.md` |
| class-register (B) pair term (C7b) | `qnu.classreg` | (B) pair term with an energy-class label register: class table, label optimisation, cube-cover lookup (NT / exact Clifford+T), W and flavor stage controlled on (Z, label), `pairwise_step` for one N-register Strang step; exact with zero leakage, but costlier than C5 mux-layering (11 modes: 1458 vs 1088 SUM at dE_tol = 0.3; 4x on 28 modes); `analysis/c7b/RESULTS.md` |
| memory guard | `qnu._guard` | `MAX_DENSE_DIM = 4096`, `check_dense`, `DenseTooLargeError` |

`legacy/` holds verbatim copies of the exploratory scripts that `grid`/`weights` port (see `legacy/README.md`). The tests import only the function definitions from `legacy/t6_dictionary.py`; do not run the script itself.

## Running the tests

Memory is shared with other jobs, so always use a virtual-memory cap and a thread limit:

```bash
# default suite (excludes @slow): ~50 s, peak RSS ~0.3 GB
bash -c 'ulimit -v 3500000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 1200 python3 -m pytest -q'

# slow set (35-mode two-neutrino space, large-grid Fock checks): ~45 s, peak RSS ~0.3 GB
bash -c 'ulimit -v 3500000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 1200 python3 -m pytest -q -m slow'
```

`pyproject.toml` registers the `slow` marker and sets `addopts = "-m 'not slow'"`. A test is marked slow if it takes more than about 20 s or uses the 35-mode two-neutrino space.

| file | covers |
|---|---|
| `tests/test_grid.py` | mode counts/order (vs legacy), balanced ternary round trip, register layout, negation permutation, guard |
| `tests/test_weights.py` | f/g convention and symmetries, rank one on 11/28/35, energy classes (tol=0: exact shells; tol=inf: one class per Z; gap rule), legacy partner counts (3.3) |
| `tests/test_hamiltonians.py` | Hermiticity, total momentum, particle exchange; F = Pi_sym; two-flavor limit = notes eq:Hkin-2flavor; `H_eff1` limits and kinetic-energy conservation; one-body piece; Fock cross-check (11 modes, plus 28/35 in the slow set) |
| `tests/test_block_evolution.py` | block paths (`BlockEvolver`, `evolve_times(method="blocks")`, `exact_U` methods, `blockwise_expm`, `trotter_U`/`trotter_error`) vs verbatim copies of the old algorithms to `1e-10`; guards; 28 modes (35 in the slow set) |
| `tests/test_evolution.py` | rank-one pair unitary == expm == blockwise; Trotter order 1 and 2 scaling; expm_multiply vs dense; guard; 28/35-mode sparse paths |
| `tests/test_nbody.py` | `sector_H` == antisymmetrised first-quantized H (all sectors): N=1-3 on 11 modes, N=4-5 on a 4-mode grid; `dE_tol`, non-normal-ordered, kinetic/interaction only, CSY parameters; N=2 spectrum vs `restrict_antisym(H_full)`; sector counts; dynamics; chunking; memory guard |
| `tests/test_arith.py` | adders and controlled shifts are exact permutations; carry truth tables; n=1-5 adders vs balanced-ternary arithmetic; subtraction via negation |
| `tests/test_arith_bcrs.py`, `tests/test_resources.py` | BCRS adder and its gate constructions as exact matrices; balanced wrapper output; exact Clifford+T adder; T-count classifier; cost counters |
| `tests/test_flavor.py` | flavor gate exact incl. global phase; controlled versions (k=1-4 dense/all columns, k=6 sampled); multiplexer vs `pair_term_target`; FT exactness criteria |
| `tests/test_antisym.py` | comparator and antisymmetrizer exact on all sorted physical pairs (11 modes); key orders (`s`, `csy`); CSY reference states; cost counts |
| `tests/test_kinetic.py` | PMNS factors; all designs vs `U_kin_1` incl. global phase on 11/28/35 modes (flags: sparse, all inputs, 35 modes in the slow set); zero leakage; walk lower bound; angles linear in t; mass-basis commutation |
| `tests/test_stateprep.py`, `tests/test_pairterm.py` | W building blocks vs dense targets; W on every block (11 modes; 28/35 in the slow set); full pair term vs `U_pair_rank1` incl. global phase, zero leakage, clean ancillas (all 1089 columns in the slow set) |
| `tests/test_c4_table.py` | C4 block table rebuilds `H_nunu/(2 mu)`; partition; rank one; zero leakage of the reference code |
| `tests/test_twirl.py` | C6: L = 28 is the smallest lattice index; reconstruction of G and of `H_nunu` on A (11/28 modes, B0 on 11); no twirl for gap-clustered classes; collective product leak-free, orders 1/2; pairwise product leaks; W columns (11/35 modes, NT/FT); one point vs exact group exponentials (N=2 sampled on 11 modes, N=3 on a 4-mode grid; all 1089 / 1331 inputs on 11 modes in the slow set); full step circuit on a 4-mode grid; cost structure a N + b C(N,2) |
| `tests/test_assembly.py` | N = 3 antisymmetrizer (all sorted triples on 11 modes, composite; native/p9 in the slow set); assembled circuit orders 1/2 vs the classical collective product and the plain sparse simulator (4-mode grid; one 11-mode step; FT and 11-mode order 2 in the slow set); Fock-sector map (slow); census additivity |
| `tests/test_muxw.py` | mux2 pair term and W exact against the target; options reproduce C5 when off; single-level fit full rank |
| `tests/test_twirl_opt.py` | C6c: SUM fusion exact (random and ladder patterns); C6c W columns exact (11/28/35 modes, NT/FT); pruned flags separate the special codes; one point vs exact group exponentials (sampled 11/28 modes; all inputs on 11 modes in the slow set); assembled step with C6c W and fusion on a 4-mode grid (NT, FT) and 11 modes; defaults unchanged; register cost |
| `tests/test_ftmbu.py` | L1c2: carry has one cubic monomial; shift and phase gadgets exact with and without MBU; adder component, controlled negation and tree uncomputation with MBU exact; `realize` is the identity without gadgets |
| `tests/test_c10_truncation.py` | register sizes, aliasing, cutoff drop vs wrap, 3D f identities and rank one, 3D Hamiltonian Hermitian and momentum conserving, 3D at z_z = 0 equals 2D |
| `tests/test_pairwise.py` | pairwise product == sparse Trotter; N = 2 leak-free; twirl reduces the N = 3 leak; 1-factorization; schedule equivalences; layered N = 4 cycle cancels the dt^3 leak; N = 5 "a4" cycle (dt^4) and N = 6 "psl25" cycle |
| `tests/test_assembly_b.py` | (B) circuit vs `PairwiseProduct` (N = 3, 4; NT and FT; compiled and direct), clean ancillas, zero leak; cost census |
| `tests/test_antisym_n.py`, `tests/test_ccu.py` | general-N antisymmetrizer (N = 2-4 on all sorted tuples of 11 modes, N = 5, 6 sampled, vs `nbody` sector, cost formula); CC(U) on all 27 control/target inputs, any wire order, C1c special case |
| `tests/test_heff2.py` | second-order H_eff: linked-cluster cancellation (N = 3), two-body closed form, model spaces, generators and mass term, N = 2 error scaling, three-body flavor circuit |
| `tests/test_classreg.py` | class table and labels; lookup exact on all inputs; class-register pair term vs `U_pair(dE_tol)` on all columns, zero leakage; N = 3 Strang step vs `PairwiseProduct` (slow set) |
| `tests/test_observables.py` | one-body density matrix: trace N, Hermitian, eigenvalues in [0, 1], first-quantized == Fock route on random sector states (N = 2, 3); Slater determinant gives a rank-N projector and S = log N (S_AF = 0, S_F per flavor content); cat of two Slater determinants gives log 2N; N = 3 exact evolution |
| `tests/test_csy_regression.py` | CSY `|c20|^2` and KL numbers on the 11-mode grid (see CONVENTIONS.md section 1) |
| `tests/test_qutrit_sim.py`, `tests/test_embedding.py` | gates, circuits vs dense unitary, controlled ops, isometries, negation circuit, two-neutrino register comparisons, zero leakage |

## Fast time evolution (block structure)

Every Hamiltonian here conserves the total momentum `Z = z1 + z2`, so it is block diagonal. The blocks are the connected components of its sparsity graph. Each has at most `9 * (pairs with that Z)` states. For `H_full` the largest block has 72 states on the 11-mode grid (48 blocks), 252 on 28 modes (153 blocks) and 270 on 35 modes (188 blocks). `qnu.evolution` uses this structure:

- `BlockEvolver(H)` diagonalises every block once, with one batched `eigh` per block size. After that:
  - `.evolve_times(psi, times)` returns the states at all times (any order or sign);
  - `.evolve(psi, t)` returns one state;
  - `.U(t)` returns the sparse unitary;
  - `.dense_U(t)` returns the dense unitary, guarded on the full dimension.

  The cost per time point does not depend on `||H|| t`, so long CSY runs (`t = Tbar * tbar` up to `1e4`) cost the same as short ones. With `expm_multiply`, the cost grows linearly in `||H|| t`.
- `evolve_times(H, psi, times, method="blocks")` and `evolve(H, psi, t, method="blocks")` are the same thing through the old interface. The default stays `method="expm"` (expm_multiply), so existing results are unchanged.
- `exact_U(H, t, method="auto")` is the new default. It uses the block path when `H` has more than one block, and otherwise does one dense `eigh`. `method="eigh"` forces the old full dense `eigh`.
- `blockwise_expm`, `U_pair`, `U_kin_1`, `trotter_U` and `trotter_error` (operator norm) now compute block by block on the common block structure of their terms (`block_structure(*H_terms)`).
- `trotter_error(..., psi=psi)` gets its exact reference state from `BlockEvolver` when every block passes the guard. Otherwise it falls back to `expm_multiply`.
- `weights.z_blocks` caches the blocks of the last few grids and returns fresh copies on every call. Repeated calls such as `pair_term_target` sweeps and `H_nunu` builds no longer recompute `f` for every pair.
- No complex64 option was added, and it was not benchmarked. With the block path every benchmarked dynamics case runs in under a second, so it would cost accuracy for little gain.
- The block paths agree with the reference paths to rounding. `tests/test_block_evolution.py` checks the agreement to `1e-10` against verbatim copies of the old algorithms.

Guard semantics are unchanged. Every block must pass `check_dense`. Functions that return a dense full-space matrix (`exact_U`, `trotter_U`, `BlockEvolver.dense_U`) still guard the full dimension, and so does `trotter_error(psi=None)`. On block-diagonal terms, `trotter_error(..., allow_large=True)` only ever forms the small blocks, so the operator-norm Trotter error is affordable on the 28- and 35-mode grids.

Benchmarks are in `benchmarks/`. `bench_dynamics.py` holds the cases, `BASELINE.md` has the profile before this change and `RESULTS.md` the before/after comparison.

## N neutrinos (`qnu.nbody`)

The two-neutrino code above is first quantized on the full product space, (3M)^N states, which is hopeless beyond N≈3. `qnu.nbody` works in the antisymmetric (Fock) basis instead and builds one total-momentum sector at a time; H never connects sectors.

```python
from qnu import grid, hamiltonians as HM, nbody as NB
modes, P = grid.modes(3, flux=True), HM.Params()
Z, dim = NB.largest_sector(modes, 6)          # ((10, 0), 36783)
H, S = NB.sector_H(modes, P, 6, Z)             # sparse Hermitian, dim x dim
psi = S.basis_state(S.occ[0])                  # b+_{o1}...b+_{oN}|0>
# evolve with qnu.evolution.evolve(H, psi, t) / scipy expm_multiply
```

- The pair operator is taken from `hamiltonians.H_nunu`, so `dE_tol` (first-order H_eff, classes on pair energy) and `blocks` work exactly as for N=2. The one-body piece removed by normal ordering is added once per particle.
- `sector_H` refuses to build when 1.3 x the estimated CSR size exceeds `max_bytes` (default 768 MiB, so the ~4x peak of the build stays near 3 GiB) unless you raise it. `estimate_sector_bytes` is an estimate, not a bound: measured nnz/row is 0.6-1.15x of it on the 11/28/35-mode grids.
- Largest sector, measured on this repo's dev machine (single process, 4 BLAS threads, loaded machine):

| grid | N | dim | nnz/row | CSR | build | one H·ψ | expm(t=1) | peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 modes | 6 | 36,783 | 47 | 0.04 GB | 2 s | 4 ms | 0.3 s | 0.3 GB |
| 11 modes | 7 | 125,625 | 59 | 0.15 GB | 6 s | 19 ms | 1.6 s | 0.7 GB |
| 11 modes | 8 | 384,177 | 70 | 0.54 GB | 40 s | 87 ms | 10 s | 2.3 GB |
| 28 modes | 4 | 30,189 | 73 | 0.04 GB | 2 s | 5 ms | 0.6 s | 0.4 GB |
| 35 modes | 4 | 63,774 | 93 | 0.12 GB | 7 s | 45 ms | 2.5 s | 0.6 GB |

`benchmarks/bench_nbody.py GRID N ...` reproduces the table. Peak RSS is about 4x the final CSR size. Larger cases (11 modes N≈10, 28/35 modes N≈5-6) need a machine with tens of GB.

## Memory policy

- Never form a dense matrix with dimension above `qnu.MAX_DENSE_DIM = 4096`. Every dense routine goes through `check_dense` and raises `DenseTooLargeError` unless you pass `allow_large=True` explicitly.
- Above 4096, use `scipy.sparse` and `expm_multiply` (`evolution.evolve`), `blockwise_expm`, or `trotter_evolve` on statevectors.
- Dense register-space unitaries are allowed only up to 7 qutrits (`3^7 = 2187`). Two-neutrino registers (3^10 or more) are statevector only.
- Run one heavy Python process at a time, without multiprocessing.

## Known gaps

- The second-order term of notes `eq:Heff` is not implemented. `H_eff1` is first order.
- The CSY off-grid toy model (real-valued momenta) is not supported, because `grid.kinetic_energy` casts components to `int`.
- The two-neutrino register comparison uses the ordered product basis. A fermionic projector or isometry on the register is not provided yet; `hamiltonians.antisym_isometry` works on the physical product space.
