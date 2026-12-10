# C2: one-neutrino kinetic step U_kin(t) = exp(−i t h_kin)

> **Referee pass (2026-12-10).** Corrections: the bound ⌈(3M−1−2W)/2⌉+1 holds only for walks whose lines span all functions on the physical codes; D(t) lies in a 4-dim span (|z|, δ_i/|z|), so shorter circuits are not excluded (a 10^5-walk random search found none). FT verdict depends on the cost model: per unit rotation, walk wins on 11 modes and flags above 97/315 T on 28/35; counting a general diagonal as two single-angle phases (walk: 17/28/52 general + 0/14/2 single), flags win above ≈63/45/70 T per phase on 11/28/35 modes, i.e. flags are the FT choice.

Code: `qnu/kinetic.py`. Tests: `tests/test_kinetic.py` (31 default tests, ~30 s on the loaded machine; 3 `slow` tests, ~10 min, for the ancilla design on all inputs and on 35 modes). Cost tables: `analysis/c2/c2_counts.py`, output in `c2_counts.out`. Notes snippet: `c2_notes_snippet.tex`.

h_kin = |z| 1 + U M̃² U†/(2|z|), M̃² = diag(0, dm21, dm31) − m2_shift (notes eq:Hkin, CONVENTIONS.md §2). |z| and the mass term commute, so

  **U_kin(t) = U_PMNS · D(t) · U_PMNS†**, with D(t) = Σ_{i,z} e^{−it(|z| + m̃_i²/2|z|)} |i, z⟩⟨i, z|.

U_PMNS acts on the flavor qutrit and is **never controlled**. All of the z dependence sits in one diagonal D on the mass index (the flavor qutrit after U†) and the 2n momentum trits.

## Verification

Every circuit is compared with `evolution.U_kin_1`. The global phase is included and never fitted.

- **Ancilla-free designs:** `compare_on_physical` on all 3M physical basis states plus random states. Grids: 11, 28 and 35 modes. Parameters: `Params()` (3 flavors, δ_CP = 195°), `Params.csy(10)` (two-flavor limit, traceless mass term) and a random 3-flavor set with m2_shift ≠ 0. Times: t = 0.3, 1.7, 25.
  - Max error is ≤ 3e-14 and leakage is 0.
  - The full 5-qutrit register unitary (11 modes) is block diagonal in the z code: no gate changes z, so no amplitude can move between codes.
  - On physical codes it equals U_kin_1 in all 33 columns.
  - The `identity` design is exactly 1 on unphysical codes.
- **`flags` (ancillas):** sparse simulation column by column (`kinetic.verify_sparse` → `flavor.apply_sparse`).
  - All 33 inputs (11 modes, two parameter sets, two times), all 84 (28 modes) and all 105 (35 modes, slow test).
  - Max error ≈ 1e-13. Ancillas come back to |0⟩ exactly (leak 0).
  - On unphysical codes (z = 0, z_x ≤ 0, |z| > zmax) D_flags = 1 with clean ancillas.
- **C2.0:** the three Givens rotations reproduce `hamiltonians.pmns` to 1e-16 for all three parameter sets.
- **C2.1:** U diag(e^{−itm̃²/2|z|}) U† = expm(−it U M̃² U†/2|z|) at several z.

## C2.0: PMNS

U = R^{(12)}(2θ23) R^{(02)}(2θ13, δ) R^{(01)}(2θ12), with `qutrit_sim.givens(j, k, θ, φ)`:
- φ = −π/2 for R^{(01)} and R^{(12)}, which gives the real rotation [[c, s], [−s, c]];
- φ = δ_CP − π/2 for R^{(02)}, so that R[0,2] = s13 e^{−iδ} (tested).

In time order, U† is R12†, R13†, R23† applied as R^{(12)†} first. The cost is three fixed (t-independent), non-diagonal single-qutrit gates each for U and U†; the two-flavor limit needs only R^{(01)}. There are no entanglers.

**Mass basis (new; tested).** H_νν = 2μ G ⊗ Π_sym commutes with U ⊗ U, because Π_sym = (1+SWAP)/2 is flavor-SU(3) invariant: ‖[U⊗U, H_νν]‖ = 9e-19 on the 11-mode N = 2 space, for both normal orderings. The one-body piece is flavor universal too.
- The whole N-neutrino simulation can therefore run in the mass basis. U_PMNS^{⊗N} is applied once after state preparation and once before readout.
- **Each Trotter step then needs only N × D(t)**, one per neutrino register, and no PMNS gate.
- Without this, a step costs N × (D + 6 fixed Givens).

## C2a/C2b: the diagonal D

D is diagonal, so it maps every z code to itself. **Physical amplitude can never leak**, whatever D does on unphysical codes (z = 0, |z| > zmax, z_x ≤ 0 on flux grids, out-of-range codes). Those codes are therefore true don't-cares for D. The PMNS gates act only on flavor, so they do not change this.

Distinct physical phases: K distinct |z| × distinct m̃_i². K = 6, 6, 13 for 11, 28, 35 modes, which gives 18/18/39 phases for 3 flavors. For the CSY two-flavor limit, e and τ are degenerate, which gives 12/12/26.

### Designs built

1. **`identity`** (C2b literally): `flavor.diagonal_nq` on all 2n+1 qutrits, with phase 0 on unphysical codes. Generic support gives (3^{2n+1} − 3)/2 SUM.
2. **`walk`** (C2b with don't-cares; new):
   - D = ∏ Ph_l(l·x) over lines l ∈ Z₃^{2n+1}, as in diagonal_nq. The line set is chosen so that the line functions span **all** functions on the 3M physical codes. The circuit *structure* is therefore independent of t and of the Params; only the angles change, and they are linear in t (tested).
   - All non-single-wire lines lie on one pivot qutrit (a z trit) and are visited by **one closed SUM walk**. It is found by a greedy search with restarts (`find_walk`; deterministic, < 3 s).
   - The angles come from a least-squares solve on the physical rows; it is exact there (asserted). Unphysical codes receive whatever phase the solve gives.
3. **`flags`** (ancilla; new for C2): energy-class flags with the C3 square-sum zero-flag trees, exact Clifford+T.
   - For class j: u = 1 − Σ_{z∈S_j} [z-reg = z] (0 iff |z| = e_j).
   - Then diag(e^{iα_j},1,1) on u for the mass-independent part.
   - For c = 1, 2: h = u² + (i − c)², which is 0 iff (u = 0 and i = c), followed by diag(e^{iβ_{jc}},1,1) on h.
   - Uncompute.
   - **Exactly one single-angle rotation per distinct physical phase**; everything else is C′(X) = 3 SUM + 3 T.
   - Ancillas: 2n − 1 (tree) + u + h = 2n + 1.
   - T = 2M(24n − 9) + 12K(n_m − 1), with n_m the number of distinct m̃² (matches every row).

### Not built (estimates, labelled)

- **(ii) |z|² by arithmetic (notes C2a.2).** This means computing s = z_x² + z_y² into a register of 4 trits (n = 2, codes up to 32) or 6 trits (n = 3, up to 338), a phase lookup on (s, i), and an uncompute.
  - The final addition alone, computed and uncomputed with the C1 adder, costs ≥ 2 × 59 = 118 SUM (4 trits) or ≥ 2 × 115 = 230 SUM (6 trits). That is before the two squarings (controlled adders, not built in C1).
  - So it is ≥ 9×/6×/4.6× the walk on near-term hardware.
  - FT: the K-class lookup on s needs flag trees over n_s trits instead of over 2n trits per mode. The indicator part drops from 2M(24n−9) to ≈ 2K(24n_s/2 …), e.g. ≈ 1.6k vs 4.4k T on 35 modes. The squarers and adder (≥ 2 × 288 T for 6 trits, plus the squarings) eat most of that saving.
  - **Not pursued.**
- **(iii) symmetry folding.** The walk already reaches the all-function bound on 28 modes (38 = 38), so an ancilla-free z → −z fold cannot help a walk of that kind. Any fold that does help needs an ancilla sign/abs computation, which costs at least an adder-sized circuit.
- **Phase gradient** (Gidney, Quantum 2, 74 (2018), arXiv:1709.06648, rotation synthesis by addition). Every angle is linear in t: walk angles = t × fixed reals, flag angles = t × (e_j + m̃²/2e_j).
  - With a b-trit phase-gradient register, prepared once per run, each rotation becomes a (controlled) b-trit constant addition, so there are **no per-step arbitrary rotations**.
  - Estimate with the C1 exact adder (72b − 144 T): b = 7 (ε ≈ 3⁻⁷) gives ≈ 360 T per rotation. The totals would be ≈ 18 × 360 + 1002 ≈ 7.5k T (flags, 11 modes) and ≈ 39 × 360 + 4722 ≈ 19k T (flags, 35 modes).
  - This is not built; a qutrit phase-gradient state and a constant adder are needed.

## Two-metric cost table (D only, Params(); from `c2_counts.out`)

Near term: SUM count, ASAP SUM depth, ancillas. FT: exact T-count (T-depth), plus **rot** = single-qutrit diagonals with arbitrary, t-dependent angles. For the walk and identity designs these are general diagonals (2 angles each); for flags each has one angle. Two-flavor counts are in parentheses where they differ.

| grid (M, n, W, K) | design | SUM | depth | anc | T (Td) | rot |
|---|---|---|---|---|---|---|
| 11 (11, 2, 5, 6) | identity | 120 | 118 | 0 | 0 | 121 |
| | **walk** | **13** | 13 | 0 | 0 | **17** |
| | flags | 1002 (930) | 594 | 5 | 1002 (930) (584) | 18 (12) |
| | lower bound, ancilla-free | 12 | | | | |
| 28 (28, 2, 5, 6) | identity | 120 | 118 | 0 | 0 | 121 |
| | **walk** | **38** | 38 | 0 | 0 | 42 |
| | flags | 2328 (2256) | 1512 | 5 | 2328 (2256) (1468) | **18** (12) |
| | lower bound | 38 | | | | |
| 35 (35, 3, 7, 13) | identity | 1092 | 1088 | 0 | 0 | 1093 |
| | **walk** | **50** | 50 | 0 | 0 | 54 |
| | flags | 4722 (4566) | 2310 | 7 | 4722 (4566) (2240) | **39** (26) |
| | lower bound | 46 | | | | |

Extra rows:
- **C2a**, the |z| phase alone (flavor blind, z trits only): walk 4 / 11 / 16 SUM (bounds 2 / 11 / 12), against ≤ 39 / 39 / 363 for `identity`.
- **C2a.1** (n = 1, 8-mode grid |z| ∈ {1, √2}): the full D costs 11 SUM with the walk (bound 10), against 12 for `identity`. The |z| phase alone on 2 qutrits costs 3 SUM (= bound), i.e. the notes' "single-qutrit phases + one two-qutrit both-nonzero phase".

**PMNS** (only if not run in the mass basis): +6 fixed Givens rotations per step (2 for two flavors), with 0 SUM and 0 per-step-varying angles. FT: 6 fixed non-diagonal single-qutrit unitaries. They are compiled once, but their T-count is paid per use. U and U† can each be merged into one generic single-qutrit unitary.

**Lower bound (ancilla-free, SUM + single-qutrit diagonals).**
- Each SUM creates at most one new linear form on a wire, and a closed walk of L steps visits at most L − 1 new forms.
- Each line adds 2 real functions, and the W single-wire lines give 1 + 2W.
- Spanning all functions on 3M codes therefore needs #SUM ≥ ⌈(3M − 1 − 2W)/2⌉ + 1: 12, 38 and 46.
- The walk meets the all-function bound on 28 modes and is 1 and 4 above it on 11 and 35 modes; D(t) itself needs only a 4-dimensional span, so this is not a minimality result.
  - A 192k-sample random search over 12-step single-pivot walks on 11 modes found none.
  - 64 restarts did not improve 50 on 35 modes.
- The bound requires spanning *all* functions, i.e. one structure for every t and every Params. A greedy search for only the 4-dimensional span {|z|⊗1, |z|⁻¹⊗δ_i} found nothing smaller.
- **The ancilla-free cost scales with 3M (the physical dimension), not with 3^W or with K.**

## Choice per metric

- **Near term: `walk`**: 13 / 38 / 50 SUM, no ancillas, depth = count (one pivot). This is 9× / 3× / 22× below the literal diagonal. Per Trotter step the kinetic part costs **N × (13 / 38 / 50) SUM** in the mass basis.
- **Fault tolerant: depends on c_R**, the T-cost of one synthesized arbitrary diagonal. Neither design has any other non-Clifford cost apart from flags' exact T.
  - **11 modes:** walk (17 rotations, 0 T) beats flags (18 rotations + 1002 T) for every c_R.
  - **28 / 35 modes:** flags (18 / 39 rotations) beat the walk (42 / 54) once c_R ≳ 2328/24 ≈ 97 T or 4722/15 ≈ 315 T. The conditional metaplectic bound of C3 (≈ 624 log₃(1/ε) T, ≈ 4k T at ε = 10⁻³) is far above both, whereas the counting lower bound (≳ 31 T at 10⁻³, C1a) is below both. Under the only constructive bound available, **flags for 28/35 modes**.
  - Counting real angles (2 per general diagonal) favours flags more: 32 / 83 / 104 against 18 / 18 / 39.
  - Per Trotter step: N × D_flags.
- The number of distinct arbitrary angles per step is **18 / 18 / 39** for 3 flavors and **12 / 12 / 26** for two flavors (K × distinct m̃²). Flags reach this minimum: one rotation per distinct phase. With a fixed Δt they are the same angles every step.

## Open issues

- **Walk minimality:** close 13 → 12 (11 modes) and 50 → 46 (35 modes), with a better search or a multi-pivot SAT/ILP formulation.
- **Cheaper FT flags.** The per-mode flag trees dominate T (2M(24n−9)). Options:
  - share subtrees (unary iteration over z_x, then z_y);
  - use don't-cares in the indicators (a class is often fixed by a few trits among physical codes);
  - compute the class label once into ⌈log₃K⌉ trits.
- **Phase gradient:** build a qutrit phase-gradient state and a constant adder, which would remove the per-step rotations entirely (estimate above).
- **Merging diagonals.** In the mass basis all N kinetic diagonals commute and can be merged with any diagonal part of neighbouring pair terms (e.g. the C3/C5 diagonal D). Not explored.
- **FT synthesis constant:** as in C3, there is no proven Clifford+T approximation constant for single-qutrit diagonals.
