# C10: truncation, resolution and the 3+1d extension

Code:
- `qnu/grid.py`: `modes(zmax, flux, d=3)` and `cutoff="box"`. Register helpers accept `d = 3` (`[flavor, z_x, z_y, z_z]`). The 2D defaults and mode order are unchanged; the `z_z = 0` slice of a 3D grid is the 2D grid in the same order.
- `qnu/weights.py`: `spinor(z)` and the 3D `f` (notes eq:f, polar axis z). For two in-plane momenta the 2D formula is used verbatim, so 3D restricted to `z_z = 0` gives the 2D results **bit for bit**.
- `qnu/hamiltonians.py`: `total_momentum_ops` returns one operator per component. `fock_H` partner arithmetic now works for any d. 2D output is unchanged.
- `qnu/truncation.py` (new): register sizing (`register_plan`, `joint_label_trits`, `aliased_blocks`, `adder_cost`), cutoff checks (`cutoff_census`, `check_momentum_conservation`), `grid_symmetries`, `block_census`, and the W-cost proxy for any d (`prep_terms_d`, `tree_point_count`).
- tests: `tests/test_c10_truncation.py` (37 tests, about 1 s). `tests/test_grid.py::test_3d_hook_not_implemented` now checks d = 4 instead (renamed `test_unsupported_d_not_implemented`).

Scripts (from the `qnu-circuits` root):
- `c10.py [registers] [cutoff] [flux] [blocks3d] [wbuild] [dynamics] [dynamics3d]` writes `c10.json`.
  - The counting sections take under 10 s.
  - `wbuild` takes about 3 min.
  - `dynamics` takes about 20 min at about 1 GB.
  - `dynamics3d` covers the 217- and 256-mode 3D grids, at about 5 GB and about 1 h. Run it with a larger memory cap.
- `plot.py` writes `c10.png/.pdf`.

Setup for the dynamics (C10e):
- Parameters: `Params(mu, dm21=0.3, dm31=1.0)`, with PMNS defaults and μ = 0.05 or 0.3. Times are 81 points on [0, 40] (μ = 0.05) or [0, 10] (μ = 0.3).
- Hamiltonian: (A) bare `H_kin + H_nunu`, normal ordered.
- Initial states:
  - N = 2: ν_e at z_a = (1,0), ν_μ at (1,1).
  - N = 3: N = 2 plus ν_τ at (1,−1).
  - The modes are embedded with z_z = 0 in 3D.
- Observable O(t) = ⟨n_{e, z_a}⟩, the ν_e occupation of the initial ν_e mode. It is sensitive both to flavor exchange between momenta and to non-forward scattering. The total ν_e number is not used: H_νν conserves it, so it only sees vacuum mixing.
- Error = max_t |O − O_ref|, where O_ref is the largest grid of the same family (2D/3D, flux/full).

![C10](c10.png)

*(a) Qutrits per neutrino vs mode count. Solid: balanced, no wrap (current convention). Dotted: mod-3^n labels. (b) Sorted λ_Z. (c) C5 mux W (treatment A): SUM vs tree points, built and checked on six grids; dotted lines mark the proxy for larger 3D grids. (d) O(t) on the 2D full grids, z_max = 2..6, against 3D z_max = 4. (e) Convergence in z_max. (f) Register qutrits for N = 2 vs error.*

## Headline

- **Register (C10a).** Balanced n = 2 trits per component covers |z_a| ≤ 4, i.e. z_max ≤ 4; n = 3 covers z_max ≤ 13.
- **Qutrits per neutrino:**

  | grid | qutrits per neutrino |
  |---|---|
  | 2D, 11 / 28 / 20 / 48 modes | 5 |
  | 2D, 35 / 80 modes (CSY's z_max = 5) | 7 |
  | 3D, z_max ≤ 4 | 7 |
  | 3D, z_max = 5 | 10 |

- **Z register for the adder:**
  - With no wrap, it needs n + 1 trits on z_max = 1, 3, 4 grids and n trits on z_max = 2, 5, 6.
  - Wrap is harmless as long as no two non-null blocks share a label mod 3^n_Z. Under that rule the 11-mode grid needs **no padding**: Z_x ∈ [2, 6] wraps mod 9 without collisions. The adder drops from 60 to **18 SUM**, with 0 ancillas instead of 1, per application.
- **Cutoff (C10b).** The cutoff is a ball (|z| ≤ z_max), z = 0 is excluded, and there is no wrap. H on a subgrid equals the restriction of H on a larger grid (tested), so hops whose partner leaves the grid are dropped. On a periodic or mod-3^n partner, 544 spurious hops would appear on the 28-mode grid.
- **Flux cut (C10c).** z_x > 0 is a different physical model (an anisotropic, beam-like distribution), not a regulator. The flux and full families converge to different limits: O(T) is 0.79 vs 0.94 at μ = 0.05. The cut also costs symmetry: the group shrinks from 8 to 2 in 2D and from 48 to 8 in 3D, and there are more distinct λ (55 on 35 flux modes vs 45 on 80 full modes).
- **3+1d (C10d).**
  - f, rank one, Hermiticity, momentum conservation and the Fock cross-check all hold in 3D, and the z_z = 0 restriction reproduces 2D exactly.
  - W cost stays at about **2.3–3.3 × M² SUM** in 2D and 3D alike. 3D changes M, not the cost per mode pair. At z_max = 3, M grows 4.3× (flux 11 → 47 modes; full 28 → 122).
- **Convergence (C10e).**
  - O converges with z_max at fixed μ (units of 2π/L) in every family. The error to the family's largest grid falls by about 2–3× per z_max step, e.g. 2D full, N = 2, μ = 0.05: 0.19, 0.065, 0.026, 0.010 for z_max = 2..5.
  - A plausible mechanism, not checked separately: each block enters through one collective state |f̂_Z⟩ whose weight λ_Z grows with the block, so the initial pair's overlap |f(D_0)|²/λ_Z shrinks and non-forward leakage drops as modes are added.

## C10a Register size and the adder

Two readings of an n-trit component register:
- **balanced**: the stored value is the integer itself (the current convention), with |z_a| ≤ (3^n − 1)/2;
- **label**: the stored value is z_a mod 3^n.
  - Lookups (kinetic diagonal, W, flavor λ, comparator) only need an injective label.
  - The adder must then work mod 3^n with n_Z = n, because padding would break Z = z1 + z2 mod 3^{n_Z} for wrapped inputs.

The adder |z1⟩|z2⟩ → |z1⟩|Z mod 3^{n_Z}⟩ is a bijection for any n_Z, so no information is lost. The only failure mode is **aliasing**: two non-null blocks Z ≠ Z′ with Z ≡ Z′ mod 3^{n_Z}. Every lookup keyed on the label would then merge two rank-one terms. Null blocks may share a label, since they carry no term. `truncation.aliased_blocks` checks this. The test runs the 2-trit adder on all 121 pairs of the 11-mode grid and confirms that every non-null block gets its own label.

Per-component trits (x, y[, z]). Adder costs are the built `ripple_adder` SUM / ancillas summed over components; the ancillas are shared because the components run one after the other.

| grid | M | n (balanced) | Z, no wrap | needs n+1? | qutrits/ν | Z, wrap, alias-free | adder SUM/anc, no wrap → wrap | label n | qutrits/ν (label) | adder (label) |
|---|---|---|---|---|---|---|---|---|---|---|
| 2D z1 full | 4 | 1,1 | 2,2 | yes | 3 | 1,1 | 16/0 → 2/0 | 1,1 | 3 | 2/0 |
| 2D z2 flux | 4 | 2,2 | 2,2 | no | 5 | 2,2 | 18/0 → 18/0 | 1,1 | 3 | 2/0 |
| 2D z2 full | 12 | 2,2 | 2,2 | no | 5 | 2,2 | 18/0 → 18/0 | 2,2 | 5 | 18/0 |
| **2D z3 flux (11)** | 11 | 2,2 | 3,2 | yes | **5** | **2,2** | 39/1 → **18/0** | 2,2 | 5 | 18/0 |
| 2D z3 full (28) | 28 | 2,2 | 3,3 | yes | 5 | 3,3 | 60/1 → 60/1 | 3,3 | 7 | 62/1 |
| 2D z4 flux | 20 | 2,2 | 3,3 | yes | 5 | 2,3 | 60/1 → 39/1 | 2,3 | 6 | 40/1 |
| 2D z4 full | 48 | 2,2 | 3,3 | yes | 5 | 3,3 | 60/1 → 60/1 | 3,3 | 7 | 62/1 |
| **2D z5 flux (35, CSY)** | 35 | 3,3 | 3,3 | no | **7** | 3,3 | 62/1 → 62/1 | **2,3** | **6** | **40/1** |
| 2D z5 full | 80 | 3,3 | 3,3 | no | 7 | 3,3 | 62/1 → 62/1 | 3,3 | 7 | 62/1 |
| 2D z6 flux / full | 50 / 112 | 3,3 | 3,3 | no | 7 | 3,3 | 62/1 | 3,3 | 7 | 62/1 |
| 3D z1 full | 6 | 1,1,1 | 2,2,2 | yes | 4 | 1,1,1 | 24/0 → 3/0 | 1,1,1 | 4 | 3/0 |
| 3D z2 flux | 10 | 2,2,2 | 2,2,2 | no | 7 | 2,2,2 | 27/0 | 1,2,2 | 6 | 19/0 |
| 3D z2 full | 32 | 2,2,2 | 2,2,2 | no | 7 | 2,2,2 | 27/0 | 2,2,2 | 7 | 27/0 |
| 3D z3 flux | 47 | 2,2,2 | 3,2,2 | yes | 7 | 2,2,2 | 48/1 → 27/0 | 2,2,2 | 7 | 27/0 |
| 3D z3 full | 122 | 2,2,2 | 3,3,3 | yes | 7 | 3,3,3 | 90/1 | 3,3,3 | 10 | 93/1 |
| 3D z4 flux | 104 | 2,2,2 | 3,3,3 | yes | 7 | 2,3,3 | 90/1 → 69/1 | 2,3,3 | 9 | 71/1 |
| 3D z4 full | 256 | 2,2,2 | 3,3,3 | yes | 7 | 3,3,3 | 90/1 | 3,3,3 | 10 | 93/1 |
| 3D z5 flux / full | 217 / 514 | 3,3,3 | 3,3,3 | no | 10 | 3,3,3 | 93/1 | 2,3,3 / 3,3,3 | 9 / 10 | 71/1 / 93/1 |

- **Sum register.**
  - No wrap needs n + 1 trits exactly when 2 z_max > (3^n − 1)/2: z_max = 1, 3, 4 (n = 1, 2) and z_max ≥ 7 (n = 3).
  - Since 2(3^n − 1)/2 < (3^{n+1} − 1)/2, n + 1 always suffices.
  - The present code pads to 3 trits per component on every grid (`stateprep.N_Z_TRITS = 3`, the C1a sizing).
- **Pair-term ancilla block (arithmetic part).** Σ(n_Z − n) padding trits plus max(n_Z − 2, 0) carry ancillas:
  - 11 modes:
    - current padding, (3,3): 2 + 1 qutrits, 60 SUM per adder;
    - no-wrap minimum, (3,2): 1 + 1 qutrits, 39 SUM;
    - wrap, alias-free, (2,2): **0 + 0 qutrits, 18 SUM**.
  - 35 modes (balanced): 0 + 1, 62 SUM.
  - 3D z_max ≤ 4 (balanced): 3 + 1, 90 SUM (z_max = 3 flux wrap-free: 0 + 0, 27 SUM).
  - The W/flavor ancilla pool (4 on 11 modes, C5w) comes on top and is not re-derived here.
- **Pieces that compute on the integer value, not on a label, must be checked before wrap or labels are used.**
  - The reflection flag [Z_y < 0] of C5w S is fine on 11 modes, because Z_y ∈ [−4, 4] does not wrap.
  - The C6 twirl's additive label a·z mod L is not fine unless the wrap offset 3^n a_x is ≡ 0 mod L. So C6 keeps the balanced, unwrapped encoding.
- **Recommendation.**
  - Keep balanced n = 2 for z_max ≤ 4 and n = 3 for z_max ≤ 13.
  - For the 11-mode grid, use the **wrapped 2-trit Z** (18 SUM instead of 60 per adder, i.e. −84 SUM per pair term, no ancilla) wherever only C5/C5w/C3 consume Z.
  - For CSY's 35-mode grid, the label encoding saves one qutrit per neutrino (6 instead of 7) and 22 SUM per adder. This is worth it only if C2/C9/C6 are rebuilt on labels; otherwise stay at 7.
  - At fixed n, use the largest z_max that fits: n = 2 holds z_max = 4 (20 flux / 48 full modes in 2D, 104/256 in 3D) at the same 5 or 7 qutrits.

## C10b Momentum map, zero mode, cutoff

- **Map.** p = (2π/L) z, with z ∈ Z^d and |p| → |z|. Energies are in units of 2π/L, times in L/2π, μ = G_F/(√2 V) in units of 2π/L, and dm̃² = dm²/(2π/L)² (CONVENTIONS.md §1).
  - CSY's p̃ = p/T = (2π/(LT)) z with 2π/(LT) = 1 (CONVENTIONS [ref]).
  - In 2D the momenta lie in the x-y plane (θ = π/2). In 3D, V = L³ and μ has the same definition, so 2D and 3D runs at equal μ have the same pair coupling.
- **Zero mode.** z = 0 is excluded (`check_modes` rejects it). Three reasons:
  - |p| = 0 has an undefined direction, so f(0, q) and the spinor are undefined;
  - the vacuum term dm²/(2|z|) diverges;
  - the ultrarelativistic expansion of eq:Hkin fails at p ≲ m.
  - The exclusion is also used structurally: the all-zero z1 code is never physical, so it serves as the W reference |Z, 0⟩ (C4, C5). This still holds in 3D.
  - The IR scale is the lowest mode, |p| = 2π/L.
- **UV cutoff: a ball** (0 < |z|² ≤ z_max²) in `grid.modes`. `cutoff="box"` (max_a |z_a| ≤ z_max) is available for comparison only.

  | z_max | 2D flux ball / box | 2D full ball / box | 3D flux ball / box | 3D full ball / box |
  |---|---|---|---|---|
  | 2 | 4 / 10 | 12 / 24 | 10 / 50 | 32 / 124 |
  | 3 | 11 / 21 | 28 / 48 | 47 / 147 | 122 / 342 |
  | 4 | 20 / 36 | 48 / 80 | 104 / 324 | 256 / 728 |
  | 5 | 35 / 55 | 80 / 120 | 217 / 605 | 514 / 1330 |

  - Box z_max = (3^n − 1)/2 fills the n-trit register: 80 of 81 codes for 2D, n = 2.
  - The cost of a full register: no unphysical codes are left for W don't-care pruning, and the energy cutoff becomes anisotropic, with corners at √d z_max.
- **Momentum conservation at the cutoff.**
  - `H_nunu` sums only over pairs inside a Z block of grid modes, so a hop (z1, z2) → (z3, z4) with z4 = Z − z3 off the grid is **dropped**, never wrapped.
  - Checks:
    - `test_truncation_is_projection`: H(11 modes) equals H(35 modes) restricted to the 11-mode pair states, and likewise H(3D, 6) vs H(3D, 32), to 1e-13;
    - `check_momentum_conservation`: 0 violations;
    - the 3D Fock (Jordan–Wigner) cross-check.
  - Fraction of (z1, z2, z3) triples whose partner stays on the grid, and the hops a mod-3^n periodic partner would invent:

  | grid | kept | dropped | frac kept | spurious hops if wrapped |
  |---|---|---|---|---|
  | 2D 11 | 627 | 704 | 0.47 | 0 |
  | 2D 28 | 9292 | 12660 | 0.42 | **544** |
  | 2D 35 | 19627 | 23248 | 0.46 | 0 |
  | 2D 80 | 228128 | 283872 | 0.45 | 0 |
  | 3D 10 / 32 / 47 | 398 / 9984 / 35239 | 602 / 22784 / 68584 | 0.40 / 0.30 / 0.34 | 0 |

  - At circuit level the wrap cannot create these hops: W only populates in-block z1 codes, and C5 shows zero leakage on all columns. The register-level condition is the alias check of C10a.
- **Caveat on the one-body term.** The truncation is an exact projection for the normal-ordered H. The one-body piece dropped by normal ordering (`normal_ordered=False`) sums over the grid, so it does change with the cutoff.
- **Recommendation.** Keep the ball and the hard drop.
  - Physical momenta are p = (2π/L) z. Fix L through the lowest mode and the resolution through z_max.
  - CSY's z_max = 5 is a model choice. Our 11-mode grid is its z_max = 3 truncation.

## C10c The net-flux cut z_x > 0

- **Physics.** The notes and code record only that CSY keep z_x > 0 "to mimic net flux" (`legacy/grid_study.py`; CONVENTIONS cites CSY eq:gridm). We read it as a forward-peaked, beam-like distribution, as in the free-streaming region above a neutrinosphere. CSY's exact wording was not available here (no paper access in this task).
- **Its effects:**

  | grid | M | \|sym\| | Z blocks / non-null | orbits | max k | Σ support | λ_max | #λ | H^(1) diag range (units μ) |
  |---|---|---|---|---|---|---|---|---|---|
  | 2D z3 flux | 11 | 2 | 33 / 27 | 15 | 10 | 100 | 8.0 | 13 | −14.4 … −5.0 |
  | 2D z3 full | 28 | 8 | 105 / 93 | 16 | 28 | 724 | 56 | 16 | −56 (constant) |
  | 2D z5 flux | 35 | 2 | 121 / 113 | 60 | 32 | 1150 | 27.8 | 55 | −57.8 … −19.7 |
  | 2D z5 full | 80 | 8 | 309 / 293 | 45 | 80 | 6200 | 160 | 45 | −160 (constant) |
  | 3D z2 flux | 10 | 8 | 35 / 29 | 7 | 9 | 88 | 9.3 | 7 | −11.8 … −5.7 |
  | 3D z2 full | 32 | 48 | 185 / 165 | 11 | 32 | 980 | 64 | 11 | −64 (constant) |
  | 3D z3 flux | 47 | 8 | 249 / 235 | 44 | 42 | 2148 | 46.5 | 40 | −74.3 … −34.9 |
  | 3D z3 full | 122 | 48 | 829 / 793 | 36 | 122 | 14702 | 244 | 36 | −244 (constant) |

  - **Symmetry.** In 2D the full grid has D4 (8 elements); the flux grid keeps only Z_y → −Z_y (2). In 3D, O_h (48) drops to the 8 signed permutations of (y, z).
    - Inversion z → −z, x-reflection and x↔y are lost.
    - The C5w canonicalization S therefore serves 1/2 of the blocks on flux grids, against 1/8 (2D) or 1/48 (3D) on full grids, if S is extended to the whole group.
    - On flux grids `sym="xy"` is a no-op in x, because Z_x ≥ 2 always.
  - **Distinct λ = orbits** on full grids, and they stay few: 45 on 80 modes. Flux grids have more distinct λ than full grids with 2–3× the modes (55 on 35 modes). Every lookup that multiplexes λ or |f̂| (C3, the W trees) scales with these counts.
  - **One-body term.** H^(1) (dropped by normal ordering) is a constant on full grids and direction dependent on flux grids (notes App.), so normal ordering is a physics choice only on flux grids.
  - **Kinematics.** No antiparallel pairs exist on flux grids, so λ_max is much smaller (Z = 0 is absent; on full grids λ_{Z=0} = 2M).
  - **Registers.** z_x ∈ [1, z_max] allows the label encoding: 6 instead of 7 qutrits on 35 modes (C10a).
  - **Different continuum.** At the largest grids, O(T) = 0.794 (2D flux, 67 modes) vs 0.936 (2D full, 112 modes) at N = 2, μ = 0.05. The flux family also converges more slowly per z_max step (C10e).
- **Recommendation.**
  - Keep the flux grids (11, 35) as the CSY-comparison and benchmark grids, but label them a beam model, not a truncation of the isotropic problem.
  - Run the full grid (28 / 48 modes, same 5 qutrits) as the isotropic control, and use its larger symmetry group: canonicalize under D4 / O_h in W and the flavor stage.
  - In 3D, start from 3D z_max = 2 flux (10 modes, 7 or 6 qutrits) and 3D z_max = 2 full (32 modes).

## C10d 3+1d

- **f in 3D:** f(p,q) = √2 (χ_0(p)χ_1(q) − χ_1(p)χ_0(q)), with χ(z) = (e^{−iφ} sin(θ/2), cos(θ/2)).
  - This is notes eq:f with the polar axis along z, and φ = 0 on the z axis.
  - The φ convention on the axis is a single-particle rephasing: spectra and basis-state probabilities do not depend on it, signed superpositions do.
  - Half angles come from z_z/|z| (exact for z_z = 0). The 2D f is the θ = π/2 case and is used verbatim for in-plane pairs.
- **Verified** (`tests/test_c10_truncation.py`):
  - f matches eq:f to 1e-13 on all pairs of the 32-mode grid, |f|² = 1 − p̂·q̂, f(q,p) = −f(p,q), and the g identities hold;
  - rank one on every block of the 6/10/32-mode 3D grids: second singular value < 1e-10, the blocks partition all M² pairs, and f̂ is odd under z1↔z2;
  - every grid symmetry (48 / 8 / 48) maps blocks to blocks with equal λ and |f̂|;
  - H_full is Hermitian and exchange symmetric, and commutes with Z_x, Z_y, Z_z;
  - the 3D Fock (Jordan–Wigner) H equals the first-quantized H on the antisymmetric N = 2 space (6 modes);
  - `nbody.sector_H` equals the antisymmetrized first-quantized H for N = 3 (6 modes);
  - **3D restricted to z_z = 0 reproduces the 2D H_nunu, H_kin, (B) H_nunu and blocks bit for bit** (`array_equal`).
- **Blocks and W in 3D.** W is the C5 mux, treatment (A), built with d-component codes and checked on every block (sparse simulation: max err ≤ 2.5e-12, leak 0). "Tree points" uses the best order where built and the default order otherwise.

  | grid | M | \|sym\| | non-null Z | orbits | max / mean k | Σ support | λ min–max | #λ | (B) terms ΔE=0 / 0.3 (max k) | tree points | W SUM (built) | SUM / M² |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 2D 11 flux | 11 | 2 | 27 | 15 | 10 / 4.2 | 100 | 0.10–8.0 | 13 | 48 (4) / 40 (4) | 437 | 346 | 2.9 |
  | 2D 28 full | 28 | 8 | 93 | 16 | 28 / 8.3 | 724 | 0.10–56 | 16 | 302 (8) / 234 (8) | 2794 | 2282 | 2.9 |
  | 2D 35 flux | 35 | 2 | 113 | 60 | 32 / 10.8 | 1150 | 0.006–27.8 | 55 | 542 (4) / 299 (16) | 3697 | 3072 | 2.5 |
  | 3D z1 full | 6 | 48 | 13 | 2 | 6 / 2.3 | 30 | 2.0–12 | 2 | 13 (6) / 13 (6) | 122 | 98 | 2.7 |
  | 3D z2 flux | 10 | 8 | 29 | 7 | 9 / 3.2 | 88 | 0.37–9.3 | 7 | 38 (4) / 34 (4) | 413 | 233 | 2.3 |
  | 3D z2 full | 32 | 48 | 165 | 11 | 32 / 6.0 | 980 | 0.37–64 | 11 | 338 (12) / 272 (12) | 4424 | 3406 | 3.3 |
  | 3D z3 flux | 47 | 8 | 235 | 44 | 42 / 9.3 | 2148 | 0.09–46.5 | 40 | 801 (16) / 497 (20) | 9342 | ≈ 7.5k (proxy) | — |
  | 3D z3 full | 122 | 48 | 793 | 36 | 122 / 18.7 | 14702 | 0.11–244 | 36 | 4230 (30) / 2270 (36) | 61668 | ≈ 49k (proxy) | — |
  | 3D z4 flux | 104 | 8 | 593 | 92 | 79 / 18.2 | 10684 | 0.07–98.4 | 92 | 3970 (16) / 1401 (36) | 40877 | ≈ 33k (proxy) | — |

- **W cost scaling (C5 / C5w).**
  - The built mux W follows **SUM ≈ 0.80 × tree points** in both 2D and 3D (panel c). It reproduces the committed 346 / 2282 / 3072 SUM on 11 / 28 / 35 modes exactly.
  - Tree points ≈ 3–4.5 × Σ_Z s_Z. Σ s is bounded by M² (all ordered pairs minus parallel ones), so **W ≈ 2.3–3.3 M² SUM independent of d**.
  - Going to 3D at fixed z_max multiplies M by 4.3 (z_max = 3) and so W by about 18.
  - The C5w options (half lines, value-aware fits, shared Φ) cut W to 0.44× (11 modes) and 0.59× (28 modes, without `fit="best"`). Expect the same factors in 3D.
  - The proxy for Givens W (C5) is 24 Σs SUM and 34 Σs T, i.e. 52k SUM and 73k T on 47 modes.
  - The building block is still a block of size k_Z and support s_Z ≤ k_Z, with the cost linear in s (C5). In 3D the mean block size grows as about M/5 to M/6.5, and the largest block is Z = 0 (full, k = M) or the axis blocks (flux).
- **λ spread.** On full grids λ spans 0.1 to 2M. On flux grids 3D has 40 distinct λ on 47 modes, against 55 on 35 modes in 2D.
- **New on-shell channels in 3D.** In 3D, (1,1,0) + (1,−1,0) has the exact on-shell partner (1,0,1) + (1,0,−1). The N = 3 forward probability therefore drops to about 0.49 on every 3D grid (vs 0.93–0.96 in 2D), and 3D differs from 2D by up to 0.3 in O. This is real 3D physics that the 2D grid cannot see.
- **Recommendation.**
  - Use `d=3` for physics. The circuit pieces generalize mechanically: one more component register, adder and negation; W and C3 lookups with d-component codes.
  - `stateprep.z1_code`/`Z_code` and the C6 lattice search (`twirl.min_lattice_index`) are still 2D-only; those modules were not touched here.
  - The C6 construction itself carries over: F is the antisymmetrized χ̄ ⊗ χ̄ with a 2-component spinor, in 3D as in 2D.
  - The first 3D target is 3D z_max = 2 flux: 10 modes, W 233 SUM.

## C10e Convergence vs mode count; qutrits vs accuracy

Error max_t |O − O_ref| against the largest grid of each family. This is a lower bound on the true truncation error, since the reference is itself truncated.

| family | N, μ | z_max = 2 | 3 | 4 | 5 | 6 | ref |
|---|---|---|---|---|---|---|---|
| 2D flux (4, 11, 20, 35, 50 modes) | 2, 0.05 | 0.136 | 0.064 | 0.036 | 0.019 | 0.009 | z7 (67) |
| 2D full (12, 28, 48, 80) | 2, 0.05 | 0.186 | 0.065 | 0.026 | 0.010 | — | z6 (112) |
| 3D flux (10, 47, 104) | 2, 0.05 | 0.123 | 0.040 | 0.012 | — | — | z5 (217) |
| 3D full (32, 122) | 2, 0.05 | 0.104 | 0.011 | — | — | — | z4 (256) |
| 2D flux | 2, 0.3 | 0.467 | 0.151 | 0.081 | 0.048 | 0.034 | z7 |
| 2D full | 2, 0.3 | 0.236 | 0.051 | 0.022 | 0.010 | — | z6 |
| 3D flux | 2, 0.3 | 0.156 | 0.036 | 0.015 | — | — | z5 |
| 3D full | 2, 0.3 | 0.124 | 0.009 | — | — | — | z4 |
| 2D flux | 3, 0.05 | 0.174 | 0.097 | 0.054 | 0.030 | 0.013 | z7 |
| 2D full | 3, 0.05 | 0.365 | 0.158 | 0.064 | 0.018 | — | z6 |
| 3D flux | 3, 0.05 | 0.253 | 0.088 | 0.030 | — | — | z5 |
| 2D flux | 3, 0.3 | 0.499 | 0.371 | 0.122 | 0.069 | 0.043 | z7 |
| 2D full | 3, 0.3 | 0.604 | 0.110 | 0.034 | 0.017 | — | z6 |
| 3D flux | 3, 0.3 | 0.213 | 0.052 | — | — | — | z4 (104) |
| 3D full | 3, 0.05 / 0.3 | 0.229 / 0.184 | — | — | — | — | z3 (122) |

- **Convergence is fast on full grids.** In 2D the error drops about 2.5× per z_max step, roughly M^{−1.5}; in 3D it drops by about 3–10× per step.
  - The forward probability rises with z_max: e.g. 2D full, N = 2, μ = 0.3 gives min_t P_fwd = 0.78, 0.94, 0.97, 0.98, 0.99.
  - This fits the collective-state picture from the headline. The first-order forward and exchange terms do not depend on the cutoff.
- **Flux grids converge more slowly** (about 1.8× per step), and to a different limit (C10c).
- **2D vs 3D.**
  - On full grids at N = 2 they approach each other: max difference 0.096, 0.070, 0.037 at z_max = 2, 3, 4 (μ = 0.05).
  - On flux grids, and for N = 3, they do not (0.16–0.30), because of the extra on-shell channels.
- **Qutrits vs accuracy** (N = 2, μ = 0.05; panel f):
  - At 5 qutrits per neutrino (n = 2, 2D), z_max = 4 is free. It gives errors of 0.026 (full, 48 modes) and 0.036 (flux, 20 modes), against 0.065 / 0.064 on the 28 / 11-mode grids.
  - The 7-qutrit 2D grids (z_max = 5, 6) reach 0.01.
  - In 3D, 7 qutrits (z_max ≤ 4) give 0.012 (flux, 104 modes) and 0.011 (full z_max = 3, 122 modes).
  - So register qutrits are not the binding constraint: n is set by z_max, and the cost that grows is the gate count (W ≈ 3 M² SUM per pair term). Accuracy at fixed gate budget is the better axis, and it favors the full grid and the largest z_max with the same n.
- **Recommendation.**
  - For classical reference runs, z_max = 4 is the cheapest grid with error ≤ 0.03 at μ ≤ 0.3 on full grids.
  - For the first quantum runs, 11 modes (flux) and 28 modes (full) at 5 qutrits per neutrino are 6–7% runs, not converged physics.
  - Quote CSY-comparison results on 35 modes with a flux-family error of about 0.02–0.05.

## Open items

- Re-key C2, C9 and C6 on the wrapped/label encodings only if the C10a savings are taken. C6's additive twirl needs the unwrapped value.
- Extend `stateprep.z1_code/Z_code`, `pairterm` and `twirl.min_lattice_index` to d = 3 (shared modules not touched here). The W build above used `truncation.prep_terms_d`.
- `dynamics3d` (217 / 256 modes) is in `c10.json` only for the cases that finished in the time budget: N = 2 at both μ, and N = 3 at μ = 0.05 on 3D flux z_max = 5. The N = 3 3D-full z_max = 4 sector was stopped after about 25 min. N = 3 references for 3D full are therefore z_max = 3, and for 3D flux at μ = 0.3 z_max = 4.
- The 3D W for 47+ modes was not built: the exhaustive order search took more than 30 min. The table uses the tree-point proxy.
- CSY's own justification of the flux cut is not quoted here (paper text not consulted).
