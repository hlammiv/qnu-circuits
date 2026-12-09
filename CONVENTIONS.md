# Conventions for `qnu`

This file is the single reference for the conventions used in `qnu/`. The source papers are:

- **CSY**: Cirigliano, Sen, Yamauchi, arXiv:2404.16690. The LaTeX source is `../extracted/arxiv/main.tex`; equation labels below are CSY's own `\label`s.
- **Notes**: the Overleaf notes `../Q_Nu_simulations/main.tex`. Equation labels are written as `notes eq:...`.

The **agreed** conventions (sections 1-5) are fixed. Do not change them without changing the code, the tests and this file together.

Each statement carries a verification status:

- **[test]**: checked by a test in `tests/`.
- **[derived]**: derived analytically from the CSY source and then checked numerically by a test.
- **[ref]**: compared against independently reproduced CSY figure values, which were read off the plots to plotting accuracy.

---

## 1. Units and the CSY <-> dimensionless mapping

### Our units

Momenta and energies are in units of `2*pi/L`, so a mode is an integer vector `z` and `|p| -> |z|`. Times are in units of `L/(2*pi)`, and `U(t) = exp(-i H t)`.

| quantity | ours (dimensionless) |
|---|---|
| single-particle kinetic energy | `|z|` |
| pair coupling | `mu = G_F/(sqrt2 V)` in units of `2pi/L` |
| collective scale | `omega~_nunu = sqrt2 G_F N/V = 2 N mu` |
| vacuum term | `dm^2/(2|p|) -> dm~^2/(2|z|)`, `dm~^2 = dm^2/(2pi/L)^2` |

### CSY's units

- `mu` is exactly CSY's energy unit `E` ("calligraphic E", Sec. `sect:setup`).
- CSY write `H = E (Hbar_Kin + Hbar_nunu)` (`eq:Htoy`).
- They use `Tbar = T/E`, `omegabar = dm^2/(4 T E)` and `p~ = p/T`.
- On the grids, `p~ = (2pi/(L T)) z` (`eq:gridm`).

CSY never state the value of `2pi/(LT)`. Their grid figures use `2pi/(LT) = 1`, i.e. `T = 2pi/L` and `p~ = z` **[ref]**. Two checks support this:

- `fig:tbar_Nn2_c14` (file `Kec_Nn2_s20.png`) is reproduced.
- The N=2 KL points of `fig:tbar` (file `Kec_tbar_KL.png`) are reproduced.

### Mapping (implemented by `Params.csy(Tbar, omegabar=1, cos2theta=0.6)`)

| CSY | ours |
|---|---|
| `E` | `mu = 1/Tbar` |
| `omegabar` | `dm21 = 4 omegabar / Tbar` (i.e. `dm~^2 = 4 omegabar mu`) |
| time `tbar` (units `1/E`) | `t = Tbar * tbar` |
| `Hbar` | `H = Hbar / Tbar` |
| `sin2theta = 0.8` | `theta12 = acos(0.6)/2 = 26.565 deg`, `theta13 = theta23 = 0` (tau decouples) |
| dropped trace term `(m1^2+m2^2)/(4|p|)` (text after `eq:Htoy`) | `m2_shift = dm21/2` (traceless e-mu mass term) |

CSY never state `cos2theta`. Only `cos2theta = +0.6` reproduces the toy echo in `fig:toy_kec`: `-0.6` gives 0.64 at `tbar = 8` instead of about 0.92 **[ref]**.

Verification of the mapping:

- **[ref]** `tests/test_csy_regression.py`, on the 11-mode flux grid with N=2 and the uniform e-e initial state in CSY order:
  - `|c20|^2(tbar)` under `H^(K)` at nine times. Agreement is within `1e-4`; the observed maximum deviation is 5e-6.
  - `|c20|^2(0.4) = 0.04002` under the full H at `Tbar = 10`.
  - `KL(P_K || P_full)` at `tbar = 10` for `Tbar = 1, 10, 1e2, 1e3`, within 1%.
  - Example: `Tbar = 1e3`, `omegabar = 1` gives `mu = 1e-3`, `dm21 = 4e-3`, and `tbar = 10` maps to `t = 1e4`.
- **[test]** `test_csy_traceless_kinetic`: the `Params.csy` kinetic term is CSY `eq:Htoy` divided by `Tbar`.

---

## 2. Flavors, PMNS, kinetic term

- Flavors `(e, mu, tau)` map to levels `(0, 1, 2)`, the same as `grid.FLAVOR_LABELS`.
- PMNS (notes `eq:PMNS`) uses the standard parametrisation `U = R23 . R13(delta) . R12` with `nu_alpha = sum_i U_{alpha i} nu_i`. Angles are in **radians** in the API.
  - The PDG-like defaults are `theta12 = 33.4 deg`, `theta13 = 8.6 deg`, `theta23 = 49 deg` and `delta_CP = 195 deg` **[test]**.
  - The defaults `mu = 0.05`, `dm21 = 0.02` and `dm31 = 0.6` are arbitrary toy values. Set them per study.
- One-neutrino kinetic term (notes `eq:Hkin`): `h1 = |z| 1 + U Mt2 U^dag / (2|z|)` with `Mt2 = diag(0, dm21, dm31) - m2_shift`. Setting `m2_shift = -m1^2` gives a general `m1`.
- **Two-flavor limit [test]**: with `theta13 = theta23 = 0`, the e-mu block equals notes `eq:Hkin-2flavor` = CSY `kin`. In that limit:
  - the diagonals are `|z| + (m1^2+m2^2 -+ cos2theta dm^2)/(4|z|)`;
  - the off-diagonal is `sin2theta dm^2/(4|z|)`;
  - tau decouples.

  See `test_two_flavor_limit_matches_notes_eq_Hkin_2flavor`.
- The kinetic term is momentum diagonal. The vacuum-mixing part commutes with `|z1|+|z2|` **[test]**.

---

## 3. Grid, f/g phase convention, blocks, energy classes

### Grid

- The grid is 2D Cartesian: `z in Z^2` with `0 < |z| <= zmax`, plus an optional flux cut `z_x > 0`. The flux cut is CSY `eq:gridm`.
- Mode counts **[test]**:

  | `zmax` | flux cut | modes |
  |---|---|---|
  | 3 | yes | 11 |
  | 3 | no | 28 |
  | 5 | yes | 35 |

- **Mode order** is that of `t6_dictionary.cart_modes`: `z_x` outer, `z_y` inner, both ascending **[test vs legacy]**.
- `d` is a hook for 3D. Any `d != 2` raises `NotImplementedError`.

### f and g

- The convention is `t6_dictionary`'s: momenta lie in the x-y plane with `theta = pi/2` and `phi = atan2(z_y, z_x)`.
- `f(p,q) = (e^{-i phi_p} - e^{-i phi_q})/sqrt2`. This is CSY `eq:f` at `theta = pi/2`.
- `g(p',p,q',q) = conj f(p',q') f(p,q)` (CSY `eq:g`).
- Checked properties **[test]**:
  - `|f|^2 = 1 - phat.qhat` (`eq:gforward`);
  - `f(q,p) = -f(p,q)`;
  - `g(p',p,q',q) = g(q',q,p',p) = -g(p',q,q',p)`.
- This convention equals CSY's own: it reproduces their grid figures, whereas the real rephased variant `sqrt2 sin(dphi/2)` does not **[ref]**. Both are single-particle rephasings of each other:
  - Basis-state probabilities do not depend on the choice.
  - Signed superpositions, such as CSY's uniform initial state, do.

### Blocks

- `blocks_by_Z` groups ordered pairs `(z1, z2)` by `Z = z1 + z2`. Keys are sorted, and pairs are listed `z1` outer, `z2` inner, in grid order.
- **Rank one (notes `eq:rank-one`) [test on 11/28/35]**: `G_Z[D',D] = conj f(D') f(D) = lambda_Z |fhat_Z><fhat_Z|`, where:
  - `lambda_Z = sum_D |f(D)|^2` is summed over **ordered** pairs;
  - `fhat_Z = conj(f)/sqrt(lambda_Z)`.
- Blocks with `lambda_Z <= 1e-12` are `null`: G is 0 and `fhat` is 0. Example: `Z = 2z`, which contains only `(z,z)`.

### Energy classes (for notes `eq:Heff`)

Energy classes use **gap-based** clustering inside each Z block:

1. Sort the pair energies `E = |z1|+|z2|`.
2. Energies within `eq_tol = 1e-9` count as equal.
3. Start a new class wherever the gap to the next distinct energy is `>= dE_tol`.

Checked properties **[test]**:

- `dE_tol = 0` reproduces the exact degeneracy shells. The test compares canonical forms `sum k_s sqrt(s)` with squarefree `s`.
- `dE_tol -> infinity` gives one class per Z.
- The class count decreases monotonically with `dE_tol`.
- The diagnostic is `class_census(...)["max_width"]`. On the 11-mode grid:
  - `dE_tol = 0.3` gives 53 classes with max width 0.229;
  - `dE_tol = 1` gives 38 classes with max width 1.236.
- Legacy check: `partner_stats` equals `t6_dictionary.partner_stats` on the 11-, 28-, 35- and 12-mode grids, and the 11-mode bare average is 3.3 **[test]**.

---

## 4. Register encoding and basis orderings

### Qutrit register (one neutrino)

- The layout is `[flavor, z_x trits..., z_y trits...]`, so it has `1 + d*n` qutrits.
- Each momentum component uses `n` **balanced-ternary** trits `t in {-1,0,+1}`, stored **least significant trit first**.
- Trit `t` is stored as level `t mod 3`: `0 -> 0`, `+1 -> 1`, `-1 -> 2`.
- **Negation** `z -> -z` swaps levels `1 <-> 2` on every momentum trit (`qutrit_sim.X12`). It is also available as the index array `grid.negation_permutation(n)` **[test]**.
- `n` is the minimal value with `(3^n-1)/2 >= max |component|`.

  | grid | `n` | qutrits per neutrino |
  |---|---|---|
  | 11 modes | 2 | 5 |
  | 28 modes | 2 | 5 |
  | 35 modes | 3 | 7 |

- **Kronecker order**: qutrit 0 is the most significant, with `idx = sum_k level_k 3^(N-1-k)`.
  - `grid.levels_to_index`, `qutrit_sim` and `np.kron(q0, q1, ...)` all use this order **[test]**.
  - A gate on targets `(t0, ..., t_{m-1})` treats `t0` as most significant inside the gate.
- The two-neutrino register is `[nu1 | nu2] = kron(nu1, nu2)`.

### Physical bases

| object | index |
|---|---|
| one neutrino `|alpha, z>` | `s = alpha*M + m` (flavor outer, mode inner, grid order); `grid.physical_indices`, `embedding.physical_basis` |
| two neutrinos, product basis | `s1*(3M) + s2` (particle 1 most significant), dim `(3M)^2`; `embedding.isometry_two` = `kron(V1, V1)` |
| fermionic (physical) states | antisymmetric subspace; `hamiltonians.antisym_isometry(n_sp, order)` |
| Fock order used by CSY (`eq:initp`, `eq:basis`) | modes sorted by `(z_y, z_x)`, then `e < mu (< tau)`; `hamiltonians.csy_orbital_order` |

- The column `(a < b)` of `antisym_isometry` is `(|o_a o_b> - |o_b o_a>)/sqrt2`, which is `b+_{o_a} b+_{o_b}|0>` with Jordan-Wigner signs as in CSY `eq:ann1` **[test]**.
- CSY number their N=2 basis states by `itertools.combinations` over the **two-flavor** list `[(1,e),(1,mu),(2,e),...]`. State #20 is `e(1,-2) + e(2,2)` **[test]**.
- **The order matters for superpositions**: building CSY's uniform state in t6 order instead of CSY order changes `|c20|^2(0.4)` from 0.0225 to 0.0127 **[test]**.

### Embedding

- `V1` is a sparse `3^(1+2n) x 3M` matrix with `V1 e_s = e_{register_index(alpha,z)}`.
- `compare_on_physical` fits at most ONE global phase. It never fits a phase per state.
- `compare_on_physical` streams the test states: per state it keeps only the physical-space vectors `V^dag C V psi` and `U psi` and the leakage norm, so memory does not grow with the number of states **[test: `test_compare_on_physical_memory_does_not_grow_with_states`]**.
- Single pair-term targets for circuit chunks: `evolution.pair_term_target(modes, params, t, Z, cls=None, dE_tol=None)` returns `1 + (e^{-i 2 mu lambda_B t} - 1)|fhat_B><fhat_B| (x) Pi_sym` (identity elsewhere) plus `lam`, `fhat`, `pairs`. `H_nunu`, `U_pair`, `U_pair_rank1` take `blocks=` (Z or (Z, class_idx) keys) **[test: `test_pair_term_target_vs_hand_built`]**.
- Mode lists passed to the Hamiltonian builders are validated by `grid.check_modes` (rejects z=0 and duplicates).
- No dense register-space operator is formed, except in the guarded `circuit_unitary` (k <= 7).

---

## 5. Normalisation of H_nunu and the one-body term

CSY `eq:H2` is current-current (`a+ a a+ a`) with flavor factor `F = (d_{a'a} d_{b'b} + d_{a'b} d_{b'a})/2` and prefactor `G_F/sqrt2`. In finite volume `(int d^3p/(2pi)^3 -> V^{-1} sum_z`, `(2pi)^3 delta -> V delta_Kronecker`, `b = a/sqrt V`), so the prefactor becomes `mu`.

Anticommuting splits it into two pieces:

- a **two-body, normal-ordered piece**. This is CSY `eq:Hfull1` and `E * eq:Htoy`, which is `-mu sum g(i,k,j,l) b+_ia b+_jb b_ka b_lb`.
- a **one-body piece**, `-mu (1+n_f)/2 sum_q [sum_p (1 - phat.qhat)] n_q` with `n_f = 3`.

### First-quantized form (what `H_nunu` builds, `normal_ordered=True`)

```
H_nunu = 2 mu * G (x) Pi_sym,
G      = sum over ORDERED (z1,z2),(z3,z4) with z1+z2 = z3+z4 of conj f(z3,z4) f(z1,z2) |z3 z4><z1 z2|,
Pi_sym = (1 + SWAP_flavor)/2   (= the flavor factor F, for any number of flavors)  [test]
```

- This is **2 mu times notes `eq:Hnunu-cart-bare`**, whose printed form omits the prefactor. The same factor appears in notes `eq:pair-evolution`, which should read `exp(-i 2 mu lambda_Z t Pi_sym)` with `lambda_Z` summed over ordered pairs. `evolution.U_pair_rank1` uses the correct factor **[test: `test_pair_phase_uses_2mu_lambda`]**.
- Per Z block: `2 mu lambda_Z |fhat_Z><fhat_Z| (x) Pi_sym`. The spectrum is `{2 mu lambda_Z (x6)} U {0}` **[test]**.
- `f(q,p) = -f(p,q)` gives `G SWAP_mom = -G`. Hence:
  - `H_nunu = 2 mu (G (x) 1) P_A`;
  - `H_nunu` vanishes on the symmetric subspace, and is PSD **[test]**.
- Forward limit, modes `p != q`: `2 mu (1-cos) Pi_sym = (sqrt2 G_F/V)(1-cos)(1+SWAP)/2`. This is consistent with CSY `eq:Hfwd1` **[test]**.
- Independent check **[test]**: `H_nunu` equals a scalar-`g` build with explicit Kronecker deltas.
- Fock cross-check **[derived + test]**: `Q^dag H Q` equals an explicit Jordan-Wigner construction (`hamiltonians.fock_H`). It holds to 1e-12 in both s-order and CSY order:
  - on the 11-mode grid (default run);
  - on the 28- and 35-mode grids (slow run, sparse only).

  The cases checked are:
  - `Hfull1` (CSY `eq:Hfull1`, literally) vs `H_full` (normal ordered);
  - `H2` (CSY `eq:H2`, literally) vs `H_kin + H_nunu(normal_ordered=False)`;
  - `Hfull1` with `kec=True` vs `H_eff1(dE_tol=0)`;
  - the interaction only.

### One-body term: decision

**It is dropped by default** (`normal_ordered=True`), because CSY define the model through the normal-ordered interaction (text before `eq:Hfull1`, and `eq:Htoy`).

- It is still available as `normal_ordered=False` or `hamiltonians.h_one_body_no`.
- It is flavor universal and momentum diagonal.
- On a grid symmetric under `z -> -z` it is a constant times N: `-2 mu k` per particle **[test, 28 modes]**.
- On the flux grid it depends on direction, with range `[-4.32, -1.49]` at `mu = 0.3` on 11 modes **[test]**. It would therefore change full-H (non-K) dynamics for anyone who wants the literal `eq:H2`.

### Effective Hamiltonian

- `H_eff1(modes, params, dE_tol) = H_kin + H_nunu(dE_tol)` keeps the interaction only inside `(Z, energy class)` sub-blocks. This is the first-order term of notes `eq:Heff`.
- Properties **[test]**:
  - `dE_tol = 0` gives CSY `H^(K)`, and `[H_eff1(0), |z1|+|z2|] = 0`;
  - `dE_tol -> infinity` gives `H_full`;
  - for intermediate `dE_tol`, every kept hop changes `|z1|+|z2|` by at most the max class width, and kept entries equal the bare ones.
- The second-order term of `eq:Heff` is **not implemented**.

---

## 6. Memory guard

- `qnu._guard.MAX_DENSE_DIM = 4096`.
- `check_dense(dim)` raises `DenseTooLargeError` (a `ValueError`) above that, unless `allow_large=True`.
- Every dense path calls it: `exact_U`, `trotter_U`, `blockwise_expm` per component, `block_g_matrix`, `circuit_unitary`, `random_unitary`, and the dense targets in `compare_on_physical`.
- The largest dense objects allowed:
  - a register-space unitary on 7 qutrits (`3^7 = 2187`);
  - the 11-mode two-neutrino product space (1089).
- Statevector only:
  - the 28-mode (7056) and 35-mode (11025) two-neutrino spaces;
  - every two-neutrino register (3^10 or more).
