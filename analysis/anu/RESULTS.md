# ANU: the antineutrino sector (CSY App. B)

Code: `qnu/antinu.py` (opt-in; nothing else imports it), `tests/test_antinu.py` (16 tests), `analysis/anu/anu_checks.py`
(writes `summary.json`, `census.csv`, `anu_fig.pdf/png`). Runtime: a few seconds.

## Answer first

- **Registers.** No extra qubit or qutrit is needed. At the order CSY work to (number-conserving terms, leading order in m/E), H conserves
  N_ν and N_ν̄ separately. A ν̄ is stored in its own register of the same layout as a ν (flavor qutrit plus momentum trits). Which
  register a particle sits in tells you whether it is a ν or a ν̄. ν and ν̄ are distinguishable, so states are antisymmetrized within each species only.
- **Hamiltonian.** For one ν and one ν̄ (z = ν momentum, w = ν̄ momentum, 1 = in, 3 = out):

  `H_νν̄ = −4μ K ⊗ F`, with `⟨z3 w3|K|z1 w1⟩ = g(z3,z1,w1,w3) δ_{Z} = f*(z3,w1) f(z1,w3)` and `F = ½(1 + n_f P_Φ)`.
  `P_Φ` projects onto the flavor singlet `Σ_α|αα⟩/√n_f` of 3⊗3̄.

  Other terms: `H_ν̄ν̄ = conj(H_νν) = 2μ G* ⊗ Π_sym` (the y-mirror image of H_νν) and `h̄_kin = conj(h_kin)` (δ_CP → −δ_CP).
- **Rank one does not survive for νν̄.** The kernel is still block diagonal in Z = z + w. Each block, however, has rank ≤ 4 (2–4 in practice), with at most
  3 positive and 1 negative eigenvalue. The reason is that a νν pair couples through a Lorentz *scalar*, `ε` contracting two left-handed spinors, which gives rank 1. A νν̄ pair
  couples through the s-channel *vector* current `ū_L γ^μ v`, whose four components give rank ≤ 4 with Minkowski signature. Equivalently, K is the ν̄-partial
  transpose of a kernel that is rank one in the crossed channel (fixed z1 − w3). This is crossing: the ν̄ acts as a hole.
- **Circuit.** W/M/W† still works. W maps r_Z ≤ 4 references to the eigenvectors of each block, and the middle applies two flavor phases per eigenvector.
  Cost per pair term relative to νν: **7.2–9.4× in data-dependent W rotations** and **4.1–7.2× in middle phases** (census table below) (Fig. c). The adder is unchanged.
- **Dirac vs. Majorana.** They are identical at this order. Differences enter only at O(m/E), through helicity flips: sterile states for Dirac, lepton-number violation
  (ν ↔ ν̄, with Majorana phases) for Majorana. Either would then need a species/helicity flag per register.
- **A side effect for the two-flavor regression.** The annihilation channel ν_e ν̄_e → ν_τ ν̄_τ feeds τ even when θ13 = θ23 = 0. CSY's App. B is literally two-flavor,
  so reproducing it needs `nf_active=2`. In Fig. d, the three-flavor model puts about 25% of the probability in ν_τ.

![fig](anu_fig.png)

*(a) Rank of every non-null Z block of K (ν̄ν) against the block size; for νν every block has rank 1. (b) Signed eigenvalues of K_Z per block on 11 modes,
with the νν λ_Z for comparison. Tr K_Z = λ_Z exactly, so the same total weight is spread over 2–4 eigenvalues. (c) νν̄/νν ratios of the cost proxies (see below).
(d) One ν_e(1,−2) and one ν̄_e(2,2) under the full H (Params.csy, T̄ = 10), compared with the antisymmetrized ν_e ν_e pair on the same modes.*

## 1. Derivation

CSY App. B (eq. `H2primev2`) gives the number-conserving part of H with ν̄ modes `b(p) ≡ b(p,+)`:

    H = μ Σ F(α',α,β',β) g(p',p,q',q) [ a†a a†a + 2 a†_{α'}(p')a_α(p) b_{β'}(q')b†_β(q) + 2 b b† a†a + b b† b b† ].

Here F = (δ_{α'α}δ_{β'β} + δ_{α'β}δ_{β'α})/2 and the box prefactor is μ = G_F/(√2V).

- **Spinors.** In the massless limit, v(p,+) = u(p,−) component by component (chiral basis, CSY's spinors). This is why every line carries the same g = f*f.
  In `g(p',p,q',q)` the barred slots (p', q') are the *outgoing ν* and the *incoming ν̄* (b(q')).
- **νν̄ two-body part.** Normal ordering `b b† → −b†b` gives the overall minus sign. The two cross lines add, giving 4μ. ν and ν̄ are distinguishable, so there is no ½ for ordered pairs.
  The result is `⟨z3 α', w3 β|H|z1 α, w1 β'⟩ = −4μ F g(z3,z1,w1,w3)`.
- **Flavor.** In the direct term each particle keeps its flavor. The exchange term `δ_{α'β}δ_{β'α}` maps `|α ᾱ⟩ → |γ γ̄⟩` for all α, γ. Under Fierz it *is* the
  s-channel annihilation ν_α ν̄_α → Z → ν_γ ν̄_γ, so `F = ½(1 + n_f P_Φ)`, with eigenvalue ½ on the octet and (1+n_f)/2 = 2 on the singlet.
- **ν̄ν̄ part.** Normal ordering `b b† b b†` swaps in and out relative to νν, so the kernel is `conj(G)` with the same Π_sym and a + sign. That equals the νν kernel under
  z_y → −z_y.
- **Kinetic part.** From notes eq:Hkin-Dirac, `h̄ = |z| + U* M² Uᵀ/(2|z|) = conj(h)`. A matter (MSW) term, which qnu does not include, would flip sign for ν̄.
- **The dropped terms are off-shell.** These are the a†a a†b† terms (ν ↔ ννν̄) and the vacuum terms a†b†a†b†. With massless kinematics, 1→3 and 0→4 are on-shell only for collinear momenta,
  where f = 0. On the grids, every nonzero number-changing term misses energy conservation by ≥ 0.83 (11 flux), 1.41 (12 full) or 2 (3D) in units of 2π/L, against
  μ ≪ 1. The suppression argument is the same as for the effective kinetic-energy conservation.

## 2. Conserved quantities

| quantity | H_kin + H_int | H_int only (ω = 0) |
|---|---|---|
| N_ν, N_ν̄ separately (hence L = N_ν − N_ν̄ and N_tot) | yes (number-changing terms dropped/off-shell) | yes |
| total momentum z_ν + w_ν̄ (per pair: Z) | yes | yes |
| L_α = n_α(ν) − n_α(ν̄) per flavor | no | **yes** |
| n_α(ν) alone | no | **no** (annihilation) |
| SU(n_f) with ν → U, ν̄ → U* | no | yes |
| CP: swap ν ↔ ν̄ registers × (z_y → −z_y) | iff δ_CP ∈ {0, π} | yes |

All of these are checked in `test_antinu.py`. There is no analogue of the νν "vanishes on symmetric states" property: H_νν̄ has both signs, with ≤ 3 attractive and ≤ 1 repulsive
direction per Z block (H = −4μ K⊗F, F ≥ 0).

## 3. Numerical checks (all pass)

| check | grids | result |
|---|---|---|
| Field level: explicit `ν̄γ^μP_Lν` current-current product with s-channel `a†b†·ba` terms, direct flavor currents, **no Fierz**; normal-ordered two-body part vs. CSY eq. H2primev2 | 2D 4 flux, 12 full, 11 flux; 3D 6 full, 10 flux | ≤ 2.5e-15 (up to 11 580 monomials) |
| CSY App. B vs. this module (first quantized, converted to second quantized) | same | ≤ 4.5e-16 |
| Σ_μ (ūγ^μP_Lu)(ūγ_μP_Lu) = g (CSY eq:g), 2D and 3D | 4, 6 modes | 1e-13 |
| number-changing terms on-shell | 12 full, 11 flux, 3D 6 full | max coefficient 0 |
| block rank ≤ 4, inertia ≤ (3,1), K = Σ λ v v† | 11, 28 (test); 20, 35, 3D 10/32 (census) | yes; rank 4 occurs |
| forward entries `⟨zw|K|zw⟩ = 1 − ẑ·ŵ` (CSY eq:gforward) | 11 | 1e-13 |
| mean field: ν in a ν̄ of flavor b feels `−2μ(1−cos)(1 + ρ̄*)`; with the νν `+2μ(1−cos)(1+ρ)` this is the Sigl–Raffelt `ρ − ρ̄*` | 11 | 1e-13 |
| two-flavor forward: `F = ¾ − J·J̃`, `J̃ = −σ*/2`, so `H_fwd = 4μ(1−cos) J·J̃ + const`, the same coefficient as νν (`4μ(1−cos) J·J`): the known `(J + J̄)²` form | — | exact |
| spectral evolution (the circuit target) vs. expm, (A) and (B, ΔE_tol = 0) | 4, 11 | ≤ 1e-11 |
| `H_ν̄ν̄` = y-mirror of `H_νν` | 11 | 1e-12 |

## 4. Rank and cost census (`census.csv`)

The W proxy counts data-dependent two-level rotations. For νν this is Σ(u_Z − 1) over unordered pairs (notes tab:c4, "W angles (antisym.)", reproduced: 23 on 11 (A)).
For νν̄ it is the Givens count `Σ_k (d − 1 − k)` to map r references onto r generic orthonormal vectors. The middle proxy counts multiplexed reference-controlled phases:
1 per block for νν, and 2 per eigenvector for νν̄ (a flavor-blind phase plus a phase on the singlet after a fixed Bell change `B: |00⟩ → |Φ⟩` on the two flavor qutrits;
`e^{−iθF} = e^{−iθ/2}[1 + (e^{−iθ n_f/2} − 1)P_Φ]`).

| grid | treatment | blocks | rank hist (2/3/4) | W νν → νν̄ | middle νν → νν̄ |
|---|---|---|---|---|---|
| 11 flux | (A) | 27 | 10/8/9 | 23 → 214 (9.3×) | 27 → 160 (5.9×) |
| 11 flux | (B) 0 | 48 | 46/2/0 | 2 → 58 | 48 → 196 (4.1×) |
| 11 flux | (B) 0.3 | 40 | 34/6/0 | 10 → 94 (9.4×) | 40 → 172 (4.3×) |
| 20 flux | (A) | 57 | 10/14/33 | 125 → 1020 (8.2×) | 57 → 388 (6.8×) |
| 20 flux | (B) 0.3 | 127 | 94/21/12 | 55 → 446 (8.1×) | 127 → 598 (4.7×) |
| 28 full | (A) | 93 | 24/9/60 | 269 → 2170 (8.1×) | 93 → 630 (6.8×) |
| 28 full | (B) 0.3 | 234 | 148/74/12 | 128 → 924 (7.2×) | 234 → 1132 (4.8×) |
| 35 flux | (A) | 113 | 16/14/83 | 462 → 3776 (8.2×) | 113 → 812 (7.2×) |
| 3D 32 full | (A) | 165 | 72/1/92 | 325 → 2530 (7.8×) | 165 → 1030 (6.2×) |

- The non-null blocks of K and G coincide. A block with a single unordered pair {z, w} has rank 2 for νν̄ (both orders, no antisymmetry to kill one), where for νν it is the
  fixed `(|zw⟩ − |wz⟩)/√2` with no data angle. This is why (B) at ΔE_tol = 0, which is almost all single-pair blocks, goes from 2 to 58 W angles.
- **Estimate.** The arithmetic `|z⟩|w⟩ → |z⟩|Z⟩` is identical, so a νν̄ pair term costs about **5–9×** a νν pair term on the production grids. A step with N_ν, N_ν̄ has
  C(N_ν,2) + C(N_ν̄,2) rank-one terms and N_ν N_ν̄ rank-≤4 terms. These are proxies, not compiled gate counts.

## 5. Open questions

1. **Collective (A) step.** The pairwise rank-4 penalty may not carry over to the twirl form. There G = c Σ_k |s_k⟩⟨s_k| is a sum of *product* operators on the
   2-dimensional span{u, 1}. K is the ν̄-partial transpose of the crossed-channel G, and the partial transpose of a product operator is again a product operator (transpose
   the ν̄ factor; T_k → T_k* on ν̄ registers). The momentum groups therefore survive. Flavor, however, no longer drops out: P_Φ is entangled, and needs the 8 products
   λ^a ⊗ λ^{a*}. Not attempted here.
2. **Fermi leak.** The same Trotter-leak argument applies within each species; νν̄ terms do not commute with the ν–ν exchange. Whether a νν̄ collective factor that is
   invariant under S_Nν × S_Nν̄ exists is open (see 1).
3. **Compiled cost.** Build the rank-r W with `stateprep.build_W_givens`-style splits (r columns) and count SUM/T, rather than relying on the proxies above.
4. **Physics setup.** Choose a ν̄ initial ensemble, and decide between three-flavor annihilation (`nf_active=3`, physical) and CSY's literal two flavors (`nf_active=2`).
