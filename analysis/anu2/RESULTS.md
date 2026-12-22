# ANU2: a collective, leak-free (A) step for the νν̄ term

Code: `qnu/antinu.py` (section "ANU2"), tests in `tests/test_antinu.py` (6 new tests; the file passes, 23 tests), `analysis/anu2/anu2.py`
(parts `labels alg rec trot gate cost`, writes `anu2_<part>.json` and `.out`), `plot.py` (draws `anu2_fig.pdf/png`). Each part takes seconds to minutes;
`gate` takes about 25 min because the sparse simulator runs every 2+1 input.

## Answer first

- **Yes, one exists.** H_νν̄ summed over all ν–ν̄ pairs is an exact sum of **12 L** collective groups. Each group is a diagonal phase after one
  basis change per register. Each factor commutes with S_Nν × S_Nν̄, so the step stays inside the space antisymmetric within each species
  at any δt.
  - **Caveat 1: a longer twirl.** The label must separate the *crossed* momenta z − w, not Z = z + w. That gives L = 9 / 40 / 81 / 115 / 143
    on 4 / 11 / 20 / 28 / 35 modes; νν needs 6 / 28 / 66 / 105 / 125. The same label also serves νν and ν̄ν̄, so all three terms can share
    one sequence of twirl points with one W per register and point. With the νν label, H_νν̄ is not reproduced: the error is 1.38 on 11 modes.
  - **Caveat 2: four times as many groups**, and each pair diagonal acts on 4 qutrits (flag and flavor of both registers) instead of 2.
- **Cost (11 modes, C6c W, measured on built point circuits).** One twirl point costs `126 (Nν+Nν̄) + 152 NνNν̄` SUM. The νν point on the same
  W costs `126 N + 9 C(N,2)`. Fault tolerant: 234 T per register in both cases, and 0 T in the pair layers. The synthesized rotations are
  `4 (Nν+Nν̄) + 92 NνNν̄` against `N + 6 C(N,2)`.
  - The per-register part (W, flags, T₁) is **identical**: a ν̄ register uses the same W, flags and T₁ as a ν register.
  - A full order-2 step (the model is (2L−1) points) costs **2.2× / 2.9× / 7.6×** the νν step with the same total number of registers, at
    N = 2 / 4 / 32 with Nν = Nν̄ = N/2 (Fig. d). The penalty is the longer twirl at small N and the pair layer at large N.
- **Leak-free, verified.**
  - The gate-level point (actual W, flags, T₁) puts exactly 0 weight on unphysical codes or dirty ancillas, on every physical input.
  - Steps built from the exact group factors stay in the antisymmetric space to ≤ 5×10⁻¹⁴ (round-off).
  - They converge to exp(−iHt) at the expected order.

![fig](anu2_fig.png)

*(a) Twirl points L, from an exhaustive lattice search; the cyclic labels attain it. (b) The full collective step, kinetic + νν + νν̄ with one shared point sequence,
against exact evolution in the 2ν + 1ν̄ sector on 4 modes at t = 6. Solid lines: error in the antisymmetric space. Dashed lines: leak. (c) Costs per twirl point,
fitted exactly (residual < 10⁻¹²) to a·registers + b·pairs from Nν + Nν̄ ∈ {1+1, 2+1, 1+2, 2+2, 3+1} and νν N = 2, 3, 4. (d) Model of the order-2 step:
(2L−1) × point, with the νν and ν̄ν̄ pair layers included in the mixed system.*

## 1. Algebra

- **Crossing.** Write a(z, w) = f*(z, w) = (u_z − u_w)/√2. Then `⟨z3 w3|K|z1 w1⟩ = a(z3, w1) a*(z1, w3) δ`, and z1 + w1 = z3 + w3 ⇔ z3 − w1 = z1 − w3.
  - So K = C^{T_ν̄}, where C = Σ_D Π_D |a⟩⟨a| Π_D is the νν structure in the crossed channel, with crossed momentum D = z − w.
  - The flavor factor crosses too: F = Π_sym^{T_ν̄}. Hence H_νν̄ = −2 (h_νν crossed)^{T_ν̄}.
- **Twirl.** Conjugating C by T_k ⊗ T_k* becomes, after the partial transpose, conjugation by **T_k ⊗ T_k** on the physical registers.
  - The ν̄ register therefore gets the same phases as a ν register. The "T_k → T_k*" of the todo holds in the crossed frame.
  - The twirled matrix element is K₀ × [l(z3 − w1) ≡ l(z1 − w3) mod L], with K₀ = (|a⟩⟨a|)^{T_ν̄}. This is exact iff l is injective mod L on the
    **non-null crossed momenta**, i.e. those D with some f(z, w) ≠ 0, z − w = D (8 / 34 / 72 / 104 / 130 of them).
  - Then `K = (detGram/L) Σ_k (T_k⊗T_k) (|s₀⟩⟨s₀|)^{T₂} (T_k⊗T_k)†`, with the same detGram = M² − |Σu|² and the same singlet |s₀⟩ of span(1, u) as νν.
- **Momentum groups.**
  - In the bases e_i (ν) and ē_i (ν̄), `(|s⟩⟨s|)^{T₂} = QQ − ½ Σ_m E_m`, where E_m = Σ_x |x_m⟩⟨x_m| ⊗ |x̄_m⟩⟨x̄_m| runs over the three qubit MUBs (z, x, y).
    These are the νν groups g = 0, 1, 2.
  - Its eigenvalues are (−½, ½, ½, ½). This is the origin of the (3, 1) inertia of the rank-≤4 blocks.
  - Relative to νν, only the sign of the σ_y σ_y group flips.
- **Flavor groups.** The four qutrit MUBs form a 2-design: Σ_{n,x} P⊗P = 1 + SWAP. Its partial transpose is Σ_n E′_n = 1 + 3P_Φ, so
  **F = ½ Σ_n E′_n**, with E′_n = Σ_x |x_n⟩⟨x_n| ⊗ |x̄_n⟩⟨x̄_n|. This requires the full three-flavor annihilation, which is the decision taken.
  - Each MUB change is a single-qutrit Clifford: F_3, then diag(1, ω, ω)^a. On ν̄ it is the conjugate.
- **Groups.** Group (k, m, n) is diagonal in `(R_{k,m} ⊗ B_n) ⊗ (R̄_{−k,m} ⊗ B̄_n)`, with pair coefficient `(γ_m − ½δ_{bb′}) · ½δ_{xx′}` on V, where Σγ_m = 1.
  That makes 3 × 4 = 12 groups per point.
  - The ν̄ group columns are the complex conjugates of the ν columns at −k. In the real frame they are T_k (ĉ, ŝ) with the conjugate flag rotation
    (D_h* replaces D_h as the once-per-run frame).
  - **Lower bound.** The traceless operator-Schmidt rank of P⊗F on (V⊗3)⊗(V⊗3) is 35 (checked), and a group diagonal in a product basis of
    that 6-dimensional space contributes at most 5. So at least **7** groups are needed among such bases. 12 is what the product
    MUBs give; I did not search for anything better.
- **QQ split.** The split of QQ over the three momentum groups is free, and it changes the rotation count.
  - γ = (½, ¼, ¼) makes the x and y groups ¼(QQ − 2E_m). Their pair phase then has only two momentum Fourier lines.
  - The cost per pair and point is **92 rotations / 152 SUM**, against 132 / 168 for γ = (⅓, ⅓, ⅓) and 120 / 156 for (1, 0, 0). (½, ¼, ¼) is the default `NB_GAMMA`.

## 2. Checks

| check | where | result |
|---|---|---|
| MUBs unbiased; Σ_n E′_n = 1 + 3P_Φ; F = ½ΣE′ | `alg` | ≤ 4.4e-16 |
| (\|s⟩⟨s\|)^{T₂} = 1 − ½ΣE_m, eigenvalues (−½, ½, ½, ½); Schmidt rank 35 | `alg` | 3.3e-16 |
| Σ of 12L groups = `H_nunubar` (full product space, nf = 3) | `rec`, 4 / 11 modes, L = 9 / 40 | 8.6e-16 / 1.2e-14 (max \|H\| 1.2 / 1.9); every γ split ≤ 2.8e-14 |
| same with the νν label (L = 6 / 28) | `rec` | fails: 0.65 / 1.38 |
| H_νν̄ alone, one step vs expm, order 1 / 2 | `trot`, 4 modes, 1+1 and 2+1 | local slopes 2.00 / 3.00; at δt = 0.1, 2+1: 3.2e-3 / 9.0e-5 |
| step commutes with the ν–ν swap (2+1) | `trot` | 5.7e-16 |
| **full H** (kinetic + H_νν + H_νν̄; one shared point sequence; νν groups flavor-dropped), 2ν + 1ν̄, t = 6 | `trot`, 4 modes | order 2: slope 2.00, err_A = 1.03e-3 at δt = 0.1; order 1: slope 1.01; leak ≤ 4.8e-14 |
| gate-level point (W, flags, U_m, flavor MUBs, 4-qutrit pair diagonals, T₁†) vs the 12 exact group exponentials, every physical input | `gate` | see below |
| 4-qutrit pair diagonal (Fourier-line walks) vs diag(e^{iφ}), random φ | `gate` | ≤ 1e-12 |

Gate-level point (`anu2_gate.out`; every physical input; L = 9 on 4 modes, 40 on 11):

| grid | mode | 1+1 | 2+1 | 1+2 |
|---|---|---|---|---|
| 4 | NT | 1.1e-14, leak 0 | 1.8e-14, leak 0 | 1.7e-14, leak 0 |
| 4 | FT | 2.4e-14, leak 0 | 1.6e-13, leak 3e-26 | 4.4e-14, leak 7e-26 |
| 11 (C6c W) | NT | 8.2e-15, leak 0 | — | — |
| 11 (C6c W) | FT | 6.9e-14, leak 0 | — | — |

(Leak is the squared norm on unphysical codes or dirty ancillas; 16 / 24 qutrits.)

**What is exact and what is a model.**
- *Exact, checked numerically:*
  - the decomposition and its reconstruction;
  - the gate-level point on the grids listed;
  - the S₂ invariance;
  - the Trotter orders and the leak at matrix level.
- *Model:* the order-2 step cost, taken as (2L−1) × the measured point census. The kg ordering and the junction merges of the νν assembly are not
  rebuilt for νν̄; for νν the same model gives 558 × 55 = 30 690 SUM at N = 4, against 29 018 measured in c6c for the assembled step (with kinetic), so the model is about 6% high.
- *Not tested here:* ν̄ν̄ groups, which would need ≥ 2 ν̄. They follow from H_ν̄ν̄ = conj(H_νν), which uses conj columns at −k, the same as the ν̄ side of νν̄.
- *Not built:* a count-register (C6h-style) νν̄ layer. The bipartite phase Σ_{ij} φ(y_i, y′_j) is bilinear in species-wise occupation counts,
  so a counted version needs products of two counters.

## 3. Cost table (11 modes, C6c `preset_W`, `merge_1q`; per twirl point)

| | per register | per pair |
|---|---|---|
| νν point, NT SUM | 126 | 9 (νν pair) |
| νν̄ point, NT SUM | 126 | 152 (νν̄ pair) |
| νν point, FT: T / rotations | 234 / 1 | 0 / 6 |
| νν̄ point, FT: T / rotations | 234 / 4 | 0 / 92 |

The per-pair part acts only on flag and flavor qutrits, so it is the same on every grid; the per-register part follows the W of each grid (c6c table).

Order-2 step on 11 modes (model). The mixed system has Nν = Nν̄ = N/2 and L = 40 (79 points); the pure-ν system has N and L = 28 (55 points):

| N | νν only: NT SUM | mixed: NT SUM | ratio | FT T (νν only → mixed) | FT rotations (νν only → mixed) |
|---|---|---|---|---|---|
| 2 | 14 355 | 31 916 | 2.2 | 25 740 → 36 972 | 440 → 7 900 |
| 4 | 30 690 | 89 270 | 2.9 | 51 480 → 73 944 | 2 200 → 31 284 |
| 32 | 0.47 M | 3.6 M | 7.6 | 0.41 M → 0.59 M | 0.17 M → 2.0 M |

For comparison, the pairwise νν̄ proxies of ANU put one νν̄ pair term at 5–9× a νν pair term, and that product leaks.

## 4. Follow-ups

- ANU3 is unchanged, but the collective route needs only the existing W. The new pieces are four Clifford flavor bases and a 4-qutrit pair diagonal,
  14 / 12 / 12 SUM per group for m = z / x / y with the default split.
- A better group decomposition would need entangled bases of V⊗flavor. The lower bound is 7 groups, against the 12 used here.
- Fewer twirl points: a product or larger-rank twirl, as C6d did for νν. Not tried.
