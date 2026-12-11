# C7c.6–8: dressed energy classes, the three-body term as a circuit, N=4

Code:
- `qnu/heff2_dressed.py` (new): mass-basis sector, dressed pair classes, H_eff with dressed classes, rank-one census, shell structure, three-body momentum structure, group commutator, L-frame controlled SWAP and 3-cycle circuit.
- tests: 6 new tests in `tests/test_heff2.py` (18 in the file, about 5 s).

Scripts (from the `qnu-circuits` root):
- `structure.py [census] [threebody] [gc] [circuit]` writes `structure.json`. The `gc` section takes about 3 min and about 0.6 GB; run it inside the shared `flock`.
- `dynamics.py [N2] [N3] [N3b] [N4]` writes `dynamics_<case>.json`. N2/N3/N3b take about 1 min in total. N4 (dim 1776) takes about 9 min and about 0.8 GB; run it inside the shared `flock`.
- `show.py <case>` prints the tables; `plot.py` writes `c7c2.png/.pdf`.
- Logs: `dynamics_N3.log`, `dynamics_N4.log`, `structure.log`, `structure_gc.log`.

Setup is as in C7c: 11-mode grid, `Params(mu, dm21=0.3, dm31=1.0)`, other angles at their defaults, energies in units of 2π/L.

![C7c.6-8](c7c2.png)

*(a) Smallest out-of-class pair denominator against ΔE_tol. With free classes it stays at 0.0014 up to ΔE_tol ≈ 0.18; with dressed classes it is ≥ ΔE_tol for every ΔE_tol > 0. (b) N=3, Z=(4,−1): the ΔE_tol = 0 near resonance and its cure at a dressed ΔE_tol of 0.01. (c) N=3, Z=(4,0), ΔE_tol = 1: dressed classes restore the μ² slope. (d) N=4, Z=(6,0), ΔE_tol = 0.3. The error metric in (b)–(d) is the SW-frame error, max over μt ∈ [0,3] and the initial states. Dotted guides are ∝ μ and ∝ μ².*

## C7c.6 Energy classes from dressed energies

**Mass basis makes this clean.**
- The one-body H_kin per momentum is |z| + U M̃² U†/(2|z|). Its eigenvectors are the PMNS columns for every z, so H_kin is diagonal in |i, z⟩ with e(i,z) = |z| + (m_i² − m2_shift)/(2|z|).
- Π_sym is U(3) invariant, so the Fock-sector matrix of H_νν is the same in the mass basis as in the flavor basis. This is checked to 4e-15 (`test_mass_basis_sector`).
- Π_sym conserves the unordered mass content {i,j} of a pair, so H_νν is block diagonal in (Z, {i,j}).

**Definition.** Within each (Z, {i,j}) block, gap-cluster the dressed pair energies e(i,z1) + e(j,z2) of the ordered states (z1 i, z2 j) with ΔE_tol (`pair_class_table(classes='dressed')`). Hops are kept iff they stay inside one class.
- With `classes='free'` the same code reproduces `nbody.sector_H(dE_tol)` exactly, and C7c's dressed-denominator H_eff to 1e-14 (`test_free_classes_reproduce_heff2`).

**The first-order term is still rank one, per (Z, {i,j}, c).**
- P_c H_νν P_c = 2μλ |w_c⟩⟨w_c|, with w_c(z1 a, z2 b) ∝ f*(z1,z2)·[(a,b) ∈ {(i,j),(j,i)}]·1_c. This is a diagonal projector applied to a rank-one block.
- The census confirms rank 1 for every term, on the product space and on the antisymmetric subspace.
- **New: w_c can be entangled between momentum and mass order.** For i ≠ j, the states (z1 i, z2 j) and (z1 j, z2 i) differ in energy by (m_i² − m_j²)(1/2|z1| − 1/2|z2|). When a class contains only one of the two, w_c has Schmidt rank 2.
- Consequence: the forward flavor-exchange hop (z1 i, z2 j) → (z1 j, z2 i) is *out* of the model space at small ΔE_tol. It is then treated perturbatively, which is only correct when μ ≪ the mass splitting.

Census on 11 modes (`structure.json: census`). A "term" is one rank-one (Z, {i,j}, c) projector; the free-class count is the number of non-null (Z, c) of C4.

| ΔE_tol | dressed terms | free terms | Schmidt 2 (entangled) | fwd exchange out / 300 | non-forward terms | min out denom, free classes | min out denom, dressed classes |
|---|---|---|---|---|---|---|---|
| 0 | 408 | 48 | 240 | 252 | 18 | 0.0014 | 0.0014 |
| 0.01 | 398 | 48 | 222 | 236 | 20 | 0.0014 | **0.0101** |
| 0.05 | 340 | 48 | 112 | 120 | 20 | 0.0014 | 0.051 |
| 0.1 | 305 | 48 | 60 | 64 | 29 | 0.0014 | 0.103 |
| 0.3 | 236 | 40 | 4 | 4 | 79 | 0.131 | **0.323** |
| 1 | 186 | 32 | 0 | 0 | 102 | 0.960 | 1.09 |

- Free-class denominators here are the H_kin eigenvalue differences of the C7c "dressed" scheme.
- **The near resonance disappears for any dressed ΔE_tol > 0.0014.** With dressed classes, out hops have denominator ≥ ΔE_tol by construction.
  - At exactly ΔE_tol = 0 it does not disappear: the 0.0014 pair is not degenerate, so it stays out with a 0.0014 denominator.
  - With free classes the near resonance survives up to ΔE_tol ≈ 0.18.
- **What it means for the C5 W / phase / W† circuit.**
  - Rotate each flavor qutrit to the mass basis (one fixed single-qutrit U† per register). H_kin then becomes diagonal, which also simplifies the kinetic step.
  - Unentangled terms (Schmidt 1): W on momentum, multiplexed on the mass multiset. The flavor stage becomes a phase on |s_ij⟩ per multiset (a diagonal on the "fit" frame flag × multiset label), not one Π_sym phase.
  - Entangled terms (Schmidt 2): W must prepare a joint momentum ⊗ mass-order state. That means one extra two-valued index per amplitude (support ×2 for i ≠ j).
  - Term count: 5.9× (0.3) to 8.5× (0) the free count, and 5.8× at ΔE_tol = 1.
  - At ΔE_tol ≥ 0.3 almost nothing is entangled (4 of 236 terms; 0 at 1). There the cost is the multiset multiplexing, not entanglement.
  - Not built.

**μ-scaling with dressed classes** (C7c.4 redone; SW-frame error, μt ∈ [0,3]; slopes over μ = 0.001–0.01; `dynamics_*.json`). B1/B2 = first/second order; f/d = free/dressed classes. All use H_kin denominators.

| case | ΔE_tol | B1f | B2f | B1d | B2d | B2d at μ=0.001 (B2f) |
|---|---|---|---|---|---|---|
| N=2 (3,−1) | 0 | 0.96 | 1.95 | 0.96 | 1.97 | 2.3e-4 (2.2e-4) |
| N=2 (3,−1) | 0.3 | 0.93 | 1.94 | 0.93 | 1.94 | 4.4e-5 (4.4e-5) |
| N=3 (4,0) | 0 | 0.99 | 1.27 | 0.98 | 1.38 | 1.0e-2 (1.0e-2) |
| N=3 (4,0) | 0.01 | 0.99 | 1.27 | 0.98 | **2.33** | **1.2e-3** (1.0e-2) |
| N=3 (4,0) | 0.3 | 0.98 | 2.00 | 0.98 | 2.00 | 4.1e-4 (4.1e-4) |
| N=3 (4,0) | 1 | 0.99 | 1.66 | 0.98 | **2.03** | 3.6e-4 (9.2e-4) |
| N=3 (4,−1) | 0 | 0.95 | 0.64 | 0.83 | 0.90 | 6.4e-2 (6.3e-2) |
| N=3 (4,−1) | 0.01 | 0.95 | 0.64 | 0.83 | **2.11** | **3.4e-3** (6.3e-2) |
| N=3 (4,−1) | 0.3 | 1.00 | 2.08 | 1.00 | 2.08 | 3.1e-4 (3.1e-4) |

- **Dressed ΔE_tol = 0.01 cures the near resonance.** The slope goes 0.64 → 2.11 and the error is 19× smaller at μ = 0.001 in (4,−1); in (4,0) the slope goes 1.27 → 2.33. The price is a small expansion window: with denominators ~0.01, second order beats first only for μ ≲ 0.005–0.01 (panel b).
- **At 0.3 the two class choices give identical errors.** In these sectors the 0.13 hop of the free classes does not limit accuracy.
- **At ΔE_tol = 1 (N=3, (4,0)) the dressed classes fix the slope (1.66 → 2.03, 2.6× smaller at μ = 0.001).** Free classes there chain levels whose dressed energies spread past the class gap.
- **First order with dressed classes at ΔE_tol ≤ 0.01 is worse than free (B1d 1.0e-1 against B1f 6.9e-2 in (4,0)).** It drops the forward flavor exchange between |z1| ≠ |z2|, which second order restores only perturbatively.
  - The raw flavor-number error |ΔN| of B2d stays ∝ μ there, because of the O(μ/Δ) admixture of the SW frame.
- **Recommendation:**
  - Use dressed classes, with ΔE_tol above the smallest dressed gap (> 0.0014 here) and in practice ≥ the mass splittings δm²/(2|z|) (≈ 0.25–0.5 here).
  - Then forward exchange stays in, the term count is ~6× the free one, and almost all terms are unentangled.

## C7c.7 Three-body term as a circuit

**Momentum structure** (free classes and denominators as in C7c.1, p = (01), q = (12); `threebody`):
- X = G̃_01 G^out_12 acts on all three momentum registers and all three flavor registers (flavor Π_01Π_12, which contains the 3-cycle).
- One term per (Z_a of pair 01, Z_b of pair 12): **159 nonzero terms** at ΔE_tol = 0 and 0.3, **19** at 1.
  - Momentum ranks are 1–8 (histogram at 0/0.3: {1:32, 2:28, 3:42, 4:36, 5:4, 6:14, 8:3}).
  - Supports are up to 48 three-particle momentum states.
  - Not rank one, so there is no single W/phase/W† per term.
- **Key structure:**
  - Per pair block, s and v^out lie in the span of the block's **shell vectors** (exact-degeneracy classes, ΔE_tol = 0). With free classes and denominators, G̃^Z = Σ_{s≠s′} √(λ_sλ_s′)/(E_s − E_s′) |f̂_s⟩⟨f̂_s′| over shells in different classes.
  - With dressed classes and dressed denominators the same holds per (Z, {i,j}) with dressed shells (residual ≤ 6e-14, `test_dressed_generator_in_shell_span`).
  - Mixed free classes with dressed denominators break it (residual up to 67).
  - Block counts: 13 free blocks with 2–4 shells; 114 / 74 / 24 dressed blocks with 2–7 shells at ΔE_tol = 0 / 0.3 / 1.
  - Hence **e^{δ s_p} = W_sh (1 ⊕ e^{δK}) W_sh†**: W_sh is the shell W (C5's (B), ΔE_tol = 0 W) and K is an n_sh × n_sh anti-Hermitian matrix on the shell reference codes, controlled on the flavor-symmetric flag. The same holds for e^{−iδ v^out_q} and for the first-order term.
  - Checked on the largest dressed block, Z=(3,−1), {0,1}: 7 shells, rank s = 6, error 2e-16 (`circuit`).

**Proposed pattern: the group commutator of pair stages.**

e^{δS} e^{−iδV₂} e^{−δS} e^{iδV₂} = exp(−iτ ½[S,V₂] + O(δ³)), with τ = 2δ²,

where e^{δS} ≈ Π_p e^{δ s_p} and e^{−iδV₂} ≈ Π_q e^{−iδ v_q}.
- It produces the two-body and the three-body (3-cycle included) parts of H2 together, from pair circuits only. **No separate 3-cycle circuit is needed.**
- Verified on the N=3 sector (4,0), dressed, ΔE_tol = 0.3, μ = 0.05, first quantized with labelled registers (product space 1539 states, `gc`):
  - Σ_p s_p and Σ_q v_q reproduce the Fock S and V₂ to 7e-16.

  | δ | τ | ‖U_gc − e^{−iτH2}‖ on the physical space | leakage out of the antisymmetric space (pair-ordered) | ‖H2‖τ |
  |---|---|---|---|---|
  | 0.4 | 0.32 | 8.0e-3 | 1.5e-3 | 4.1e-2 |
  | 0.2 | 0.08 | 1.0e-3 | 1.8e-4 | 1.0e-2 |
  | 0.1 | 0.02 | 1.3e-4 | 2.3e-5 | 2.5e-3 |
  | 0.05 | 0.005 | 1.6e-5 | 2.9e-6 | 6.4e-4 |

  - Error and leakage are ∝ δ³, so the relative error is ≈ 0.35√τ at μ = 0.05 (≈ 7μ√τ). This is an O(μ³√τ) effective term, beyond second order.
  - A balanced 5-factor commutator formula would give O(δ⁴); not done.

**Cost per Trotter step, N=3 (estimate, not built):**
- Stages:
  - first order: 3 pair stages;
  - group commutator: 4 × 3 = 12 pair stages. Ordering A = (01,02,12), B = (12,02,01) puts two same-pair stages next to each other, which share one W_sh sandwich, so 10 W_sh sandwiches. The first-order stage of a pair can join a neighbouring sandwich too.
  - Each sandwich is W_sh, an inner n_sh-level unitary multiplexed on Z and flavor flag (Σ n_sh(n_sh−1)/2 Givens), then W_sh†.
- **Free shells** (C7c.1 scheme, the C5 B0 W):
  - W + W† ≈ 0.9k SUM (mux-layered) and 41 inner Givens per stage at about 20 SUM each (C5's 15–24 SUM per amplitude);
  - ≈ 10 × 0.9k + 12 × 0.8k ≈ **19k SUM per step**, against 3 × 1.4k = 4.3k for first order (C5 (B), ΔE_tol = 0).
- **Dressed shells** (the accurate scheme):
  - the W support is ~9× larger (each momentum pair carries 9 ordered mass labels), and there are 459 inner Givens at 0.3 (49 at 1);
  - roughly an order of magnitude more, **~0.1–0.2M SUM per step at ΔE_tol = 0.3**. This is a crude upper estimate; the dressed W is not built.
- **Direct alternative:** 6 ordered (p,q) × 159 momentum terms of rank up to 8, each × an S3 flavor operator. This is clearly worse than the group commutator.
- **Scaling:** the group commutator costs 4·N(N−1)/2 pair stages, so the three-body part needs no N³ term list.

**Cheaper controlled SWAP and the 3-cycle circuit (`circuit`, `test_cswap_lin_and_cycle_circuit`).**
- L: |x,y⟩ → |y−x, x+y⟩ costs 2 SUM. Since SWAP = L† (X12 ⊗ 1) L, **C_v(SWAP) = L† C_v(X12) L = 7 SUM** (was 12), for any set of control values.
- C^m controlled on the ancilla: C_{m=2}(P01), C_{m≠0}(P12), C_{m=1}(P01), i.e. 3 controlled SWAPs = **21 SUM** (was 46).
- Full exp(−iθ(a(C+C†) + b·i(C−C†))): **38 SUM, depth 38** after peephole (was 90). Max error 2.8e-15 over 20 random (a,b,θ); the ancilla returns to |0⟩.
- **FT (Clifford+T), exact:**
  - C_v(X12) = X-conjugated BCRS C_0(S01), **15 T**. Two control values use X12 · C_u(X12), also 15 T.
  - Controlled C^m: **45 T**, exact.
  - Full circuit: **90 T** (T-depth 90), and the **one angle-dependent two-angle diagonal on the ancilla** is the only non-Clifford+T gate. Error 1.3e-14.
  - The previous native version had 80 ζ9-class gates.
- Only needed if the three-body flavor part is done directly; the group commutator avoids it.

## C7c.8 N=4 dynamics (Z=(6,0), dim 1776, ΔE_tol = 0.3)

The modes are (1,−1), (1,0), (1,1), (3,0), with states e e e e, e e e μ and e μ e μ.

| μ | B1f | B2f | B1d | B2d |
|---|---|---|---|---|
| 0.001 | 7.4e-2 | 2.3e-4 | 7.4e-2 | 2.3e-4 |
| 0.002 | 1.5e-1 | 9.1e-4 | 1.5e-1 | 9.1e-4 |
| 0.005 | 3.7e-1 | 5.9e-3 | 3.7e-1 | 5.9e-3 |
| 0.01 | 7.1e-1 | 2.5e-2 | 7.1e-1 | 2.5e-2 |
| 0.02 | 1.3 | 1.1e-1 | 1.3 | 1.1e-1 |
| 0.05 | 1.9 | 0.76 | 1.9 | 0.84 |
| **slope** (0.001–0.01) | 0.98 | 2.04 | 0.98 | 2.05 |

- The SW-frame error over μt ∈ [0,3] scales as μ (first order) and μ² (second order), exactly as at N=2 and N=3. At μ = 0.001 second order is 320× smaller.
- |ΔN_α| behaves the same way: 4.0e-3 against 3.8e-5 at μ = 0.001, slopes 1.05 / 1.87.
- Second order helps up to μ ≈ 0.02 (0.11 against 1.3). At 0.05 both orders are O(1).
- Free and dressed classes coincide here at 0.3 (min denominators 0.13 against 0.32 do not matter for these states).

## Conclusions

- **Dressed classes:** the first-order term is rank one per (Z, {i,j}, class), in the mass basis where H_kin is diagonal.
  - The new feature is momentum–mass entanglement of the class vector for i ≠ j at small ΔE_tol (240 of 408 terms at 0, 4 of 236 at 0.3). It reflects the forward flavor exchange being integrated out.
  - The near resonance (0.0014) is gone for any dressed ΔE_tol > 0.0014.
  - Second-order convergence (slope ≈ 2) is recovered in every tested sector at ΔE_tol ∈ {0.01, 0.3, 1}, including (4,−1), and (4,0) at 1, where free classes gave slope 1.66.
- **Three-body term:** best built as a group commutator of pair stages. Each stage is a shell-W sandwich around a small multiplexed unitary; no 3-cycle circuit is needed. This is verified on N=3 to O(δ³).
  - The 3-cycle circuit itself drops to 38 SUM, or 90 T + 1 rotation.
- **N=4:** second order improves on first by 320× at μ = 0.001, with slope 2.05; it is useful for μ ≲ 0.02.

## Open
- Build the dressed (momentum ⊗ mass-order) W and the multiplexed n_sh-level inner unitary, and count them; the step costs above are estimates.
- Try a balanced group commutator (O(δ⁴)), and symmetrize the pair ordering to cut leakage.
- An end-to-end Trotterized evolution (first-order steps + group commutator) against (A) at N=3.
- A lower-T controlled X12 (with ancillas) than BCRS's 15 T.
