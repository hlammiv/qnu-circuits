# C3: flavor pair gate U_F = e^{−iθΠ_sym}, controlled and multiplexed

> **Referee pass (2026-12-10).** Corrections: the Turro phase to restore is e^{+2iJt/3}. The FT controlled/multiplexed gates need, besides the one rotation, two fixed B12 reflections that are not exact either (≈2× the synthesis bound). The square-sum node uses the C'(X) squaring gate of BCRS Sec. 5.1 (also van de Wetering–Yeh 2204.13681); only the tree is ours. Yeh–van de Wetering's O(k^3.585) is a T-count for any multiple-controlled Clifford+T unitary, ancilla-free. The multiplexed FT gate uses L+2n+1 ancillas with the 2n reference trits. 624 log3(1/ε) is our product of Bocharov et al. Lemma 20 (conditional) and the 39-T R of Glaudell et al. (borrowed ancilla).

Code: `qnu/flavor.py`. Tests: `tests/test_flavor.py`, 69 tests; one of them, the largest anc_ft multiplexer (23 s), is marked `slow`. Cost tables: `analysis/c3/c3_counts.py`, with output in `c3_counts.out`. Minimality search: `analysis/c3/min_sum_search.py`, with output in `min_sum_search.out`. Notes snippet: `c3_notes_snippet.tex`.

Every circuit below is checked exactly against its target, global phase included:
- **Dense** up to 7 qutrits.
- **Larger registers**, column by column with a sparse basis-state simulator (`flavor.apply_sparse`). Ancillas must come back to |0⟩: the leaked norm is asserted to be 0.
- **k = 4** controls: all 729 columns are checked.
- **k = 6** controls (12–14 qutrits): the reference pattern, all 12 one-trit deviations and 6 random patterns, each with all 9 flavor inputs.

Cost models are those of `qnu/resources.py` (see `analysis/c1a/RESOURCES.md`):
- **Near-term:** SUM-type entanglers and their ASAP depth. Single-qutrit gates are free but counted.
- **Fault tolerant:** qutrit Clifford+T, with T = diag(1, ζ, ζ⁸), ζ = e^{2πi/9}. BCRS P9 has T-count 1.

## Construction (C3.0, C3a)

The identities come from primer E1–E3:
- V = SUM_{a→b} SUM_{b→a} maps |x, y⟩ → |x+y, x−y⟩, and V SWAP V† = 1⊗X12.
- e^{−iθΠ_sym} = V†[1⊗G(θ)]V, with G = Ph(−θ, −θ/2, −θ/2) R^{(12)}(θ) = e^{−iθ(1+X12)/2}.

One step is new here. G has eigenvalue e^{−iθ} on span{|0⟩, |+⟩} and 1 on |−⟩, with |±⟩ = (|1⟩ ± |2⟩)/√2. So

  **G = B12 · diag(e^{−iθ}, e^{−iθ}, 1) · B12†**, where B12 is the Hadamard on levels {1, 2}.

B12 is real, symmetric and an involution. It is a two-level Householder reflection.

Every controlled or multiplexed version therefore has the form

  V† (1⊗B12) · D · (1⊗B12†) V,  D = exp(−i θ(x) [x ∈ control set] [t ∈ {0, 1}]),

where D is diagonal on (control/label register, flavor target t). V and B12 are never controlled. This is the C3b.2 form of the notes; C3b.1 is the special case of one control pattern.

## Two-metric cost table (θ generic; from `c3_counts.out`)

Column key:
- **rot**: arbitrary-angle single-qutrit diagonals, which need approximate synthesis.
- **fixed**: non-diagonal single-qutrit gates that are not exactly Clifford+T. For U_F this is G(θ); otherwise it is the 2 B12.
- **T**: exact T-count, from the P9 gates of C′(X) = (t += i²) (`arith_bcrs.cprime_x_p9`, 3 SUM, 3 P9).

| circuit | SUM | SUM depth | ancillas | T | T-depth | rot | fixed |
|---|---|---|---|---|---|---|---|
| **U_F** (C3a) | **4** | 4 | 0 | 0 | 0 | 0 | 1 (G(θ)) |
| Turro et al. Fig. 1 (corrected reading, below) | 4 | 4 | 0 | 0 | 0 | 1 | 1 |
| controlled, k=1, direct (no ancilla) | **7** | 7 | 0 | 0 | 0 | 4 | 2 |
| controlled, k=1, anc_ft | 16 | 12 | 1 | **12** | 12 | **1** | 2 |
| controlled, k=4, direct | 124 | 120 | 0 | 0 | 0 | 121 | 2 |
| controlled, k=4, anc_native | **40** | 24 | 2 | (24) | | 13 | 2 |
| controlled, k=4, anc_ft | 52 | 36 | 4 | **48** | 36 | **1** | 2 |
| controlled, k=6, direct | 1096 | 1090 | 0 | 0 | 0 | 1093 | 2 |
| controlled, k=6, anc_native | **64** | 36 | 4 | (48) | | 13 | 2 |
| controlled, k=6, anc_ft | 76 | 42 | 6 | **72** | 42 | **1** | 2 |

General k (all tested for k = 1..4 and 6):

| method | SUM | ancillas | T | rot |
|---|---|---|---|---|
| direct | (3^{k+1} − 3)/2 + 4 | 0 | 0 | (3^{k+1} − 1)/2 |
| anc_native (k ≥ 2) | **12k − 8** | k − 2 | 12(k−2) | 13 |
| anc_ft | 12k + 4 | k | **12k** | **1** |

Multiplexed, with one reference control and a label register of L qutrits carrying m distinct angles (random assignment). The full table is in `c3_counts.out`.

| L | m | direct SUM | direct rot | anc_ft SUM | anc_ft T | anc_ft rot | anc_ft ancillas |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 7 | 4 | 16 | 12 | 1 | 3 |
| 1 | 2 | 16 | 13 | 64 | 60 | 2 | 3 |
| 1 | 3 | 16 | 13 | 94 | 90 | 3 | 3 |
| 2 | 1 | 7 | 4 | 16 | 12 | 1 | 4 |
| 2 | 2 | 43 | 40 | 292 | 288 | 2 | 4 |
| 2 | 5 | 43 | 40 | 394 | 390 | 5 | 4 |
| 2 | 9 | 43 | 40 | 490 | 486 | 9 | 4 |

## Design choices and findings

**C3a, near-term.**
- U_F uses 4 SUM and 1 single-qutrit gate, which is optimal or near-optimal.
- **Lower bound.** Operator Schmidt rank gives at least 2 SUMs: U_F = ((1+u)/2)·1 + ((u−1)/2)·SWAP has rank 9, and SUM has rank 3.
- **Numerics.** BFGS over all single-qutrit layers, at θ = 0.83 and θ = 2.1 (`min_sum_search.out`):
  - 2 SUMs: best infidelity 0.057 and 0.30 (30 restarts);
  - 3 SUMs: 0.038 and 0.059 (15 restarts);
  - 4 SUMs (calibration): 7e-15 and 7e-12, i.e. the optimizer finds the known circuit.
- So 3 SUMs very likely do not suffice, and 4 is minimal (numerical evidence, not a proof).

**C3a, fault tolerant.**
- **Exactness.** U_F(θ) is exactly Clifford+T, with any ancillas and any global phase, **only for θ ∈ {0, π}**, where it is 1 or −SWAP. The proof:
  - A global phase λ must lie in μ₁₈, because the antisymmetric eigenvalue λ has all Galois conjugates of modulus 1. Then (1+u)/2 ∈ Z[1/3, ζ₉] with u = e^{−iθ}, and u itself must be in μ₁₈.
  - 2 is inert in Z[ζ₉] (its order mod 9 is 6), and μ₉ injects into F₆₄, so u ≡ 1 mod 2 forces u = ±1.
  - Checked in `test_clifford_t_status`: `uf_exact_clifford_t` uses field norms; `classify_1q(G(2πj/18))` is Clifford only for j = 0 and 9.
- **The frame change.** B12 (entries 1/√2) is never exact, even with ancillas: no x ∈ Q(ζ₉) has |x|² = 1/2, since v₂ would be odd. The same parity argument shows that no exact Clifford+T circuit maps X12 to a computational-basis diagonal.
- So R^{(12)}(θ) **cannot** be written as Clifford-conjugated diagonal rotations. G is not Clifford-equivalent to a diagonal: its spectrum {1, 1, −1} relative phase is not a power of ω. The best available forms are:
  - one generic single-qutrit unitary G(θ) per uncontrolled U_F; or
  - B12 · Rz(θ) · B12: one arbitrary-angle diagonal plus two **fixed** Householder reflections.
  - The second form is what makes all controlled and multiplexed versions cost exactly **one arbitrary angle per distinct θ**.
- **Approximate-synthesis cost.** These references were checked in the arXiv PDFs; INSPIRE keys are given.
  - **No proven, explicit Clifford+T approximation constant exists.**
    - Evra–Parzanchevski (arXiv:2401.16120, Thm 4.14) give only existence: length < K log_ρ(1/ε) for Clifford+D, with ε a volume measure. Their Thm 3.8 shows that Clifford+T generates a *thin* group.
    - Prakash et al. (Prakash:2018rrp) and Kalra–Mosca–Valluri (Kalra:2023llu) give exact synthesis only.
  - **The usable chain is metaplectic.** Bocharov–Cui–Kliuchnikov–Wang (Bocharov:2016ebg, arXiv:1504.03383) give, conditional on their Conjecture 29:
    - an arbitrary single-qutrit diagonal: R-count ≤ 16 log₃(1/ε) + O(log log) (Lemma 20, n = 1); the special form diag(e^{iα}, e^{−iα}, 1) costs ≤ 8 log₃ (Cor. 16);
    - a two-level Householder reflection such as B12: ≤ 8 log₃(1/ε) (Cor. 15, as c R_{|0⟩} c† with c of R-count ≤ 4 log₃).
  - R = diag(1, 1, −1) has T-count 39 with one borrowed ancilla (Glaudell–Ross–van de Wetering–Yeh, Glaudell:2022vvu, Thm 22).
  - Hence, per arbitrary angle: **T ≲ 39 · 16 log₃(1/ε) ≈ 624 log₃(1/ε)**. Each B12 costs ≲ 312 log₃(1/ε), and U_F costs ≲ 39 · 32 log₃(1/ε).
  - These are loose, conditional upper bounds. Bocharov–Roetteler–Svore (Bocharov:2017lmy, Sec. V.F.4) state that no efficient direct Clifford+P9 synthesis is known.
  - Since B12 is fixed, its approximation is compiled once, but its T-count is paid on every use.

**Turro et al. (arXiv:2407.13914, Fig. 1 = `fig:qutrit_qc`; the uncaptioned logo float is unnumbered), checked against the LaTeX source.**
- Their gate e^{−iJt λ·λ} equals e^{8iJt/3} U_F(4Jt), using λ·λ = 2 SWAP − 2/3.
- Their circuit reproduces it (up to global phase) **only** under two conditions; the primer's reading is **confirmed**:
  - the drawn row is read as an operator product, rightmost gate first;
  - the X^{12} gate has entries cos(2Jt) and −i sin(2Jt). That is their App. B X^{12}_α at α = 4Jt, not the printed label X^{12}_{−2tJ}.
- Two printed versions fail (`test_turro_gate`): the label −2tJ under their App. definition (cos Jt, +i sin Jt), and the matrix in their main text (cos Jt, −i sin Jt). Both reading orders were tested.
- **Construction.** Theirs equals ours up to local Cliffords: in time order CX†₁₂ then CX†₂₁ is a negated V. Counts are identical (4 CX/SUM, plus Ph and X^{12}, which merge into our single G). Their circuit equals e^{−2iJt/3} times the target, so the factor e^{+2iJt/3} must be restored, which does not matter there but does for a controlled use.

**C3b.1, controlled.** Only G is controlled. Moving its global phase e^{−iθ/2} onto the control was built (`phase_on_control`, k = 1). It costs the same 7 SUM as putting the phase inside D, because the diagonal synthesis absorbs the t-independent Fourier lines; for k > 1 that phase is itself a k-qutrit pattern phase, so it belongs in D. Three constructions:
- **direct** (no ancilla): `diagonal_nq`, the general n-qutrit phase-polynomial synthesis. It has Fourier lines over Z₃ⁿ and one SUM walk per pivot wire, for (3ⁿ − 3)/2 SUM. It is exponential in k: fine for k = 1 (7 SUM), useless for k = 6 (1096).
- **Square-sum flag tree** (new). Momentum trits use all three levels, so the Gokhale et al. trick of temporarily borrowing |2⟩ is **impossible**: their Sec. 4.1 requires qubit controls. Instead:
  - y = (x₁ − v₁)² + (x₂ − v₂)² mod 3 is 0 iff both controls match, because squares are 0/1 and 1 + 1 ≠ 0. Over F₃, x² + y² is anisotropic. Each node is two C′(X): 6 SUM and 6 T, exact.
  - **anc_native**: the tree stops at 2 flags and D becomes a 3-qutrit diagonal (12 SUM). This gives **12k − 8 SUM** with k − 2 ancillas. A third node would cost 12 and save only 9.
  - **anc_ft**: the tree goes down to one flag y, then h = y² − (t+1)² goes into one more ancilla. h is 2 iff (y = 0 and t ≠ 2). D is then diag(1, 1, e^{−iθ}) on h. This gives **12k T, one arbitrary angle**, k ancillas, and Clifford+T is exact apart from that angle and the 2 B12.
  - Comparison: Yeh–van de Wetering (Yeh:2022eow) give ancilla-free |2⟩^{⊗k}-controlled Clifford+T gates in O(k^{3.585}) gates, with no constants. Our linear 12k uses k clean ancillas.
- **Physics sizes** (reference z₁ = 0 is level 0 on all 2n trits):
  - n = 2 (k = 4): 40 SUM with 2 ancillas, or 48 T + 1 rotation with 4 ancillas;
  - n = 3 (k = 6): 64 SUM, or 72 T + 1 rotation.

**C3b.2, multiplexed.**
- **Near-term.** The direct diagonal on (label, ref flag, t) costs at most (3^{L+2} − 3)/2 + 4 SUM: 16 for L = 1 and 43 for L = 2.
  - This saturates for generic assignments as soon as m ≥ 2. The SUM count follows the Fourier support of θ(z), not m.
  - m = 1 collapses to the controlled gate (7 SUM, tested).
  - For the real label (Z on 2×3 trits, L = 6) the bound is 3283 SUM: linear in the number of label values 3^L, exponential in L.
  - Fusing degenerate λ helps near-term only through a smaller class register: L′ = ⌈log₃ m⌉ gives ≤ (27m − 3)/2 + 4, plus a Z → class lookup that is not built.
- **Fault tolerant (anc_ft): exactly m arbitrary angles**, one per distinct θ after fusing (tested).
  - For each group S_j an exact indicator u_j is formed: either u = 1 − Σ_{z∈S_j}[label = z] or u = Σ_{z∉S_j}[label = z], whichever is shorter. Each [label = z] = 1 − y_z², with y_z a label flag tree.
  - Then w = u² + r² (r the reference flag) and h = w² − (t+1)².
  - T-count (one reference control): Σ_j [2 c_j (12L − 9) + 24], with c_j = min(|S_j|, 3^L − |S_j|) ≥ 1; a group covering every label (c_j = 0) costs 12. Matches every row of `c3_counts.out`. Ancillas: L − 1 + 3.
  - It is linear in the number of label values touched, and only m rotations.
- **Check against `evolution.pair_term_target`** (`test_against_pair_term_target`):
  - Setup: nine non-null 11-mode Z blocks on a 2-qutrit label, with θ_z = info['phi'] = 2μλ_Z t.
  - The target's flavor block on |f̂_Z⟩ equals exp_pi_sym(φ_Z), and on f̂_Z^⊥ it is 1.
  - Our gate's (label z, ref) block equals the same 9×9 matrix, and the off-reference block is 1.
  - That is the content of eq:pair-evolution with W = identity (W itself is C5).

## Open issues

- **Proof of 4-SUM minimality.** It is numerical only (BFGS, 15–30 restarts).
- **FT synthesis constant.** No proven Clifford+T approximation constant exists. The 39 × (metaplectic) chain is a loose, conditional upper bound. A direct Clifford+T approximation of Rz(θ) and B12 (e.g. numerically, via exact synthesis over Z[1/3, ζ₉]) would settle the real T-cost per angle.
- **Better FT multiplexer.** Options not yet tried:
  - unary iteration over labels with shared prefixes, the qutrit analogue of Babbush et al.;
  - phase-gradient or addition-based rotations, since every θ_j = 2μλ_j t shares the factor t;
  - "don't-care" labels: Z values not on the grid can take any θ, to shrink c_j or the Fourier support.
- **Ancilla counts.** anc_ft uses k ancillas for k controls. They could be traded for T-count by Bennett-style early uncompute; this is not explored.
- **Z → class lookup.** For fused near-term multiplexing it is not built; it is C7b territory.
- **Connectivity.** All counts assume all-to-all SUM connectivity.

## Drawn controlled gate check (`ctrl_check.py`)

`ctrl_check.json`: the k = 4 controlled flavor gate (`anc_native`, the notes' drawing: 40 SUM, 2 ancillas; and `anc_ft`: 52 SUM, 48 T) against `controlled_flavor_target` on all 3^6 data inputs, for 5 reference patterns v and 3 angles: max error 3.8e-15 (`anc_native`) and 7.6e-15 (`anc_ft`), leak 0.
