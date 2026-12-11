# C7c: second-order term of H_eff (notes eq:Heff)

Code:
- `qnu/heff2.py`: sector H_eff to first and second order (pair or total-energy model space, free or mass-dressed denominators), the first-quantized pair generator, the linked-cluster decomposition, the closed two-body form, and the three-body flavor circuit.
- tests: `tests/test_heff2.py` (10 tests, < 1 s).

Scripts (from the `qnu-circuits` root):
- `structure.py [linked3] [linked4] [closed] [s3] [census] [cross]`: writes `structure.json` and takes about 25 s. The `linked4` section (N=4 sector of dim 1776) peaks at 1.3 GB, so wrap it in the shared `flock`.
- `dynamics.py`: writes `dynamics.json` and takes about 45 s.
- `plot.py`: writes `c7c_heff2.png/.pdf`.
- `circuit.py`: C7c.5, writes `circuit.json`.

Setup: 11-mode grid `grid.modes(3, True)`, `Params(mu, dm21=0.3, dm31=1.0)` with the other angles at their defaults. Energies are in units of 2π/L. Structure numbers are at μ = 1, so the second-order matrix elements are in units of μ².

![C7c](c7c_heff2.png)

## C7c.1 Operator content

**Splitting.** We take H_0 = Σ_i |z_i| and V = H_mass + H_νν. The model space splits V = V_1 (in) + V_2 (out). The Schrieffer–Wolff generator is S_aC = (V_2)_aC/(E_a − E_C), which satisfies [S, H_0] = −V_2 and S† = −S. Then

e^S H e^−S = H_0 + V_1 + ½[S, V_2] + [S, V_1] + O(V³),

and the matrix elements of ½[S, V_2] are exactly the second-order term of eq:Heff, ½ Σ_C (1/(E_a−E_C) + 1/(E_b−E_C)) V_aC V_Cb. We keep it only between states in the same total-energy class (the secular part). [S, V_1] and the non-secular part change the dynamics only at O(V³).

**Pair model space (the notes' (B)).** A hop of pair (ij) is "out" iff it changes the pair's energy class in its Z_ij block. Spectators cancel in E_a − E_C, so the generator is a sum over pairs, S = Σ_p s_p, where s_p = v_p^out/ΔE_pair is a two-body operator. Hence

½[S, V_2] = ½ Σ_p [s_p, v_p] (same pair, two-body) + ½ Σ_{p≠q, |p∩q|=1} [s_p, v_q] (shared neutrino, three-body) + ½ Σ_{p∩q=∅} [s_p, v_q] (disconnected, = 0).

- **Disconnected pieces cancel (linked cluster).** s_p and v_q act on different particles, so their commutator vanishes. In the sum of eq:Heff these are the paths in which two disjoint pairs hop. The path weighted by 1/(E_a−E_C) cancels the path weighted by 1/(E_b−E_C) taken in the other order. Fock-sector check (`structure.json: linked`):

  | sector | ΔE_tol | ‖H2 − two − three‖_max | disc. paths, one-sided | H2 between states differing in 4 orbitals |
  |---|---|---|---|---|
  | N=3, (4,0) | 0 / 0.3 / 1 | 4e-14 / 3e-14 / 1e-14 | – | – |
  | N=4, (6,0) | 0 | 8e-13 (of 158) | 69 | 3e-13 |
  | N=4, (6,0) | 0.3 | 6e-14 | 30 | 4e-14 |
  | N=4, (6,0) | 1 | 6e-14 | 30 | 4e-14 |

  The N=2 sector (3,−1) also matches (residual ≤ 1e-14).
- **The total-energy model space breaks this.** Its H2 between states differing in 4 orbitals is **6.4** (ΔE_tol = 0.3) and **10.2** (ΔE_tol = 1) at N=4. The disconnected pieces survive because whether a hop counts as "out" depends on the spectators.
- **Two-body same-pair piece, closed form.** For each (Z, class c), with u = f* and κ_c(E) = Σ_{C∈Z, C∉c} |f_C|²/(E − E_C):

  h2 = (2μ)²/2 · (D_c u_c u_c† + u_c u_c† D_c) ⊗ Π_sym,  D_c = diag κ_c(E_a).

  - Π_sym² = Π_sym, so the flavor part is unchanged.
  - The momentum part has **rank ≤ 2** per class. Over the classes of the 11-mode grid the rank counts are {0: 9, 1: 18, 2: 8} at 0.3 and {0: 13, 1: 34} at 0.
  - **A degenerate class (width 0, e.g. every class at ΔE_tol = 0) gives rank 1.** It is a pure renormalisation of the first-order projector, 2μλ_c → 2μλ_c(1 + 2μκ_c), so it runs on the same pair circuit with a shifted angle.
  - This matches the secular part of ½[s, v] to ≤ 7e-15 (`closed`).
- **Three-body piece.** For p = (01), q = (12), ½[s_p, v_q] contains (2μ)²/2 (G̃_01 G_12 ⊗ Π_01Π_12 − G_12 G̃_01 ⊗ Π_12Π_01). Expanding the flavor parts,

  Π_01Π_12 = (1 + P_01 + P_12 + C)/4,  C = P_01P_12 = the 3-cycle.

  The 3-cycle is the only genuinely three-qutrit flavor operator in the S3 algebra. Decomposing the first-quantized h3 over the six flavor permutations (residual ≤ 8e-15) gives these coefficient norms at Z=(4,0):

  | ΔE_tol | 1 | each P_ij | C, C² |
  |---|---|---|---|
  | 0 | 39.1 | 32.7 | 29.3 |
  | 0.3 | 15.6 | 13.2 | 12.0 |
  | 1 | 6.2 | 5.1 | 4.4 |

  The 3-cycle part is as large as the pairwise part.

## C7c.2 Vacuum-mixing cross terms

- **In powers of V, they do not enter at second order.** H_mass is diagonal in momentum, so it commutes with H_0 and with every class projector. It is therefore always in V_1, and V_mass,aC V_νν,Cb with C out of the model space vanishes identically. Tests: `test_generators_and_mass_term`, `test_n2_pair_equals_total`.
- **In powers of μ, they do enter at O(μ²), the same order as the term kept.** H_mass is O(μ⁰), so:
  - [S, H_mass] is an O(μ·δm/Δ) off-diagonal term in the SW frame;
  - V_out H_mass V_out/Δ² is an O(μ² δm/Δ²) term in H_eff.

  The suppression is only δm/(2|z|Δ), which is O(1) here: ‖H_mass‖ = 0.72 (N=2) and 1.08 (N=3), against gaps of 0.18–0.41. With free denominators the second-order H2 is off by 30–60% in norm (`cross`):

  | sector | ΔE_tol | ‖H2 free‖ | ‖H2 dressed‖ | ‖difference‖ | min dressed denominator |
  |---|---|---|---|---|---|
  | N=2, (3,−1) | 0 | 75.5 | 116.3 | 52.1 | 0.032 |
  | N=2, (3,−1) | 0.3 | 13.2 | 15.3 | 2.1 | 0.65 |
  | N=3, (4,0) | 0 | 114.7 | 165.4 | 67.4 | **0.0014** |
  | N=3, (4,0) | 0.3 | 44.1 | 50.1 | 15.9 | 0.13 |

- **Fix: put H_mass into H_0** (`denominators='dressed'`). The denominators then become differences of H_kin eigenvalues, still pair local, and this resums all the cross terms. Numerically, only this version shows true second-order convergence (C7c.4).
- **Caveat: the mass term can close a |z| gap.** At ΔE_tol = 0, states whose free energies differ by 0.178 come within **0.0014** of each other once dressed (N=3; e.g. (1,0)(1,1)(2,−2) ↔ (1,−1)(2,−1)(1,1)), with coupling 0.17μ. These hops are near-resonant for any μ ≳ 10⁻⁴, and perturbation theory in either form fails for states that couple to them (panel d, dashed). At ΔE_tol = 0.3 the levels are merged into one class and the smallest dressed denominator is 0.13.
  - **Recommendation:** build the classes from the dressed (H_kin) energies, or require ΔE_tol ≳ max δm/(2|z|).

## C7c.3 Pair-energy vs total-energy model space

- **Definitions on the grid:**
  - *pair*: a hop of pair (ij) is kept iff |z_i|+|z_j| before and after lie in the same gap class of block Z_ij. This is `nbody.sector_H(dE_tol=…)`, the (B) of the notes.
  - *total*: gap classes of Σ_i |z_i| over the N-body sector; keep P_c V P_c.
- **Relations (proved, and checked over all 67 N=3 sectors):**
  - The two coincide at N=2.
  - Pair-kept ⊂ total-kept: the gaps inside a pair class reappear, shifted by the spectator energy, in the denser total spectrum.
  - They are identical at ΔE_tol = 0, where both keep exactly the hops with ΔE_pair = 0.
- **Where they differ (N=3, 11 modes; nonzero off-diagonal Fock matrix elements, `census`):**

  | ΔE_tol | sectors that differ | kept / bare, pair | kept / bare, total | sectors where total = one class | max total-class width |
  |---|---|---|---|---|---|
  | 0, 0.1 | 0 / 67 | 0.26 | 0.26 | 0 | 0.06 |
  | 0.2 | 1 | 0.39 | 0.39 | 0 | 0.36 |
  | 0.3 | 12 | 0.43 | 0.49 | 4 | 0.76 |
  | 0.5 | 14 | 0.57 | 0.76 | 22 | 2.06 |
  | 1.0 | 17 | 0.83 | 0.94 | 31 | 2.47 |

  - The smallest total-energy gap at N=3 is 0.051, against 0.178 for pair energies, so total classes chain sooner.
  - At ΔE_tol = 1 the total space is the whole sector in 31 of 67 sectors; the sector Z=(4,0) is one of them, so there T1 = (A) exactly.
  - The 12 sectors that differ at 0.3 are Z = (4,±1), (4,±3), (5,±1), (5,±3), (6,±1), (6,±3).
- **Structure.** The total space is not pair local:
  - its first-order term depends on the spectators, so there is no rank-one projector per (Z, c);
  - its second order has disconnected pieces (C7c.1).
- **Accuracy (sector (4,−1), ΔE_tol = 0.3, `dynamics.json: N3b`):**
  - At second order the two are indistinguishable: in the SW frame with μt ∈ [0,3], dressed, the error is 3.1e-4 / 1.3e-3 / 8.5e-3 for pair and 3.1e-4 / 1.3e-3 / 8.4e-3 for total, at μ = 0.001 / 0.002 / 0.005.
  - The total space only looks better at first order in the model-space-projected error (2.2e-4 against 2.3e-3 at μ = 0.001, t ≤ 6). The reason is that some pair-"out" hops land inside the same total class.
- **Conclusion: keep the pair model space.** It is two-body, rank one per class, and has a linked second order. The total space costs locality and gains no accuracy at O(μ²).

## C7c.4 Dynamics: (A) vs first-order (B) vs second-order H_eff

**Cases.** Sector (3,−1) at N=2 (states e e and e μ on (1,0), (2,−1)) and sector (4,0) at N=3 (the L1f states). Sector (3,−1) has 4 / 2 / 1 classes at ΔE_tol = 0 / 0.3 / 1. Sector (3,0) at N=3 does not distinguish the windows (H2 is identical at all three ΔE_tol).

**Metrics.** Each is the max over t and the states:
- the state error, raw;
- the error projected on the model space (P = total class of the initial state);
- the error in the SW frame, ‖ψ_A − e^−S e^−iH_eff t e^S ψ_0‖, which removes the O(μ/Δ) admixture that any effective Hamiltonian misses;
- |ΔN_α|;
- |ΔL| for the Loschmidt echo.

**Fitted slopes** of log error against log μ, for μ = 0.001–0.01:

| | window | 1st order (B) | 2nd, free | 2nd, dressed |
|---|---|---|---|---|
| error in SW frame | μt ∈ [0,3] | **1.0** | 0.9–1.0 | **1.9–2.0** (N=3, ΔE_tol = 0: 1.3, near resonance) |
| error in model space | μt ∈ [0,3] | 1.0 | 0.9 | 1.9–2.0 |
| \|ΔN_α\| | μt ∈ [0,3] | 0.9–1.0 | 0.9–1.1 | 1.8–2.0 |
| error in model space | t ∈ [0,6] | 2.0 | 2.0 | 2.0 |
| error in SW frame | t ∈ [0,6] | 1.0–1.4 | 1.0 | 2.0 |

These hold for N=2 at ΔE_tol = 0 and 0.3, and N=3 (4,0) at ΔE_tol = 0 and 0.3. In the fixed window t ∈ [0,6] the error is dominated by its non-growing floor, so the orders do not separate there.

**What the slopes mean:**
- **First order:** the phase error grows like μ²t/Δ. That is ∝ μ at fixed μt, as expected.
- **Second order, dressed:** the error is ∝ μ² at fixed μt, i.e. ~μ³t, as expected. At μ = 0.001 it is 7–170× smaller than first order (7× in N=3 at ΔE_tol = 0, about 170× at ΔE_tol = 0.3).
- **Second order, free denominators:** still ∝ μ, only with a 2–20× smaller coefficient. The missing O(μ²·δm) cross terms of C7c.2 set the leading error.

Errors in the SW frame, μt ∈ [0,3], ΔE_tol = 0.3:

| μ | N=2: 1st | N=2: 2nd free | N=2: 2nd dressed | N=3: 1st | N=3: 2nd free | N=3: 2nd dressed |
|---|---|---|---|---|---|---|
| 0.001 | 7.4e-3 | 3.7e-4 | 4.4e-5 | 7.2e-2 | 4.0e-3 | 4.1e-4 |
| 0.002 | 1.5e-2 | 7.0e-4 | 1.7e-4 | 1.4e-1 | 7.5e-3 | 1.7e-3 |
| 0.005 | 3.4e-2 | 1.6e-3 | 1.0e-3 | 3.5e-1 | 1.6e-2 | 1.0e-2 |
| 0.01 | 6.2e-2 | 3.5e-3 | 3.8e-3 | 6.9e-1 | 3.1e-2 | 4.2e-2 |
| 0.05 | 2.5e-1 | 7.9e-2 | 8.7e-2 | 1.9 | 7.7e-1 | 9.3e-1 |
| 0.3 | 0.74 | 0.94 | 0.95 | 1.9 | 1.9 | 1.9 |

**Large μ: perturbation theory breaks down.**
- The second order beats the first only up to μ ≈ 0.05 (N=2) and μ ≈ 0.02 (N=3).
- At μ = 0.2–0.3 the second order is *worse*. For N=2 at t ≤ 6, the model-space error is 0.70 / 1.0 at second order against 0.47 / 0.68 at first order.
- The expansion parameter is 2μλ/Δ with Δ ≈ 0.2–0.4. At the L1f value μ = 0.3 it is above 1, so neither order is controlled there.

**Other results:**
- ΔE_tol = 1, N=2, sector (3,−1): one class, so (B) = (A) and all errors are 0.
- ΔE_tol = 1, N=3, sector (4,0): the model space is the whole sector, so the projected error equals the raw error with its O(μ) floor. In the SW frame the dressed second order fits slope 1.7.
- At ΔE_tol = 0 the near resonance of C7c.2 appears in some states. In N=3 sector (4,−1), the dressed second order does not converge (SW-frame error 0.06 → 0.10 → 0.19 for μ = 0.001 → 0.005), while at ΔE_tol = 0.3 it does (3e-4 → 8.5e-3, slope 2.1); see panel d.

## C7c.5 Three-body flavor circuit

**Target.** U = exp(−iθ(a(C + C†) + b·i(C − C†))) = Σ_k e^{−iφ_k} Π_k, where C|x0 x1 x2⟩ = |x2 x0 x1⟩, Π_k projects on C = ω^k, and φ_k = θ(2a cos(2πk/3) − 2b sin(2πk/3)).

**Circuit** (one ancilla; exact phase estimation, since C³ = 1):
1. F on the ancilla.
2. C^m controlled on the ancilla value m: C^m = C_{m=1}(P_01) C_{m≠0}(P_12) C_{m=2}(P_01), i.e. 4 controlled qutrit SWAPs.
3. F† on the ancilla, which now holds k.
4. The phase diag(e^{−iφ_k}) on the ancilla.
5. Undo steps 1–3.

**Check against expm on the 27-dim register** (20 random (a, b, θ)): max error 3.4e-15, ancilla leak 1.2e-15 (`circuit.json`, `test_three_body_flavor_circuit`).

**Near-term cost: 90 SUM, depth 90.**
- Each controlled SWAP costs 12 SUM: SWAP = SUM†·B·SUM with B|a,b⟩ = |b−a, b⟩, and C_v(B) = C_v(X12) followed by the multiplexed shift a += b·[c=v].
- The controlled C^m costs 46 SUM.
- Nothing is optimised yet. Obvious savings: merge the two halves around the phase, and use a cheaper controlled SWAP.

**Fault tolerant:**
- The only angle-dependent gate is **one single-qutrit diagonal on the ancilla (two angles)**. Controlling the term on a momentum reference (as for the pair term) therefore only controls that one diagonal.
- Everything else is a classical permutation (8 controlled SWAPs). The native decomposition used here has Z[ζ9] phases (80 gates), so a Clifford+T count needs a Toffoli-class construction of the controlled SWAP. Not done.

## Conclusions

- **Operator content.** In the pair model space (B), the second-order term is two-body (rank ≤ 2 per (Z, class); for degenerate classes just a coupling shift 2μλ_c → 2μλ_c(1+2μκ_c)) plus three-body with one shared neutrino. Disconnected pieces cancel exactly. The three-body flavor part contains the S3 3-cycle with weight comparable to the pairwise part.
- **The literal eq:Heff (free denominators) does not achieve second-order accuracy in μ when δm/(2|z|) ~ gap.** The vacuum-mixing cross terms it drops are O(μ²δm/Δ²). Using H_kin eigenvalues in the denominators fixes this: the error then scales as μ² at fixed μt (μ³t), against μ (μ²t) at first order.
- **Pair vs total model space.** The two are equal at ΔE_tol = 0 and differ from ΔE_tol ≈ 0.2 on (12 of 67 N=3 sectors at 0.3). The total space is non-local and gains nothing at second order. Keep the pair space.
- **Classes should be built from mass-dressed energies when the mass term can close gaps.** The class gaps should come from H_kin eigenvalues or exceed the mass splittings. At ΔE_tol = 0 with dm31 = 1, dressed near-resonances (0.0014) defeat perturbation theory.
- **At μ = 0.3 neither order is controlled.** The second order helps only for μ ≲ 0.02–0.05.

## Open

- A dressed-energy class definition (and its rank-one structure).
- A circuit for the full three-body term (momentum × flavor, not just the flavor 3-cycle).
- Cheaper controlled SWAP and an FT count.
- N=4 dynamics.
