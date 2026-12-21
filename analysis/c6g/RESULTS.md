# C6g: permutation-symmetric block encoding + QSP vs our Trotter circuits

![c6g](c6g.png)

*(a) Block-encoding normalisation α vs N (lines, from the exact λ tables), with the exact half-range ‖H − c‖ of H on the fermionic sector (circles, 11 modes N = 2–4, 28 modes N = 2). (b) T-equivalents to t = 6 of block encoding + QSP divided by the Trotter total of `analysis/l3cd` (Clifford+D measured, phase-fixed max-over-states K, compiled census). Trotter side: (B) with C5k2, (A) with L3i2 and the C6h count-register pair layers. Solid ε = 1e-3, dashed 1e-2. μ = 0.3, dm21 = 0.3, dm31 = 1.0, ΔE_tol = 0.3 for (B).*

## Answer

- **On paper, block encoding + QSP beats our order-2 Trotter circuits in FT cost for every case and N we have (N = 2–32).** To t = 6 with Clifford+D measured pricing:
  - Trotter totals: (B) with C5k2, (A) with L3i2 and the C6h count-register pair layers (current l3cd headline).
  - ε = 1e-3: 3.6–83x cheaper on 11 modes, 9.6–350x on 28 modes.
  - ε = 1e-2: 1.15–25x cheaper on 11 modes, 3.1–110x on 28 modes.
  - The smallest gain is (B) 11 at N = 2, ε = 1e-2: 0.87x the Trotter cost.
- **N = 4 headline (ε = 1e-3, T-eq):**
  - (B) 11: 1.15e7 vs 2.27e8 (20x cheaper).
  - (A) 11: 1.74e7 vs 2.91e8 (17x).
  - (B) 28: 1.59e8 vs 6.49e9 (41x).
  - (A) 28: 5.7e8 vs 6.80e10 (120x).
- **Why it wins.** Each walk step applies one pair-term block encoding, which costs about one of our Trotter pair terms. So the comparison is the number of pair-term applications:
  - BE: Q ≈ 2αt ≈ 12 C(N,2) μλ_max.
  - Trotter: n · 2C(N,2), with n = 6√(K/ε).
  - Their ratio is ≈ μλ_max / √(K/ε). On 11 modes μλ_max = 1.6 ((B)) and 2.4 ((A)), against √(K/ε) ≈ 80 at K ≈ 7, ε = 1e-3.
  - Trotter pays for its error constant K and for ε^(-1/2). QSP pays only α, plus log(1/ε) additively.
  - The gain is largest where K is large: (A) 28 (K = 1163) and (B) 28 (K = 105).
- **Recommendation.** For FT resource estimates, adopt the block-encoding + QSP route as the headline, or at least report it next to Trotter, for both (A) and (B), on both grids, at all N and at both ε. On 11 modes, (B) BE is the cheapest option at every N (1.15e7 T-eq at N = 4; 7.5e8 at N = 32, ε = 1e-3).
  - (A) BE costs 1.3–1.7x (B) BE on 11 modes (larger λ_max), and 3.6–4.1x on 28 modes (the Z = 0 block, λ = 56).
  - **Caveat 1, the baseline.** We compare against our *order-2* Trotter. A 4th-order product formula (n ∝ ε^(-1/4)) would shrink the gap at ε = 1e-3. It has not been built or costed here, and is the fair next check.
  - **Caveat 2, not built.** The block encoding is a cost model built from our censused pair terms (see Assumptions); no circuit was assembled.
- **Near-term (two-qudit count).** BE needs 0.02–0.53x the Trotter SUM count on 11 modes at ε = 1e-3, and is never above 1.6x at 1e-2. On 28 modes it needs ≤ 0.12x at 1e-3 and ≤ 0.36x at 1e-2.
  - QSP needs long coherent sequences of precise rotations, so this count is only indicative. It is not a near-term proposal.
  - The register swaps (220N SUM per query) cost more than the pair term itself in NT from N ≥ 2. A different selection scheme would matter for NT.

## Construction

H = Σ_i h1(i) + Σ_{i<j} H_ij, where H_ij = 2μ Σ_B λ_B |f̂_B⟩⟨f̂_B| ⊗ Π_sym. B = Z for (A), and B = (Z, energy class) for (B). The blocks B are mutually orthogonal (they have disjoint supports), and each is rank one.

1. **Shift.** Use H − c with c = N c₁ + C(N,2) μλ_max. Then:
   - ‖h1 − c₁‖ = a_k = (E_max − E_min)/2, where E are the eigenvalues |z| + m_k²/(2|z|);
   - ‖H_ij − μλ_max‖ = μλ_max exactly (H_ij is PSD with top eigenvalue 2μλ_max).

   The shift halves α relative to the unshifted encoding and is only a global phase.
2. **Pair block encoding (one pair, on two work slots).** Take our C5 pair-term circuit A† W M W† A and replace the phase layer M by a (Z, class)-multiplexed rotation on one ancilla. On the flag ∧ sym states it has amplitude u_B = 1 − 2λ_B/λ_max; everywhere else it is the identity; an overall sign is applied.
   - The ⟨0|·|0⟩ block is then exactly (H_ij − μλ_max)/(μλ_max) on the whole register space.
   - The (B) class layers compose: their supports are orthogonal, and each layer acts as the identity off its own flag.
   - The rotation count is the same as the Trotter pair term's: each phase becomes one ancilla rotation.
3. **Kinetic block encoding (one register).** U_PMNS† (mass frame), then a multiplexed ancilla rotation loading (E(z,k) − c₁)/a_k over the 3M codes, then U_PMNS.
4. **Permutation-symmetric LCU.**
   - PREP: amplitude √(N a_k) on "kin" and √(C(N,2) μλ_max) on "pair", then a uniform superposition over particles i, or over unordered pairs i < j.
   - SELECT: swap registers i and j into the two work slots (unary iteration, N controlled register swaps per sweep, 4 sweeps), apply the type-controlled block encoding (only the middle multiplexed rotation needs the control), and swap back.
   - The encoded operator is invariant under particle exchange, so antisymmetry is preserved exactly.
5. **Leak-free in the success branch.** The encoded block is (H − c)/α on the physical codes and acts on non-physical codes without coupling them to physical ones:
   - every non-flag code gets the same value, so W's non-physical columns drop out;
   - the kinetic gadget gives non-physical codes the constant c₁.

   Any QSP polynomial of the block therefore keeps the physical antisymmetric subspace invariant. Only synthesis errors can leak, as for Trotter (C6e3).
6. **Query count.**
   - R = the smallest Jacobi–Anger degree with 2 Σ_{k>R} |J_k(αt)| ≤ ε.
   - Q = 2R walk steps, each one SELECT plus PREP, PREP† and a reflection (standard qubitization + QSP).
   - Generalized QSP (Berry, Motlagh, Pantaleoni, Wiebe 2024, "doubling") reaches ≈ R. That would halve every BE number here.
   - The error budget is the same as in L3: polynomial ε plus synthesis ε, total ≤ 2ε, with δ = ε / (Q × synthesized factors per query).

## α law (exact λ data from `qnu`)

| grid | a_k | (A): λ_max (block), μλ_max | (B) 0.3: λ_max (block), μλ_max | blocks (A) / (B) |
|---|---|---|---|---|
| 11 | 1.0833 (h1 ∈ [1, 3.167]) | 8.000 (Z = (3,0)), 2.400 | 5.265 (Z = (3,0), class 2), 1.579 | 27 / 40 |
| 28 | 1.0833 | 56.00 (Z = 0, back-to-back), 16.80 | 16.00 (Z = 0, one shell), 4.800 | 93 / 234 |

**α = N a_k + C(N,2) μλ_max.** For example:
- (B) 11: α = 1.083 N + 1.579 C(N,2), so 13.8 at N = 4 and 818 at N = 32.
- (A) 28: α = 1.083 N + 16.8 C(N,2), so 105 at N = 4.

A naive LCU over the Z blocks (Σ_B 2μλ_B per pair) would be 12x ((A) 11) to 98x ((B) 28) larger; the orthogonal-block amplitude loading avoids it.

**Tightness against the exact spectrum** (half-range of H on all fermionic sectors):

| grid, N | (A): α / ‖H − c‖ | (A) interaction only | (B): α / ‖H − c‖ | (B) interaction only |
|---|---|---|---|---|
| 11, 2 | 4.57 / 3.88 = 1.18 | 1.00 | 3.75 / 3.24 = 1.16 | 1.00 |
| 11, 3 | 10.45 / 5.21 = 2.00 | 2.36 | 7.99 / 4.58 = 1.75 | 1.88 |
| 11, 4 | 18.73 / 8.14 = 2.30 | 2.46 | 13.81 / 6.69 = 2.07 | 2.26 |
| 28, 2 | 18.97 / 18.19 = 1.04 | 1.00 | 6.97 / 6.26 = 1.11 | 1.00 |

- The pairwise α is tight at N = 2.
- From N = 3 on it overshoots the true norm by about 2x and rising: the triangle inequality over pairs ignores Pauli blocking and the fermionic sign structure.
- An encoding that exploits this (for example a second-quantized or sector-aware one) could cut Q by up to that factor. Not attempted here.

## Costs to t = 6 (Clifford+D measured T-eq; Trotter = l3cd `Teq_CD_meas_Kmax`, (B) with C5k2, (A) with L3i2 and count layers)

Q = BE walk steps; n = Trotter order-2 steps (L3cd K). Full table (N = 2–32, also Clifford+D unitary) in `c6g.out` / `c6g.json` (`tables`).

| case | N | ε | α | Q | n | BE T-eq | Trotter T-eq | BE / Trotter | BE SUM | Trotter SUM |
|---|---|---|---|---|---|---|---|---|---|---|
| (B) 11 | 4 | 1e-2 | 13.8 | 186 | 156 | 9.7e6 | 6.1e7 | 0.16 | 2.8e5 | 6.5e5 |
| (B) 11 | 4 | 1e-3 | 13.8 | 194 | 492 | 1.15e7 | 2.27e8 | 0.050 | 3.0e5 | 2.0e6 |
| (B) 11 | 8 | 1e-3 | 52.9 | 678 | 466 | 4.3e7 | 1.17e9 | 0.037 | 1.6e6 | 1.0e7 |
| (B) 11 | 16 | 1e-3 | 207 | 2550 | 814 | 1.76e8 | 9.86e9 | 0.018 | 1.1e7 | 7.8e7 |
| (B) 11 | 32 | 1e-3 | 818 | 9924 | 1150 | 7.5e8 | 6.2e10 | 0.012 | 7.8e7 | 4.6e8 |
| (A) 11 | 4 | 1e-2 | 18.7 | 246 | 94 | 1.48e7 | 8.0e7 | 0.18 | 3.9e5 | 2.7e6 |
| (A) 11 | 4 | 1e-3 | 18.7 | 256 | 295 | 1.74e7 | 2.91e8 | 0.060 | 4.1e5 | 8.6e6 |
| (A) 11 | 16 | 1e-3 | 305 | 3740 | 572 | 2.95e8 | 2.49e9 | 0.12 | 1.6e7 | 9.4e7 |
| (A) 11 | 32 | 1e-3 | 1225 | 14822 | 808 | 1.28e9 | 6.63e9 | 0.19 | 1.2e8 | 3.7e8 |
| (B) 28 | 4 | 1e-2 | 33.1 | 424 | 614 | 1.39e8 | 1.78e9 | 0.078 | 1.4e6 | 1.3e7 |
| (B) 28 | 4 | 1e-3 | 33.1 | 434 | 1942 | 1.59e8 | 6.49e9 | 0.024 | 1.5e6 | 4.2e7 |
| (B) 28 | 16 | 1e-3 | 593 | 7216 | 3367 | 2.99e9 | 2.95e11 | 0.010 | 4.4e7 | 1.7e9 |
| (A) 28 | 4 | 1e-2 | 105 | 1300 | 2047 | 5.1e8 | 1.92e10 | 0.026 | 4.2e6 | 7.2e8 |
| (A) 28 | 4 | 1e-3 | 105 | 1316 | 6471 | 5.7e8 | 6.80e10 | 0.008 | 4.2e6 | 2.3e9 |
| (A) 28 | 16 | 1e-3 | 2033 | 24544 | 13159 | 1.20e10 | 5.95e11 | 0.020 | 1.5e8 | 2.1e10 |

- **Per query** at N = 4, Clifford+D measured, δ ≈ 1e-8 (11 modes) and 2–8e-10 (28 modes):
  - (B) 11: 5.9e4 T-eq. One Trotter (B) pair term costs 5.95e4 T-eq in the l3cd total.
  - (A) 11: 6.8e4.
  - (B) 28: 3.7e5.
  - (A) 28: 4.3e5.
- Rotations are > 95% of the per-query cost. Raw T per query is 1.1e3–2.3e3, of which the register swaps are 160N.
- **Scaling.**
  - BE: Q ∝ N² (α ∝ C(N,2)), with an O(N) per-query swap overhead (about 9% of the query at N = 32 on 11 modes). So the BE cost is ∝ N² up to N ~ 100 and N³ beyond.
  - Trotter: ∝ N^2.5 (n ∝ √K, K ∝ N; C(N,2) pair terms per step).
  - So (B)'s BE gain grows like √N. (A)'s gain shrinks with N (ε = 1e-3): 17x at N = 4 to 5.2x at N = 32 on 11 modes, 120x to 32x on 28 modes. With the C6h count-register pair layers the (A) Trotter totals grow only about as N^1.5 (their synthesized rotations per layer scale as w², not C(N, 2)), while α is O(N²). With the pairwise layers it was flat at 20–33x (11 modes).
- **Width (qutrits).** BE needs 5N + 10 (work slots) + 6 (pair-term scratch) + 2⌈log₃N⌉ (index) + 3 (type, BE and QSP ancillas).
  - That is 43 vs 26 ((B) Trotter, serial) at N = 4, and 187 vs 177 at N = 32.
  - It is narrower than the (A) collective step (8N) from N ≥ 8.
  - Synthesis ancillas are not counted, as in L3.

## Assumptions (model, not built)

- **Per-query census.** One pair term + one kinetic gadget + selection overhead.
  - Pair term:
    - (B): L3 per-pair law (C5j / C10g on 11 modes, L2d on 28, ΔE_tol 0.3).
    - (A) 11: C5w (A) pair term (new mux: T 336, ζ9 20, 17 single, 223 general, 50 non-diagonal; 479 SUM).
    - (A) 28: C5w.7 "pair sym xy" (1985 SUM, 3129 units), with the (B) 28 kind split and T scaled from 11 modes. This is an assumption.
  - The M → ancilla-rotation swap is taken as count-neutral.
  - Kinetic: 2 non-diagonal gates (PMNS) + 3M single-level rotations + 4 T per mux node.
  - Selection: 20N controlled qutrit swaps at 8 T / 11 SUM each (2 controlled-SUM-class gates; the Horner Λ(SUM) is 4 P9 per BRS 2017), unary iteration 16N T, PREP / reflection about 40⌈log₃N⌉ + 30 T and 6 general rotations.
- **Pricing.** `analysis/l3cd` `price()` with the compiled-census ratios of the mux pair-term family:
  - (B) 11 ratios for the 11-mode cases;
  - (B) 20 ratios for the 28-mode cases.
- **Trotter side.** Unchanged from l3cd. (A) 11 / (B) 11 / (B) 28: `rows`; (A) 28: `A28.rows`, phase-fixed max-over-states K.
  - Trotter K is an empirical per-state error. The BE ε is a rigorous operator-norm bound, so the comparison is conservative for BE.
- **Query rule.** Q = 2R, conservative. GQSP halves it; QSVT with separate cos / sin parts and oblivious amplitude amplification would be about 3x. The ranking survives either, except (B) 11 N = 2 at ε = 1e-2.
- **Not modelled.**
  - QROM-based angle loading (it would cut the per-query rotation cost of both methods).
  - Higher-order Trotter.
  - Interaction-picture or sector-aware encodings.
  - 28 modes at N = 3 exact spectrum (more than 15 min per Hamiltonian part on one core; skipped).

## Files and how to run (from the `qnu-circuits` root)

- `c6g.py data`: λ tables, h1 range and exact fermionic spectral ranges, into `c6g.json` (`data`, `spectra`). About 6 min on one core, < 0.2 GB.
- `c6g.py tables`: query counts, cost tables vs Trotter, into `c6g.json` (`tables`, `pair_census`, `kin_census`, `assumptions`) and `c6g.out`. Takes seconds. It reads `analysis/l3/l3.json` and `analysis/l3cd/l3cd.json`, and imports `analysis/l3cd/l3cd.py` for pricing.
- `plot.py`: draws `c6g.png/pdf`.
- No change to `qnu/`.
