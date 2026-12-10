# C9: two-neutrino antisymmetric state preparation

> **Referee pass (2026-12-10).** Corrections: |−> is exactly preparable with Clifford+T plus one measurement (≈42 T, success 2/3), so the seed route is not the only exact alternative. The exactness argument is: no x in Q(ζ9) has |x|² = 1/2 (2 is inert); '1/√2 ∉ Z[1/3,ζ9]' alone ignores global phases. It shows at least one non-exact gate, not one per pair. The cheaper 'diff' variant flips 71–84% of columns (grid/key dependent). Table rows mix two builds: SUM from the native build, T from the Clifford+P9 build. General-N formula gives 1.1k SUM / 3.2k T at N=4, L=5; 1.2k/3.3k includes the N−1 equality flags. Related prior work: Taheri Monfared, Ciriani, Haghparast, J. Phys. A 58, 245305 (2025), a balanced-ternary qutrit comparator.

Code: `qnu/antisym.py`. Tests: `tests/test_antisym.py`. Costs: `analysis/c9/c9_costs.py` (output in `c9_costs.out`). Notes snippet: `c9_notes_snippet.tex`.

## Result in one paragraph

The sign step maps a sorted pair |a>|b> to (|ab> − |ba>)/√2 in three moves:

1. Put the sign qutrit in |−> = (|0>−|1>)/√2.
2. Swap the registers controlled on it.
3. Reset it with c −= [reg1 > reg2].

The output **equals the column of `hamiltonians.antisym_isometry`**, with no sign map. Two orders are available:

- the codebase order s = α·M + m (`key='s'`);
- CSY's Fock order `csy_orbital_order` (`key='csy'`).

The two keys are the same circuit with the comparator digits read in a different order, so they cost the same.

On the physics registers (L = 1+2n qutrits each) the cost is:

- **27L+1 SUM-type gates**;
- **75L T** (exact Clifford+P9);
- **one arbitrary-angle rotation** (the |−> preparation);
- 2 ancillas.

| n | L | SUM | T |
|---|---|---|---|
| 2 (11/28 modes) | 5 | 136 | 375 |
| 3 (35 modes) | 7 | 190 | 525 |

A cheaper orientation (`design='diff'`, 17L−3 SUM, 45L−24 T) exists. It does not match the codebase order: it flips about 75% of the columns. It is fine for basis-state inputs and wrong for CSY's superposition.

## Convention choice

**Chosen: lexicographic comparator, `key='s'` (default).**

- `grid.modes` lists modes with z_x outer and z_y inner, both ascending, and s = α·M + m. So the s order *is* lexicographic order on (α, z_x, z_y) as signed integers.
- The comparator reads one register as an unsigned base-3 number, digits most significant first:
  - **flavor** level as is (e < μ < τ);
  - **z_x trits**, most significant first, each made unsigned by X^{+1}. This maps balanced −1, 0, +1 to 0, 1, 2 and preserves order;
  - **z_y trits**, the same way.
- Comparison of these numbers equals comparison of s on physical codes. `key_matches_order` checks this on 11, 28 and 35 modes.
- `key='csy'` reads the digits as (z_y, z_x, flavor). That is exactly `csy_orbital_order`, checked on the same grids.
- Hence `sign_step(key)` on the sorted pair (o_i, o_j), i < j, outputs column (i, j) of `antisym_isometry(3M, order)` exactly. Here order = None for `key='s'` and `csy_orbital_order` for `key='csy'`.
- **Sign map between the orders.** A column built in one order is ε = ±1 times the same pair's column in another order. ε = −1 iff the two orders disagree on which orbital of the pair comes first.
  - For one basis-state input this is a global sign.
  - For a superposition over pairs it is a relative sign. This is the reason CSY's uniform state differs between orders (`test_ordering_matters_for_superpositions`).
  - With `key` matched to the order the state is defined in, no correction is needed. Cost difference between the keys: **zero**.
- The comparator is defined on **all** codes. Unphysical codes (z = 0, off-grid) are ordered too, so the promise is only "a < b in key order", and physical inputs give physical outputs.

### The `diff` alternative (built, not default)

- After V = SUM(y→x) SUM(x→y) (the same V as `flavor.relmap`), the second register holds v = x − y digitwise. Exchanging the registers is v → −v.
- So the sign qutrit can be reset from v alone, by c −= sgn(v), where sgn(v) = [the most significant nonzero digit of v is −1].
- sgn is a ripple of one C₂(X) plus (L−1) two-way swaps S_{11,20} on one scratch qutrit. These are cheaper than BCRS Carry cells.
- The orientation "x first iff sgn(x−y) = 0" is a tournament, not an order. On a single digit it is cyclic: 0 → 1 → 2 → 0. So it is not the s order.
- Fraction of `antisym_isometry` columns flipped (ε = −1, `order_sign_map`):

  | modes | key s | key csy |
  |---|---|---|
  | 11 | 0.748 | 0.843 |
  | 28 | 0.711 | 0.801 |
  | 35 | 0.718 | 0.717 |

- Savings over `lex`:
  - n = 2: 82 vs 136 SUM, 201 vs 375 T (−40% SUM, −46% T);
  - n = 3: 116 vs 190 SUM, 291 vs 525 T.
- **Recommendation:**
  - Use `lex` by default and for every superposition input; CSY's uniform state needs it.
  - Use `diff` only for single basis-state initial states, where ε is a global sign.
  - The saving is not small, so `diff` is kept as an option.

## Constructions

**Comparator (C9a.1, C9a.2).** This is BCRS's comparison (arXiv:1512.03824, Sec. "Comparison").

- Form B' = 3^L − 1 − B: S₀₂ on every digit. For a trit this fuses with X^{+1} into one Clifford level permutation.
- The carry out of A + B' is [A > B].
- Compute it with the L BCRS Carry cells on one carry ancilla, add it into the target with one SUM, and uncompute.
- Totals: 2L Carry + 1 SUM, 1 ancilla.
- A Carry cell costs 10 SUM (native) or 30 P9 (BCRS Sec. 5). Total: **20L+1 SUM, 60L T**.

**Controlled register swap (C9a.3).**

- V SWAP V† = 1 ⊗ X12, so C-SWAP = V† · C₁(X12) · V on each qutrit pair.
- C₁(X12) costs:
  - near-term: 3 SUM (`controlled_u_native`);
  - FT: (X⁻¹⊗X⁻¹) C₀(S₀₁) (X⊗X), using BCRS's 15-P9 C₀(S₀₁).
- Totals: **7L SUM, 15L T**.
- The L gates C₁(X12) share the control, so their SUM depth is serial on the sign qutrit: depth 6L+1 for the swap alone. Fanning the control out to L−1 ancillas would make it O(log L), as in Berry et al. App. B. This is not built.

**|−> preparation.**

- `MINUS_PREP` is a real Givens rotation on levels {0,1}.
- It is **not Clifford+T, with or without ancillas**. The amplitude 1/√2 is not in Z[1/3, ζ₉], because 2 is inert in Z[ζ₉]; this is the same argument as for B12 in `qnu/flavor.py`.
- More generally, every unitary qutrit Clifford+T antisymmetriser fails to be exact, since 1/√2 (and 1/√N! for any N ≥ 2) has the same problem. One approximately synthesised rotation per pair is the floor for a unitary circuit.
- `resources.classify_1q` reports it as `other` (the `arb` column).

**Promise (C9a.4), checked in `test_C9a4_promise_violations`.**

- `lex`: reg1 < reg2 in key order, any codes.
- If a = b, the input is returned and the sign qutrit stays in |−>.
- If a > b, the output is (|ab>|2> − |ba>|1>)/√2, so the ancilla is not reset. The input must be sorted by the classical preparation.
- `diff`: the promise is sgn(x−y) = 0 (`is_promise`, `orient`).

**C9.0 warm-up.** V†(|s>⊗|−₁₂>) is SWAP-odd for s = 0, 1, 2.

- It equals ±(columns (1,2), (0,1), (0,2)) of `antisym_isometry(3)`, with signs (−, −, +) in that order.
- It is the flavor-only case of the `diff` construction, with the sign already in the |−₁₂> qutrit.
- `diff` in turn is the C9.0 trick (an antisymmetric state = V†(|u> ⊗ odd function of v)) promoted to full registers. The comparator then only has to say which of ±v it holds.

## Two-metric costs (built, `c9_costs.out`)

Counts, all from built circuits:

- 2 ancillas throughout.
- **SUM**: SUM-type gate count.
- **SUM pp**: the same after the exact SUM peephole (`resources.peephole_sums`).
- **SUM depth**: SUM-layer depth.
- **T**: P9 count; every P9 has T-count 1 (`resources.ft_counts`).
- **arb**: arbitrary-angle rotations.

| design | n | L | qutrits | SUM | SUM pp | SUM depth | T | T-depth | arb |
|---|---|---|---|---|---|---|---|---|---|
| lex | 0 (flavor) | 1 | 4 | 28 | 26 | 28 | 75 | 75 | 1 |
| lex | 1 | 3 | 8 | 82 | 76 | 50 | 225 | 165 | 1 |
| lex | **2** | **5** | 12 | **136** | 126 | 69 | **375** | 240 | 1 |
| lex | **3** | **7** | 16 | **190** | 176 | 88 | **525** | 315 | 1 |
| diff | 0 | 1 | 4 | 14 | 14 | 14 | 21 | 20 | 1 |
| diff | 1 | 3 | 8 | 48 | 48 | 40 | 111 | 110 | 1 |
| diff | 2 | 5 | 12 | 82 | 82 | 63 | 201 | 198 | 1 |
| diff | 3 | 7 | 16 | 116 | 116 | 86 | 291 | 273 | 1 |

Closed forms, asserted in the tests:

| design | piece | SUM | T |
|---|---|---|---|
| lex | comparator | 20L+1 | 60L |
| lex | controlled swap | 7L | 15L |
| lex | **total** | **27L+1** | **75L** |
| diff | sign chain | 10L−3 | 30L−24 |
| diff | controlled swap | 7L | 15L |
| diff | **total** | **17L−3** | **45L−24** |

For the flavor-only C9a.1 comparator (L = 1, 21 SUM / 60 T) BCRS is overkill. A direct 2-control shift would be cheaper; this is not pursued.

## Verification

- **C9a.1.** The flavor comparator truth table (all 27 (α1, α2, t) inputs) holds in the composite, native and Clifford+P9 levels.
- **C9a.2.** The register comparator was tested against the signed lexicographic order, including z = 0 and off-grid codes:
  - **exhaustive** for one-trit, n = 1 2D and n = 2 2D registers (3¹⁰ = 59049 pairs), both keys;
  - 2·10⁵ sampled pairs for n = 3 (biased toward long common prefixes; slow test).
  - Native and P9 gate levels match the composite level on n = 1.
- **C9a.3.** The controlled swap is the dense exact unitary, in all gate levels.
- **C9a.5.** In every check below:
  - the output equals the `antisym_isometry` column;
  - it is odd under exchange;
  - the ancillas return to |0>;
  - there is no leakage.

  | registers | pair space | gate levels | coverage |
  |---|---|---|---|
  | flavor-only | 9-dim | composite / native / P9 | every sorted pair, both keys |
  | one-trit | 81-dim | composite / native / P9 | every sorted pair, both keys |
  | n = 1 2D | 729-dim | composite / native / P9 | all 351 sorted pairs |
  | 11 modes (10 register qutrits + 2 ancillas, sparse basis-state simulation) | — | composite | all 528 physical sorted pairs, both keys; outputs checked against Q's 33-orbital columns with zero leakage |
  | 11 modes | — | native / P9 | slow run: all 528 pairs (`key='s'`); every 5th pair for `key='csy'` and for `diff` |
  | 28 modes | — | composite | slow run: all 3486 pairs (`key='s'`); every 3rd pair (`key='csy'`) |
  | 35 modes (n = 3, 7 qutrits per register) | — | composite | slow run: every 2nd of 5460 pairs (`key='s'`); every 5th pair (`key='csy'`) |

  - n = 1 2D: native and P9 run in the slow suite; the default run samples native.
  - The `diff` design was checked with its ε on the same sets.
- Default run: `pytest -q tests/test_antisym.py`: 42 passed in ≈15 s.
- Slow run: `pytest -q -m slow tests/test_antisym.py`: 14 passed in 11 min on the loaded machine. It covers the full gate-level sweeps and the 28/35-mode grids.

## C9b: CSY initial states

CSY (arXiv:2404.16690) use two kinds of initial state for N = 2.

**(i) Basis states.** An example is #20, e(1,−2) + e(2,2), 1-indexed in their two-flavor combinations order.

- Preparation: X-type level shifts to the CSY-sorted product state (Clifford), then `sign_step(key='csy')`.
- Verified against the CSY-numbered column.
- Any of the 528 pair columns is prepared the same way. This is covered by the 11-mode all-pairs test.

**(ii) The uniform +1 superposition of the 55 e-e antisymmetric states in CSY order.** This is the state in `tests/test_csy_regression.py`. It is prepared without the sign step:

1. **Uniform prep on each register:** (Σ_z |e,z>)/√11 on each register. This is one-register state preparation, built here as a composite tree of value-controlled rotations; its cost belongs to C5.
2. **Phase oracle** (−1)^{[reg1 >_csy reg2]}: comparator into an ancilla, then diag(1,−1,1), then the comparator again.
3. **Postselection** on reg1 ≠ reg2: compute an equality flag, measure it, keep 0.

The kept state is Σ_{a<b}(|ab> − |ba>)/√110. It **equals the regression vector exactly**, and with `key='s'` it equals the t6-order variant. The success probability is 1 − 1/M = 10/11.

C9b costs on 11 modes, excluding the uniform prep:

| piece | SUM | SUM depth | T | other |
|---|---|---|---|---|
| phase oracle | 202 | 106 | 600 | diag(1,−1,1) |
| equality flag | 61 | 29 | 51 | — |

- diag(1,−1,1) is Clifford-conjugate to the metaplectic R = diag(1,1,−1). That gate is exact in Clifford+T with T-count 39 and one borrowed ancilla (Glaudell–Ross–van de Wetering–Yeh, arXiv:2202.09235, Thm. 22, verified).
- With it, steps 2–3 are **exact Clifford+T plus one measurement**: 690 T, with no arbitrary angle (the uniform prep aside).
- Alternative (not built): prepare Σ_{a<b}|ab> deterministically, then apply the sign step. That swaps the postselection and the oracle for a harder sorted-state preparation.

## General-N estimate (labelled; not built)

The reference is Berry, Kieferová, Scherer, Sanders, Low, Wiebe, Gidney, Babbush, npj Quantum Inf. 4, 22 (2018), arXiv:1711.10460. Verified: arXiv abstract and Sec. II text. INSPIRE key `Berry:2018ggo`.

Their algorithm:

1. Seed: N keys from {0..f−1}, f ≥ N², in uniform superposition.
2. Sort the seed with a sorting network, storing each comparator outcome in a record.
3. Measure collisions. Success is > 1/2, and the seed then disentangles from the record.
4. Apply the network in reverse to the sorted target. Each step is a controlled swap plus a controlled phase, and the record is erased by comparing the target registers.

The gate count is O(N log N log M) and the depth O(log N log log M) for optimal networks. Odd-even mergesort is the practical choice.

Qutrit version and our estimate:

- **Seed.** Keys of m = ⌈2 log₃ N⌉ trits. The seed prep F|0> is **Clifford**.
- **Network.** Odd-even mergesort with S(N) = (p²−p+4)2^{p−2} − 1 comparators, N = 2^p.
- **Per seed comparator:** 27m+1 SUM, 75m T.
- **Per system comparator:** 27L+1 SUM, 75L T + diag(1,−1,1) (39 T).
- **Collision step:** N − 1 equality flags.

| N | S(N) | network depth | m | SUM (L=5) | T (L=5) | SUM (L=7) | T (L=7) | record+seed qutrits |
|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 1 | 2 | 210 | 579 | 264 | 729 | 5 |
| 4 | 5 | 3 | 3 | 1189 | 3276 | 1459 | 4026 | 17 |
| 8 | 19 | 6 | 4 | 4984 | 13839 | 6010 | 16689 | 51 |
| 16 | 63 | 10 | 6 | 19962 | 55377 | 23364 | 64827 | 159 |

- This is ≈ S(N)·27(L+m) SUM and S(N)·(75(L+m)+39) T, i.e. O(N log²N · L) with mergesort.
- The depth is the network depth times the ripple depth per comparator. That is O(L) per round with the BCRS ripple, so log-depth comparators (BCRS carry look-ahead comparison) would be needed for the O(log log M) factor.
- Point to note: with a qutrit seed the whole antisymmetriser is **exact Clifford+T plus measurement**. The 1/√N! normalisation comes from postselecting the collision-free seed, not from a rotation.
- For N = 2 the direct sign step (136 SUM, 375 T, 1 rotation at L = 5) is cheaper than the seed route (≈210 SUM, 579 T, exact).

## Open issues

- **Cheaper comparator.**
  - The first Carry has c₀ = 0 and could be a 2-input cell.
  - A direct Clifford+T Carry (C1f) would cut the 60L T, which is 80% of the lex cost.
  - A carry-look-ahead comparator would cut the depth.
- **C₁(X12) in FT.** 15 T each, using BCRS's generic two-way-swap construction. The sign qutrit only takes values {0,1}, so a cheaper gate that is free on c = 2 may exist. Not searched.
- **Control fan-out** for the swap (depth): not built.
- **|−> rotation synthesis cost** (T per ε): not assigned. Exact alternative with one measurement: F|0>, flag and measure level 2 (keep 'no', p = 2/3), then diag(1,−1,1) (Clifford-conjugate to R, 39 T with a borrowed ancilla): ≈42 T, so the sign step is exact Clifford+T plus measurement at ≈75L+42 T, cheaper than the seed route.
- **Uniform one-register prep in C9b** is a composite placeholder. Its gate cost comes from C5 (`qnu/stateprep.py`) once that is settled.
- **diff orientation** could be made to match a different but fixed convention by redefining the physical order. That would change the codebase convention, so it was not done.
