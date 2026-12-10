# C1a: resource comparison, our adder vs BCRS (two cost models)

Code:
- `qnu/arith_bcrs.py`: the BCRS adder (arXiv:1512.03824), its gate constructions, the balanced relabel wrapper, and an exact Clifford+T form of our adder.
- `qnu/resources.py`: the counters and the single-qutrit Clifford+T classifier.

Tests: `tests/test_arith_bcrs.py` and `tests/test_resources.py`. Every number below is asserted there or printed by the snippet at the end.

```
bash -c 'ulimit -v 3500000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 900 python3 -m pytest -q tests/test_arith_bcrs.py tests/test_resources.py'
```

## Cost models

**A. Near-term (`resources.nearterm_counts`)**
- **2q** counts SUM and SUM† gates; a SWAP counts as 3 (`swap_native`).
- Single-qutrit gates are free. **1q** gives their raw count, with no merging.
- **d2** is the ASAP depth over two-qutrit gates.
- **pp**: the count after `peephole_sums`. It merges adjacent SUM-type gates on the same ordered pair (SUM·SUM = SUM†, SUM·SUM† = 1). It is exact, and it only helps BCRS: our circuits are unchanged by it.

**B. Fault tolerant (`resources.ft_counts`)**
- The gate set is qutrit Clifford+T with T = diag(1, ζ, ζ⁸), ζ = e^{2πi/9}. References: Howard & Vala, PRA 86, 022316 (2012); Yeh & van de Wetering, arXiv:2204.00552, Def. 8.
- BCRS use P9 = diag(ζ⁻¹, 1, ζ) = X T X† (tested), so the P9-count equals the T-count.
- Clifford gates are free: SUM, SWAP, X, X12, F, S, Z.
- **T** counts T/P9 gates. **Td** is the ASAP depth over those gates only.
- Every single-qutrit gate is classified by `classify_1q` (see the classifier section below).

## Per-gate table

| gate | 2q native (best) | 2q of the Clifford+P9 circuit | T | Td | notes |
|---|---|---|---|---|---|
| **ours** CC-X^{±1} (any control values) | 9 | n/a | **not exact** (9 lines at angles 2π/27) | | no lift is exactly Clifford+T (below) |
| **ours** half carry T_c2 (fused) | 7 | 18 (`half_carry_cprime_p9`) | as built: 6 ζ9 lines, not ancilla-free; exact form: **18** | 16 | 6 C′(X) |
| **ours** half-carry uncompute T_c2′ | 7 | 18 (`shift2_cubic_p9`) | 18 | 15 | |
| **ours** full carry T_c3 | 13 | not built | as built: 8 ζ9 lines, not ancilla-free | | has an abc term; the exact adder uses half cells |
| C₂(X), any control value, ±1 | **3** | 3 | **3** | 3 | the BCRS C₂(Z) circuit is already native; equals our T_f with one control |
| C′(X): t += i² | 3 | 3 | 3 | 3 | |
| C₀(S₀₁) | **3** (`cs01_native`) | 22 (19 SUM + 1 SWAP) | 15 | 15 | |
| S₀₀,₂₂ (2-SWAP) | **5** (`s0022_native`) | 20 (17 + SWAP) | 15 | 15 | |
| S₀₁,₁₀ | n/a | 18 (15 + SWAP) | 15 | 15 | |
| C₀(SUM) | 7 (our T_f) | 16 | 15 | 13 | not used by the ripple adder |
| SWAP | 3 | n/a | 0 | 0 | |
| **BCRS Carry**, SWAPs elided | 10 raw / **9** pp | 44 / 40 | **30** | 30 | |
| BCRS Carry with its 2 SWAPs | 16 / 15 | 50 / 46 | 30 | 30 | |

Minimality of the native counts (numerical; BFGS over all single-qutrit layers, 40 restarts):
- With two SUMs the best infidelity 1 − |Tr(W†U)|/9 is 0.141 for C₂(X) and 0.118 for C₀(S₀₁). Both need 3.
- For S₀₀,₂₂, two SUMs give 0.162 and three give 0.0445 (25 restarts). So 3 SUMs very likely do not suffice. Four SUMs were not tested to completion; our construction uses 5.

## Adders, n = 1..6 (z₁ and z₂ both n trits)

Our adder wraps mod 3^n. Its BCRS counterpart is the mod-3^n variant (BCRS Sec. 4.1: 2(n−1) Carry gates, 2n−1 SUM).

| n | ours, native: 2q (d2) | BCRS, native, SWAPs elided: pp 2q (raw) (pp d2) | ours exact FT: T (Td) | BCRS Clifford+P9: T (Td) | ancillas ours / BCRS |
|---|---|---|---|---|---|
| 1 | 1 (1) | 1 (1) (1) | 0 | 0 | 0 / 1 (unused) |
| 2 | 9 (8) | 20 (23) (19) | 18 (16) | 60 (60) | 0 / 1 |
| 3 | 31 (27) | 39 (45) (33) | 72 (44) | 120 (105) | 1 / 1 |
| 4 | 59 (52) | 58 (67) (47) | 144 (84) | 180 (150) | 2 / 1 |
| 5 | 87 (77) | 77 (89) (61) | 216 (124) | 240 (195) | 3 / 1 |
| 6 | 115 (102) | 96 (111) (75) | 288 (164) | 300 (240) | 4 / 1 |

Notes on the table:
- "ours, native" is `ripple_adder(n)` (fused cells), from RESULTS.md.
- "ours exact FT" is `ours_ripple_adder_exact_ft(n)`: our half-cell adder with every two-control shift built from C′(X) gates.
- Our native circuit as built is **not** exact in Clifford+T. It has 16n − 28 ζ9 lines for n ≥ 3 (20 at n = 3).

**Closed forms.** The counts are tested for n = 1..6; the first two bullets also hold at n = 1. Depths hold for n ≥ 2, ours for n ≥ 3.
- **BCRS near-term, mod 3^n** (native, SWAPs elided):
  - 2q: 22n − 21 raw, **19n − 18** pp;
  - d2 (pp): 14n − 9.
- **BCRS near-term, other variants** (pp):
  - with the SWAPs: 31n − 30;
  - with the overflow trit (n Carry gates): 19n (raw 22n), or 31n with the SWAPs;
  - Clifford+P9 circuits counted natively: 90n − 89 raw / 80n − 79 pp (overflow: 90n / 80n).
- **BCRS fault tolerant:**
  - T = **60(n − 1)** for mod 3^n, **60n** with overflow; this matches BCRS's 2(n−1) or 2n Carry gates at 30 T each;
  - Td = 45n − 30 (mod), 45n + 15 (overflow).
- **Ours, near-term:** 28n − 53 (RESULTS.md).
- **Ours, exact FT:** T = **72n − 144**, Td = 40n − 76 (n ≥ 3), with n − 2 ancillas. This is 4n − 8 two-control cubic shifts at 18 T each.

## Physics case: z₁, z₂ ∈ [−4, 4] on 2 trits, Z = z₁ + z₂ on 3 trits

The BCRS overflow trit supplies the third trit of Z directly. We use the BCRS overflow adder with n = 2 (`balanced_bcrs_adder(2)`). It has 6 qutrits: z₁ (2), the output (2 + overflow), and 1 ancilla (c₀). The layout is the same as `ripple_adder(3, n_a=2)`.

| | ours `ripple_adder(3,2)` native | ours exact FT `ours_ripple_adder_exact_ft(3,2)` | BCRS native | BCRS Clifford+P9 | BCRS + correction to balanced (native / P9) |
|---|---|---|---|---|---|
| 2q (pp) | **30** | 75 | 44 (**38**) | 180 (160) | 89 (77) / 361 (321) |
| d2 (pp) | 27 | 53 | 38 (33) | 159 (141) | 76 (66) / 318 (282) |
| 1q raw | 26 | 264 | 54 | 358 | 109 / 717 |
| T (Td) | not exact: 20 ζ9 lines | **72 (44)** | n/a | **120 (105)** | n/a / 240 (210) |
| ancillas | 1 | 1 | 1 | 1 | 1 + 3 |

**Output encoding (BCRS, no correction).**
- Per trit, X^{+1} maps a balanced digit d (level d mod 3) to level d + 1. The register then holds u = z + 4 (in general u = z + R_n, R_n = (3^n − 1)/2).
- BCRS returns s = u₁ + u₂ = **Z + 8** as an unsigned 3-trit number, s ∈ [0, 16]. In general s = Z + 3^n − 1, LSB first, with the overflow trit last.
- z₁ is restored to balanced form by X^{−1} on each of its trits, and the ancilla returns to |0⟩.
- Option `carry_in=1` (one X on c₀, plus 1 SUM) gives s = Z + 3^n, whose low n trits are Z mod 3^n.
- Z only feeds a lookup control, so this shifted encoding is enough.

**Correction to balanced form** (`correct=True`, tested):
- Add the constant K = R_n + 1 (= 5) mod 3³, then apply X^{−1} on the 3 output trits. The output is then exactly `grid.encode_levels(Z, 3)`.
- The cost above is an upper bound. It uses a generic BCRS mod-27 adder with a classical register of 3 extra ancillas, which roughly doubles everything. A constant adder specialised to a classical addend would be cheaper; it is not built.

## Who wins where

**Near-term (SUM count)**
- Ours wins for n ≤ 3 and in the **physics case: 30 vs 38** (38 is BCRS after the peephole; it is 44 raw).
- BCRS wins for n ≥ 4, by 9n − 35 per adder: 58 vs 59 at n = 4, so at that width they are effectively level.
- BCRS has the lower 2q depth from n = 4 and always uses 1 ancilla; ours uses n − 2.
- If BCRS's SWAPs are kept as drawn instead of elided by relabeling, BCRS costs 31n − 30 and never wins for n ≤ 6.

**Fault tolerant (T-count)**
- Our native circuit is **not** exactly Clifford+T, but its exact C′(X) form wins for n ≤ 6:
  - T-count: 72n − 144 vs 60(n − 1). They tie at n = 7 (360), and BCRS wins for n ≥ 8.
  - T-depth: ours is lower at every n tested (40n − 76 vs 45n − 30).
- **Physics case: 72 T (Td 44) vs 120 T (Td 105).**
- Caveat: both exact circuits are compositions of C(X)-type gates with no T-optimisation. BCRS's Carry is especially loose: 30 T from going through S₀₁,₁₀ = 5 C(X). See the open issues.

## FT status of our native phase gates

`resources.line_report(f, m)` prints every θ line (units of 2π, relative to level 0). The diagonal core of T_f is ω^{−f(x)t}.

| T_f | lines | θ on levels (0, 1, 2) | class | T-count per line |
|---|---|---|---|---|
| C₂(X), one control | 3 | (0, −1/9, 1/9), (0, 2/9, 1/9), (0, −1/9, −2/9) | T-type | 1 each: **3 T**, identical to BCRS |
| half carry T_c2 | 6 | (0, ∓1/9, ∓1/9) | ζ9, not T-type | not ancilla-free |
| full carry T_c3 | 8 | (0, ∓1/9, ∓1/9) | ζ9, not T-type | not ancilla-free |
| CC-X^{±1} | 9 | (0, ∓1/27, ±1/27), (0, 2/27, 1/27), (0, −1/27, −2/27), … | outside Z[ζ9] | approximate only |

**Classifier** (`classify_diag`). Take the relative phases (x, y) in units of 2π/9.
- **Clifford:** x ≡ y ≡ 0 mod 3.
- **T-count exactly 1:** integers with x + y ≡ 0 mod 3, not both ≡ 0. Such a gate is a Clifford diagonal times T^{±1}.
- **Not an ancilla-free single-qutrit Clifford+T gate:** any other ζ9 diagonal, e.g. diag(1, ζ, ζ) or diag(1, 1, ζ). The argument:
  - With the conventions of Yeh & van de Wetering (S = ζ⁸ diag(1, 1, ω), H = −iF), every generator has det 1 and entries in Z[1/3, ζ9].
  - A global phase λ that puts λd into that group must be a root of unity in Q(ζ9), i.e. λ ∈ μ₁₈.
  - det(λd) = 1 then forces x + y ≡ 0 mod 3.
  - Checked by brute force: the minimal T-count from enumerating all Clifford+T words with T-count ≤ 2 (216, 1728 and 10368 operators) matches the classifier on all 81 ζ9 diagonals. A scratch run up to T-count 6 found none of diag(1, ζ^{±1}, ζ^{±1}) or diag(1, 1, ζ).
- With ancillas these gates are exact. Entries in Z[1/3, ζ9] suffice: Kalra et al., arXiv:2405.08147, use ≤ 2 ancillas; see also Glaudell–Ross–van de Wetering–Yeh, arXiv:2405.08136. We do not assign a T-count here.
- For comparison, the metaplectic R = diag(1, 1, −1) has no single-qutrit Clifford+T form and costs T-count 39 with one ancilla (Glaudell–Ross–van de Wetering–Yeh, arXiv:2202.09235).

**Could another phase lift make them exact?** We solved the lift question exactly as a linear system over Z/9 (`shift_phase_polynomial_exists`, tested). It asks whether any lift of ω^{−f t} is a sum, in units of 2π/9, of single-qutrit phases on linear forms of (x, t):

| f | T-type phases + Clifford quadratics (ancilla-free SUM+T phase polynomial) | arbitrary ζ9 phases, any form | ζ9 phases, target lines only |
|---|---|---|---|
| C₂(X), Horner | yes | yes | yes |
| half / full carry | **no** | yes (our current lift) | yes |
| CC-X | **no** | **no** | **no** |

- The carries' F-conjugated diagonal has degree 4 over F₃, beyond the third level of the Clifford hierarchy, so no lift is a T phase polynomial.
- The carries *are* exact in Clifford+T by another route. `shift2_cubic_p9` builds any two-control shift of F₃-degree ≤ 3 from C′(X) gates (t += g² for linear forms g, nested). The half carry c(a, b) = 2a²b + 2ab² costs 6 C′(X) = **18 T**.
- CC-X needs ζ27 angles in every lift. Exact Clifford+T forms exist (Yeh & van de Wetering 2022, Lemmas 2–3), but we have no T-count for them, and the adders do not use CC-X.

**If our native phase gates were approximated instead.**
- Each non-exact line needs approximate synthesis to some ε.
- The best rigorous scaling we found is O(log(1/ε)) per single-qutrit unitary: metaplectic basis, Bocharov–Cui–Kliuchnikov–Wang, PRA 93, 012313 (2016), plus R → Clifford+T at 39 T with one ancilla.
- Lower bound by counting: the number of operators of T-count exactly k is 216·8·6^{k−1} (tested for k ≤ 2), and PU(3) has dimension 8. So T ≳ 8 log₆(1/ε) ≈ 31 per line at ε = 10⁻³. This is a heuristic lower bound, not a construction.
- For the physics case that is ≳ 600 T for 20 lines, against 72 for the exact C′(X) form. **Use the exact form.**

## Caveats
- **SWAP elision.** BCRS's Carry ends with SWAP(c, a), SWAP(a, b). By default these are compiled away as relabelings, so the carry stays on the ancilla wire c₀ and c₀ interacts with every trit; no qutrit connectivity is assumed. Counts with the SWAPs are given separately (`swaps=True`).
- **BCRS typo.** As printed, C₀(S₀₁) = SUM₂₁⁻¹(X⁻¹⊗X⁻¹)S₀₀,₂₂(X⊗X)SUM₂₁ is wrong. The identity holds with X ↔ X⁻¹, and `cs01_p9` uses the corrected form (tested). Their other Sec. 5 constructions were verified as printed: C₂(Z), S₀₁,₁₀, S₀₀,₂₂, C₀(SUM) and the C′(X) relation.
- **Native C₀(S₀₁) and S₀₀,₂₂.** These use non-Clifford basis changes V (entries 1/√2), so they are for the near-term metric only. The FT numbers use the BCRS Clifford+P9 circuits.
- **BCRS n = 1.** The mod-3 adder is a single SUM; its ancilla is allocated but unused.
- **Not T-optimised.** No circuit was T-optimised beyond the constructions named; the peephole is SUM-only.

## Open
- **S₀₀,₂₂ minimal SUM count.** Three SUMs fail numerically (best infidelity 0.0445). Four is untested; if four suffice, BCRS's near-term Carry drops by 1 (to 8 per Carry after the peephole).
- **Cheaper BCRS Carry in Clifford+T.** BCRS's Carry is a 3-qutrit permutation, so a direct construction like `shift2_cubic_p9` could cut its T-count well below 30. That could flip the FT comparison.
- **Full carry T_c3.** An exact form of the fused full carry (the abc term needs a Horner-type nesting) would shorten our exact-FT adder.
- **Constant adder.** A constant adder specialised to a classical addend would lower the cost of the balanced correction (only needed if Z must be balanced).

Reproduce the tables:

```python
from qnu import arith as ar, arith_bcrs as B, resources as R
R.nearterm_counts(B.balanced_bcrs_adder(2).circuit, peephole=True)
R.ft_counts(B.balanced_bcrs_adder(2, mode="p9").circuit)
R.ft_counts(B.ours_ripple_adder_exact_ft(3, 2).circuit)
[r for r in R.line_report(ar.bt_carry, 2)]
```
