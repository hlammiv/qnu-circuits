# C1a technical referee report: LITERATURE.md claims on qutrit adders

Stance: a claim counts as established only if the referee reproduced it with independent code or a derivation. Scripts live in
`analysis/c1a/referee_scripts/`:
- `r1.py`: carry polynomials and exact Clifford-hierarchy levels;
- `r3_det.py`: determinant check;
- `r2b_anc.py`: one-ancilla exact line phase;
- `r4_diwei.py`: Di–Wei Fig. 11;
- `r5_horner.py`: Horner-based Clifford+P9 carries and adders, built and simulated;
- `r6_bcrs_figs.py`, `r6b.py`: Bocharov et al. figures and identities;
- `r7_relabel.py`, `r7b_unsigned_cost.py`: BCRS gate-level model, relabel test, unsigned-carry cost;
- `r8_counts.py`: recount of our circuits and an exact permutation check with the referee's own tensor applier.

The referee's simulations reuse `qnu.arith` only to build circuits. Counting, simulation and hierarchy levels use independent code.

## Verdict table

| # | claim (LITERATURE.md) | verdict | evidence | correction |
|---|---|---|---|---|
| 1 | c2 = −ab(a+b), c3 = abc − (a+b+c)(ab+bc+ca) over F_3; both cubic | **CONFIRMED** | Interpolation over F_3 (reduced monomials, unique): c2 = 2a²b + 2ab², degree 3; c3 = e3 − e1e2 (7 monomials), degree 3. The closed forms match on all 9 / 27 inputs. Bocharov's unsigned carry 2(1+e1)e2 + e3 = e3 − e1e2 − e2 matches ⌊(a+b+c)/3⌋ on all 27 inputs | none |
| 2a | carry line phases diag(1, ζ9^∓, ζ9^∓), level 4 | **CONFIRMED** | `r1.py`: exact level computation mod 3^7. T_c2 (both forms) and T_c3 have exactly the phases diag(1,ζ9^{-1},ζ9^{-1}) and diag(1,ζ9,ζ9), level 4. The whole T_f is level 4 | none |
| 2b | CC-X line phases diag(1, ζ27^∓, ζ27^±), level 5 | **PARTLY REFUTED (form), CONFIRMED (level)** | Every CC-X line phase, and T_f itself, is level 5 for all 9 control values. The stated form holds only for controls (0,0). For e.g. (1,1) the lines also carry diag(1,ζ27^{-1},ζ27^{-2}) and diag(1,ζ27^{2},ζ27) | Say "ζ27-type phases, level 5", not one fixed form |
| 2c | hence "not exact in qutrit Clifford+T" | **NEEDS QUALIFICATION** | Derived: diag(1,ζ9^a,ζ9^b) is a single-qutrit Clifford+T gate (up to global phase) **iff a+b ≡ 0 mod 3 ⇔ level ≤ 3**. Proof in §2. The determinant obstruction also holds for D⊗I on 2 qutrits, but vanishes on ≥ 3 qutrits. With **one clean ancilla**, diag(1,ζ9^{-1},ζ9^{-1}) is exact in Clifford+P9 (built: 7 P9, 6 SUM). ζ27 phases are never exact, with any number of computational-basis ancillas (field argument). The *gates* T_c2, T_c3 and CC-X are permutations and **are** exactly Clifford+T (see 5) | "Our *decomposition* uses line phases that are not single-qutrit Clifford+T gates. Carry lines are exact with an ancilla; CC-X lines never are. The unitaries themselves are Clifford+T-exact." |
| 3 | no-go: SUM + 1-qutrit diagonals with Clifford+T phases cannot give the cubic carries | **TRUE ONLY IN A RESTRICTED FORM; the argument as written has gaps** | A correct theorem with its proof is in §3. Gaps: (i) "Clifford+T phase ⇔ level ≤ 3" was asserted, not shown. (ii) It applies only to circuits whose middle is a pure SUM+diagonal network (one Clifford conjugation of a diagonal). It does not cover non-diagonal mid-circuit gates (the Horner carries are a counterexample to the broad reading), ancillas in non-computational states, or multi-qutrit Clifford+T line subcircuits on ≥ 3 qutrits | State it as the restricted theorem in §3 |
| 4 | Di–Wei Fig. 11: \|11⟩-controlled X^{+1} = 6 TCX + 8 R_y, ancilla-free, exact up to global phase | **CONFIRMED** | Transcribed from the rendered PDF page (not from the other agent's script). With the paper's R_y = exp(−iθσ_y/2), U equals CC-X^{+1} with max error 1e-16 and global phase exactly 1. Not CC-X^{−1}. With the opposite R_y sign convention it fails | "Not FT" should read "TCX is non-Clifford, so it is not FT-native". Controlled Clifford gates are exactly Clifford+T-synthesizable (Yeh–vdW), at a cost |
| 5 | Horner rewrite: T_c2 = 12 P9, T_c3 = 32 P9, 1 scratch, adder 64n−136 P9 | **CONFIRMED but NOT OPTIMAL; was an estimate** | The other agent's `horner.py` checked only the classical trit logic, and `cnt.py` counted our phase gates. No P9 circuit existed. Referee built both as real circuits: Horner by our phase-polynomial synthesis = **7 SUM + 4 P9**, every phase checked Clifford+T. T_c2: 12 P9 / 23 SUM, exact. T_c3: 32 P9 / 60 SUM, exact. Adder P9 = 64n−136 for n = 3..6, simulated exactly (n = 3 exhaustive, n = 4 random). **Better:** c3 = c2(a,b) + c2(a+b,c) gives T_c3 = 24 P9 (6 Horner), and the adder becomes **48n−96 P9** (n = 3..6; exhaustive n = 3, random n = 4). SUM per T_c2 is 23, not 29 | Replace 64n−136 by **48n−96 (built)**. 48n−96 < 60(n−1) for every n, so "comparable, not better" is wrong against the naive BCRS expansion. Both remain unoptimized upper bounds |
| 6a | Bocharov ≈ 60(n−1) P9 | **CONFIRMED as derivation; not in paper** | Paper: mod-3^n adder = 2(n−1) Carry + (2n−1) SUM + 1 ancilla (§5.1). Carry = S00,22 + Λ0(S01) + 2 SUM + 2 SWAP (§3.1). Each reflection is Clifford-equivalent to S01,10 = 5 C(X) + SWAP (§5.1; figure verified numerically). C(X) = 3 SUM + 3 P9 (Fig. C2(Z), verified). So 30 P9 per Carry and 60(n−1) total. The paper gives no P9 count. BRS 2017's "15 P9 per carry" applies to a *classical* addend (one reflection per carry) | Label as "derived upper bound from naive expansion" |
| 6b | naive ≈ 78n−77 SUM + 8(n−1) SWAP | **CONFIRMED as derivation** | Per Carry: 5 C(X)·3 + 2 (S00,22) + 2 (Λ0) + 2 = 38 SUM, + 4 SWAP. Then 2(n−1)·38 + 2n − 1 = 78n−77. Small paper slip: the Λ0(S01) identity as printed gives Λ0(S12), which is Clifford-equivalent, so the count is unchanged. The ΛΛZ figure: 9 SUM + 4 P9, verified to equal ω^{ijk} | SWAPs are free by wire relabelling. If charged at 3 SUM each, the total is 102n−101 |
| 7 | "relabel needs constant add of (3^n−1)/2; +1 per column breaks carry∈{0,1}" | **REFUTED for our use; counter-hypothesis CONFIRMED** | Gate-level BCRS model (`r7_relabel.py`) reproduces unsigned addition mod 3^n (n ≤ 5, exhaustive). With u = z + (3^n−1)/2 (one X^{+1} per trit), BCRS outputs W = z1 + z2 + (3^n−1) mod 3^n for all inputs (n = 2, 3, 4). Incoming carries stay in {0,1}, and W ↦ wrap(Z) is a bijection. Physics case (u1 on 2 trits, u2 on 3): W = Z + 17 exactly, no wrap. A correction (subtract (3^n−1)/2 mod 3^n) is needed only if Z must come out in balanced/offset digits. Only that per-column formulation has carries in {−1,0,1} | Rewrite: relabel + unsigned adder is exact with no correction when Z is only a lookup control. Under our synthesis the unsigned carries cost the same walks (half: 7 lines, walk 7; full with BCRS don't-cares: best 9 lines, walk 13), so expect about the same SUM count (not built) |
| 8 | CC-X = 9 SUM; adder 28n−53 (fused), 30n−58 (half), n−2 ancillas; physics 30 SUM + 1 ancilla | **CONFIRMED** | Own count (matrix-identified SUM/SUM†) for n = 1..8: fused 31, 59, 87, …, 171; half 32, 62, …, 182. Phases 16n−28 / 24n−48. 2q depth 25n−48 / 20n−37. CC-X: 9 SUM, exact, all 18 cases. Own dense unitary for (n, n_a) ∈ {(1,1), (2,1), (2,2), (3,2), (3,3)}, both cells: an exact permutation with every phase exactly 1, correct wrap(z1+z2), ancillas restored. ripple_adder(3,2): 30 SUM, 1 ancilla, depth 27 | none |
| 9 | other table numbers | mixed, see §9 | Confirmed in source text: Pavlidis–Floratos QFT = (q²−q/2)(d−1)(2d−1) GCX → 10q²−5q at d = 3; ≈ 30q² is the agent's leading-order extrapolation. Li–Yeh 3 T (\|2⟩-X±1), 51 T (\|22⟩-X12); Yeh–vdW Lemma 3 has no count. BRS Table III 12n / 19n; balanced FA fires on 8/27 vs unsigned 17/27. Unsupported: "hard-controlled CC-X costs more than 9 SUM via Horner↔C(X)". The Deaconu 2026 citation was not checked, but its conclusion for ζ9 lines is reproduced independently | see §9 |

## Most important corrections
1. **FT count:** the best built Horner-based balanced adder is **48n−96 P9** with n−1 ancillas (n−2 carries + 1 scratch), not 64n−136. It beats the naive BCRS 60(n−1). Neither number is optimized. Measurement-based uncomputation of the scratch (an X-basis measurement plus a Clifford CZ^m fix-up, since p = ab) would plausibly cut a third Horner per T_c2, to about 32n−64 (not built).
2. **Relabel:** offset relabel + unsigned (BCRS or ours) needs no constant addition when Z is only used as a control. LITERATURE's "+1 per column breaks the carry trick / roughly doubles cost" is wrong for this use.
3. **No-go:** true only as the restricted theorem below. "Not Clifford+T" applies to our *line phases* (single-qutrit, ancilla-free), not to the carry *unitaries*.
4. The CC-X line-phase form in LITERATURE's Q4 table is wrong for control values other than (0,0). The level (5) is right.

## Details

### 1. Polynomials
`r1.py` interpolates over F_3 with exponents ≤ 2, so the representation is unique. Half carry: {a b²: 2, a² b: 2} = −ab(a+b). Full carry: monomials a b c (coefficient 1) and all a²b-type (coefficient 2) = e3 − e1e2, since e1e2 = Σ_sym a²b + 3abc. Degree 3 is intrinsic: it is the degree of the unique reduced polynomial.

### 2. Hierarchy levels and Clifford+T exactness
**Definition used.** C_1 is the Paulis up to phase. U ∈ C_k iff U P U† ∈ C_{k−1} for every Pauli P.

For a diagonal D = e^{2πiφ(x)}, conjugating Z-type Paulis is trivial. Conjugating X^a gives X^a·diag(e^{2πi(φ(x)−φ(x−a))}). C_{k−1} is closed under Pauli multiplication (k−1 ≥ 1), so:

> D ∈ C_k ⇔ Δ_aφ ∈ C_{k−1} for all a ≠ 0, with C_1 diagonals = φ affine in x with coefficients in (1/3)Z (mod global phase).

`r1.py` implements this exactly in integers mod 3^7. Sanity checks: T = diag(1,ζ9,ζ9^{-1}) and P9 are level 3, diag(1,1,ω) is level 2, Z is level 1.

**Table for diag(1,ζ9^a,ζ9^b), computed for all 81 (a,b):** level ≤ 3 ⇔ a+b ≡ 0 mod 3; otherwise level 4.

**Exactness theorem (derived).** U = λ·diag(1,ζ9^a,ζ9^b) lies in ⟨H,S,T⟩ for some λ iff a+b ≡ 0 mod 3.
- *If:* T^k times the Clifford diagonals (all ω^{αx+βx²}) gives every such diagonal.
- *Only if:* entries of the group lie in Z[1/3, ζ36] (because 1/√3 ∈ Z[1/3, ζ12]).
  - λ is an entry, |λ| = 1, and 3 has a single prime above it in Q(ζ36). Hence λ/3^k is a unit with all absolute values 1, so λ ∈ μ36 (Kronecker).
  - det F = −i, det S = ω, det T = 1. So det⟨H,S,T⟩ ⊂ μ12, confirmed on 3000 random words.
  - det(λD) = λ³ζ9^{a+b} ∈ μ12 forces ζ9^{a+b} ∈ μ3.
- *Two qutrits:* the same argument works for D⊗I (λ⁹ ∈ μ4, and every generator has det ∈ μ4).
- *Three or more qutrits:* the obstruction disappears.

**With an ancilla:** y += x² (our synthesis: 3 SUM + 3 P9), then diag(1,ζ9^{-1},ζ9) on y ∈ {0,1}, then uncompute. This gives exactly diag(1,ζ9^{-1},ζ9^{-1}) on the |0⟩-ancilla block: 7 P9, 6 SUM (`r2b_anc.py`).

**ζ27 lines:** ζ27 ∉ Q(ζ36). So no Clifford+P9 circuit with computational-basis ancillas implements them exactly.

### 3. The no-go, stated correctly
**Theorem.** Let a circuit be: a Clifford G on the target, then any network of SUM/affine-reversible gates and single-qutrit *diagonal* gates (or single-qutrit Clifford+T subcircuits that are diagonal overall) whose affine part composes to identity, then G†. Ancillas are allowed only in computational basis states and must be returned. If this circuit implements T_f with level(T_f) ≥ 4, then some line phase is not a single-qutrit Clifford+T diagonal.

*Proof.*
1. The middle is a product ∏_j g_j(ℓ_j(x)) with ℓ_j affine.
2. Each g_j∘ℓ_j has the level of g_j, since affine reversible maps are Clifford.
3. Diagonal C_k gates form a group, because Δ_a is a homomorphism (Cui–Gottesman–Krishna).
4. Restricting a level-≤3 diagonal to ancilla = 0 keeps it level ≤ 3, since restrictions of Δ's of Clifford diagonals are Clifford diagonals.
5. Conjugation by a Clifford preserves level.
6. Hence a level-≥4 T_f needs some g_j of level ≥ 4. By §2, such a g_j is not Clifford+T.

The carries are level 4 and CC-X is level 5 (`r1.py`), so the theorem applies.

**What it does not cover:**
- non-diagonal gates in the middle (Horner carries, built in §5, realize the same level-4 T_c2 with only Clifford+P9 and one scratch);
- magic or |+⟩ ancillas;
- Yeh–vdW's ancilla-free constructions;
- multi-qutrit Clifford+T replacements of a line phase on ≥ 3 qutrits.

LITERATURE's sentence "no relabelling … can make them Clifford+T" is fine, since all 6 level relabellings are affine, hence Clifford.

### 4. Di–Wei Fig. 11
Gate sequence read from the PDF page (top wire = control 1, middle wire = control 2):

R_y^{12}(−π/4), X^{12}[c2], R_y^{12}(−π/4), X^{12}[c1], R_y^{12}(π/4), X^{12}[c2], R_y^{12}(π/4), R_y^{01}(π/4), X^{01}[c2], R_y^{01}(π/4), X^{01}[c1], R_y^{01}(−π/4), X^{01}[c2], R_y^{01}(−π/4)

Every TCX is controlled on |1⟩. The result: |Tr(T†U)|/27 = 1, global phase 1, so it is exact. That is 6 TCX + 8 R_y.

### 5. Horner-based carries (built)
| object | P9 | SUM | scratch | check |
|---|---|---|---|---|
| Horner t += ab (our synthesis) | 4 | 7 | 0 | phases all a+b ≡ 0 mod 3 |
| T_c2: p+=ab; b+=a; t−=pb; b−=a; p−=ab | 12 | 23 | 1 | exact on all 27 inputs |
| T_c3, LITERATURE recipe (8 Horner) | 32 | 60 | 1 | exact on all 81 inputs |
| T_c3 = T_c2(a,b) · SUM · T_c2(a+b,c) · SUM† (6 Horner) | 24 | 48 | 1 | exact on all 81 inputs |
| adder, fused layout, 8-Horner T_c3 | 64n−136 (56, 120, 184, 248 for n = 3..6) | 110, 232, … | n−1 total | n = 3 exhaustive (729), n = 4 40 random, all exact with phase 1 |
| adder, 6-Horner T_c3 | **48n−96** (48, 96, 144, 192) | 98, 196, … | n−1 total | same checks |

### 6. Bocharov et al. 2016: what is in the paper
**In the paper:**
- the Carry gate list, with 2 non-Clifford reflections;
- mod-3^n: 1 ancilla, 2(n−1) Carry, 2n−1 SUM, depth 4(n−1) (in Carry/SUM units);
- §5.1 identities;
- Fig. S01,10 (5 C(X) + SWAP, verified);
- Fig. ΛΛ(Z) (9 SUM + 4 P9, verified, equal to ω^{ijk});
- Fig. C2(Z) (3 SUM + 3 P9, verified).

**Not in the paper:** any P9 or SUM total for the adder. 60(n−1) P9 and 78n−77 SUM + 8(n−1) SWAP are the agent's naive expansions, and the referee re-derives the same numbers.

A referee-built gate-level classical model of the Carry and of the §5.1 adder is correct for n ≤ 5.

### 7. Relabel
See the table. Also: setting the BCRS incoming-carry ancilla to 1 gives u1 + u2 + 1 ≡ Z mod 3^n, with carries still in {0,1}, i.e. the standard residue at zero cost. The offset (balanced) output form is the only case that needs a constant subtraction of (3^n−1)/2 (equivalently, adding (3^n+1)/2).

### 8. Recount
All numbers in RESULTS.md reproduce (see the table). The single-qutrit counts (26/32 at n = 3) also reproduce.

### 9. Other table entries
- **BRS 2017:**
  - 15 P9 per carry is for the classical-addend shift: each column needs one reflection.
  - 30m ≈ 19n P9; Table III gives 12n vs 19n.
  - "C2(INC) known to be 3 P9": all confirmed in the text.
  - The "12 P9 emulated Toffoli": per Li–Yeh, BRS needed a clean ancilla for 12 (15 without), and Li–Yeh get 12 ancilla-free.
- **Pavlidis–Floratos:** the paper states that the QFT uses (q²−q/2)(d−1)(2d−1) GCX, which is 10q²−5q at d = 3. Table 1 gives QFT and ADD the same leading cost, 4d²q². So ≈ 30q² for QFT+ADD+QFT† is a plausible leading-order derivation by the agent. The −5q subleading term is not established.
- **Faghih 8/27 vs 17/27:** the arithmetic is reproduced.
- **Unchecked:** Mondal, Faghih and other paywalled works; the Deaconu 2026 statement; the lookahead ancilla formulas.
