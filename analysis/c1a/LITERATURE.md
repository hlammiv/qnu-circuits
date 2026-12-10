# C1a literature: balanced-ternary quantum adders vs unsigned qutrit adders

> **Errata (2026-12-10, from two independent referees).** Read with `REFEREE_TECHNICAL.md`, `REFEREE_REFERENCES.md` and `RESOURCES.md`; those supersede this file where they disagree.
> - **Relabel claim is wrong for our use.** Offset relabel + an unsigned adder needs NO constant correction when Z is only a lookup control; carries stay in {0,1}. Output s = Z + 3^n − 1 (mod 3^n), one-to-one. Verified by both the referee and the built `balanced_bcrs_adder`.
> - **FT comparison superseded.** Built and tested: BCRS 60(n−1) T; our exact Clifford+T adder 72n−144 T (`ours_ripple_adder_exact_ft`). The referee built a better 48n−96 T variant (Horner, n−1 ancillas) that is not yet in the repo. All are unoptimized upper bounds.
> - **"No-go" holds only in restricted form.** Our single-qutrit carry LINE phases are not single-qutrit Clifford+T (diag(1, ζ9^a, ζ9^b) is Clifford+T iff a+b ≡ 0 mod 3), but with one clean ancilla they are exact (7 P9, 6 SUM). The carry unitaries themselves are permutations and exactly Clifford+T.
> - **CC-X line phases:** the level (5) is right; the diag(1, ζ27^∓, ζ27^±) form holds only for control values (0,0).
> - **References:** Pavlidis–Floratos is ≈15q²−5q GCX, not 30q²; Bullock–O'Leary–Brennen do NOT use Gray codes; Li–Yeh 2026 do give CX counts; Glaudell 2019 is exact canonical forms, not approximate synthesis; BRS 2017 ancilla counts are wrong in the table; Satoh et al. 2007 EXISTS (Keio AQUA two-page abstract). Missed priors: Toffano–Dubois 2017 (balanced half-adder as observables), Ilyas et al. 2022, Kurt et al. 2024.


## Verdict

Balanced-ternary *reversible/quantum* adders already exist, but only in the multiple-valued-logic / reversible-logic literature, and only as single-cell (half/full adder) designs:
- Mondal et al., ISMVL 2013;
- Faghih et al. 2023, which calls itself the first *quantum* balanced-ternary design.

These works use the Muthukrishnan–Stroud "quantum cost" metric, with garbage and constant inputs. We did not find an n-trit, garbage-free, in-place balanced-ternary quantum adder with exact native two-qutrit counts, and we found none with fault-tolerant counts. The quantum-circuit literature (Bocharov et al. 2016; Bocharov–Roetteler–Svore 2017) treats only unsigned {0,1,2} arithmetic. Our adder is therefore **new as an artifact**: it is balanced, in place, mod 3^n, exhaustively verified, and comes with closed-form SUM counts. **Methodologically it is incremental.** The synthesis route (Fourier-conjugate the target, then a qutrit phase polynomial on affine "lines", then a SUM walk) is the qutrit phase-polynomial method. Bocharov et al. 2016 §5.3 already use it explicitly for the qutrit Toffoli (Horner/ΛΛZ) and for C₂(Z). Yang et al. 2025 (qudit phase gadgets) and the qubit Gray-code/phase-polynomial literature generalize it.

**Near-term (SUM count):** we found no published qutrit adder, balanced or unsigned, with a lower explicit two-qutrit count. The SUM-level expansion of Bocharov et al. is ≈3× more SUMs (our derivation, below).

**Fault-tolerant:** our circuit is not directly competitive.
- Its single-qutrit phases are Clifford-hierarchy level 4 (carries) and level 5 (CC-X). This puts them outside the qutrit Clifford+T diagonal group.
- A Horner-gate rewrite of our carries gives ≈64n P9, versus ≈60n P9 for the Bocharov et al. unsigned ripple adder. So it is comparable, not better.
- Our ancilla count (n−2) is worse than Bocharov's 1.

**Not superseded, but the paper should not claim the synthesis method as new.**

## Comparison table

Units: "2q" = two-qudit entangling gates of the gate set named. P9 = qutrit T gate diag(ζ9^{-1},1,ζ9) (Clifford-equivalent to the Howard–Vala T); it is the non-Clifford resource of the "supermetaplectic" basis. n = number of trits.

| paper | encoding | gate set | 2q gate count | non-Clifford count | ancillas | depth | notes |
|---|---|---|---|---|---|---|---|
| **This work** (`qnu/arith.py`, RESULTS.md) | balanced {−1,0,1} as levels {2,0,1} | 1-qutrit + SUM/SUM† | **28n−53** SUM (fused, n≥3); 30n−58 (half) | 16n−28 (fused) / 24n−48 (half) generic 1-qutrit phases, **level 4** (not Clifford+T phases, see Q4) | n−2 | 2q depth 25n−48 (fused), 20n−37 (half) | ripple, mod 3^n, in place; exhaustive check n≤5. CC-X = 9 SUM |
| This work, FT rewrite (our estimate, not built) | balanced | Clifford + P9 | (≈9 SUM per Horner, not optimized) | **64n−136 P9** (12 per T_c2, 32 per T_c3) | n−1 | — | Horner-based carries, classically verified (see Q4) |
| Bocharov, Cui, Roetteler, Svore 2016 [Bocharov:2016wjv] | unsigned {0,1,2} | Clifford + C(X), or Clifford + P9 | not stated. Our naive expansion of their figures: ≈38 SUM + 4 SWAP per Carry, so ≈78n−77 SUM + 8(n−1) SWAP for mod 3^n | 2 non-Clifford reflections per Carry (§3.1). Each = 5 C(X) = 15 P9 (BRS 2017 §III B), so ≈**60(n−1) P9** for mod 3^n (derived) | **1** | 4(n−1) Carry/SUM layers (mod 3^n, §4.1); 2 non-Clifford layers per Carry | ripple (Cuccaro-like) + log-depth lookahead (n−ω(n)−⌊log n⌋ ancillas). The trick needs carries ∈ {0,1}, so it does not carry over to balanced |
| Bocharov, Roetteler, Svore 2017 [Bocharov:2017lmy] | unsigned (and binary emulated in qutrits) | Clifford + P9; metaplectic | not stated | classical-quantum ternary additive shift ≈ 30m P9 (m trits); 15 P9 per carry; emulated qubit Toffoli 12 P9 (§III A–B, Table III) | 0–1 | P9-depth 10m with 1 ancilla | for Shor; one addend classical |
| Pavlidis & Floratos 2021 [Pavlidis:2017vwk] | unsigned, d-ary | GCX (value-controlled 2-level X) + rotations | ≈30q²−5q GCX for QFT+ADD+QFT† at d=3 (our derivation from Fig. 15) | arbitrary angles 2π/3^k (not exact FT) | 0 | O(d²q) (Table 1) | Draper-style qudit adder |
| Mondal, Sarkar, Saha, Chakraborty 2013 [Mondal:2013ismvl] | **balanced** | balanced-ternary reversible gates | not accessible (paywalled) | n/a | not accessible | n/a | half/full adder, multiplier gate |
| Faghih, Taheri, Navi, Bagherzadeh 2023 [Faghih:2023suscom] | **balanced** | 1-qutrit shifts + Muthukrishnan–Stroud | not accessible. Abstract (via search): multipliers improve by 17% (2×2) and 34% (3×3) in quantum cost | n/a | not accessible | n/a | full/half adder cells + partial-product generators. Abstract: balanced FA carry fires on 8/27 inputs vs 17/27 unsigned |
| Monfared, Ciriani, Haghparast 2025 [Monfared:2025jpa] | **balanced** | MS-type | comparator, not adder; "65% reduction in quantum cost" (abstract) | n/a | — | — | shows that balanced-ternary quantum circuits are an active MVL topic |
| Khan & Perkowski 2007; Satoh et al. 2007; Haghparast et al. 2017; Asadi et al. 2020 | unsigned | Muthukrishnan–Stroud | QC 7 (HA), 14 (FA) for Haghparast 2017 (abstract); others not checked | n/a | Satoh: n (per Bocharov) | O(n) | MVL quantum-cost metric, not comparable to SUM counts |
| Di & Wei 2011 [Di:2011cvl] (building block) | — | TCX (value-controlled 2-level X) + 1-qutrit rotations | **CC-X^{+1} on \|11⟩: 6 TCX** + 8 R_y (Fig. 11; **we verified it numerically: exact, global phase only**) | not FT | 0 | 6 | beats our 9 in raw entangler count, but TCX ≠ SUM (TCX is non-Clifford) |
| Bocharov et al. 2016 §5.3 (building block) | — | SUM + P9 | Horner \|i,j,k+ij⟩: 9 SUM-type (counted from Fig. ΛΛZ); C(X): 3 SUM | Horner: 4 P9; C(X): 3 P9 | 0 | — | the same phase-polynomial idea as ours |
| Yeh & van de Wetering 2022 [Yeh:2022eow]; Li & Yeh 2026 [Li:2026jvw] | — | qutrit Clifford+T | not stated | \|22⟩-controlled X+1 exact, ancilla-free (Lemma 3, no number stated); \|22⟩-X12: 51 T; \|2⟩-X±1: 3 T (Li–Yeh App. D.3) | 0 | — | every ternary reversible function is ancilla-free Clifford+T |

## Per-paper notes

**Balanced ternary (signed digits)**
- Mondal et al. 2013 (ISMVL, 10.1109/ISMVL.2013.53). This is the earliest balanced-ternary *reversible* adder we found: synthesis of balanced-ternary reversible logic, half/full adders and a multiplier gate. Gate counts and ancillas could not be read (IEEE paywall, no abstract in Crossref/S2). It is not a quantum-circuit paper in the SUM/Clifford sense.
- Faghih et al. 2023 (Sust. Comput. 40, 100908). Balanced FA/HA plus partial-product generators, costed in Muthukrishnan–Stroud quantum cost; it claims to be the first quantum balanced-ternary design. The numbers above come from the abstract as returned by search. The full text is paywalled; it was not read and nothing is verified.
- Monfared et al. 2025 (J. Phys. A 58, 245305). Balanced-ternary reversible comparator (1-trit and n-trit). It is relevant as a "balanced ternary on qutrits" precedent, not an adder.
- Gundersen & Berg ISMVL 2006 and El-Slehdar et al. 2013 are classical CMOS/memristor balanced adders. They are not reversible, so do not cite them as quantum precedents.
- None of these has an in-place n-trit ripple adder, fault-tolerant costs, or an exhaustive unitary check.

**Unsigned qutrit/qudit adders**
- Bocharov et al. 2016 (anchor).
  - Carry = S_{00,22} + C(S_{0,1}) + 2 SUM + 2 SWAP, with 2 non-Clifford gates (§3.1).
  - Mod-3^n ripple adder: 1 ancilla, 2(n−1) Carry, 2n−1 SUM, depth 4(n−1) (§4.1).
  - It relies on carries never being 2 (§3.1). In balanced ternary the carry takes all three values on all 27 inputs, so this don't-care trick is unavailable. This is a good point for the paper.
  - Two-qutrit counts are never given: the non-Clifford reflections are treated as units.
- Bocharov–Roetteler–Svore 2017. The best source for FT magic-state counts of ternary ripple shifts.
  - 15 P9 per carry. Both reflection types reduce to 5 C(X) = 15 P9 (§III B, citing [8] §5.1).
  - Horner = 4 P9. An emulated qubit Toffoli = 12 P9 (Cor. 8).
  - Table III compares ternary and emulated-binary shifts: 12n vs 19n P9 uncontrolled.
- Pavlidis & Floratos 2021. The only Draper/QFT qudit adder with explicit costs.
  - Arbitrary-angle rotations, so it is near-term only.
  - Our two-qutrit estimate ≈30q² (from Fig. 15: each controlled R_k is (d−1)(2d−1) = 10 GCX at d = 3). The quadratic scaling loses to ours for all n ≥ 2.
- Agrawal et al. 2025 (PRA 111, 032408). Qudit QFT adder: noise vs banding (approximate QFT). No new gate counts relevant here.
- Khan & Perkowski 2007 (J. Syst. Arch. 53, 453): unsigned parallel adder/subtractor with partial lookahead, MS gates. Satoh, Nagayama, Van Meter 2007 (AQIS): **UNVERIFIED**. We found no DOI or arXiv; it is known only through Bocharov's citation (n ancillas). Miller–Dueck–Maslov ISMVL 2004: synthesis method demonstrated on a 3-input ternary adder. Haghparast et al. 2017 and Asadi et al. 2020 (QIP): MS-cost cell designs.
- Qutrit-assisted *binary* arithmetic is a different problem: qutrits are used as temporary ancilla space for qubit adders. Cite it only for context, not as a competitor. Examples:
  - Gokhale et al. 2019: qubit Toffoli with 3 two-qutrit gates; log-depth generalized Toffoli.
  - Baker–Duckering–Chong 2020.
  - Saha–Chattopadhyay–Chakrabarti 2023.

**Synthesis/building blocks**
- Di & Wei 2011 (arXiv:1105.5485).
  - Fig. 11 synthesizes the "typical ternary Toffoli" (target +1 iff both controls are |1⟩) with 6 TCX + 8 R_y^{(ij)}(±π/4).
  - We rebuilt it in numpy (R_y(θ) = exp(−iθσ_y/2) on the level pair, TCX controlled on |1⟩). It equals CC-X^{+1} exactly, up to global phase.
  - Its 2-level controlled-X gates are not Clifford, and as Yeh–vdW note they are not fault-tolerant without code switching.
- Di & Wei 2013 (PRA 87, 012325) and 2015 (PRA 92, 062317): general multivalued synthesis. They exist (verified via Crossref), but their counts were not checked.
- Yeh & van de Wetering 2022; Li & Yeh 2026. These give exact ancilla-free Clifford+T constructions of all value-controlled qutrit permutations. Explicit T-counts appear only for some gates (3 for |2⟩-X±1; 51 for |22⟩-X12).
- Zi, Li, Sun 2023: linear-size multi-controlled qudit Toffoli, ancilla-free for odd d. Asymptotic; no small-n constants were checked.
- Yang, Xu, Tian, Sun 2025 (arXiv:2504.12710): qudit phase gadgets. Any diagonal is a product of gadgets (SUM fan-in, then a 1-qudit phase on ⟨s,x⟩, then uncompute), with a transform between the diagonal and the gadget angles, plus Gray-code ordering. This is the general form of our step 2–3.
- Bullock, O'Leary, Brennen 2005: qudit Gray-code/QR synthesis; asymptotic two-qudit counts for generic unitaries.
- Amy–Maslov–Mosca 2014; Amy–Azimzadeh–Mosca 2018: qubit phase-polynomial and Gray-synth parity-network synthesis.
- Howard–Vala 2012; Campbell–Anwar–Browne 2012; Cui–Gottesman–Krishna 2017: the qutrit T gate, its distillation, and diagonal Clifford-hierarchy levels.
- Glaudell–Ross–Taylor 2019: single-qutrit Clifford+T canonical forms, T-optimal. Deaconu 2026: exact synthesis of unitaries over Z[1/3, ζ_{3^k}] with one clean ancilla.

## Q3: is the "Fourier-conjugate → phase polynomial → SUM walk" construction known?

**Yes, in substance.**
- Bocharov et al. 2016 §5.3 ("Construction of diagonal gates from polynomial expressions"):
  - They write any diagonal in their group D as ζ9^{Σ_f A_f f(x)} · ζ3^{quadratic}, with f running over affine linear forms on F_3^n.
  - They implement it as SUM networks with P9 on the lines.
  - They do this explicitly for ΛΛ(Z) (7 linear forms) and C₂(Z), and then get Horner = (1⊗1⊗H)·ΛΛ(Z)·(…)† and C₂(X) by Fourier (H) conjugation of the target. That is exactly our step 1.
  - Their remark credits the qubit analogue (Amy et al.).
- Yang et al. 2025 give the general qudit phase-gadget version, with arbitrary angles and a Fourier-type transform between the diagonal and the gadget parameters.
- Gray-code ordering for qudit diagonals goes back to Bullock–O'Leary–Brennen 2005 and is used again in Yang et al.

What is specific to us:
- (a) real-valued Fourier lifting over Z_3^{m+1} with *generic* angles (Bocharov restrict to ζ9 / level 3);
- (b) the exact BFS-optimal closed walk on the torus Z_3^m;
- (c) applying it to the balanced carries, where the zero Fourier weight on k1+k2 ≡ 0 gives 6 lines and a walk of 7.

This is a nice observation, not a new method.

**CC-X count.** Our CC-X^{±1} (any control values) uses 9 SUM and no ancilla. The comparators we found:
- Di & Wei Fig. 11: **6 two-qutrit TCX gates**, exact, no ancilla. We verified this. It is the best ancilla-free entangler count we found for a doubly-value-controlled X^{+1}, but its entangler is a value-controlled two-level X, not SUM.
- Bocharov et al. qutrit Toffoli (Horner, *soft* controls |i,j,k+ij⟩): 9 SUM-type + 4 P9. That is the same SUM count as ours, but for a different (level-3) gate.
- Through Horner ↔ C(X) equivalences (Bocharov §5.1), a hard-controlled CC-X costs several Horner/C(X) gates. That is more than 9 SUM.
- Yeh–vdW / Li–Yeh do not report CSUM counts.
- No proven lower bound exists. The qubit analogue is that a Toffoli needs 6 CNOTs, and that bound is proven optimal.

**Verdict on 9:** our 9 SUM is the best SUM-native count we found for a hard-controlled CC-X, but in raw entangler count it is beaten by Di–Wei's 6 TCX. Which number matters depends on the hardware entangler: SUM/CZ-type versus level-selective controlled gates. On transmon/ion qutrits a TCX/MS-type gate is often the natural native gate.

## Q4: fault-tolerant view

We computed the line phases θ_l from `_line_functions` and their Clifford-hierarchy level by exact brute-force recursion on diagonal gates. The script is in the session scratchpad. It reproduces Howard–Vala: diag(1,ζ9,ζ9^{-1}) is level 3.

| gate | lines | single-line phase (up to global) | level of line phase | level of whole T_f |
|---|---|---|---|---|
| CC-X^{±1}, any control values | 9 | diag(1, ζ27^{∓1}, ζ27^{±1}) | **5** | **5** |
| half carry T_c2 (and its uncompute form) | 6 | diag(1, ζ9^{∓1}, ζ9^{∓1}) | **4** | **4** |
| full carry T_c3 | 8 | diag(1, ζ9^{∓1}, ζ9^{∓1}) | **4** | **4** |
| (control) qutrit Toffoli t+=ab | — | ζ9-type | 3 | 3 |

What this means:
- The angles are not multiples of 2π/3, so they are not Clifford. The carries use 2π/9 multiples, but in a level-4 pattern, not the T pattern. CC-X uses 2π/27.
- The balanced carries are cubic over F_3:
  - half carry c = −ab(a+b);
  - full carry c = abc − (a+b+c)(ab+bc+ca) = e3 − e1e2.
  - (Interpolated; Bocharov's unsigned carry is e3 − e1e2 − e2.)
- So ω^{c·t} has degree 4 and the diagonal is level 4. CC-X is degree 5 (hard controls are quadratic).
- A pure phase polynomial (affine SUM network plus single-qutrit diagonals) with only Clifford+T phases can produce only level ≤3 diagonals (Bocharov's group D). **Therefore no relabelling of our ancilla-free phase-polynomial circuits can make them Clifford+T.**
- For FT use, the 16n−28 line phases would each need:
  - approximate synthesis (≈O(log 1/ε) T each, Glaudell–Ross–Taylor-type); or
  - exact synthesis with an ancilla (the carry phases have entries in Z[ζ9], so this is possible per Deaconu 2026; CC-X's ζ27 entries are not); or
  - a different circuit.
- The FT-native alternative, which we checked classically on all inputs:
  - **half carry:** p += ab (Horner), t −= p·(a+b) (Horner, with a SUM conjugation), p −= ab. That is 3 Horner = **12 P9**, 1 clean scratch qutrit.
  - **full carry:** p += ab; t += p·c; p += bc + ca; c := a+b+c; t −= p·c; restore c; then uncompute p. That is 8 Horner = **32 P9**, 1 scratch qutrit.
  - With the fused ripple layout this gives **64n−136 P9** (n≥3), against Bocharov's unsigned ≈60(n−1) P9 (derived).
  - It costs more SUMs: each Horner is about 9 SUM-type gates (Bocharov's ΛΛZ figure), so a T_c2 costs 29 SUM against our 7.
  - So there is a genuine near-term vs FT trade-off between our phase-polynomial carries and Horner-based carries.

## Recommended comparisons for the paper

1. **Near-term (two-qutrit count):**
   - **Table:** ours 28n−53 SUM, n−2 ancillas.
   - **Bocharov et al. 2016, expanded to SUM:** ≈78n−77 SUM plus SWAPs, 1 ancilla. State clearly that this expansion is ours and that they did not optimize for SUM.
   - **Offset relabel + Bocharov:** our balanced → unsigned relabel needs an extra constant addition of (3^n−1)/2. Equivalently, every column is an unsigned full adder with an extra +1, and that +1 breaks Bocharov's carry ∈ {0,1} trick. So the relabel roughly doubles the cost; give a number if C1a.5 is done.
   - **Draper-style qudit QFT adder (Pavlidis–Floratos):** O(q²) arbitrary-angle gates.
   - **Building blocks:** quote CC-X 9 SUM against Di–Wei 6 TCX, explaining the different entangler; and Horner 9 SUM / 4 P9 against our T_c2 7 SUM.
2. **Fault-tolerant:** report the P9 / qutrit-T count for a Clifford+T version (Horner-based carries, 64n−136 P9) next to Bocharov ≈60(n−1) P9 and BRS 2017's 15 P9 per carry. Say explicitly that the near-term circuit uses level-4 phases and is not FT-native.
3. **Ancillas:** acknowledge n−2 against Bocharov's 1 (Cuccaro-style). A Cuccaro-style balanced variant is the obvious open improvement.
4. **Priority statement:**
   - cite Mondal 2013 and Faghih 2023 as prior balanced-ternary reversible/quantum adder *cells* (MS-cost metric);
   - cite Bocharov 2016 §5.3, Yang 2025 and Amy et al. for the synthesis method;
   - claim novelty only for the verified, in-place, garbage-free n-trit balanced adder with explicit native counts and its use for signed momentum registers.

## Reference verification

Verified (arXiv abstract, INSPIRE record, or Crossref DOI record):
- 1512.03824; 1605.02756; 1105.5485; 2204.00552; 2603.04548; 1905.10481; quant-ph/0410116; 2504.12710; 1707.08834; 2303.12979; 2212.11305; 2002.10592; 2310.11514; 1206.1598; 1205.3104; 1608.06596; 1803.05047; 2612.11384; 1712.01859; quant-ph/0410184; quant-ph/0008033.
- DOI records: 10.1109/ISMVL.2013.53; 10.1016/j.suscom.2023.100908; 10.1088/1751-8121/ade1b8; 10.1016/j.sysarc.2007.01.007; 10.1109/ISMVL.2004.1319923; 10.1103/PhysRevA.62.052309; 10.1103/PhysRevA.87.012325; 10.1103/PhysRevA.92.062317; 10.1109/TCAD.2014.2341953; 10.1007/s11128-017-1735-3; 10.1007/s11128-020-02707-4.

Contents read: Bocharov 2016 (local source); BRS 2017, Di–Wei 2011, Yeh–vdW 2022, Li–Yeh 2026, Yang 2025, Pavlidis–Floratos (PDFs).

Contents not read (paywalled; existence verified only): Mondal 2013, Faghih 2023, Khan–Perkowski 2007, Haghparast 2017, Asadi 2020, Di–Wei 2013/2015.

**UNVERIFIED:** Satoh, Nagayama, Van Meter, "A reversible ternary adder for quantum computation", AQIS 2007 (no DOI or arXiv found; cited only through Bocharov et al.).

## BibTeX

```bibtex
% ---- INSPIRE entries (format=bibtex from inspirehep.net) ----
@article{Bocharov:2016wjv,
    author = "Bocharov, Alex and Cui, Shawn X. and Roetteler, Martin and Svore, Krysta M.",
    title = "{Improved quantum ternary arithmetic}",
    eprint = "1512.03824", archivePrefix = "arXiv", primaryClass = "quant-ph",
    doi = "10.26421/QIC16.9-10-8",
    journal = "Quant. Inf. Comput.", volume = "16", number = "9-10", pages = "0862--0884", year = "2016"
}
@article{Bocharov:2017lmy,
    author = "Bocharov, Alex and Roetteler, Martin and Svore, Krysta M.",
    title = "{Factoring with qutrits: Shor's algorithm on ternary and metaplectic quantum architectures}",
    eprint = "1605.02756", archivePrefix = "arXiv", primaryClass = "quant-ph",
    doi = "10.1103/PhysRevA.96.012306",
    journal = "Phys. Rev. A", volume = "96", number = "1", pages = "012306", year = "2017"
}
@article{Di:2011cvl,
    author = "Di, Yao-Min and Wei, Hai-Rui",
    title = "{Elementary gates for ternary quantum logic circuit}",
    eprint = "1105.5485", archivePrefix = "arXiv", primaryClass = "quant-ph",
    month = "5", year = "2011"
}
@article{Di:2013qvb,
    author = "Di, Yao-Min and Wei, Hai-Rui",
    title = "{Synthesis of multivalued quantum logic circuits by elementary gates}",
    doi = "10.1103/PhysRevA.87.012325",
    journal = "Phys. Rev. A", volume = "87", pages = "012325", year = "2013"
}
@article{Yeh:2022eow,
    author = "Yeh, Lia and van de Wetering, John",
    title = "{Constructing all qutrit controlled Clifford+T gates in Clifford+T.}",
    eprint = "2204.00552", archivePrefix = "arXiv", primaryClass = "quant-ph",
    doi = "10.1007/978-3-031-09005-9_3",
    journal = "Lect. Notes Comput. Sci.", volume = "13354", pages = "28", year = "2022"
}
@article{Li:2026jvw,
    author = "Li, Christine and Yeh, Lia",
    title = "{Transversal AND in quantum codes}",
    eprint = "2603.04548", archivePrefix = "arXiv", primaryClass = "quant-ph",
    doi = "10.1007/978-3-032-30839-9_1",
    journal = "Lect. Notes Comput. Sci.", volume = "16626", pages = "3", year = "2026"
}
@inproceedings{Gokhale:2019ujm,
    author = "Gokhale, Pranav and Baker, Jonathan M. and Duckering, Casey and Brown, Natalie C. and Brown, Kenneth R. and Chong, Frederic T.",
    title = "{Asymptotic improvements to quantum circuits via qutrits}",
    booktitle = "{Proceedings of the 46th International Symposium on Computer Architecture (ISCA)}",
    eprint = "1905.10481", archivePrefix = "arXiv", primaryClass = "quant-ph",
    doi = "10.1145/3307650.3322253", pages = "554", year = "2019"
}
@article{Bullock:2004oum,
    author = "Bullock, Stephen S. and O'Leary, Dianne P. and Brennen, Gavin K.",
    title = "{Asymptotically optimal quantum circuits for d-level systems}",
    eprint = "quant-ph/0410116", archivePrefix = "arXiv",
    doi = "10.1103/PhysRevLett.94.230502",
    journal = "Phys. Rev. Lett.", volume = "94", pages = "230502", year = "2005"
}
@article{Yang:2025wcj,
    author = "Yang, Shuai and Xu, Lihao and Tian, Guojing and Sun, Xiaoming",
    title = "{Quantum circuit synthesis with qudit phase gadget method}",
    eprint = "2504.12710", archivePrefix = "arXiv", primaryClass = "quant-ph",
    year = "2025"
}
@article{Pavlidis:2017vwk,
    author = "Pavlidis, Archimedes and Floratos, Emmanuel",
    title = "{Quantum-Fourier-transform-based quantum arithmetic with qudits}",
    eprint = "1707.08834", archivePrefix = "arXiv", primaryClass = "quant-ph",
    doi = "10.1103/PhysRevA.103.032417",
    journal = "Phys. Rev. A", volume = "103", pages = "032417", year = "2021"
}
@article{Agrawal:2023jsi,
    author = "Agrawal, Gaurang and Konar, Tanoy Kanti and Lakkaraju, Leela Ganesh Chandra and De, Aditi Sen",
    title = "{Tradeoff between noise and banding in a quantum adder with qudits}",
    eprint = "2310.11514", archivePrefix = "arXiv", primaryClass = "quant-ph",
    doi = "10.1103/PhysRevA.111.032408",
    journal = "Phys. Rev. A", volume = "111", pages = "032408", year = "2025"
}
@article{Zi:2023drn,
    author = "Zi, Wei and Li, Qian and Sun, Xiaoming",
    title = "{Optimal Synthesis of Multi-Controlled Qudit Gates}",
    eprint = "2303.12979", archivePrefix = "arXiv", primaryClass = "quant-ph",
    year = "2023"
}
@article{Saha:2022ibf,
    author = "Saha, Amit and Chattopadhyay, Anupam and Chakrabarti, Amlan",
    title = "{Robust Quantum Arithmetic Operations with Intermediate Qutrits in the NISQ-era}",
    eprint = "2212.11305", archivePrefix = "arXiv", primaryClass = "quant-ph",
    doi = "10.1007/s10773-023-05339-3",
    journal = "Int. J. Theor. Phys.", volume = "62", pages = "92", year = "2023"
}
@article{Muthukrishnan:2000eye,
    author = "Muthukrishnan, Ashok and Stroud, Jr., C. R.",
    title = "{Multivalued logic gates for quantum computation}",
    doi = "10.1103/PhysRevA.62.052309",
    journal = "Phys. Rev. A", volume = "62", pages = "052309", year = "2000"
}
@article{Howard:2012wif,
    author = "Howard, Mark and Vala, Jiri",
    title = "{Qudit versions of the qubit pi/8 gate}",
    eprint = "1206.1598", archivePrefix = "arXiv", primaryClass = "quant-ph",
    doi = "10.1103/PhysRevA.86.022316",
    journal = "Phys. Rev. A", volume = "86", pages = "022316", year = "2012"
}
@article{Campbell:2012olh,
    author = "Campbell, Earl T. and Anwar, Hussain and Browne, Dan E.",
    title = "{Magic-State Distillation in All Prime Dimensions Using Quantum Reed-Muller Codes}",
    eprint = "1205.3104", archivePrefix = "arXiv", primaryClass = "quant-ph",
    doi = "10.1103/PhysRevX.2.041021",
    journal = "Phys. Rev. X", volume = "2", pages = "041021", year = "2012"
}
@article{Cui:2016bxt,
    author = "Cui, Shawn X. and Gottesman, Daniel and Krishna, Anirudh",
    title = "{Diagonal gates in the Clifford hierarchy}",
    eprint = "1608.06596", archivePrefix = "arXiv", primaryClass = "quant-ph",
    doi = "10.1103/PhysRevA.95.012329",
    journal = "Phys. Rev. A", volume = "95", pages = "012329", year = "2017"
}
@article{Glaudell:2019wyv,
    author = "Glaudell, Andrew N. and Ross, Neil J. and Taylor, Jacob M.",
    title = "{Canonical forms for single-qutrit Clifford+T operators}",
    eprint = "1803.05047", archivePrefix = "arXiv", primaryClass = "quant-ph",
    doi = "10.1016/j.aop.2019.04.001",
    journal = "Annals Phys.", volume = "406", pages = "54", year = "2019"
}
@article{Deaconu:2026naz,
    author = "Deaconu, Mark",
    title = "{An Arithmetic Characterization of Clifford-Cyclotomic Circuits}",
    eprint = "2612.11384", archivePrefix = "arXiv", primaryClass = "quant-ph",
    year = "2026"
}
@article{Amy:2013hrf,
    author = "Amy, Matthew and Maslov, Dmitri and Mosca, Michele",
    title = "{Polynomial-Time T-Depth Optimization of Clifford+T Circuits Via Matroid Partitioning}",
    doi = "10.1109/TCAD.2014.2341953",
    journal = "IEEE Trans. Comput.-Aided Des. Integr. Circuits Syst.", volume = "33", number = "10",
    pages = "1476--1489", year = "2014"
}
@article{Amy:2018oae,
    author = "Amy, Matthew and Azimzadeh, Parsiad and Mosca, Michele",
    title = "{On the controlled-NOT complexity of controlled-NOT--phase circuits}",
    eprint = "1712.01859", archivePrefix = "arXiv", primaryClass = "quant-ph",
    doi = "10.1088/2058-9565/aad8ca",
    journal = "Quantum Sci. Technol.", volume = "4", pages = "015002", year = "2018"
}
@article{Cuccaro:2004xxx,
    author = "Cuccaro, Steven A. and Draper, Thomas G. and Kutin, Samuel A. and Moulton, David Petrie",
    title = "{A new quantum ripple-carry addition circuit}",
    eprint = "quant-ph/0410184", archivePrefix = "arXiv", year = "2004"
}
@article{Draper:2000vuj,
    author = "Draper, Thomas G.",
    title = "{Addition on a Quantum Computer}",
    eprint = "quant-ph/0008033", archivePrefix = "arXiv", year = "2000"
}

% ---- Not on INSPIRE: entries built from Crossref DOI records ----
@inproceedings{Mondal:2013ismvl,
    author = "Mondal, Bikromadittya and Sarkar, Pradyut and Saha, P. K. and Chakraborty, Susanta",
    title = "{Synthesis of Balanced Ternary Reversible Logic Circuit}",
    booktitle = "{2013 IEEE 43rd International Symposium on Multiple-Valued Logic (ISMVL)}",
    pages = "334--339", year = "2013", doi = "10.1109/ISMVL.2013.53"
}
@article{Faghih:2023suscom,
    author = "Faghih, Ehsan and Taheri, MohammadReza and Navi, Keivan and Bagherzadeh, Nader",
    title = "{Efficient realization of quantum balanced ternary reversible multiplier building blocks: A great step towards sustainable computing}",
    journal = "Sustainable Computing: Informatics and Systems", volume = "40", pages = "100908",
    year = "2023", doi = "10.1016/j.suscom.2023.100908"
}
@article{Monfared:2025jpa,
    author = "Taheri Monfared, Asma and Ciriani, Valentina and Haghparast, Majid",
    title = "{Balanced ternary reversible comparator for qutrit quantum circuits}",
    journal = "J. Phys. A: Math. Theor.", volume = "58", pages = "245305",
    year = "2025", doi = "10.1088/1751-8121/ade1b8"
}
@article{Khan:2007jsa,
    author = "Khan, Mozammel H. A. and Perkowski, Marek A.",
    title = "{Quantum ternary parallel adder/subtractor with partially-look-ahead carry}",
    journal = "J. Syst. Archit.", volume = "53", number = "7", pages = "453--464",
    year = "2007", doi = "10.1016/j.sysarc.2007.01.007"
}
@inproceedings{Miller:2004ismvl,
    author = "Miller, D. Michael and Dueck, Gerhard W. and Maslov, Dmitri",
    title = "{A synthesis method for MVL reversible logic}",
    booktitle = "{Proceedings 34th International Symposium on Multiple-Valued Logic (ISMVL)}",
    pages = "74--80", year = "2004", doi = "10.1109/ISMVL.2004.1319923"
}
@article{Haghparast:2017qip,
    author = "Haghparast, Majid and Wille, Robert and Taheri Monfared, Asma",
    title = "{Towards quantum reversible ternary coded decimal adder}",
    journal = "Quantum Inf. Process.", volume = "16", pages = "284",
    year = "2017", doi = "10.1007/s11128-017-1735-3"
}
```
