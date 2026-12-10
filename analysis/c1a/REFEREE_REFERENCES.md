# Referee report on the references in LITERATURE.md (C1a)

Scope: every reference cited in `LITERATURE.md`. For each one we checked (a) that it exists with the stated metadata and (b) every claim the review attributes to it.

Sources used:
- arXiv API and arXiv PDFs (full text read where marked "text");
- INSPIRE (`/api/arxiv/<id>`, `/api/doi/<doi>`, BibTeX);
- Crossref (`/works/<doi>`);
- OpenAlex for abstracts that Crossref and S2 elide (Mondal 2013, MDM 2004);
- the local LaTeX source of 1512.03824;
- the Keio AQUA publication page for Satoh et al.

Paywalled items (ScienceDirect, Springer, IEEE) could not be opened; claims about them are marked **abstract-only** or **unverifiable**.

Verdict keys:
- CONFIRMED: the source says it.
- WRONG: the source contradicts it, or the number is wrong.
- OVERSTATED: true in part, but stronger than the source supports.
- abstract-only: confirmed from the abstract only.
- unverifiable: the text could not be accessed.

## 1. Reference-by-reference table

| reference | exists? (source) | metadata corrections | attributed claims → verdict | notes |
|---|---|---|---|---|
| Bocharov, Cui, Roetteler, Svore, QIC 16 (2016) 862, arXiv:1512.03824 | yes (arXiv, INSPIRE, Crossref; local .tex read in full) | none. arXiv title is "...Arithmetics"; the journal/INSPIRE title is "...Arithmetic". | Carry = S_{00,22} + C(S_{0,1}) + 2 SUM + 2 SWAP, 2 non-Clifford, non-Clifford depth 2 (§3.1): **CONFIRMED**. Relies on carry ∈ {0,1} (§3.1): **CONFIRMED** ("every carry trit c_i can only be either 0 or 1"). c_out = 2(1+a+b+c)(ab+ac+bc)+abc ≡ e3 − e1e2 − e2: **CONFIRMED**. Mod-3^n: 1 ancilla, 2(n−1) Carry, 2n−1 SUM, depth 4(n−1) (§4.1): **CONFIRMED**. "1 ancilla": **CONFIRMED**. Lookahead "n−ω(n)−⌊log n⌋ ancillas": **OVERSTATED/incomplete**. That is the *out-of-place* count; the in-place lookahead needs 2n−ω(n)−⌊log n⌋ (and 2(n−1)−ω(n−1)−⌊log(n−1)⌋ mod 3^n). §5.3 diagonal form ζ9^{ΣA_f f}·ζ3^{quadratic} over affine forms: **CONFIRMED**. ΛΛ(Z) with 7 linear forms: **CONFIRMED** (Eq. solution has 7 terms). Horner/C₂(X) via H-conjugation: **CONFIRMED**. Fig. ΛΛZ has 9 SUM-type gates and 4 P9 (P9, P9†, P9†, P9): **CONFIRMED** by counting the figure source. Fig. C₂(Z) has 3 SUM + 3 P9: **CONFIRMED**. Horner ↔ C(X) equivalence in §5.1: **CONFIRMED**. "Remark credits the qubit analogue (Amy et al.)": **CONFIRMED**, but the remark cites *two* papers: Amy–Maslov–Mosca–Roetteler 2013 (meet-in-the-middle) and AMM 2014. Satoh adder uses n ancillas "per Bocharov": **CONFIRMED** (also in the primary source, below). "Two-qutrit counts are never given": **CONFIRMED**. Naive SUM expansion ≈38 SUM + 4 SWAP per Carry, 78n−77 SUM mod 3^n: **re-derived, consistent**. S01,10 = 5 C(X) + SWAP (Fig. S0110); S00,22 adds 2 SUM; C0(S01) adds 2 more SUM around S00,22; C(X) = 3 SUM; so 17 + 19 + 2 = 38 SUM and 4 SWAP. | The review should say "§3.1/§4.1/§5.1/§5.3 of the arXiv v2 / journal numbering". The numbering is consistent with the .tex. |
| Bocharov, Roetteler, Svore, PRA 96 (2017) 012306, arXiv:1605.02756 | yes (arXiv, INSPIRE, Crossref; text) | none | 15 P9 per carry (classical addend): **CONFIRMED** (§III B). Both reflection types → 5 C₂(INC) → 15 P9, citing [8] §5.1: **CONFIRMED**. Horner Λ(SUM) = 4 P9 (P9-depth 2): **CONFIRMED** (stated in §IV, not §III). Emulated qubit Toffoli = 12 P9 with 1 clean ancilla (Cor. 8): **CONFIRMED**. Table III 12n vs 19n P9 (simple shift): **CONFIRMED**. "≈30m P9", "P9-depth 10m with 1 ancilla": **CONFIRMED**. Table row "ancillas 0–1": **WRONG**. The ternary ripple *additive shift* needs ≈2m − w1(a) qutrits in total (≈m − w1(a) beyond the m-trit register; ≈5/3 m on average). The emulated-binary shift uses n+2 qutrits plus 1–2 ancillas for Cor. 8/9. | The review omits BRS's headline conclusion, which bears on the FT comparison: for *ripple-carry* additive shifts the emulated-binary encoding beats true ternary in both P9 count and width. Note that the 15 P9 carry is for a *classical* addend, so it has 1 reflection per carry. The review's ×2 reflections for the quantum–quantum Bocharov adder (→60(n−1) P9) is its own derivation and is labelled as such. |
| Di & Wei, arXiv:1105.5485 (2011) | yes (arXiv, INSPIRE; text) | unpublished preprint (v3). No journal version found. | Fig. 11 "typical ternary Toffoli" (target ⊕1 iff both controls \|1⟩) = 6 TCX + 8 one-qutrit R_y(π/4)-type gates: **CONFIRMED** (text: "needs six TCX gates and eight one-qutrit elementary gates"). The review's numerical rebuild was not re-run here. | Fig. 10 (the "elementary" ternary Toffoli) uses 6 TCX + 10 one-qutrit gates. That is a different gate; don't mix them up. |
| Di & Wei, PRA 87 (2013) 012325; PRA 92 (2015) 062317 | yes (Crossref, INSPIRE) | add eprints 1302.0056 and 1506.04394. The 2015 title is "Optimal synthesis of multivalued quantum circuit(s)". | general multivalued synthesis: **CONFIRMED** (abstract) | The review has no BibTeX for the 2015 paper; added below. |
| Yeh & van de Wetering, RC 2022, LNCS 13354, 28–50, arXiv:2204.00552 | yes (arXiv, INSPIRE, Crossref; text) | none | \|22⟩-controlled X+1 exact, ancilla-free, no number (Lemma 3): **CONFIRMED**. Every ternary reversible function is ancilla-free Clifford+T (Thm 2, T-count O(3ⁿ n^3.585)): **CONFIRMED**. Di–Wei-style 2-level controlled gates are not FT without code switching: **CONFIRMED** (Remark 1). | |
| Li & Yeh, "Transversal AND in Quantum Codes", RC 2026, LNCS 16626, 3–40, arXiv:2603.04548 | yes (arXiv v2, INSPIRE, Crossref; text) | the arXiv ID 2603.04548 is correct | \|22⟩-controlled X12 has T-count 51 (App. D.3): **CONFIRMED**. \|2⟩-controlled X±1 = 3 T (and 3 CX): **CONFIRMED** (§3.1 and App. D.3, attributed there to BRS 2017). "Li–Yeh give exact ancilla-free constructions of all value-controlled qutrit permutations": **OVERSTATED**. That is Yeh–vdW 2022; Li–Yeh is about transversal AND / qutrit codes and qubit-gate emulation. "Yeh–vdW / Li–Yeh do not report CSUM counts": **WRONG for Li–Yeh**. They give Clifford-CX (= SUM) counts for several gates: \|2⟩-ctrl X±1 has 3 CX; binary AND has T-count 3 and CX-count 4; n-ary AND has 3(n−1) T and 4(n−1) CX. They do not give one for a hard-controlled CC-X. | The table cell lumps the 51 T under "Yeh & vdW 2022; Li & Yeh 2026". It belongs to Li–Yeh only. |
| Yang, Xu, Tian, Sun, arXiv:2504.12710 (2025) | yes (arXiv, INSPIRE; text) | preprint, no journal ref | qudit phase gadgets P_{α,s,t} (phase on ⟨s,x⟩ = t via a SUM fan-in), any diagonal = product of gadgets, transform between the diagonal and gadget parameters: **CONFIRMED**. Gray-code ordering: **CONFIRMED** ("adjacent gadgets differ in only one" position; "parallel d-level Gray code"). "Fourier-type transform" is the review's gloss; the paper calls it a parameter transform. | |
| Bullock, O'Leary, Brennen, PRL 94 (2005) 230502 | yes (arXiv, INSPIRE, Crossref) | none | "qudit Gray-code/QR synthesis" and "Gray-code ordering for qudit diagonals goes back to BOB 2005": **WRONG**. Their abstract says explicitly "Gray codes are not required". BOB give a qudit QR decomposition with Θ(d^{2n}) two-qudit gates. Gray codes belong to Vartiainen–Möttönen–Salomaa (qubits). For qudit diagonals, credit Yang et al. 2025. | Asymptotic count claim: CONFIRMED. |
| Pavlidis & Floratos, PRA 103 (2021) 032417, arXiv:1707.08834 | yes (arXiv, INSPIRE, Crossref; text) | the journal title differs from the arXiv title ("Arithmetic Circuits for Multilevel Qudits Based on QFT") | Draper-style qudit adder with GCX + rotations: **CONFIRMED**. Each controlled R_k = (d−1) CD × (2d−1) GCX = 10 GCX at d=3 (Fig. 15): **CONFIRMED**. "≈30q²−5q GCX for QFT+ADD+QFT†": **WRONG (≈2× too high)**. Fig. 15's edge labels "q2−q/2", "q2+q/2" mean (q²∓q)/2: Sec. 4 builds the QFT from Σ_l (q−l) = q(q−1)/2 rotations. So QFT = 5q²−5q, ADD = 5q²+5q, total ≈ **15q² − 5q GCX** at d=3. The paper's own text "(q² − q/2)(d−1)(2d−1)" is typographically ambiguous, which is probably where the error came from. Depth O(d²q) (Table 1: QFT 8d²q, ADD 4d²q): **CONFIRMED**. "The only Draper/QFT qudit adder with explicit costs": **OVERSTATED**. Agrawal et al. 2025 and Kurt et al. 2024 (arXiv:2411.00260, ququart QFT adders with gate counts) also exist. | The conclusion (quadratic, loses to linear) is unaffected. |
| Agrawal, Konar, Lakkaraju, Sen De, PRA 111 (2025) 032408, arXiv:2310.11514 | yes | Crossref spells the last author "Sen(De), Aditi"; INSPIRE has "De, Aditi Sen" | qudit QFT adder, noise vs banding: **CONFIRMED** (title/abstract) | |
| Mondal, Sarkar, Saha, Chakraborty, ISMVL 2013, 334–339, DOI 10.1109/ISMVL.2013.53 | yes (Crossref, DBLP conf/ismvl/MondalSSC13, OpenAlex abstract) | P. K. Saha = Pranay Kumar Saha | balanced-ternary reversible synthesis, half/full adders, multiplier gate: **abstract-only CONFIRMED**. The abstract also mentions single- and multi-trit multiplier circuits and "hardware complexity". "No abstract in Crossref/S2": true, but OpenAlex has it. "Uses the Muthukrishnan–Stroud quantum-cost metric" (Verdict, applied to Mondal and Faghih together): **unverifiable for Mondal**. The abstract mentions only "hardware complexity", not quantum cost or MS gates. | Not paywall-free; gate counts unverifiable. |
| Faghih, Taheri, Navi, Bagherzadeh, Sustain. Comput. 40 (2023) 100908 | yes (Crossref, DBLP, S2, OpenAlex) | online 18 Aug 2023; issue Dec 2023 | balanced FA/HA + BTPPGs; 2×2 and 3×3 multipliers; QC improved 17% (2×2) and 34% (3×3): **abstract-only** (abstract text via search-engine snippets; ScienceDirect blocked us). Balanced FA carry on 8/27 inputs vs 17/27 unsigned: **abstract-only**. We also checked the arithmetic: 8/27 is right; 17/27 assumes c_in ∈ {0,1,2}. "First quantum balanced-ternary design": the claim as reported is **CONFIRMED** (abstract: first to use balanced representation in quantum ternary reversible logic, for multipliers). As a fact it is **OVERSTATED**: Mondal 2013 (balanced reversible adders) and Toffano–Dubois 2017 (qutrit balanced half-adder operators, arXiv:1703.10788 §4.3) predate it. "1-qutrit shifts + MS gates": **unverifiable** (paywalled). | The review is right to flag it as unread. Do not repeat the "first" claim in the paper. |
| Taheri Monfared, Ciriani, Haghparast, J. Phys. A 58 (2025) 245305 | yes (Crossref with abstract) | issue 24; first author's surname is "Taheri Monfared" | balanced-ternary reversible comparator, 1-qutrit and n-qutrit: **CONFIRMED (abstract)**. 65% QC reduction: **CONFIRMED (abstract)**. The abstract adds 50% fewer constant inputs and 33% fewer garbage outputs. | |
| Khan & Perkowski, J. Syst. Archit. 53 (2007) 453–464 | yes (Crossref) | none | unsigned parallel adder/subtractor with partial look-ahead: **CONFIRMED (title)**. "MS gates": **unverifiable** (paywalled; no abstract in Crossref/OpenAlex). | An earlier conference version exists: RM2005 (Tokyo). |
| Satoh, Nagayama, Van Meter, "A Reversible Ternary Adder for Quantum Computation", AQIS 2007 | **yes**, contrary to "UNVERIFIED". A 2-page abstract is on the Keio AQUA publications page (`web.sfc.keio.ac.jp/~rdv/quantum/publications/qubitscircle-a4.pdf`), listed as "Asian Conference on Quantum Information Science (AQIS), Aug. 2007". | the title has a leading "A". No DOI; non-archival abstract. | VBE-style ripple adder, 3n+1 qutrits for two n-trit numbers, "n ancillae c" for carries, rotor/C-R/C-C-R gates: **CONFIRMED (primary text)**. Bocharov's "n ancillas": **CONFIRMED**. | Citers give Kyoto, 3–6 Sep 2007; the AQUA page says Aug. 2007. |
| Miller, Dueck, Maslov, ISMVL 2004, 74–80 | yes (Crossref, OpenAlex abstract) | none | synthesis method demonstrated on a 3-input ternary adder: **CONFIRMED (abstract)** | reversible MVL, not a quantum gate set |
| Muthukrishnan & Stroud, PRA 62 (2000) 052309 | yes (Crossref, INSPIRE) | add eprint quant-ph/0002033 | origin of MS gates: **CONFIRMED** | Bocharov's bibliography has a typo (051309); don't copy it. |
| Haghparast, Wille, Taheri Monfared, QIP 16 (2017) 284 | yes (Crossref, INSPIRE Haghparast:2017lax) | issue 11; INSPIRE key differs from the review's custom key | HA QC 7, FA QC 14, MS-based: **abstract-only CONFIRMED** | it is a ternary-coded-decimal adder paper |
| Asadi, Mosleh, Haghparast, QIP 19 (2020) 204 | yes (Crossref, INSPIRE Asadi:2020mea) | **missing from the review's BibTeX** | MS-cost FA/FS cell: **abstract-only** (no numbers in the abstract) | |
| Amy, Maslov, Mosca, IEEE TCAD 33 (2014) 1476, arXiv:1303.2042 | yes (Crossref, INSPIRE) | add eprint 1303.2042 | qubit phase-polynomial (matroid) synthesis: **CONFIRMED** | Bocharov's remark also cites AMMR 2013 (added below). |
| Amy, Azimzadeh, Mosca, QST 4 (2019) 015002, arXiv:1712.01859 | yes | Crossref print date is 2019 (vol. 4, issue 1); INSPIRE says 2018 (online). Either is OK. | gray-synth / parity-network CNOT synthesis: **CONFIRMED (abstract)** | |
| Gokhale et al., ISCA 2019, 554–566, arXiv:1905.10481 | yes | INSPIRE lacks pages | log-depth ancilla-free generalized Toffoli: **CONFIRMED (abstract)**. Qubit Toffoli with 3 two-qutrit gates: **CONFIRMED** (reproduced as Eq. (58) of Li–Yeh 2026). | |
| Baker, Duckering, Chong, arXiv:2002.10592 | yes | published in IEEE ISMVL 2020, 303–308, DOI 10.1109/ISMVL49045.2020.9345604 (Crossref; INSPIRE lacks it) | qutrit-assisted in-place adder, O(log n) depth: **CONFIRMED (abstract)** | missing from the review's BibTeX |
| Saha, Chattopadhyay, Chakrabarti, IJTP 62 (2023) 92 | yes | none | qutrit-assisted binary arithmetic: **CONFIRMED** | |
| Zi, Li, Sun, arXiv:2303.12979 | yes | preprint | linear-size multi-controlled qudit Toffoli, ancilla-free for odd d: **CONFIRMED (abstract)** | |
| Howard & Vala PRA 86 022316; Campbell–Anwar–Browne PRX 2 041021; Cui–Gottesman–Krishna PRA 95 012329 | yes | none | qutrit T gate at level 3; distillation; diagonal hierarchy: **CONFIRMED** | Bocharov's footnote: P9 = M3† of Campbell et al. |
| Glaudell, Ross, Taylor, Ann. Phys. 406 (2019) 54–70 | yes | pages 54–70 | single-qutrit Clifford+T canonical forms, T-optimal: **CONFIRMED**. Used for "approximate synthesis ≈O(log 1/ε) T each, GRT-type": **OVERSTATED/misattributed**. GRT is about *exact* canonical forms, not ε-approximation. For qutrit approximate synthesis, cite e.g. Evra–Parzanchevski (arXiv:2401.16120) or Clifford+R work. | |
| Deaconu, arXiv:2612.11384 | yes (arXiv v1 dated **7 Dec 2026**, two days before today; INSPIRE Deaconu:2026naz). The date is plausible. | preprint | unitaries over Z[1/p, ζ_{p^k}] exactly implementable with one clean ancilla over Clifford+T_{p,k}: **CONFIRMED** (Thm 1.2). Carry phases in Z[ζ9] → exact with Clifford+P9 + 1 ancilla: consistent. "CC-X's ζ27 entries are not": **OVERSTATED**. That is true only for the ζ9 (P9) gate set; with an order-27 phase gate, Thm 1.2 covers it. | The prior ancilla counts that Deaconu improves (Kalra et al. 2024: 2 ancillas; Glaudell–Ross–vdW–Yeh 2024: k ancillas) are missing from the review. |
| Cuccaro et al. quant-ph/0410184; Draper quant-ph/0008033 | yes | none | context only | |
| "Gundersen & Berg ISMVL 2006", "El-Slehdar et al. 2013" | not checked (the review tells us not to cite them) | — | — | No BibTeX supplied; fine. |

## 2. Missed prior work (verified)

- **Toffano & Dubois, "Interpolation Methods for Binary and Multivalued Logical Quantum Gate Synthesis", arXiv:1703.10788** (INSPIRE Toffano:2018nhx).
  - §4.3, "Operators for a qutrit balanced half-adder {−1, 0, +1}", writes the balanced half-adder sum and carry ("consensus") as diagonal qutrit observables.
  - It is not a unitary reversible circuit and gives no gate counts.
  - It is still a *quantum/qutrit* balanced-ternary adder treatment, and it predates Faghih 2023's "first" claim. Cite it in the priority paragraph.
  - Conference version: Proceedings 2 (2018) 152, ECEA-4, DOI 10.3390/ecea-4-05006, under the title "Interpolating Binary and Multivalued Logical Quantum Gates".
- **Ilyas, Cui, Perkowski, "Ternary logic design in topological quantum computing", J. Phys. A 55 (2022) 305302, arXiv:2204.01000.** Unsigned ternary half/full adders and a two-qutrit adder built from MS and shift gates in a metaplectic/anyonic setting. This is relevant to the "unsigned MS-cost cells" list.
- **Kalra, Saikia, Valluri, Winnick, Yard, "Multi-qutrit exact synthesis", arXiv:2405.08147**: exact synthesis over Z[1/3, ζ9] with 2 ancillas. Also **Glaudell, Ross, van de Wetering, Yeh, "Exact Synthesis of Multiqutrit Clifford-Cyclotomic Circuits", EPTCS 406 (2024) 44**: k(+1) ancillas for phase order 3^k. Both are needed to state the FT Q4 claims correctly: ζ9 carry phases and ζ27 CC-X phases are exactly synthesizable over a cyclotomic gate set with ancillas.
- **Kurt et al., "Scalable quantum circuit design for QFT-based arithmetic", arXiv:2411.00260**: qudit (ququart) multi-input QFT adders with gate counts. It undercuts "Pavlidis–Floratos is the only Draper/QFT qudit adder with explicit costs".
- **Amy, Maslov, Mosca, Roetteler, IEEE TCAD 32 (2013) 818** (meet-in-the-middle): the second paper credited in Bocharov's §5.3 remark.
- **Searches that found nothing:** n-trit balanced-ternary *quantum* ripple, carry-lookahead or QFT adders (2010–2026), signed-digit qutrit arithmetic for Shor, and balanced adders from the Haghparast/Monfared group. Bocharov et al. also hold a patent (WO2017095652A1) on the same unsigned ternary arithmetic; it is not needed.

## 3. BibTeX

All INSPIRE entries are verbatim from `inspirehep.net/api/{arxiv,doi}/…` (format bibtex, fetched 2026-12-09), with INSPIRE texkeys kept. The non-INSPIRE entries were built from Crossref, plus the author's page for Satoh. The comment lines (`%`) are ours.

```bibtex
% ===== INSPIRE entries (verbatim) =====
% Note: Baker:2020vpt was published as IEEE ISMVL 2020, pp. 303--308, doi 10.1109/ISMVL49045.2020.9345604 (not in INSPIRE record).
% Note: Agrawal:2023jsi last author is "Sen(De), Aditi" per publisher; INSPIRE spelling kept.
% Note: Kurt:2024bky treats ququarts (d=4); cite only to qualify the "only QFT qudit adder" claim.
@article{Bocharov:2016wjv,
    author = "Bocharov, Alex and Cui, Shawn X. and Roetteler, Martin and Svore, Krysta M.",
    title = "{Improved quantum ternary arithmetic}",
    eprint = "1512.03824",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.26421/QIC16.9-10-8",
    journal = "Quant. Inf. Comput.",
    volume = "16",
    number = "9-10",
    pages = "0862--0884",
    year = "2016"
}

@article{Bocharov:2017lmy,
    author = "Bocharov, Alex and Roetteler, Martin and Svore, Krysta M.",
    title = "{Factoring with qutrits: Shor's algorithm on ternary and metaplectic quantum architectures}",
    eprint = "1605.02756",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.1103/PhysRevA.96.012306",
    journal = "Phys. Rev. A",
    volume = "96",
    number = "1",
    pages = "012306",
    year = "2017"
}

@article{Di:2011cvl,
    author = "Di, Yao-Min and Wei, Hai-Rui",
    title = "{Elementary gates for ternary quantum logic circuit}",
    eprint = "1105.5485",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    month = "5",
    year = "2011"
}

@article{Yeh:2022eow,
    author = "Yeh, Lia and van de Wetering, John",
    title = "{Constructing all qutrit controlled Clifford+T gates in Clifford+T.}",
    eprint = "2204.00552",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.1007/978-3-031-09005-9_3",
    journal = "Lect. Notes Comput. Sci.",
    volume = "13354",
    pages = "28",
    year = "2022"
}

@article{Li:2026jvw,
    author = "Li, Christine and Yeh, Lia",
    title = "{Transversal AND in quantum codes}",
    eprint = "2603.04548",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.1007/978-3-032-30839-9_1",
    journal = "Lect. Notes Comput. Sci.",
    volume = "16626",
    pages = "3",
    year = "2026"
}

@inproceedings{Gokhale:2019ujm,
    author = "Gokhale, Pranav and Baker, Jonathan M. and Duckering, Casey and Brown, Natalie C. and Brown, Kenneth R. and Chong, Frederic T.",
    title = "{Asymptotic improvements to quantum circuits via qutrits}",
    booktitle = "{46th International Symposium on Computer Architecture}",
    eprint = "1905.10481",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.1145/3307650.3322253",
    month = "5",
    year = "2019"
}

@inproceedings{Baker:2020vpt,
    author = "Baker, Jonathan M. and Duckering, Casey and Chong, Frederic T.",
    title = "{Efficient Quantum Circuit Decompositions via Intermediate Qudits}",
    eprint = "2002.10592",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    month = "2",
    year = "2020"
}

@article{Bullock:2004oum,
    author = "Bullock, Stephen S. and O{\textquoteright}Leary, Dianne P. and Brennen, Gavin K.",
    title = "{Asymptotically Optimal Quantum Circuits for d-Level Systems}",
    eprint = "quant-ph/0410116",
    archivePrefix = "arXiv",
    doi = "10.1103/PhysRevLett.94.230502",
    journal = "Phys. Rev. Lett.",
    volume = "94",
    number = "23",
    pages = "230502",
    year = "2005"
}

@article{Yang:2025wcj,
    author = "Yang, Shuai and Xu, Lihao and Tian, Guojing and Sun, Xiaoming",
    title = "{Quantum circuit synthesis with qudit phase gadget method}",
    eprint = "2504.12710",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    month = "4",
    year = "2025"
}

@article{Pavlidis:2017vwk,
    author = "Pavlidis, Archimedes and Floratos, Emmanuel",
    title = "{Quantum-Fourier-transform-based quantum arithmetic with qudits}",
    eprint = "1707.08834",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.1103/physreva.103.032417",
    journal = "Phys. Rev. A",
    volume = "103",
    number = "3",
    pages = "032417",
    year = "2021"
}

@article{Agrawal:2023jsi,
    author = "Agrawal, Gaurang and Konar, Tanoy Kanti and Lakkaraju, Leela Ganesh Chandra and De, Aditi Sen",
    title = "{Tradeoff between noise and banding in a quantum adder with qudits}",
    eprint = "2310.11514",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.1103/PhysRevA.111.032408",
    journal = "Phys. Rev. A",
    volume = "111",
    number = "3",
    pages = "032408",
    year = "2025"
}

@article{Zi:2023drn,
    author = "Zi, Wei and Li, Qian and Sun, Xiaoming",
    title = "{Optimal Synthesis of Multi-Controlled Qudit Gates}",
    eprint = "2303.12979",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    month = "3",
    year = "2023"
}

@article{Saha:2022ibf,
    author = "Saha, Amit and Chattopadhyay, Anupam and Chakrabarti, Amlan",
    title = "{Robust Quantum Arithmetic Operations with Intermediate Qutrits in the NISQ-era}",
    eprint = "2212.11305",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.1007/s10773-023-05339-3",
    journal = "Int. J. Theor. Phys.",
    volume = "62",
    number = "4",
    pages = "92",
    year = "2023"
}

@article{Howard:2012wif,
    author = "Howard, Mark and Vala, Jiri",
    title = "{Qudit versions of the qubit {\ensuremath{\pi}}/8 gate}",
    eprint = "1206.1598",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.1103/PhysRevA.86.022316",
    journal = "Phys. Rev. A",
    volume = "86",
    number = "2",
    pages = "022316",
    year = "2012"
}

@article{Campbell:2012olh,
    author = "Campbell, Earl T. and Anwar, Hussain and Browne, Dan E.",
    title = "{Magic-State Distillation in All Prime Dimensions Using Quantum Reed-Muller Codes}",
    eprint = "1205.3104",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.1103/PhysRevX.2.041021",
    journal = "Phys. Rev. X",
    volume = "2",
    number = "4",
    pages = "041021",
    year = "2012"
}

@article{Cui:2016bxt,
    author = "Cui, Shawn X. and Gottesman, Daniel and Krishna, Anirudh",
    title = "{Diagonal gates in the Clifford hierarchy}",
    eprint = "1608.06596",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.1103/PhysRevA.95.012329",
    journal = "Phys. Rev. A",
    volume = "95",
    number = "1",
    pages = "012329",
    year = "2017"
}

@article{Glaudell:2019wyv,
    author = "Glaudell, Andrew N. and Ross, Neil J. and Taylor, Jacob M.",
    title = "{Canonical forms for single-qutrit Clifford+T operators}",
    eprint = "1803.05047",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.1016/j.aop.2019.04.001",
    journal = "Annals Phys.",
    volume = "406",
    pages = "54--70",
    year = "2019"
}

@article{Deaconu:2026naz,
    author = "Deaconu, Mark",
    title = "{An Arithmetic Characterization of Clifford-Cyclotomic Circuits}",
    eprint = "2612.11384",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    month = "12",
    year = "2026"
}

@article{Amy:2013hrf,
    author = "Amy, Matthew and Maslov, Dmitri and Mosca, Michele",
    title = "{Polynomial-Time T-Depth Optimization of Clifford+T Circuits Via Matroid Partitioning}",
    eprint = "1303.2042",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.1109/TCAD.2014.2341953",
    journal = "IEEE Trans. Comput. Aided Design Integr. Circuits Syst.",
    volume = "33",
    number = "10",
    pages = "1476--1489",
    year = "2014"
}

@article{Amy:2013afl,
    author = "Amy, Matthew and Maslov, Dmitri and Mosca, Michele and Roetteler, Martin",
    title = "{A Meet-in-the-Middle Algorithm for Fast Synthesis of Depth-Optimal Quantum Circuits}",
    eprint = "1206.0758",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.1109/TCAD.2013.2244643",
    journal = "IEEE Trans. Comput. Aided Design Integr. Circuits Syst.",
    volume = "32",
    number = "6",
    pages = "818--830",
    year = "2013"
}

@article{Amy:2018oae,
    author = "Amy, Matthew and Azimzadeh, Parsiad and Mosca, Michele",
    title = "{On the controlled-NOT complexity of controlled-NOT{\textendash}phase circuits}",
    eprint = "1712.01859",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.1088/2058-9565/aad8ca",
    journal = "Quantum Sci. Technol.",
    volume = "4",
    number = "1",
    pages = "015002",
    year = "2018"
}

@article{Cuccaro:2004xxx,
    author = "Cuccaro, Steven A. and Draper, Thomas G. and Kutin, Samuel A. and Moulton, David Petrie",
    title = "{A new quantum ripple-carry addition circuit}",
    eprint = "quant-ph/0410184",
    archivePrefix = "arXiv",
    month = "10",
    year = "2004"
}

@article{Draper:2000vuj,
    author = "Draper, Thomas G.",
    title = "{Addition on a Quantum Computer}",
    eprint = "quant-ph/0008033",
    archivePrefix = "arXiv",
    month = "8",
    year = "2000"
}

@article{Toffano:2018nhx,
    author = "Toffano, Zeno and Dubois, Fran{\c{c}}ois",
    title = "{Interpolation Methods for Binary and Multivalued Logical Quantum Gate Synthesis}",
    eprint = "1703.10788",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    month = "2",
    year = "2018"
}

@article{Ilyas:2022bjs,
    author = "Ilyas, Muhammad and Cui, Shawn and Perkowski, Marek",
    title = "{Ternary logic design in topological quantum computing}",
    eprint = "2204.01000",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.1088/1751-8121/ac7b55",
    journal = "J. Phys. A",
    volume = "55",
    number = "30",
    pages = "305302",
    year = "2022"
}

@article{Kalra:2024gnc,
    author = "Kalra, Amolak Ratan and Saikia, Manimugdha and Valluri, Dinesh and Winnick, Sam and Yard, Jon",
    title = "{Multi-qutrit exact synthesis}",
    eprint = "2405.08147",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    month = "5",
    year = "2024"
}

@article{Glaudell:2024tvz,
    author = "Glaudell, Andrew N. and Ross, Neil J. and van de Wetering, John and Yeh, Lia",
    title = "{Exact Synthesis of Multiqutrit Clifford-Cyclotomic Circuits}",
    eprint = "2405.08136",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.4204/EPTCS.406.2",
    journal = "EPTCS",
    volume = "406",
    pages = "44--62",
    year = "2024"
}

@article{Kurt:2024bky,
    author = "Kurt, Murat and Kaltehei, Ayda and Gen{\c{c}}ten, Azmi and {\c{C}}akmak, Sel{\c{c}}uk",
    title = "{Scalable quantum circuit design for QFT-based arithmetic}",
    eprint = "2411.00260",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    month = "10",
    year = "2024"
}

@article{Muthukrishnan:2000eye,
    author = "Muthukrishnan, Ashok and C. R. Stroud, Jr",
    title = "{Multivalued logic gates for quantum computation}",
    eprint = "quant-ph/0002033",
    archivePrefix = "arXiv",
    doi = "10.1103/PhysRevA.62.052309",
    journal = "Phys. Rev. A",
    volume = "62",
    number = "5",
    pages = "052309",
    year = "2000"
}

@article{Di:2013qvb,
    author = "Di, Yao-Min and Wei, Hai-Rui",
    title = "{Synthesis of multivalued quantum logic circuits by elementary gates}",
    eprint = "1302.0056",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.1103/physreva.87.012325",
    journal = "Phys. Rev. A",
    volume = "87",
    number = "1",
    pages = "012325",
    year = "2013"
}

@article{Di:2015ddv,
    author = "Di, Yao-Min and Wei, Hai-Rui",
    title = "{Optimal synthesis of multivalued quantum circuit}",
    eprint = "1506.04394",
    archivePrefix = "arXiv",
    primaryClass = "quant-ph",
    doi = "10.1103/PhysRevA.92.062317",
    journal = "Phys. Rev. A",
    volume = "92",
    pages = "062317",
    year = "2015"
}

@article{Haghparast:2017lax,
    author = "Haghparast, Majid and Wille, Robert and Monfared, Asma Taheri",
    title = "{Towards quantum reversible ternary coded decimal adder}",
    doi = "10.1007/s11128-017-1735-3",
    journal = "Quant. Inf. Proc.",
    volume = "16",
    number = "11",
    pages = "284",
    year = "2017"
}

@article{Asadi:2020mea,
    author = "Asadi, Mohammad-Ali and Mosleh, Mohammad and Haghparast, Majid",
    title = "{An efficient design of reversible ternary full-adder/full-subtractor with low quantum cost}",
    doi = "10.1007/s11128-020-02707-4",
    journal = "Quant. Inf. Proc.",
    volume = "19",
    number = "7",
    pages = "204",
    year = "2020"
}

% ===== Not on INSPIRE: built from Crossref (DOI verified) =====
@inproceedings{Mondal:2013ismvl,
    author = "Mondal, Bikromadittya and Sarkar, Pradyut and Saha, Pranay Kumar and Chakraborty, Susanta",
    title = "{Synthesis of Balanced Ternary Reversible Logic Circuit}",
    booktitle = "{2013 IEEE 43rd International Symposium on Multiple-Valued Logic (ISMVL)}",
    pages = "334--339",
    year = "2013",
    doi = "10.1109/ISMVL.2013.53"
}

@article{Faghih:2023suscom,
    author = "Faghih, Ehsan and Taheri, MohammadReza and Navi, Keivan and Bagherzadeh, Nader",
    title = "{Efficient realization of quantum balanced ternary reversible multiplier building blocks: A great step towards sustainable computing}",
    journal = "Sustain. Comput. Inform. Syst.",
    volume = "40",
    pages = "100908",
    year = "2023",
    doi = "10.1016/j.suscom.2023.100908"
}

@article{TaheriMonfared:2025jpa,
    author = "Taheri Monfared, Asma and Ciriani, Valentina and Haghparast, Majid",
    title = "{Balanced ternary reversible comparator for qutrit quantum circuits}",
    journal = "J. Phys. A",
    volume = "58",
    number = "24",
    pages = "245305",
    year = "2025",
    doi = "10.1088/1751-8121/ade1b8"
}

@article{Khan:2007jsa,
    author = "Khan, Mozammel H. A. and Perkowski, Marek A.",
    title = "{Quantum ternary parallel adder/subtractor with partially-look-ahead carry}",
    journal = "J. Syst. Archit.",
    volume = "53",
    number = "7",
    pages = "453--464",
    year = "2007",
    doi = "10.1016/j.sysarc.2007.01.007"
}

@inproceedings{Miller:2004ismvl,
    author = "Miller, D. Michael and Dueck, Gerhard W. and Maslov, Dmitri",
    title = "{A synthesis method for MVL reversible logic}",
    booktitle = "{Proceedings of the 34th International Symposium on Multiple-Valued Logic (ISMVL)}",
    pages = "74--80",
    year = "2004",
    doi = "10.1109/ISMVL.2004.1319923"
}

% ===== No DOI: verified from the authors' own publication page (2-page abstract read) =====
@misc{Satoh:2007aqis,
    author = "Satoh, Takahiko and Nagayama, Shota and Van Meter, Rodney",
    title = "{A Reversible Ternary Adder for Quantum Computation}",
    howpublished = "{Asian Conference on Quantum Information Science (AQIS), Kyoto, 2007; two-page abstract}",
    url = "https://web.sfc.keio.ac.jp/~rdv/quantum/publications/qubitscircle-a4.pdf",
    year = "2007"
}
```
