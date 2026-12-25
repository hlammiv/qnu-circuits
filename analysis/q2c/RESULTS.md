# Q2c: qubit-native FT estimate of the full step, and a fair qubit/qutrit comparison

> **Current conclusion (sections from [Parameter-lean qubit W](#parameter-lean-qubit-w-and-linear-phase-t-qubit_w2py-part-qubitw2-partsqubitw2json) on):** with both sides optimized, the νν part needs about the same number of synthesized gates per register on qubits and qutrits, and with rotations batched across registers the qubit encoding needs about 10× fewer T per register at large N; with the cheaper ternary counter cells (4:2 cell at 18 T) about 5.5× (r* about 0.18 at N = 1024 on 11 and 20 modes). **Near term** ([Near-term native qubit step](#near-term-native-qubit-step-qubit_ntpy-part-qubitnt-partsqubitntjson)): the native qubit step needs 0.5 to 1 CNOT per qutrit SUM for a few neutrinos, and the qutrit step needs fewer two-body gates from N ≈ 4 (11 modes), 24 (20) and 28 (28), because the qubit pair layers need 20 CNOT per pair and point against 9 SUM. With count layers on both sides at large N ([Near-term large N](#near-term-large-n-count-layers-on-both-sides-part-ntcount-partsntcountjson)) the qutrit lead is 1.2 to 1.7× (1.40 / 1.21 / 1.16 at N = 1024), not the 2.2× of pairwise layers. **Near-shell pair term** ([Near-shell pair term on qubits](#near-shell-pair-term-on-qubits-qubit_nspy-part-qubitns-partsqubitnsjson)): natively on qubits it uses 722 / 2204 / 3908 CNOT against 406 / 1416 / 2128 SUM (1.6–1.8×), 7–9× fewer than the embedding. The earlier sections are kept as the record of the intermediate steps.

`q2c.py`, `qubit_w.py`, `qubit_step.py`, `qubit_nb.py`, `qutrit_nb.py`. Q2b translated the qutrit FT step to qubits gate by gate, which is an upper bound for a qubit design. Q2c replaces the arithmetic with qubit-native constructions. Step 1 is an inventory of the qutrit FT step by component.

## Inventory (`parts/inventory_11_N*.json`, 11 modes, FT order-2 step, count-register pairs)

Per point piece times the 2L − 1 = 55 points, plus K(dt). The model total matches the measured Q2b step: T 39 600 vs 39 666 at N = 2, 61 380 vs 61 506 at N = 3.

| piece (N = 3, per step) | SUM | qutrit T | rotations | fixed non-Clifford+T |
|---|---|---|---|---|
| W and W^dag | 52 800 | 43 560 | 0 | 10 890 |
| flags and flags^dag | 9 570 | 8 910 | 0 | 0 |
| count layers D1, D2, D3 | 17 050 | 8 910 | 1 210 | 0 |
| U frames | 0 | 0 | 0 | 495 |
| T^dag | 0 | 0 | 0 | 660 |
| kinetic K(dt) | 39 | 0 | 0 | 51 |

- **The W dominates:** 71% of the T, 66% of the SUM and 90% of the fixed non-Clifford gates. A qubit-native estimate therefore stands or falls with a qubit-native W.
- Flags (equality tests of the momentum register against constants) and count layers (adders) are 15% each of the T. They have standard qubit replacements (AND trees with measured uncompute, binary adders).
- All dt-dependent rotations are in the count layers.

## Qubit-native W (`qubit_w.py`, part `qubitw`, `parts/qubitw.json`)

Encoding and construction are in the `qubit_w.py` docstring. In short:
- **Mirror encoding (11 and 20 modes):** sign bit s plus a mirror-pair index m. The special codes c1 = (1, 1) and c2 = (1, −1) are m = 0 with s = 0 and s = 1.
- **W = Y P:** P is one real state-preparation tree on m, multiplexed on s, made of uniformly controlled Ry gates (no T). Y is a Hadamard on s controlled on [m < P].
- **28 modes (no mirror symmetry):** generic W = A R, with A a tree preparing chat and R a Householder reflection built from two trees and one multi-controlled Z.

Checks (exact unitaries of the qubit circuits):
- Uniformly controlled Ry against its block-diagonal form, up to 3 controls: 3e-16.
- W|c1⟩ = chat and W|c2⟩ = shat to 3e-16 on all three grids, unitarity to 2e-15.

One W, fault tolerant (W^dag is the same):

| grid | qubit W: data qubits + ancillas | rotations | CNOT | T | qutrit W: qutrits | qutrit T | fixed non-Clifford+T |
|---|---|---|---|---|---|---|---|
| 11 | 4 + 0 | 14 | 16 | 2 | 6 | 132 | 33 |
| 20 | 5 + 0 | 30 | 32 | 2 | 7 | 336 | 60 |
| 28 | 5 + 3 | 93 | 97 | 12 | 7 | 732 | 123 |

- The qubit W has about half the fixed rotations of the qutrit W and almost no T. The qutrit W's 132 to 732 T come from its controlled ternary steps.
- The rotation counts are not minimal. The two columns have 9 free parameters on 11 modes (6 + 3 for the half vectors), 18 on 20 modes (11 + 7) and 53 on 28 modes (27 + 26), against 14, 30 and 93 rotations here. The multiplexed trees keep all 2^k Walsh angles, and the generic Householder route spends three trees.
- The qubit and qutrit rotations do not cost the same after synthesis (Q1: 83 T per qubit rotation by Ross–Selinger, 114 to 124 T per qutrit Clifford+D factor, both at the Q1 precision). With those rates one W on 11 modes is about 1.2 × 10³ T on qubits against about 4.1 × 10³ on qutrits. This is an estimate, not a compiled count.

## Qubit-native point and step (`qubit_step.py`, part `qubitstep`, `parts/qubitstep.json`)

Every piece of the point is built on the binary encoding (details in the `qubit_step.py` docstring):
- **Flags:** a_r = [m_r = 0] by an AND ladder over the m bits. The V qubit is the sign bit s itself, so no "move" is needed.
- **Group frames:** on qubits these are the 2 × 2 blocks H and S·H, so they are **Clifford** (3 fixed rotations per register on qutrits). They act on every s_r without a control, which is allowed because a register with a_r = 0 sees no pair phase and its frames multiply to 1.
- **Pair layers:** pairwise (one 4-qubit diagonal per pair) or count (binary counters n₀, n₁ by controlled increments, one diagonal on the counters).
- **T₁ phases and the kinetic step:** diagonals in Walsh form. The phases on unused codes are free and are set to zero as many Walsh terms as possible.

Checks (exact statevector, one core, 100 s, 460 MB):
- Point against `point_target_apply` (all three groups and T₁^dag): 11 modes N = 2 and 3, 20 modes N = 2, pairwise and count, max error 1.3e-15, leak ≤ 2e-15 (ancillas included).
- Kinetic diagonal against `kinetic_phases`, 11 / 20 / 28 modes: phase error ≤ 5e-16.

**The two T counts are different gates.** Qutrit T is the P9 gate diag(ζ⁻¹, 1, ζ), ζ = e^{2πi/9}. Qubit T is diag(1, e^{iπ/4}). They come from different magic-state factories, and the qutrit factory is not costed, so a T column is comparable only within its own platform.

Per step, 11 modes, N = 3, FT, count pair layers (the qutrit numbers are part `inventory`):

| | qubit-native | qutrit (C6c FT W) |
|---|---|---|
| width | 29 qubits | 30 qutrits |
| two-body gates | 29 606 CNOT | 79 459 SUM |
| T (own platform) | 14 850 qubit T | 61 380 qutrit T |
| synthesized rotations, dt-dependent | 1 375 | 1 210 |
| synthesized rotations, fixed | 5 505 | 8 466 (+ 3 630 ζ₉, exact with ancillas) |
| synthesized total | **6 880** | **9 676** |

- **Fewer synthesized rotations on qubits, by 1.4× here, against the C6c W.** The qubit W (14 rotations) replaces the qutrit W, and the qubit frames are Clifford. Against the headline qutrit W (shared W of L3i2) the order reverses; see [Fair comparison](#fair-comparison-both-sides-optimized).
- **Where the qubit rotations are:** W and W^dag 67%, T₁^dag 12% (5 rotations per register per point, against 4 qutrit phases), pair layers 20%, kinetic 1%.
- **Count layers do not pay on qubits at N = 3.** Pairwise gives 7 980 rotations and 2 970 T per step, count gives 6 880 and 14 850. The count form has fewer rotations at every N computed (4 385 against 4 495 at N = 2, 18 035 against 37 780 at N = 8), but more T up to at least N = 8.
- **What the totals mean depends on the factory.** With the Q1 synthesis rates (83 qubit T per rotation, 114 to 124 qutrit T per Clifford+D factor), the step is about 0.59 M qubit T against about 1.2 M qutrit T. That comparison holds only if a qubit and a qutrit magic state cost about the same.

Qubit step, FT, count pair layers (per step; 20 and 28 modes have no qutrit inventory yet):

| grid | N | qubits | rotations | qubit T | CNOT |
|---|---|---|---|---|---|
| 11 | 2 / 4 / 8 | 22 / 39 / 70 | 4 385 / 9 100 / 18 035 | 9 900 / 30 360 / 81 840 | 19 114 / 52 528 / 132 226 |
| 20 | 2 / 4 / 8 | 25 / 44 / 79 | 22 471 / 45 728 / 91 063 | 25 152 / 75 456 / 201 216 | 65 434 / 164 928 / 394 570 |
| 28 | 2 / 4 / 8 | 25 / 44 / 79 | 91 499 / 184 252 / 367 877 | 48 906 / 137 940 / 356 136 | 174 966 / 404 272 / 911 790 |

## Fair comparison (both sides optimized)

Parts `fair`, `qubitnb`, `qutritnb` (`parts/fair.json`, `parts/qubitnb.json`, `parts/qutritnb.json`), 11 modes, FT. Each side gets its best construction:
- **Qutrit νν:** the headline (A) census of `analysis/l3cd`: shared W (L3i2 junctions), count-register pair layers, merged and compiled (l3j) census. "Compiled factors" are l3cd's R_Z plus reflections after the l3j census ratios.
- **Qubit νν:** the qubit-native step above, after an exact Rz/Ry merge (`qubit_step.merge_rot`; checked on the N = 2 point, error 0). The merge removes nothing: the qubit circuits have no adjacent rotations left.
- **Qubit νν̄ (`qubit_nb.py`):** two flavor-group sets, both checked exactly at 1 ν + 1 ν̄ (error 5e-16 and 8e-16):
  - *mub*: the 4 qutrit MUBs, as in the qutrit circuit (12 groups per point). On 2 flavor qubits each frame is a generic unitary on 3 codes, so it needs synthesized rotations (the MUB entries 1/√3 and e^{2πi/3} are not in Z[1/√2, i]).
  - *c2*: 7 flavor groups (the computational basis and the X / Y two-level bases of each flavor pair), exact in Clifford+T. They give the same flavor factor, 1 + 3|Φ⟩⟨Φ| (checked to 0), with 21 groups per point.
- **Qutrit νν̄ (`qutrit_nb.py`, `pair_diag_ind`):** the pair table depends only on u = f_i f_j mod 3 (1 = same column, 2 = different, 0 = outside V) and on [x_i = x_j]. One SUM^dag, two exact `shift2` products (q = f_i f_j, t = q(1 − d²)) and one diagonal on t replace the generic line walk of `pair_diag_4q`. It is checked exactly on all 81 inputs of the gadget (3e-15, ancillas clean) and on the full point at 1 + 1 (1.2e-13, 30 inputs, every measurement branch). The default point is unchanged.

**νν per order-2 step** (no flavor dependence):

| N | qubit rotations | qutrit gates to synthesize | qutrit compiled factors |
|---|---|---|---|
| 2 | 4 385 | 3 286 | 4 103 |
| 3 | 6 880 | 4 483 | 5 394 |
| 4 | 9 100 | 5 680 | 6 686 |
| 8 | 18 035 | 11 583 | 13 752 |

- **The qutrit step needs about 1.3× fewer synthesized factors from N = 3.** The shared W carries most of this.
  - Qutrit, per register per point: about 21 non-diagonal gates (junction and U frames).
  - Qubit, per register per point: 29 rotations (W, W^dag and T₁^dag).
- **Exact gates go the other way.** At N = 3: 51 516 qutrit T against 14 850 qubit T.

**νν̄ per point, flavor part only** (frames + pair diagonals). W, W^dag, T₁^dag and the flags are the same pieces as in the νν point. Qubit entries are Rz/Ry rotations. Qutrit entries are compiled factors with l3cd's (A) 11 rules: 0.85 × 2 R_Z per diagonal, 0.36 × 3 reflections per non-diagonal gate. Raw gate counts are in brackets: diagonals + non-diagonal.

| ν + ν̄ | qubit mub | qubit c2 | qutrit, structured pairs | qutrit, default pairs |
|---|---|---|---|---|
| 1 + 1 | 194 | 62 | 29 (12 + 8) | 179 (100 + 8) |
| 2 + 2 | 444 | 248 | 99 (48 + 16) | 670 (384 + 16) |
| 4 + 4 | 1 112 | 992 | 361 (192 + 32) | 2 591 (1 504 + 32) |
| 8 + 8 | 3 120 | 3 968 | 1 376 (768 + 64) | – |

The qutrit 8 + 8 entry uses the exact per-pair and per-register law of the computed rows: 12 diagonals per pair, 4 non-diagonal gates per register.

- **The qutrit flavor part needs 2.1 to 2.7× fewer synthesized factors than the better qubit set.** That is 2.1 at 1 + 1, 2.5 at 2 + 2, 2.7 at 4 + 4 and 2.3 at 8 + 8. In raw gate counts the ratio is 3.1 to 4.4.
- **Where the qubit gates are:**
  - *mub*: 83 rotations per register per point in the flavor frames, plus 28 per pair.
  - *c2*: no frame rotations, but 21 groups instead of 12, so 62 per pair.
- **Where the qutrit gates are:** one diagonal per pair and group, 12 per pair (4 of them have a single free phase), and 4 non-diagonal gates per register (the U_m frames). The MUB frames are Clifford.
- **Exact gates per pair per point:**
  - qutrit: 252 qutrit T and 624 SUM;
  - qubit mub: 144 qubit T and 264 CNOT;
  - qubit c2: 252 qubit T and 588 CNOT.
- **The structured qutrit pair diagonal is needed for this.** With the default line walk (100 diagonals per pair) the qutrit flavor part is 2.6 to 2.9× larger than qubit c2.

**What this supports.**
- **With both sides optimized, qutrits need fewer synthesized rotations for the full three-flavor step on 11 modes.**
  - Where the dynamics ignores flavor (νν) the margin is small, 1.3×, and it comes from the W.
  - Where the dynamics acts on flavor (νν̄ annihilation) it is 2.1 to 2.7× up to 4 + 4. The reason is that the qutrit flavor MUBs are Clifford. A qubit pays for the missing bases either in synthesized frames or in 7/4 as many groups.
  - At larger N this νν̄ lead disappears once both sides use count layers. See [Scaling with N and modes](#scaling-with-n-and-modes).
- **Other flavor-changing terms should behave the same way.** The same argument applies to any term with this basis structure, such as the matter potential or NSI. Those terms were not built here.
- **It does not settle the total cost.**
  - The exact-gate counts favor qubits, and the two T gates come from different factories.
  - Q1 synthesis rates: 83 qubit T per rotation and 114 to 124 qutrit T per factor (119 used below). ζ₉ is counted as 4 T.
  - νν step at N = 3: about 0.59 M qubit T against about 0.70 M qutrit T, so qubits are about 1.2× ahead.
  - νν̄ flavor part per point at 4 + 4: about 87 k qubit T (c2) against about 47 k qutrit T, so qutrits are about 1.9× ahead.
  - Both comparisons hold only if a qubit and a qutrit magic state cost about the same.
- **The qubit side had one optimization round, and the qutrit W had many** (L3h, L3i, L3i2).
  - A qubit junction W (sharing W between points, as L3i2 does) was not tried.
  - There may be fewer qubit groups than c2's 7, using Clifford+T bases with full support (entries ±1/2, ±1/√2). This is an open search, like `analysis/anu2c` for the qutrit groups.
- **The l3j compiled-census ratios were measured on the νν circuit.** Here they are applied to the νν̄ gates as well.

## Scaling with N and modes

Part `nbcount` (`parts/nbcount.json`), `analysis/anu2b` part `costft` (`anu2b_costft.json`), `parts/qubitstep.json`, `analysis/l3cd/l3cd.json`.

**Qubit count-register νν̄ layer** (`qubit_nb.count_pair_gates`):
- The pair coefficient splits as coef(s = s′) = A + B ŝŝ′ with ŝ = ±1. Here A = −ang (γ − ¼)/2, which is 0 for m = 1, 2, and B = ang/8. This is the same split as the qutrit A and d terms.
- Each layer is therefore a sum of products K · C · C̄ of a few counters per side:
  - per flavor class, [x = x₀] for the A part and ŝ[x = x₀] for the B part;
  - for c2 group 0, also the class "all";
  - for the c2 two-level groups, σ and ŝσ.
- Signed counters are two's complement. The bilinear phase is ZZ and Z rotations on the counter bits.
- Checked on every basis input (a, s, flavor label) of 1+1, 2+1, 2+2 and 3+2 registers, for every group of both sets: phase error 8e-17 against the pair formula, ancillas clean. The pairwise gates pass the same check.

**νν̄ flavor part per point against N** (11 modes; frames + pair layers; each side takes its best option at each size):
- Qubit: mub or c2, pairwise or count.
- Qutrit: structured pairwise or the ANU2b count layer. Its pair rotations are the `costft` count rotations, and its pair T is the point T minus 318 per register (W, T₁^dag, flags).
- Qutrit factors are compiled as in the previous section. Raw T uses 83 qubit T per rotation and 119 qutrit T per factor, and assumes equal magic-state cost.

| ν + ν̄ | qubit rotations | qutrit factors | ratio | qubit raw T | qutrit raw T | ratio |
|---|---|---|---|---|---|---|
| 1 + 1 | 62 (c2, pairwise) | 29 (structured) | 2.1 | 5.6 k | 3.7 k | 1.5 |
| 2 + 2 | 248 (c2, pairwise) | 99 (structured) | 2.5 | 22 k | 13 k | 1.7 |
| 4 + 4 | 924 (c2, count) | 361 (structured) | 2.6 | 87 k | 47 k | 1.9 |
| 8 + 8 | 1 356 (c2, count) | 1 376 (structured) | 1.0 | 183 k | 180 k | 1.0 |
| 16 + 16 | 1 868 (c2, count) | 2 753 (count) | 0.68 | 324 k | 449 k | 0.72 |
| 32 + 32 | 2 460 (c2, count) | 2 890 (count) | 0.85 | 600 k | 627 k | 0.96 |

Ratio = qubit / qutrit, so above 1 favors qutrits. The raw-T columns use the cheaper option on each side, which at 4 + 4 is qubit c2 pairwise (87 k), not the count layer.

- **The νν̄ advantage is a small-N effect.** Qutrits lead by 2 to 2.6× in rotations up to 4 + 4. The two sides are even at 8 + 8, and qubits are slightly ahead beyond.
- **Why it fades.** With count layers the pair rotations stop growing with N; they depend only on the counter widths. What is left per register:
  - qutrit: 4 non-diagonal U frames and the counter increments;
  - qubit c2: no frame rotations at all, and binary counters, whose bilinear phases are cheap.
  The qubit price of the missing flavor bases (7/4 as many groups) is paid in increments, which are exact T, not rotations.
- **The qubit mub set never wins at large N.** Its frames cost 83 rotations per register (5 312 at 32 + 32).
- **Exact T:** at 32 + 32 the qubit c2 count layer has about 395 k qubit T and the qutrit count layer about 283 k qutrit T.

**Against the number of modes** (νν step, count layers, synthesized rotations, qubit / qutrit):

| grid | N = 2 | N = 4 | N = 8 |
|---|---|---|---|
| 11 modes | 1.07 | 1.36 | 1.31 |
| 20 modes | 1.65 | 1.94 | 1.89 |
| 28 modes | 2.9 | 3.2 | 3.2 |

- **The νν lead grows with the grid.** The qutrit shared W scales better than the qubit W. T₁ and W are applied at 2L − 1 points, and L = 28 / 66 / 105.
- **The 28-mode qubit W is the generic Householder form**, with no mirror version, so that row is an upper bound.
- **Exact T on its own platform still favors qubits, but less on larger grids.** Qutrit ÷ qubit is 3.3 to 2.0 on 11 modes and 6.1 to 3.5 on 20 modes for N = 2 to 8.
- **Raw T with equal magic-state cost:** qubits are about 1.1× ahead on 11 modes. Qutrits are about 1.2× ahead on 20 modes at N = 4, and about 2× on 28 modes.
- **The νν̄ flavor part does not depend on the grid.** Only its W and T₁^dag pieces do, and they are the same pieces as in νν. On larger grids the step is therefore dominated by the part where qutrits lead.

## Would a shared W help the qubit side? And what is a qutrit T worth?

**Shared W on qubits: a parameter count, not a build.**
- **Junction cost on qubits.** A shared-W junction must map two frame columns onto the special codes. For generic complex columns on the 11 physical codes this is a two-column isometry: 2·22 − 4 = 40 real parameters, 38 after the two free column phases. On qubits every synthesized rotation carries one parameter, so a junction needs at least about 38 rotations.
- **Current qubit block.** W, T₁^dag, W^dag together cost 29 rotations per register per point. This is already below that bound because it uses the structure: W is real (9 parameters) and T₁ is a few structured phases.
- **So sharing gives qubits nothing.** The block has some slack: a parameter-optimal W would bring it to about 9 + 9 + 5 = 23 rotations.
- **Why sharing helped qutrits.** The default qutrit W was far above its parameter count (about 48 synthesized gates per register per point). The junction brings it to about 21. That is roughly its own bound, because a qutrit non-diagonal gate (a Givens step on 2 or 3 levels) carries about 2 parameters.
- **What the mode advantage is.** It is parameters per synthesized gate: about 2 for a qutrit factor and 1 for a qubit rotation.
  - At 11 modes, the gap against a parameter-optimal qubit W shrinks from 29/21 = 1.4 to about 23/21 = 1.1.
  - At 20 modes the same estimate gives about 1.25 (qutrit junction about 45 per register per point against a qubit floor of about 56). These are estimates, not built circuits.
- **Per T, the advantage is smaller.** Qubit synthesis costs fewer T per rotation than qutrit synthesis per factor (83 with Ross–Selinger or 41 with RUS, against 114 to 124; Q1). This offsets the 2× in parameters per gate.

**Exchange rate of a qutrit T (literature, not computed here).**
- **Code-level yield exponents.** Raw states per output grow as log^γ(1/ε).
  - Qutrit triorthogonal codes [[9m−k, k, 2]]₃ reach γ ≈ 1.51 already at [[20, 7, 2]]₃, with γ → 1 for large m (Prakash and Saha, Quantum 2025, arXiv:2403.06228).
  - Qubit references: 15-to-1 has γ ≈ 2.46, Bravyi–Haah γ → 1.585, and large-code qubit families reach γ < 1 or constant overhead (arXiv:2408.07764).
  - So at the code level a qutrit T is not more expensive. Campbell (PRL 113, 230501, 2014) also finds that distillation improves with qudit dimension.
- **Factory level: no comparison exists.** I found no qutrit surface-code factory with a spacetime-volume estimate. The qubit side has detailed ones, for example cultivation at about 3×10⁴ qubit-rounds for a 10⁻⁷ T state. Qutrit hardware error rates are also currently higher.
- **Which state.** Our qutrit T is P9 = diag(ζ⁻¹, 1, ζ), the third-level diagonal gate that triorthogonal qutrit codes target. I have not checked the exact distilled state in the full text.
- **Correction to an earlier statement in this file.** The earlier note said qutrits use "about 1.4× fewer T in the dense limit". That held only for the νν̄ count layers (about 4.9 k qutrit T per register per point, U frames included, against 6.2 k qubit T at 32 + 32, so about 1.3×). In the νν part the qutrit W carries many exact T and the qubit W none. Exact T per step therefore favors qubits by 2.0 to 5.5× (table below).

**Break-even exchange rate, whole νν step** (count layers, per step).
- Qutrit cost: 119 T per compiled factor, 4 T per ζ₉, plus the exact T.
- Qubit cost: 83 T (Ross–Selinger) or 41 T (RUS) per rotation, plus the exact T.
- r* is the qutrit-T price, in qubit T, below which the qutrit step needs fewer T in total.

| grid | N | rotations, qubit / qutrit | exact T, qutrit / qubit | r* (Ross–Selinger) | r* (RUS) |
|---|---|---|---|---|---|
| 11 | 4 | 1.36 | 2.3 | 0.90 | 0.46 |
| 11 | 8 | 1.31 | 2.0 | 0.87 | 0.45 |
| 20 | 4 | 1.94 | 4.2 | 1.22 | 0.61 |
| 20 | 8 | 1.89 | 3.4 | 1.19 | 0.60 |
| 28 | 4 | 3.19 | 5.5 | 1.99 | 0.99 |
| 28 | 8 | 3.15 | 4.5 | 1.96 | 0.98 |

- **Against the best qubit synthesis (RUS), qutrits need fewer T in total only if a qutrit T costs about half a qubit T on 11 modes, 0.6 on 20 modes, and 1.0 on 28 modes.** The 28-mode qubit W is the unoptimized generic form, so that r* is an upper bound.
- **The synthesized-rotation count favors qutrits and grows with the grid.** The total T does not favor them unless qutrit magic states turn out cheaper than qubit ones. Code-level yield exponents make that possible, but it is not shown.
- **The νν̄ flavor part at small N moves r* toward qutrits.** It needs 2 to 2.7× fewer factors up to 4 + 4. It is a small share of the step, though, and at large N it is at parity.

## Parameter-lean qubit W and linear-phase T† (`qubit_w2.py`, part `qubitw2`, `parts/qubitw2.json`)

> **Supersedes** the qubit rows of [Fair comparison](#fair-comparison-both-sides-optimized), [Scaling with N and modes](#scaling-with-n-and-modes) and the break-even table above for the νν part.

- **Field encoding:** qubit 0 = sign of z_y, then X = z_x − z_x,min and Y = |z_y| in binary.
  - The twirl label is linear, ℓ = a·z, so T† is Z terms on the X bits, ZZ terms on (s, Y bit) and one Z on s: 3 to 8 rotations on every grid.
- **W = F Y P:**
  - P is a real state-preparation tree on the m bits multiplexed on s. A node needs an angle only if both subtrees carry weight; empty subtrees are don't-cares.
  - Each level takes the cheaper of the Möttönen multiplexor (don't-cares chosen to zero Walsh angles) and an indicator form (one ZZ rotation per node, its pattern by an AND ladder, plus one Rz per level).
  - Y is H on s for the mirror pairs. F moves the negative-z_x-axis modes (full grids only, where ĉ = 0 and ŝ has an even part) from s = 1 to s = 0. So the mirror construction works on full grids too.
- **Checks (exact):** W columns ≤ 8e-16 on all six grids, T phases ≤ 2e-15, full point against `point_target_apply` 4e-16 (11 modes, N = 2, pairwise and count; 20 and 28 modes, N = 2, pairwise).

| grid | qubits | W rotations (old) | free angles | T† rotations (old) | W exact T | per register per point (W, W†, T†) |
|---|---|---|---|---|---|---|
| 11 | 5 | 11 (14) | 9 | 3 (5) | 75 | 25 (33) |
| 20 | 6 | 18 (30) | 18 | 5 (19) | 145 | 41 (79) |
| 28 | 6 | 24 (93) | 26 | 6 (26) | 408 | 54 (212) |
| 35 | 7 | 36 | 33 | 7 | 384 | 79 |
| 48 | 8 | 44 | 46 | 8 | 1042 | 96 |
| 50 | 7 | 49 | 48 | 7 | 702 | 105 |

- **Large N (no batching), per register per point, νν part:** qubit rotations / qutrit compiled factors = 1.06 (11), 1.07 (20), 0.87 (28).
  - Break-even qutrit-T price r* (RUS 41 – Ross–Selinger 83 T per qubit rotation, 119 T per qutrit factor): 0.43–0.75, 0.43–0.76, 0.38–0.65.
  - The qubit W now needs about one rotation per free angle, about 2M per register per point with W†. The qutrit junction needs about 1.6M (mirror grids) to 1.95M (full grids) non-diagonal gates: its rows are complex (T is folded in), which doubles the parameters it must carry.

## The qutrit side: block form and larger grids

- **Block form W' T† W'† on qutrits** (`analysis/l3i/block_w.py`, `analysis/l3i/parts/block_W.json`): the linear T† is 4 diagonals, but the confined real W' needs as many Householder steps as the complex junction (each step zeroes 2 amplitudes either way), and the block needs two of them.

  | grid | W' steps (non-diag) | block, compiled factors / register / point | shared-W junction path |
  |---|---|---|---|
  | 11 | 13 (21) | 51.7 | 23.5 |
  | 20 | 21 (39) | 90.3 | 38.2 |
  | 28 | 34 (62) | 139.5 | 62.1 |

- **Not built, by counting:** general-U(3) junction steps remove more amplitudes per step but cost more compiled factors per amplitude removed. The qubit mirror trick (one Clifford H per pair) has no Clifford qutrit analogue.
- **Larger grids** (`analysis/l3i/l3i2_big.py`, sampled: 6 junctions after a 12-pair screen, light search settings; `analysis/l3i/parts/big_<grid>.json`). Per register per point, νν single-register part, same conventions as the batching sections below (qutrit unbatched = 119 · 1.07 · (non-diagonal + 3.45) + exact T + 4 · zeta9; qutrit batched with the 4:2 cells and pg diagonals estimated at 2.2–2.6 per non-diagonal gate, the 11 / 20 / 28-mode range, plus 15 for the frames):

  | grid | junction non-diag (steps) | qutrit unbatched T | qubit unbatched rotations / T | qubit rot / qutrit factors | r* unbatched | N = 1024: qubit / qutrit batched | r* N = 1024 |
  |---|---|---|---|---|---|---|---|
  | 35 | 52.0 (36) | 8.2 k | 79 / 768 | 1.33 | 0.49–0.89 | 1.12–1.15 k / 3.8–4.2 k | 0.26–0.30 |
  | 50 | 102.8 (59.2) | 15.6 k | 105 / 1404 | 0.92 | 0.37–0.65 | 1.87–1.92 k / 7.1–7.9 k | 0.24–0.27 |
  | 48 | 77.7 (50.7) | 12.3 k | 96 / 2084 | 1.11 | 0.49–0.82 | 2.51–2.55 k / 5.8–6.5 k | 0.39–0.44 |

  - The picture of 11 / 20 / 28 modes holds on the larger grids: about parity in synthesized gates without batching (r* 0.4–0.9), and r* about 0.25–0.3 at N = 1024 with batching on both sides on the mirror grids (35, 50). The full 48-mode grid gives 0.39–0.44, like 28 modes (0.28–0.29) higher than the mirror grids: on full grids the qubit W needs more exact T (2084 per register per point on 48 modes), because the negative-z_x-axis modes break the mirror form.
  - On 35 modes the qutrit junction is relatively short (52 non-diagonal gates for 35 modes, mirror grid); on 50 modes it needs about 2.1 per mode.

## Batched rotations across registers (`batch.py`, part `batch`, `parts/batch.json`)

At a twirl point every register gets the same W, T† and frame gates. N copies of one rotation are applied together by counting (module docstring of `batch.py`):
- **Qubits:** Hamming-weight phasing. A full/half-adder tree (one temporary AND, 4 T, per adder; undone by measurement), then Rz(2^j φ) on each output bit. Ry is Clifford-conjugated; a pattern-controlled Rz is an Rz on (target ⊕ indicator).
- **Qutrits:** diag(φ₀, φ₁, φ₂) = φ₀ + α t + β t² in the balanced value t, so the product over registers needs Σt and Σt². Each sum is a tree of balanced-ternary compressors (two `ftmbu.shift2` half carries, 9 T each with MBU; carries cleared by Fourier measurement with cubic-phase corrections, 3 T each). The non-diagonal gates are first written as Clifford + diagonal words (L3h pg frames, `analysis/l3i/l3i2_pg.py`): 18 / 32 / 54 non-diagonal gates per junction become 45 / 83 / 121 diagonals, plus about 15 for the U_g frames.
- **Checks (exact):** qubit Hamming-weight phasing against N separate rotations, N ≤ 7, ≤ 2e-16, ancillas clean. Qutrit batched diagonal, N ≤ 3, ≤ 4e-15. Batched qubit point against `point_target_apply` (11 modes, N = 2): 1.1e-15.
- **One batched layer, per register:** qubit about 4 T and log₂N + 1 rotations in all. Qutrit general diagonal 36 T (N = 8) to 51 T (N = 1024) and 4 (N = 2) to 22 (N = 1024) synthesized diagonals in all, about 2 log₂N + 2 with this compressor (special form diag(1, e^{iθ}, e^{−iθ}): 24 T per register and 11 diagonals at N = 1024).

**Exact T per register per point, νν single-register part (W, W†, T†, U_g frames), each side at its best** (qubit: batched; qutrit: the cheaper of unbatched compiled and batched pg; synthesized gates converted at 41–83 T per qubit rotation and 119 T per qutrit factor):

| N | 11 modes: qubit / qutrit / r* | 20 modes | 28 modes |
|---|---|---|---|
| 2 | 1.2–2.3 k / 3.0 k / 0.41–0.76 | 2.1–3.8 k / 5.1 k / 0.40–0.74 | 3.1–5.4 k / 8.3 k / 0.38–0.65 |
| 8 | 0.75–1.3 k / 3.0 k / 0.25–0.42 | 1.3–2.1 k / 5.1 k / 0.25–0.42 | 2.1–3.2 k / 8.3 k / 0.26–0.39 |
| 64 | 361–475 / 3.0 k / 0.12–0.16 | 635–824 / 5.1 k / 0.12–0.16 | 1.3–1.5 k / 8.3 k / 0.15–0.18 |
| 1024 | 261–272 / 3.0 k / 0.09 | 472–490 / 5.1 k / 0.09–0.10 | 1.1 k / 8.3 k / 0.13 |

- **Batching removes the qubit rotations at large N** (0.27 rotations per register per point at N = 1024 on 11 modes) and adds about 4 T per register per rotation layer on top of the unbatched W ladders.
- **It does not help the qutrit side.** The pg form has about 2.5 diagonals per non-diagonal gate, and a batched general diagonal costs about 50 T per register for the two compressor trees. That is about what the unbatched compiled gate costs, so the qutrit optimum stays near 3.0 k / 5.1 k / 8.3 k qutrit T per register per point.
- **What it means:** for many neutrinos, the qutrit encoding needs fewer T only if a qutrit magic state costs less than about 0.1 qubit magic states. That is a question about magic-state preparation that this repository does not settle.
- **Not included:** flags and pair layers (O(log N) per register on both sides; the count layers could use the same adder trees), and the νν̄ flavor part (Clifford MUBs on qutrits; counted separately above, also with count layers).
- **Open on the qutrit side:** a cheaper ternary compressor (the 3-input carry as one cubic shift instead of two half carries) and special-form (β = 0) pg words would each roughly halve the batched qutrit layer. Neither brings r* near 1.

## Cheaper ternary counter cells (`tcell.py`, `counter_search.py`, part `batch2`, `parts/batch2.json`)

- **Cost model.** A carry f of k balanced digits is written f = Q(w, x) with w_i = u_i(x)² (u_i linear forms) and Q quadratic over F₃.
  - Each w_i is one C'(X) (3 T). t += Q costs one C'(X)^{±1} (3 T) per square of the diagonalized quadratic part; linear terms are SUMs.
  - If the w_i are kept alive until the tree is undone, clearing t by Fourier measurement needs only the Clifford phase w^{−mQ(w,x)}, and each w_i clears at 0 T. One cell costs 3(p + rank) T.
  - `counter_search.py` tries every choice of the u_i and minimizes the rank over the solution space.
- **Cells found (exact; each checked on every input, uncompute clean, both measurement branches 0 T):**

  | cell | digits removed | squares p | rank | T | before |
  |---|---|---|---|---|---|
  | 2:1 (half) | 0 | 1 | 2 | 9 | 12 |
  | 3:2 | 1 | 2 | 2 | 12 | 24 |
  | 4:2 | 2 | 3 | 3 | 18 | (none) |

  No 4-digit carry exists with p ≤ 2. Balanced ternary allows a 4:2 cell because four digits sum to at most ±4, which two balanced digits hold; binary has no analogue.
- **Layer.** A general diagonal is θ₁ bal(x) + θ₂ bal(x − 1) up to a global phase: two level sums over the trits themselves, no x² register.
  - Checked against the unbatched product for N ≤ 5: ≤ 2e-15, ancillas clean.
  - Census per register (exact T only):

  | N | 8 | 64 | 1024 |
  |---|---|---|---|
  | general diagonal, old cell | 36 | 48 | 51 |
  | general diagonal, 4:2 + 3:2 cells | 14 | 17 | 18 |
  | special diagonal, 4:2 + 3:2 cells | 7 | 8.5 | 9.0 |

  - Ancillas: about 3N qutrits (was about 4N).
  - Synthesized output phases: 6 / 10 / 14 general diagonals in all at N = 8 / 64 / 1024.
- **Each output digit phase is a synthesized diagonal** (2 × 0.85 compiled factors, 202 T). Counted per register, a batched general layer costs 166 / 49 / 21 T at N = 8 / 64 / 1024 (old cell: 238 / 92 / 55). The unbatched compiled qutrit gate is 127 T per non-diagonal gate, and in pg form that becomes about 2.5 diagonals. So batching now pays on the qutrit side for N above about 100.
- **Updated break-even r\*** (same conventions as the table above; qutrit = cheaper of unbatched and batched with the new cells):

  | N | 11 modes | 20 modes | 28 modes |
  |---|---|---|---|
  | 2, 8, 64 | unchanged | unchanged | unchanged |
  | 1024 | 0.17–0.18 (was 0.09) | 0.18–0.19 (was 0.09–0.10) | 0.28–0.29 (was 0.13) |

  At N = 1024 the qutrit side is 1.5 k / 2.6 k / 3.7 k T per register per point: 272 / 584 / 917 exact T from the junction controls, plus 60 / 98 / 136 batched diagonals.
- **What is left, by counting** (not built):
  - *Parameter-lean qutrit W* (the analogue of `qubit_w2.py`): designed, not built, because by counting it does not beat the junction.
    - The 11-mode junction carries about 40 real parameters, and pg uses 45 diagonals (90 phases), because each Householder step uses its column word twice. `phasegrad.df_column` is already minimal per column.
    - A ternary tree with Fourier-sandwiched multiplexed diagonals gets 2 magnitudes per general diagonal only at nodes with 3 non-empty children. A node with exactly one zero child cannot be reached with one interior diagonal (a zero of F D F|0⟩ forces a basis state), so it needs 2 general diagonals for 1 parameter.
    - Two columns on overlapping supports need a column carrier (the zy sign qutrit, as in the qubit W). Then the even/odd mixer is a two-level Hadamard on that qutrit, which is non-Clifford (a fixed word of about 5 diagonals).
    - On 11 modes the second column has 4 support codes, so every node on that side has two children. Counting tree layers as multi-qutrit diagonals, plus the final phase diagonal and the mixer, gives about 23 diagonals per W. The block W, T†, W† then needs about 50 diagonals, against 45 for the junction, which also absorbs T† and needs no mixer.
    - Unbatched it is worse still: a non-diagonal gate (127 T) carries more parameters than a general diagonal (202 T).
  - *Frames* (15 diagonals per point). The U_g frames are two-level Hadamards on the flag qutrit. A two-level state has support 2, and qutrit stabilizer states have support 1 or 3, so no qutrit Clifford does this. That is structural for this flag encoding. Removing them entirely would give r* about 0.22 (11 modes, N = 1024).
  - So the qutrit side is within about 2x of its parameter floor (about 20 diagonals per junction), and the realistic native forms do not reach it. The remaining gap is about 12 T (3:2) or 9 T (4:2) per removed trit against 4 T per removed bit on qubits, plus the exact controls (272 against the qubit ladders' 150 T on 11 modes).

## Near-term native qubit step (`qubit_nt.py`, part `qubitnt`, `parts/qubitnt.json`)

The paper's near-term qubit number is the gate-by-gate embedding of the qutrit step (two qubits per qutrit, about 13.6 CNOT per SUM for the full step). Here the full step is built natively on qubits (field encoding of `qubit_w2.py`) and counted in CNOT gates, against the near-term qutrit SUM law of `analysis/nta` (NT beam W, pairwise layers: a N + b C(N, 2) per order-2 step). Single-qubit and single-qutrit gates are free in this metric. Construction (module docstring):
- **W:** `qubit_w2.build_W` with each tree level chosen on its CNOT count (Möttönen multiplexor or indicator form; Möttönen wins on every level here). Multi-controlled H and X are exact: 6(k − 1) CNOT for k ≥ 2 controls, 1 for one control.
- **Flags:** an AND ladder of relative-phase Toffolis (3 CNOT), its scratch kept alive until flags†, so the relative phases cancel (between the two, the m bits and scratch are untouched and the flag only controls diagonal gates). 6(k − 1) CNOT per register and point for k = n − 1 m bits, and k − 2 scratch qubits per register.
- **Pair layers:** the phase of group g has Walsh terms on {a_i, a_j} × {1, Z_si Z_sj}. The four terms with Z_si Z_sj share one parity chain on s_j (6 CNOT). Group 1 also has the a_i a_j term (2 CNOT). So 8 + 6 + 6 = 20 CNOT per pair and point.
- **Count layers** (counters with relative-phase ANDs undone by their inverse, quadratic phase on the counters) are also counted. They need fewer CNOT than the pairwise layers from N = 64 on all three grids (corrected: an earlier version of this line said the opposite). The qutrit side has count layers too; see [Near-term large N](#near-term-large-n-count-layers-on-both-sides-part-ntcount-partsntcountjson). The table below uses pairwise layers on both sides.
- **Checks (exact):** Gray-code diagonals (k ≤ 5, at the 2^k − 2 bound) and the pair gadget (all 16 inputs, every group) to 1e-15. W columns to 1.2e-15 on 11 / 20 / 28 modes. Full point against `point_target_apply`: 11 modes N = 2 (pairwise and count) and N = 3 (pairwise), 20 and 28 modes N = 2, max error 4.1e-16, leak ≤ 3.3e-15.

Per register and point (W, W†, flags, flags†, T†), per pair and point (three pair layers), and per order-2 step:

| grid | qubits / register | qubit CNOT per register / point | qutrit SUM per register / point | qubit CNOT per pair / point | qutrit SUM per pair / point | qubit step law | qutrit step law |
|---|---|---|---|---|---|---|---|
| 11 | 5 | 94 (W 36) | 108 | 20 | 9.1 | 5206 N + 1100 C(N, 2) | 5953 N + 501 C(N, 2) |
| 20 | 5 | 94 (W 36) | 222 | 20 | 9.0 | 12406 N + 2620 C(N, 2) | 29109 N + 1185 C(N, 2) |
| 28 | 6 | 188 (W 80) | 338 | 20 | 9.0 | 39408 N + 4180 C(N, 2) | 70680 N + 1887 C(N, 2) |

The qutrit per-register value is a / (2L − 1) and includes its kinetic step; the qubit laws include the kinetic diagonal (36 / 92 / 116 CNOT per register and step).

CNOT per SUM, whole order-2 step, **pairwise layers on both sides** (qubit / qutrit; above 1 the qutrit step needs fewer two-body gates). For N ≥ 64 see the next section, where each side may use count layers:

| grid | N = 2 | 4 | 8 | 16 | 32 | 64 | 128 | crossing | large N |
|---|---|---|---|---|---|---|---|---|---|
| 11 | 0.93 | 1.02 | 1.18 | 1.39 | 1.62 | 1.72 | 1.99 | N ≈ 3.5 | 2.20 |
| 20 | 0.46 | 0.53 | 0.65 | 0.84 | 1.12 | 1.34 | 1.71 | N ≈ 24 | 2.21 |
| 28 | 0.58 | 0.62 | 0.70 | 0.83 | 1.04 | 1.24 | 1.60 | N ≈ 28 | 2.22 |

- **Native qubits need 6 to 30 times fewer CNOT than the embedding** (13.6 CNOT per SUM; 30× at N = 2 on 20 modes, 6× at large N). The paper's qubit statement for the full step is thus far too pessimistic for qubits.
- **Per register, qubits need fewer two-body gates**, 1.15× (11), 2.4× (20) and 1.8× (28). A binary register holds 20 modes in 5 qubits, and its state preparation is a Möttönen tree (2^n − 2 CNOT for the two columns), while the qutrit W is a sequence of controlled Givens steps on balanced-ternary codes.
- **Per pair, qutrits need 2.2× fewer.** A register's pair variable (flag and sign) takes three values. That is one qutrit, but two qubits, and the pair phase becomes a four-qubit diagonal (6 to 8 CNOT per group) instead of a two-qutrit one (about 3 SUM).
- **So the near-term advantage of qutrits grows with N:** from N ≈ 4 on 11 modes and N ≈ 24 to 28 on the larger grids. With pairwise layers on both sides it reaches 2.2× at large N; with each side at its best (next section) it peaks at 1.2 to 1.7× near N = 64 and is 1.2 to 1.4× at N = 1024. Like r* in the fault-tolerant comparison, this is a break-even rate: the qutrit step needs fewer errors only if a SUM gate has at most this many times the error of a CNOT gate.
- **Width:** 10 qubits per register on 11 and 20 modes (5 momentum, flag, 2 scratch, 2 flavor) and 12 on 28 modes, against 8 qutrits.
- **Not done:** the near-shell pair term natively on qubits, so the full / near-shell comparison on qubits still uses the embedding for both. The Möttönen trees are not CNOT-cancelled across levels (a few CNOT per W). The qutrit NT side uses pairwise layers only.

## Near-term large N: count layers on both sides (part `ntcount`, `parts/ntcount.json`)

For many neutrinos the pairwise layers (C(N, 2) per point) give way to count layers on both platforms: qubit binary counters (`qubit_nt.pair_count`) and the qutrit NT count layers of `analysis/c6h` (`qnu.countpair.count_layer`, mode 'nt', balanced-ternary counters with the half-cell ripple adder; checked exactly in C6h). Each step is the side's per-register term a N (from `parts/qubitnt.json`) plus 2L − 1 points of the three layers. The qubit count rows reproduce the stored `count_per_step` (N ≤ 64) exactly (asserted).

Qutrit NT count layers per point (D1 + D2 + D3, SUM): 108 / 1068 / 8088 / 21128 / 49932 / 627380 at N = 2 / 8 / 32 / 64 / 128 / 1024.

CNOT per SUM, whole order-2 step, each side at its best (pairwise or count) at each N:

| grid | N = 2 | 8 | 32 | 64 | 128 | 256 | 1024 |
|---|---|---|---|---|---|---|---|
| 11 | 0.93 | 1.18 | 1.62 | **1.72** | 1.52 | 1.45 | 1.40 |
| 20 | 0.46 | 0.65 | 1.12 | **1.34** | 1.24 | 1.21 | 1.21 |
| 28 | 0.58 | 0.70 | 1.04 | **1.24** | 1.17 | 1.15 | 1.16 |

- **Switch points.** The qubit count layers win from N = 64, the qutrit ones from N = 128 (C6h: from N ≈ 80). Below N = 64 both sides use pairwise layers and the previous table holds.
- **The qutrit lead at large N is 1.2 to 1.4×**, not 2.2×. Both counters grow like N log N per layer. A qubit increment is a few relative-phase ANDs per bit, and a ternary increment is a few two-qutrit gates per trit, with log₂ N bits against log₃ N trits. The constant per register (W, flags) still favors qubits.
- The ratio peaks near N = 64, where the qubit side has switched to counters and the qutrit side has not.

## Near-shell pair term on qubits (`qubit_ns.py`, part `qubitns`, `parts/qubitns.json`)

The near-shell (treatment B) pair term e^{−iH^{(ij)}t} = A† W U_F W† A built natively on qubits at ΔE_tol = 0.3, counted in CNOT (single-qubit gates free), next to the qutrit pair term in SUM (C10h on 11 and 20 modes, C10g on 28). Construction in the `qubit_ns.py` docstring. In short:
- **Encoding:** flavor on 2 qubits, x − x_min and y − y_min in binary. P is stored mod 2^{n_P}, with the final carry dropped where that stays injective.
- **A:** ripple adders with relative-phase ANDs.
- **Flavor gate:** a Bell frame on the flavor pairs, so Π_sym = [a0 b0 ⊕ a1 b1 = 0] (computed once per pair term).
- **W:** layered by class. Per layer:
  - a P-multiplexed binary tree, fitted only on the nodes that carry weight;
  - the cheapest bit order (DP over subsets);
  - **value-aware fits** (orthogonal matching pursuit over Walsh terms, kept when it beats the rank-greedy fit and the full Möttönen multiplexor).
- **Φ:** one shared phase diagonal on (P, z1) with a free phase per block.
- **D_c:** an AND-ladder flag on [z1 = 0, Π_sym], a P-multiplexed Rz on it, and the P-only leftover phases in one diagonal Ψ(P).
- **Optional y reflection S, as the qutrit `sym="y"`:** f = [P_y < 0], then P_y and z1_y are negated under control of f. Each negation is a controlled constant adder.

Every variant was checked against `qnu.evolution.U_pair_rank1` on all physical columns, with max error ≤ 5e-12 and leak 0:
- 11 modes: 1089 columns, both variants, t = 0.37 and 2.1.
- 20 modes: 3600 columns.
- 28 modes: 7056 columns.

CNOT per pair term (qubits) against SUM per pair term (qutrits), ΔE_tol = 0.3:

| grid | qubits, no S | qubits, with S | qutrit SUM | CNOT / SUM (best) |
|---|---|---|---|---|
| 11 | **722** | 734 | 406 | 1.78 |
| 20 | 2778 | **2204** | 1416 | 1.56 |
| 28 | 5164 | **3908** | 2128 | 1.84 |

By piece, best variant (CNOT): trees / Φ / flavor stage (flags + Rz + q + Ψ) / adder / S:
- 11 modes: 280 / 156 / 190 / 96 / 0.
- 20 modes: 936 / 596 / 394 / 96 / 182.
- 28 modes: 1640 / 1280 / 686 / 120 / 182.

For comparison, C5w's qutrit pieces on 11 modes are: adder 120, Φ 94, S 34, trees 164, flavor 136 SUM.

- **The near-shell term favors qutrits more than the full-treatment pair layers do.** The pairwise full-treatment comparison was 20 CNOT against 9 SUM per pair and point (2.2×). Here it is 1.6–1.8× per pair term on equal footing, and the native qubit term needs 7–9× fewer CNOT than the embedding (13.3–13.6 CNOT per SUM).
- **Where the qutrit side gains:**
  - Φ: a qutrit Fourier line carries two constraints and a Walsh term one, so 60 phases cost 156 CNOT against 94 SUM.
  - S: balanced-ternary negation is a single-qutrit gate, while binary negation is a controlled constant adder (75–91 CNOT per side). S therefore only pays from 20 modes on.
  - Trees: a trit tree has fewer levels per code than a bit tree.
- **Where the qubit side gains:** the adder (96–120 CNOT against 120 SUM).
- **Effort level.** The qubit build has the C5w-level ideas: value-aware fits, order search, shared Φ, shared flavor frame, reflection. OMP alone took the 11-mode trees from 704 to 280 CNOT, and the whole term from 1146 to 722. The qubit build lacks the later qutrit searches (flag-aware tree search, junction merges, refine), which took the qutrit term from 548 (C5w) to 406 on 11 modes. A greedy CNOT frame on z1 (sources z1 and P bits, up to 2-CNOT lookahead) found nothing on 11 modes. The ratio could therefore move by about 10–25% toward qubits with the same further effort.
- **Gauge note (not used on either side).** With φ_z the azimuth, f(p, q) = −i√2 sin((φ_p − φ_q)/2) e^{−iφ_p/2} e^{−iφ_q/2}. The phases of f̂ are thus a single-register gauge e^{i(φ_1 + φ_2)/2}, times signs the tree can carry. The gauge diagonal commutes with the kinetic step and cancels between consecutive pair terms. Both encodings could therefore drop Φ from the step, which is 22–33% of the qubit term and 17% of the C5w qutrit term on 11 modes. The comparison above keeps Φ on both sides.

## Caveats

- **Width compares unit counts, not encodings at equal footing.** At N = 3 on 11 modes:
  - Qutrit: 30 = 3 × (1 flavor + 4 momentum + 3 ancillas: 2 flag-tree qutrits and f) + 6 count wires.
  - Qubit: 29 = 3 × (2 flavor + 4 momentum + 1 flag) + 1 shared scratch + 7 count wires.
  - The qutrit momentum register stores the coordinates (zx, zy) in balanced ternary, 2 trits each (81 codes for 11 modes). The qubit one stores a dense mode index (16 codes). A dense qutrit index would need 3 qutrits, but the coordinate code is what makes T₁ a product of single-qutrit phases and the flag a zero test of fixed trits.
  - The qutrit layout keeps a flag pool per register. The qubit flags share one scratch because the temporary ANDs are cleared by measurement at once. The qutrit flag trees are also cleared by measurement, so they could share a pool too.
  - In Hilbert-space dimension the qutrit machine is far larger (3^30 ≈ 2^47.5 against 2^29).

- **Per-step model:** per point × (2L − 1) + K(dt). This is the same model as part `inventory`, which matched the measured qutrit step to 0.2%. No merges across points on the qubit side.
- **Uncompute:** temporary ANDs are uncomputed by measurement (0 T), counted with one CNOT. The qutrit side also uses measurement-based uncompute.
- **Not minimal (qubit_w.py):** W has 14 rotations for 9 parameters, and the Walsh diagonals do not share CNOT ladders. The 28-mode W is the generic Householder form (93 rotations). Superseded by `qubit_w2.py` (W at the parameter count). Its indicator ladders do not yet share prefixes.
- **Once per evolution, not in the step:** the D_h and PMNS frames, and the state preparation.
- **20 modes:** the qubit W is the mirror form. The headline qutrit step on 20 modes uses the shared W of l3i, which has no public builder, so there is no like-for-like qutrit row yet.
