# Q2c: qubit-native FT estimate of the full step, and a fair qubit/qutrit comparison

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
  - Where the dynamics acts on flavor (νν̄ annihilation) it is 2.1 to 2.7×. The reason is that the qutrit flavor MUBs are Clifford. A qubit pays for the missing bases either in synthesized frames or in 7/4 as many groups.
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

## Caveats

- **Width compares unit counts, not encodings at equal footing.** At N = 3 on 11 modes:
  - Qutrit: 30 = 3 × (1 flavor + 4 momentum + 3 ancillas: 2 flag-tree qutrits and f) + 6 count wires.
  - Qubit: 29 = 3 × (2 flavor + 4 momentum + 1 flag) + 1 shared scratch + 7 count wires.
  - The qutrit momentum register stores the coordinates (zx, zy) in balanced ternary, 2 trits each (81 codes for 11 modes). The qubit one stores a dense mode index (16 codes). A dense qutrit index would need 3 qutrits, but the coordinate code is what makes T₁ a product of single-qutrit phases and the flag a zero test of fixed trits.
  - The qutrit layout keeps a flag pool per register. The qubit flags share one scratch because the temporary ANDs are cleared by measurement at once. The qutrit flag trees are also cleared by measurement, so they could share a pool too.
  - In Hilbert-space dimension the qutrit machine is far larger (3^30 ≈ 2^47.5 against 2^29).

- **Per-step model:** per point × (2L − 1) + K(dt). This is the same model as part `inventory`, which matched the measured qutrit step to 0.2%. No merges across points on the qubit side.
- **Uncompute:** temporary ANDs are uncomputed by measurement (0 T), counted with one CNOT. The qutrit side also uses measurement-based uncompute.
- **Not minimal:** W has 14 rotations for 9 parameters, and the Walsh diagonals do not share CNOT ladders. The 28-mode W is the generic Householder form (93 rotations).
- **Once per evolution, not in the step:** the D_h and PMNS frames, and the state preparation.
- **20 modes:** the qubit W is the mirror form. The headline qutrit step on 20 modes uses the shared W of l3i, which has no public builder, so there is no like-for-like qutrit row yet.
