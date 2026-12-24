# Q2c: qubit-native FT estimate of the full step (started)

`q2c.py`, `qubit_w.py`. Q2b translated the qutrit FT step to qubits gate by gate, which is an upper bound for a qubit design. Q2c replaces the arithmetic with qubit-native constructions. Step 1 is an inventory of the qutrit FT step by component.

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

## What is still qutrit

- This W is a drop-in only for a binary register. The flags, the T_1 phases, the U frames and the kinetic walk all act on the same register, so a full qubit step needs all of them on the binary encoding. Until then there is no consistent qubit step to count.
- **Flags on the mirror encoding:** the special states are m = 0, so the flag is an AND of the n_m negated m bits (n_m − 1 temporary ANDs, 8 T on 11 modes against 27 T for one qutrit flag piece per register), and the V qubit is s itself. Not built.
- **T_1 phases:** a diagonal over the mode codes (label a · p mod L). In binary it is a general diagonal on n qubits (at most 2^n − 1 rotations, fewer with structure). Not built.
- **Count layers:** binary adders. Not built.
- The shared W of the headline step (l3i) is still not in a public builder (Q2b caveat).
