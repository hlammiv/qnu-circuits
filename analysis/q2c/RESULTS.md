# Q2c: qubit-native FT estimate of the full step (started)

`q2c.py`. Q2b translated the qutrit FT step to qubits gate by gate, which is an upper bound for a qubit design. Q2c replaces the arithmetic with qubit-native constructions. Step 1 is an inventory of the qutrit FT step by component.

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

## Next (design, not started)

- Qubit-native W: binary momentum register (11 modes in 4 qubits), W as a lookup over the mode index. This needs a decision on the encoding before any code.
- Flags and counts: price with Gidney AND trees and binary adders on the binary encoding.
- The shared W of the headline step (l3i) is still not in a public builder (Q2b caveat).
