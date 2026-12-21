# C1a / C1c: balanced-ternary adder

> **Referee pass (2026-12-10).** Corrections: (1) since level = digit mod 3, any unsigned mod-3^n adder already adds balanced registers mod 3^n (two's-complement analogue), so 'signed vs unsigned' is not a novelty; what is new is the balanced-carry ripple adder and its native/Clifford+T counts. The X^{+1} offset is needed only for BCRS's overflow-trit variant. (2) C1a.5 (offset + BCRS) is done: qnu/arith_bcrs.py, RESOURCES.md; no constant subtraction is needed since Z only controls lookups. (3) C1d is covered by the C5 pair-term checks (zero leakage on all 1089 columns). (4) Yeh:2022eow is in wise.bib. (5) The non-Clifford+T line phases are exact with ≤2 ancillas (Kalra et al.; Glaudell et al. 2405.08136); not yet costed. (6) BCRS's FT Carry is 10 C(X) (30 T), not 5.

Code: `qnu/arith.py`. Tests: `tests/test_arith.py` (60 tests, about 17 s). Reproduce:

```
bash -c 'ulimit -v 3500000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 900 python3 -m pytest -q tests/test_arith.py'
```

Encoding: trit values −1, 0, +1 are stored as levels 2, 0, 1 (level ≡ digit mod 3), least-significant trit first, as in `qnu.grid.encode_levels`. Native gate set: single-qutrit gates and SUM/SUM†. "2q" below counts SUM-type gates. Every native two-qutrit gate in these circuits is SUM or SUM†.

## Gate counts

### Building blocks

| piece | 2q (native) | ancillas |
|---|---|---|
| C1a.0 one-trit add | 1 (= SUM) | 0 |
| C1c CC-X^{±1}, any control values | 9 | 0 |
| C1a.1 half carry as two CC-X^{±1} | 18 | 0 |
| C1a.1 half carry fused, T_c2 | 7 | 0 |
| C1a.2 2-trit mod-9 adder (fused / two CC-X) | 9 / 20 | 0 |
| C1a.3 full-adder cell, fused (T_c3 + 2 SUM) | 15 | 1 (c_out) |
| C1a.3 full-adder cell, two half carries | 16 | 1 (c_out) |
| full-adder carry T_c3 alone | 13 | 0 |

### n-trit ripple adder (C1a.4), |z1⟩|z2⟩|0⟩ → |z1⟩|z1+z2 mod 3^n⟩|0⟩

| n | ancillas | 2q fused | 2q half | 2q depth fused / half | 1q fused / half |
|---|---|---|---|---|---|
| 1 | 0 | 1 | 1 | 1 / 1 | 0 / 0 |
| 2 | 0 | 9 | 9 | 8 / 8 | 8 / 8 |
| 3 | 1 | 31 | 32 | 27 / 23 | 26 / 32 |
| 4 | 2 | 59 | 62 | 52 / 43 | 46 / 64 |
| 5 | 3 | 87 | 92 | 77 / 63 | 66 / 96 |
| 6 | 4 | 115 | 122 | 102 / 83 | 86 / 128 |

Closed forms for n ≥ 3, tested for n ≤ 7:
- fused: **28n − 53** SUM-type gates;
- half: **30n − 58**;
- ancillas: **n − 2** in both.

The single-qutrit counts are raw: adjacent single-qutrit gates on one wire are not merged.

**Physics case (zmax = 3 grids), `ripple_adder(3, n_a=2)`.** It uses 30 SUM-type gates and 1 ancilla, with 2q depth 27. Each pair needs one adder per momentum component, so 2 adders in 2+1 D. The ancilla can be shared between them if they run one after the other.

## Constructions

**Multiplexed shift T_f** (`multiplexed_shift`): |x⟩|t⟩ → |x⟩|t + f(x)⟩. The CC-X gate, the half carry and the full carry are all of this form.
1. Write X^f = F Z^{−f} F† (F = `HADAMARD`). The middle gate is the diagonal phase φ(x,t) = −(2π/3) f_bal(x) t_bal.
2. φ has zero mean over t. Its Fourier support on Z_3^{m+1} therefore groups into lines l ∈ Z_3^m, and φ = Σ_l θ_l(t + l·x).
3. The target walks through the needed values t + l·x along the shortest closed walk on the torus Z_3^m. Each step is one SUM or SUM† from a control, and a single-qutrit diagonal e^{iθ_l} is applied at each line.

This is the phase-polynomial / Gray-code synthesis of diagonal gates, with Fourier analysis over Z_3, derived here. It needs no ancilla.

Support and walk length:

| f | lines | walk |
|---|---|---|
| [x = (v1, v2)], i.e. CC-X | all 9 lines | 9 |
| half carry | 6 lines; the carry has no Fourier weight on k1 + k2 ≡ 0 | 7 |
| full carry | 8 lines | 13 |

The walk length is optimal for this construction (exact BFS). It is **not** shown to be optimal among all circuits. I have not compared against the explicit counts of Di & Wei (arXiv:1105.5485), Bullock–O'Leary–Brennen or Yeh 2022. Yeh 2022 is also not in `wise.bib`.

**Ripple adder** (`ripple_adder`):
- **Forward pass.** For i = 0..n−2, compute c_{i+1} = carry(a_i, b_i, c_i) with b untouched. This is T_c2 for i = 0 and T_c3 otherwise.
- **Top digit.** The top carry c_{n−1} is never stored. Its T gate targets b_{n−1} directly, which saves one ancilla and its uncompute. That is why n = 2 needs no ancilla and reproduces C1a.2 exactly.
- **Backward pass.** For each lower digit, b_i += a_i + c_i (2 SUMs), then c_i is uncomputed by the inverse T, from top to bottom.
- **The 'half' variant.** It builds each carry from two T_c2 gates, (a,b) and then (a+b, c). Its uncompute uses carry(a, b' − a), which also has 6 lines and costs 7. It has 3 more gates per middle cell but a smaller 2q depth.

**Width and overflow.**
- The final carry is dropped, so the result wraps mod 3^n into [−(3^n−1)/2, (3^n−1)/2]. This holds for both cell types and is tested.
- The adder allows `n_a < n`: z1 is implicitly zero-extended. In balanced ternary a leading 0 trit keeps the value, including for negative numbers, so no sign extension is needed.
- For zmax = 3: |z_i| ≤ 3 fits n = 2 (±4), but Z = z1 + z2 reaches ±6. So Z gets n = 3 (±13): z2 is padded by one |0⟩ trit and z1 stays at 2 trits. With 2-trit inputs |Z| ≤ 8 < 13, so the sum never wraps.

## Verified (all exact)
- **C1c.** The native CC-X^{±1} matches the 27×27 permutation for all 9 control-value pairs and both powers. It contains only SUM/SUM† two-qutrit gates.
- **Generic T_f.** Random f with m = 1, 2, 3 controls (up to 81×81) agrees with the composite value-controlled version.
- **Carry truth tables.**
  - Half carry: +1 only on (+1,+1) and −1 only on (−1,−1).
  - Full adder: a + b + c_in = s + 3 c_out on all 27 inputs.
- **C1a.1.** The half carry matches the 27×27 matrix for all four variants (native/composite × fused/two CC-X).
- **C1a.2.** The 81×81 permutation equals |a, a+b mod 9⟩, for the fused and unfused variants.
- **C1a.3.** The 81×81 matrix is a permutation, with the correct truth table on c_out = 0.
- **C1a.4, small n.** For (n, n_a) ∈ {(1,1), (2,1), (2,2), (3,2), (3,3)}, both cells:
  - the native dense unitary (≤ 3^7) equals the composite circuit;
  - it is a 0/1 permutation;
  - every |z1⟩|z2⟩|0⟩ maps to |z1⟩|wrap(z1+z2)⟩|0⟩, with inputs built by `grid.encode_levels`.
- **C1a.4, larger n.** n = 4, 5 and (4, 3) are checked exhaustively by classical basis-state propagation of the composite circuit. The native n = 4 circuit (10 qutrits) is checked by statevector simulation on 40 random inputs.
- **Physics sizing.** `ripple_adder(3, 2)` gives the exact Z for all component pairs in [−4, 4].
- **Subtraction.** X12^{⊗n} on z1, then the adder, then X12^{⊗n} gives |z1⟩|z2 − z1⟩ for n = 1, 2, 3. Negation agrees with `grid.encode_levels(−v)`.
- **Counts.** The gate counts match the closed forms for n = 1..7.

## Not done / open
- **C1a.5.** The offset relabel plus the unsigned Bocharov et al. adder is not done (it is optional). The offset version needs an extra constant subtraction, so it is unlikely to beat 28n − 53.
- **CC-X count.** Can the count of 9 be lowered? Options are a different real lift of φ, which moves Fourier weight onto control-only lines, or a borrowed ancilla (C0a.1/C0a.2). Not explored.
- **Gate set.** Only SUM-type two-qutrit gates are counted. On hardware whose native gate is, e.g., a CZ-type gate, SUM costs extra single-qutrit dressing but no extra entanglers.
- **C1d.** Checks against the embedding/leakage tooling of `qnu` are not done. The adder acts on bare registers only.

## ftmbu adder laws for general n (`ftmbu_laws.py`)

`python3 analysis/c1a/ftmbu_laws.py > analysis/c1a/ftmbu_laws.out` builds the `qnu.ftmbu` forward adder for n = 3..7 (n_a = n and n_a = 2), checks it against our ripple adder on 200 sampled inputs each (≤ 3.3e-14), and counts T on both measurement branches (`ftmbu_laws.json`).
- n_a = n: exact carries 48n − 96 T, MBU 24n − 42 T, n − 1 ancillas, and the C1 exact adder 72n − 144 T, for every n = 3..7.
- n_a = 2 (pair-term addend): equal to the laws at n = 3 only (48 / 30 T); fewer T for n ≥ 4.
