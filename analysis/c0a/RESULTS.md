# C0a.1: single-qutrit U controlled on two qutrit values

Code: `qnu/ccu.py` (`ccu`, `ccu_target`). Tests: `tests/test_ccu.py` (17 tests, < 1 s). Script: `ccu.py`, output in `ccu.out`.

## Result

CC_{v1 v2}(U): |c1, c2, t> → |c1, c2> U^{[c1=v1][c2=v2]} |t>, any U in U(3), any (v1, v2), no ancilla, native gates only (single-qutrit + SUM/SUM†).

| U | SUM-type gates | SUM depth | single-qutrit gates |
|---|---|---|---|
| det U = 1 (SU(3); X^{±1} = C1c) | **9** | 9 | 11 |
| det U ≠ 1 (generic U(3)) | **12** | 12 | 15 |
| one control, any U (for comparison) | ≤ 3 | ≤ 3 | — |

## Construction

1. U = V diag(e^{iλ}) V† (Schur; V = F for X^{±1}), eigenphases chosen with Σλ = arg det U ∈ (−π, π].
2. CC(U) = V · exp(iφ) · V† on the target, φ(c, t) = [c = v] λ(t).
3. Split φ = φ₀(c) + φ₁(c, t), φ₀ the mean over t.
   - φ₁: Fourier on Z₃³, grouped into lines l ∈ Z₃², φ₁ = Σ_l θ_l(t + l·c). The target walks through the 9 lines on a closed walk of the torus Z₃² (`arith.shift_walk`), one SUM/SUM† from c1 or c2 per step, a diagonal at each line: **9 SUM**.
   - φ₀ = [c = v]·(Σλ)/3: a phase on the controls only, zero iff det U = 1. Otherwise it is `arith_bcrs.diagonal_2q` on (c1, c2) (two lines): **3 SUM**.
- The walk is the one of `arith.multiplexed_shift`; the step here is general U, not just shifts.
- For any non-scalar U all 9 lines are present, because [c = v] has all 9 Fourier modes. So 9 is the minimum within this phase-walk family (checked: `test_nine_lines_always_present`). It is not a proof of optimality over all circuits.

## C1c is the special case

- U = X^{±1}: det = 1, V = F, 9 SUM.
- The unitary equals `arith.cc_x(±1, …)` to 5e-16, and the SUM count is the same (9) for all 9 control values.

## Verification (`ccu.out`)

- Dense 27×27 check, all 9 (v1, v2) for each of 45 unitaries: X^{±1}, X12, F, a diagonal, 20 Haar U(3), 20 Haar SU(3). Max |circuit − target| = **2.0e-15**.
- SUM count: 9 for every det-1 case, 12 for every other case.
- Controls on arbitrary wires and in either order (`test_control_wires_any_order`).
- One control: ≤ 3 SUM, equal to `arith_bcrs.controlled_u_native`.

## FT note

- This is the near-term (native) construction. Its line phases are generic angles (`approx`/`zeta9` class in `resources.ft_counts`), so it is not a Clifford+T circuit.
- The FT cost of CC-X^{±1} belongs to C1c / the BCRS constructions (`qnu.arith_bcrs`), not to this module.

## Open

- det U ≠ 1: the 3 extra SUM pay for the doubly-controlled global phase. Whether 9 suffice for some det ≠ 1 gates (e.g. X12) with a different decomposition was not searched.
