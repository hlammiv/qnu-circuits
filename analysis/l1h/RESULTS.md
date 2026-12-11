# L1h: shorter relabeling schedules for the pairwise Strang product, N ≥ 4

![max leak vs dt for the relabeling schedules](l1h_schedules.png)

*Max leak ‖(1 − P_A)ψ‖ over t ∈ [0, 6], pairwise product at order 2 (Strang).*
- *(a), (b) N = 4 on 11 modes (the L1f setup: e e e e on (1,−1), (1,0), (1,1), (3,0), sector Z = (6,0), dim 1776), treatments (A) and (B) at ΔE_tol = 0.3.*
- *(c) Leak vs t for N = 4, (A), δt = 0.1.*
- *(d) N = 3 on 11 modes (the three L1f states, Z = (4,0)). The palindromic layer cycle is the C3 twirl (hollow orange circles, under the dark green line).*

Code:
- `qnu/pairwise.py`, additions only:
  - `one_factorization(N)`;
  - `pair_order_cycle(N, cycle)`;
  - a `cycle=` argument to `PairwiseProduct.run` / `schedule`. The default (`cycle=None`) is unchanged.
- Tests: `tests/test_pairwise.py`, 20 pass. The new tests cover:
  - the 1-factorization;
  - equivalence of `cycle="alt"` / `"none"` with `twirl=True` / `False`;
  - layers = C3 at N = 3;
  - one-cycle leak ∝ δt⁵ for `"layers"` at N = 4;
  - the gain of `"layers-cyclic"`.

Scripts:
- `generic_leak.py` (theory check, random models, about 1 min) writes `generic_leak.json` and `generic_leak.out`;
- `schedules.py screen | n4 | n3` writes `schedules.json`, `screen.out` and `n4_n3.out`. The n4 section takes about 75 min;
- `plot.py` draws the figure.

## Recommendation

- **Use `cycle="layers-cyclic"` at N = 4.**
  - **Pair order.** Each step orders the 6 pairs as the 3 perfect matchings ("layers") {01,23}, {02,13}, {03,12}.
  - **Rotation.** The layer order rotates by one every step, so the cycle is 3 steps.
  - **Cost.** It costs no gates. It even saves one pair gate per Strang step (10 instead of 11), because the two pairs of the middle layer commute.
- **Gains at N = 4 (11 modes) at the moderate steps where the A_4 cycle fails:**
  - **(A):** max leak 2.8× lower than plain Strang at δt = 0.2, 7.6× at 0.1 and 15× at 0.05. The A_4 cycle gives 0.6×, 0.7× and 1.1×.
  - **(B) at ΔE_tol = 0.3:** 4.3× lower at δt = 0.4, 9.8× at 0.2, 19× at 0.1 and 39× at 0.05. The A_4 cycle gives 1.1×, 1.3×, 2.6× and 11×.
  - **Error in A.** The layered pair order also lowers err_A, with or without the rotation. For (B) it is 2.4× lower, for (A) 1.2× lower, and 3.6× lower on the 5-mode grid.
- **N = 3.** The layer rotation is the C3 twirl, applied in a different cycle order.
  - The palindromic `"layers"` equals the C3 cycle to 3 digits.
  - `"layers-cyclic"` is no worse than C3 at every δt and case. It is 1.0–1.5× better, and 2–3× better at δt = 0.2–0.4 for (A).
- **The palindromic 6-step version (`"layers"`)** cancels one order more per cycle (the one-cycle leak scales as δt⁵ in the test). Over [0, 6] on 11 modes, though, its max leak is never lower than the 3-step version's. It is within 1.2× at δt = 0.05 and at δt = 0.1 for (B), 1.8× higher at δt = 0.1 for (A), and 1.1–3.7× higher at δt ≥ 0.2. Prefer the 3-step cycle.
- **Caveat.** The schedule does not make the step leak-free.
  - At δt = 0.4 for (A), every schedule leaks more than plain Strang: 0.12 against 0.07.
  - At δt = 0.2 for (A), the leak (6e-3) is still 9% of err_A.
  - For (A), the C6 collective step remains the leak-free option (see `../c6e`).

## Why the layer rotation cancels the leading leak (N = 4)

Notation:
- w is a pair order;
- S_w(δt) is the Strang step with that order;
- log S_w = −iδt (H + δt² E₃(w) + O(δt⁴));
- the leak generator is X(w) = (1 − P_A) E₃(w) P_A.

1. **Relabeling law.**
   - For a permutation s of the registers, S_{s·w} = U_s S_w U_s†.
   - On A, U_s† acts as sgn(s), so X(s·w) = sgn(s) U_s X(w).
   - Verified to 1e-15 (`generic_leak.out`).
2. **No leak into the symmetric irrep.**
   - `H_nunu` annihilates swap-symmetric pair states (‖H_nunu P_sym‖ = 0 exactly, for (A) and every ΔE_tol on 11 modes).
   - Hence P_S h_ij = 0, and P_S U P_A = 0 for every product of pair and kinetic exponentials, to all orders.
   - For N = 4 the leak can therefore reach only the irreps (31), (211) and (22).
   - A random swap-symmetric h₂ would also leak into the trivial irrep (37–40% of |X|), and there A_4 would not cancel the leak.
3. **Cancellation condition.**
   - A sequence s_1..s_K of relabelings of one order cancels the dt³ leak iff Σ_k sgn(s_k) ρ_λ(s_k) = 0 on every irrep λ ∈ {(31), (211), (22)}.
   - By Fourier inversion on S_4, the shortest such multiset is A_4 or its odd coset, with 12 elements; the palindrome then gives 24 steps. No subgroup of fewer than 12 elements works.
   - Residual |avg X|/|X| for the physical model class (random h₁, random h₂ supported on pair-antisymmetric states, n = 5):

| relabeling set | size | residual | irrep left |
|---|---|---|---|
| V4 | 4 | 0.40 | (22) |
| C4 | 4 | 0.26 | (31), (22) |
| C3 | 3 | 0.71 | (31), (211) |
| S3 | 6 | 0.70 | (211) |
| D4 | 8 | 0.08 | (22) |
| A4 | 12 | 0 | none |
| **layer rotation** | **3** | **0** | none |

4. **Layered order.**
   - The Klein group V_4 = {e, (01)(23), (02)(13), (03)(12)} maps each layer to itself, and the two pairs of a layer commute. Hence S_{v·w} = S_w for v ∈ V_4.
   - By the relabeling law, X(w) = v X(w): X is V_4-invariant.
   - (31) and (211) contain no V_4-invariant vector, so the layered leak lies **entirely in (22)** (checked: 100%).
   - (22) is the 2-dimensional standard irrep of S_4/V_4 ≅ S_3, which permutes the three layers. Rotating the layer order is a 3-cycle in S_3, and Σ_{C3} ρ_std = 0.
   - So 3 layer orders cancel the δt³ leak exactly. In effect, the A_4 average collapses to its 3 V_4-cosets.
5. **Price.** |X(layered)| ≈ 2.0 |X(lexicographic)|, and the lexicographic order has the smallest |X| of all 720 orders. The unrotated layered order therefore leaks 1.4× more than plain Strang (5-mode screen).

**Why short cycles matter.**
- The leak of a cycle of K steps is ≈ δt³ Σ_k e^{iω t_k} X_k, where ω is the energy difference between the leaked and in-A components. Cancellation needs K δt ω ≪ 1, and the within-cycle transient is ~ δt³ max_j |Σ_{k≤j} X_k|.
- At K = 24 (A_4) this fails for δt ≳ 0.1 in (A). At K = 3 it holds to δt ≈ 0.2.

## Results

### N = 4, 11 modes

Max leak over t ∈ [0, 6], with err_A at t = 6 in parentheses.

**(A):**

| schedule (cycle length) | δt = 0.4 | 0.2 | 0.1 | 0.05 |
|---|---|---|---|---|
| none | 7.0e-2 (0.33) | 1.7e-2 (8.2e-2) | 4.2e-3 (2.0e-2) | 1.1e-3 (5.1e-3) |
| A_4 palindrome (24) | 1.1e-1 (0.33) | 2.7e-2 (8.2e-2) | 5.8e-3 (2.1e-2) | 9.9e-4 (5.1e-3) |
| D_4 palindrome (16) | 1.4e-1 (0.33) | 2.5e-2 (8.3e-2) | 2.8e-3 (2.1e-2) | 2.8e-4 (5.1e-3) |
| layers, palindrome (6) | 1.3e-1 (0.28) | 2.2e-2 (7.0e-2) | 1.0e-3 (1.7e-2) | 8.3e-5 (4.3e-3) |
| **layers-cyclic (3)** | 1.2e-1 (0.29) | **6.0e-3** (7.0e-2) | **5.6e-4** (1.7e-2) | **6.9e-5** (4.3e-3) |

**(B), ΔE_tol = 0.3:**

| schedule (cycle length) | δt = 0.4 | 0.2 | 0.1 | 0.05 |
|---|---|---|---|---|
| none | 1.6e-2 (4.4e-2) | 4.0e-3 (1.1e-2) | 1.0e-3 (2.8e-3) | 2.5e-4 (6.9e-4) |
| A_4 palindrome (24) | 1.4e-2 (4.4e-2) | 3.1e-3 (1.1e-2) | 3.8e-4 (2.8e-3) | 2.3e-5 (6.9e-4) |
| D_4 palindrome (16) | 1.2e-2 (4.4e-2) | 1.6e-3 (1.1e-2) | 1.5e-4 (2.8e-3) | 3.3e-5 (6.9e-4) |
| layers, palindrome (6) | 1.2e-2 (1.8e-2) | 5.8e-4 (4.5e-3) | 5.6e-5 (1.1e-3) | 6.5e-6 (2.8e-4) |
| **layers-cyclic (3)** | **3.7e-3** (1.8e-2) | **4.1e-4** (4.5e-3) | **5.2e-5** (1.1e-3) | **6.4e-6** (2.8e-4) |

- **Reproduction.** The none and A_4 rows reproduce L1f to 2 digits.
- **Scaling.** With layers-cyclic, the (B) max leak falls as δt^3.0–3.2.
- **Size relative to err_A.** At δt = 0.1 the (B) leak is 4.6% of the new err_A; at δt = 0.2 it is 9%.

### 5-mode screen (N = 4, (A) = (B))

Max leak; err_A is 1.5e-2 / 3.7e-3 / 9.3e-4 / 2.3e-4 for the lexicographic order and 4.2e-3 / 1.0e-3 / 2.6e-4 / 6.5e-5 for the layered one.

| schedule | δt = 0.4 | 0.2 | 0.1 | 0.05 |
|---|---|---|---|---|
| none | 8.7e-3 | 2.2e-3 | 5.4e-4 | 1.4e-4 |
| A_4 palindrome (24) | 9.8e-3 | 2.1e-3 | 1.2e-4 | 1.1e-5 |
| A_4 in V_4-coset order (24) | 4.5e-3 | 8.2e-4 | 6.3e-5 | 6.8e-6 |
| D_4 (16) | 4.1e-3 | 4.6e-4 | 5.5e-5 | 1.1e-5 |
| C_4 (8) | 4.3e-3 | 4.5e-4 | 8.5e-5 | 2.0e-5 |
| V_4 (8) | 6.6e-3 | 1.0e-3 | 2.3e-4 | 5.8e-5 |
| random A_4 per step | 1.0e-2 | 1.5e-3 | 2.1e-4 | 3.8e-5 |
| layers, unrotated | 4.8e-3 | 1.2e-3 | 3.0e-4 | 7.5e-5 |
| layers, palindrome (6) | 1.2e-3 | 1.2e-4 | 1.4e-5 | 1.7e-6 |
| **layers-cyclic (3)** | **9.2e-4** | **1.1e-4** | **1.4e-5** | **1.8e-6** |

- **Subgroup relabelings.** D_4 and C_4 help at moderate δt but stall at δt³ × residual. This matches the theory table: D_4 leaves 8% of the leak in (22).
- **Coset ordering.** Ordering A_4 by V_4-cosets roughly halves the A_4 transient.
- **Random relabeling.** A random A_4 relabeling per step is 1.7–3.4× worse than the ordered A_4 cycle at δt ≤ 0.1, and the worst schedule at δt = 0.4.

### N = 3, 11 modes

Max leak:

| case | schedule | δt = 0.4 | 0.2 | 0.1 | 0.05 |
|---|---|---|---|---|---|
| (A) | none | 4.7e-2 | 1.1e-2 | 2.8e-3 | 7.0e-4 |
| | C3 (alt) | 1.2e-1 | 1.1e-2 | 5.2e-4 | 5.6e-5 |
| | layers | 1.2e-1 | 1.1e-2 | 5.2e-4 | 5.6e-5 |
| | layers-cyclic | 6.2e-2 | 3.5e-3 | 4.1e-4 | 5.2e-5 |
| (B) 0.3 | none | 1.1e-2 | 2.7e-3 | 6.8e-4 | 1.7e-4 |
| | C3 (alt) | 3.1e-3 | 2.9e-4 | 3.3e-5 | 4.0e-6 |
| | layers | 3.1e-3 | 2.9e-4 | 3.3e-5 | 4.0e-6 |
| | layers-cyclic | 2.1e-3 | 2.5e-4 | 3.1e-5 | 3.8e-6 |

err_A is identical across schedules at N = 3: every schedule uses the same 3 orders.

## Negative results and limits

- **No exact short relabeling cycle exists for one fixed pair order.** Among relabelings of one order, nothing shorter than A_4 (12) cancels the δt³ leak. The layered order escapes this bound because its step is V_4-invariant.
- **N = 5.** The layer trick does not carry over.
  - With the 5-layer round-robin rotation, the residual is 0.49 × 2.19 |X(lex)|, which is no better than no twirl (n = 6, random physical-class model).
  - A_5 is simple, so no normal subgroup can collapse the average. Exact cancellation by relabelings needs A_5 (60 steps).
  - A shorter N ≥ 5 schedule is open: it would need a pair order whose step is invariant under a large relabeling subgroup.
- **(A) at δt ≥ 0.2.** Every twirl is at best 2.8× better than plain Strang there, and all are worse at δt = 0.4.
- **Other candidates.**
  - Within-step symmetrization (a different order in the two Strang halves) was not run. It breaks the palindromic form of the step, which is what removes the δt² term, so it is generically first order.
  - Odd permutations (D_4, S_3) were covered by the sign rule above and gave no advantage.
