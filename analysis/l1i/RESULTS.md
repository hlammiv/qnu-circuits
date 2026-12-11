# L1i: a short zero-gate schedule for the pairwise Strang product at N = 5

![max leak vs dt for the N = 5 schedules](l1i_n5.png)

*Max leak ‖(1 − P_A)ψ‖ over t ∈ [0, 6], pairwise product at order 2 (Strang), N = 5.*
- *(a), (b) 11 modes, sector Z = (6, 0) (Fock dim 2745), states e⁵ and e⁴μ on (1,−2), (1,−1), (1,1), (1,2), (2,0); treatments (A) and (B) at ΔE_tol = 0.3.*
- *(c) 5-mode grid (Z = (7, 1), Fock dim 360; (A) = (B) there), states e⁵ and e⁴μ.*
- *(d) Leak vs t, 11 modes, (B), δt = 0.1: the 12-step cycle is past its resonance limit there and the leak grows secularly.*

Code:
- `qnu/pairwise.py`, additions only:
  - `N5_A4_BASE`, `N5_A4_SEQ`;
  - `pair_order_cycle(5, "a4")` (12 steps) and `"a4-pal"` (its 24-step palindrome).
  - `pair_order_cycle(6, "psl25")` (60 steps, N = 6), with `N6_PSL25_BASE`, `N6_PSL25_GENS` and `generated_group`.
- Tests: `tests/test_pairwise.py`, 23 pass (about 50 s; the N = 6 test takes 30 s). The new tests cover the cycle structure, the one-cycle leak at N = 5, and its δt⁴ scaling for `"psl25"` at N = 6 (measured 15.9×).
- One-cycle leak at N = 5: on halving δt it drops 8.0× (none, δt³), 15.9× (`"a4"`, δt⁴) and 31× (`"a4-pal"`, δt⁵).

Scripts (theory on random physical-class models as in `../l1h/generic_leak.py`; run with `PYTHONPATH=analysis/l1h`):
- `leakfeat.py` (module): the leak generator as an affine function of the pair order;
- `check_features.py` → `check_features.out/json`: the feature model is exact; visible rank;
- `lattice.py N` → `lattice_N{4,5}.out/json`, `visible_N{4,5}.npz`: exact visible space, integrality bound;
- `irreps_visible.py` → `irreps_visible.out/json`: S_5 content, and what each subgroup average leaves;
- `enumerate_groups.py` → `enumerate_groups_{a,b,c}.out/json`: exhaustive search over all 10! pair orders;
- `design_n5.py` → `design_n5.out/json`: all A_4 solutions, choice of the schedule;
- `design2_n5.py` → `design2_n5.out/json`: in-A error of the A_4 solutions on the physical model;
- `residuals.py` → `residuals.out/json`: bookkeeping of the named schedules;
- `sa_mixtures.py`, `sa_group.py` → `sa_*.out`: annealing over arbitrary cycles;
- `n6_theory.py` → `n6_theory.out/json`: N = 6;
- dynamics: `sector_pw.py` (the pairwise product restricted to one momentum sector; equals `PairwiseProduct` to 2e-14), `dynamics.py g5|m11` → `dynamics_*.out/json`; `plot.py` (figure), `tables.py` (tables below).

## Recommendation

- **N = 5: use `cycle="a4"` at small steps, plain Strang at large ones.**
  - **Schedule.** One fixed pair order w* = `N5_A4_BASE` = (02, 03, 24, 14, 12, 01, 04, 23, 34, 13), relabeled in turn by the 12 even permutations of registers 0–3 (A_4, register 4 fixed), in the order `N5_A4_SEQ`. Zero gates; the step has the same 10 pair gates as plain Strang.
  - **What it does.** It cancels the δt³ leak generator exactly over 12 steps (cycle sum 8e-16 relative); the one-cycle leak drops to δt⁴ (δt⁵ for the 24-step palindrome `"a4-pal"`). The A_5 cycle needs 60 steps (120 palindromic).
  - **Where it pays.** It needs 12 δt W ≲ 2π, W = width of the sector spectrum (resonance argument below).
    - 5-mode grid (W ≈ 6): max leak 5.4× below plain Strang at δt = 0.1, 12× at 0.05 and 25× at 0.025. It falls as δt³ (8.2× per halving), against δt² for plain Strang.
    - 11 modes (W ≈ 13–16): 3.2× below plain Strang at δt = 0.05 in both treatments. At δt = 0.025 it is 14× below in (A) (4.3e-5 against 6.0e-4) and 7.3× below in (B) (3.6e-5 against 2.6e-4).
  - **Where it hurts.** Above that step size the leak grows secularly instead of saturating, and is 1.3–3.5× ((A)) and 3.7–9.5× ((B)) worse than plain Strang (11 modes, δt = 0.4–0.1). Do not use it there. On 5 modes it is no worse than plain Strang at any δt.
  - **Price in A.** err_A, the in-A error, depends on the case:
    - (B) on 11 modes: 1.5× that of plain Strang (1.2e-2 against 8.1e-3 at δt = 0.05; 3.0e-3 against 2.0e-3 at 0.025);
    - (A) on 11 modes: 1.0–1.03×;
    - 5 modes: 0.73× (lower than plain Strang).
    - The price cannot be avoided by picking another base order. The 720 solutions fall into 4 classes (relabeling plus commuting swaps), and all four have the same in-A error generator (`design2_n5.out`). For (B), |P_A E₃ ψ₀| = 0.746 in every class, against 0.491 for the lexicographic order and 0.899 for the layered one.
    - At δt = 0.025 the (B) leak is 1.2% of err_A.
- **The A_5 palindrome is useless at N = 5 in practice.** Its 120-step cycle is longer than the whole run at δt ≥ 0.05 (2 cycles at 0.025). Its max leak is 1.0× plain Strang's on 5 modes and 1.2–2.7× on 11 modes.
- **N = 6**: a cancelling zero-gate cycle exists, but with 60 steps (`cycle="psl25"`: PSL(2,5), acting transitively on the 6 registers). That is 6× shorter than A_6 (360 steps), and its one-cycle leak is ∝ δt⁴ (test). By the resonance bound it needs δt ≲ 2π/(60 W), so it is not useful at practical steps. No shorter cycle was found (section N = 6). For N ≥ 6, use plain Strang and report the leak, or use the C6 collective step or post-selection on A.

## Theory

### 1. The leak is an affine function of local order data

Notation as in L1h: S_w is the Strang step with pair order w, log S_w = −iδt(H + δt² E₃(w) + …), X(w) = (1 − P_A) E₃(w) P_A.

- **Feature model.** Symmetric BCH gives E₃(w) = const + Σ_{a before b} D(a,b) − (1/12) Σ_{a before b and c} T(a; b, c), with D, T nested commutators of pair terms only (`leakfeat.py`).
  - The kinetic term enters only the order-independent, permutation-symmetric constant, which does not leak.
  - Only overlapping pairs matter: X(w) = Σ_f L_f (φ_f(w) − φ̄_f), with features φ_f ∈ {0, 1}:
    - [a before b] for pairs sharing a register;
    - [a first among a, b, c] for triples with a nonzero commutator.
  - φ̄ (1/2, 1/3) is the uniform average over all orders, where X averages to zero.
  - Counts: N = 4: 72 features; N = 5: 300; N = 6: 840. Agreement with the direct E₃ of L1h: 1e-15.
- **Visible rank.** The leak sees only part of the order data. The rank of the Gram matrix G = L†L is:
  - 31 at N = 4, 119 at N = 5, 319 at N = 6;
  - the same for two random models and for n = 6, 7.
  - The visible subspace is rational and model independent: two models give the same RREF to 1e-13, with denominators dividing 4.
  - So "cancels for a generic model" is an exact combinatorial statement about the orders.
- **S_5 content of the visible part.** Irrep labels are those of the leaked state, as in L1h: (2111)×5, (221)×7, (311)×5, (32)×6, (41)×1; no trivial or sign irrep.

### 2. Why the N = 4 trick cannot work for odd N (proof)

- **Condition.** The layer trick needs a relabeling h ≠ e with S_{h·w} = S_w, i.e. h·w equal to w up to swaps of adjacent commuting pairs.
- **Reformulation.** That holds iff h preserves the relative order of every two overlapping pairs: an acyclic orientation of the overlap graph that is invariant under h.
- **No pair can map to an overlapping pair.** If h maps a pair e to an overlapping pair h(e), then e → h(e) → h²(e) → … closes a directed cycle. So every nonidentity h must map each pair to itself or to a disjoint pair.
- **Consequence.** Such an h has no fixed point (a fixed point z and a moved point x give {x, z} → {h(x), z}, which overlaps) and no cycle of length ≥ 3. It is therefore a fixed-point-free involution.
  - Odd N: impossible. **No step is invariant under any relabeling.**
  - N = 6: the invariance group has order ≤ 2.
  - N = 4, 8, …: regular elementary abelian groups (V_4 at N = 4).

### 3. What a relabeling average leaves

- **Group sums.** For a subgroup H, Σ_{h∈H} X(h·w) = |H| Π_H X(w), where Π_H projects on the vectors with U_h v = sgn(h) v.
- **What is left.** The dimension of Π_H on the visible space (`irreps_visible.out`; irrep labels as above):

| H | \|H\| | dim left | irreps left |
|---|---|---|---|
| C2, C3, C4, V4 | 2–4 | 30–65 | most |
| C5 | 5 | 23 | (221)×7, (311)×10, (32)×6 |
| S3, C6, S3 twisted | 6 | 18–22 | |
| D4 | 8 | 18 | |
| D5 | 10 | 13 | (221)×7, (32)×6 |
| S3×S2 | 12 | 12 | (2111)×5, (221)×7 |
| **A4 (fixes one register)** | **12** | **6** | **(2111)×5, (41)×1** |
| F20 | 20 | 6 | (32)×6 |
| S4 (fixes one register) | 24 | 5 | (2111)×5 |
| A5 | 60 | 0 | none |

- **Escape from |H| = 60.** A_5 is simple, so no subgroup average is zero for every order. A base order w with Π_H X(w) = 0 escapes. For A_4 that is only 6 conditions.

### 4. Exhaustive search over the 10! pair orders

Script: `enumerate_groups.py`. Exact rational arithmetic, hashed; every hit is verified exactly.

| H | \|H\| | J = 1 | J = 2 | J = 3 |
|---|---|---|---|---|
| C2 (01), C2 (01)(23), C3, C4, V4 (both), C5, C6, S3 twisted | 2–6 | no | no | not checked (too many values) |
| S3 | 6 | no | no | **yes** (K = 18) |
| D4 | 8 | no | no | yes (K = 24) |
| D5 | 10 | no | no | yes (K = 30) |
| S3×S2 | 12 | no | yes (K = 24) | yes |
| **A4** | **12** | **yes: 720 base orders** (K = 12) | yes | yes |

Here J base orders are each relabeled by all of H, so K = J|H| steps.

- **Integrality bound.** Any cancelling cycle (any K orders, no group structure) needs 3 \| K (`lattice.py`; the same bound at N = 4, met by the 3-step layers).
- **Unstructured annealing.** Annealing over arbitrary K-cycles (`sa_mixtures.out`) found no exact cancellation for K ≤ 30. Its best residual |ΣX|/|X(lex)| is 1.08 (K = 2), 0.99 (K = 3), 0.99 (K = 6), 1.11 (K = 12), 1.41 (K = 30).
  - This search is not conclusive: it also misses the A_4 solutions at K = 12, which it finds only when given the group structure.
- **Status of K < 12.**
  - Excluded: K = 1, 2, 4, 5, 7, 8, 10, 11 (integrality), and every H-relabeling schedule with J ≤ 2.
  - Open: K = 3, 6, 9 with arbitrary orders. Unchecked: C2×3 (K = 6), C3×3 (K = 9).
- **The 720 solutions** fall into 4 classes under S_5 relabeling and commuting swaps (288 + 72 + 288 + 72; `design2_n5.out`).
  - On the physical model they share the in-A error generator exactly.
  - Their per-step leak generator differs by about 10%: the class of (01, 04, 02, 34, 13, 03, 12, 14, 24, 23) is about 10% lower than the chosen one; not rerun.
- **Choosing among the 720 solutions** (`design_n5.out`). |X(w)|/|X(lex)| = 1.77–1.95. The chosen w* has the smallest value (1.77) and, among those, the smallest cycle transient max_j |Σ_{k≤j} X_k| = 2.0 |X(lex)|.

### 5. Bookkeeping of the named schedules

Script: `residuals.out`. Two random models, n = 6.

| schedule | K | per-step \|X\|/\|X(lex)\| | cycle residual \|ΣX\|/(K\|X(lex)\|) | transient max_j\|Σ_{k≤j}X\|/\|X(lex)\| |
|---|---|---|---|---|
| none | 1 | 1 | 1 | 1 |
| layers fixed | 1 | 2.0 | 2.0 | 2.0 |
| layers-cyclic (C5 rotation) | 5 | 2.0 | 0.45 | 3.1 |
| **a4** | 12 | 1.7 | **< 1e-15** | **2.0** |
| A_5 palindrome | 120 | 1 | < 1e-15 | 7.3–8.4 |

### 6. Why long cycles fail at large δt (resonance)

- **Mechanism.** A leaked component at energy offset ω picks up the phase e^{iωkδt} at step k. Over a K-cycle the leak amplitude is ≈ δt³ |Σ_k e^{iωkδt} X_k| / |1 − e^{iωKδt}|.
- **Resonance.** At ωKδt = 2πm (m ≠ 0) the numerator does not vanish, and the denominator does. Those components grow linearly in t.
- **Plain Strang.** It resonates only at ωδt = 2π, beyond the spectrum.
- **Condition.** Cancellation works only if 2π/(Kδt) exceeds the spread W of energy differences between the state and its leaked part.
  - The sector widths are W ≈ 6.2 (5 modes) and 12.9 / 15.8 (11 modes, (B) / (A)).
  - For K = 12 this needs δt ≲ 0.08 (5 modes) and δt ≲ 0.03–0.04 (11 modes).
  - The data follow it:
    - on 11 modes, secular growth for a4 at δt ≥ 0.1 (panel (d)), a crossover between δt = 0.1 and 0.05, and the full δt³ gain only at 0.025;
    - on 5 modes, the gain from δt = 0.1 on.
  - Layers-cyclic (K = 5) has the same problem at δt ≥ 0.2.
- **This is the real limit of any zero-gate schedule.** Exact cancellation needs K ≥ 12 at N = 5 (within the families searched), so a step δt ≲ 2π/(12 W).

## Results

Max leak over t ∈ [0, 6], max over the two states; err_A at t = 6 in parentheses. Exact reference: Fock sector (H check ≤ 5e-15).
- 11 modes: Z = (6, 0), Fock dim 2745, restricted product space D = 462915.
- 5 modes: Z = (7, 1), Fock dim 360, D = 63180.
- δt = 0.025 was run only for none, layers and a4 on 11 modes.

### N = 5, 11 modes, (A)

| schedule (cycle length) | δt = 0.4 | δt = 0.2 | δt = 0.1 | δt = 0.05 | δt = 0.025 |
|---|---|---|---|---|---|
| none | 1.5e-01 (8.8e-01) | 3.8e-02 (2.4e-01) | 9.5e-03 (6.0e-02) | 2.4e-03 (1.5e-02) | 5.9e-04 (3.7e-03) |
| layers, rotated (5) | 5.4e-01 (9.1e-01) | 1.7e-01 (2.6e-01) | 6.3e-03 (6.4e-02) | 1.2e-03 (1.6e-02) | 2.9e-04 (4.0e-03) |
| **a4 (12)** | 5.1e-01 (9.5e-01) | 7.9e-02 (2.5e-01) | 1.2e-02 (6.2e-02) | 7.4e-04 (1.5e-02) | 4.3e-05 (3.8e-03) |
| a4-pal (24) | 4.9e-01 (9.4e-01) | 8.6e-02 (2.5e-01) | 1.3e-02 (6.2e-02) | 1.7e-03 (1.5e-02) |  |
| A_5 palindrome (120) | 2.5e-01 (8.9e-01) | 5.9e-02 (2.4e-01) | 1.3e-02 (6.0e-02) | 3.0e-03 (1.5e-02) |  |

### N = 5, 11 modes, (B) ΔE_tol = 0.3

| schedule (cycle length) | δt = 0.4 | δt = 0.2 | δt = 0.1 | δt = 0.05 | δt = 0.025 |
|---|---|---|---|---|---|
| none | 6.4e-02 (5.1e-01) | 1.7e-02 (1.3e-01) | 4.2e-03 (3.2e-02) | 1.1e-03 (8.1e-03) | 2.6e-04 (2.0e-03) |
| layers, rotated (5) | 3.0e-01 (9.7e-01) | 1.3e-01 (2.6e-01) | 4.3e-03 (5.8e-02) | 5.1e-04 (1.4e-02) | 8.0e-05 (3.6e-03) |
| **a4 (12)** | 6.1e-01 (8.6e-01) | 7.7e-02 (2.0e-01) | 1.6e-02 (4.9e-02) | 3.3e-04 (1.2e-02) | 3.6e-05 (3.0e-03) |
| a4-pal (24) | 5.5e-01 (8.7e-01) | 6.1e-02 (2.0e-01) | 1.0e-02 (4.9e-02) | 1.3e-03 (1.2e-02) |  |
| A_5 palindrome (120) | 1.7e-01 (5.2e-01) | 4.4e-02 (1.3e-01) | 8.2e-03 (3.3e-02) | 1.6e-03 (8.1e-03) |  |

### N = 5, 5-mode grid ((A) = (B))

| schedule (cycle length) | δt = 0.4 | δt = 0.2 | δt = 0.1 | δt = 0.05 | δt = 0.025 |
|---|---|---|---|---|---|
| none | 2.7e-02 (9.7e-02) | 6.8e-03 (2.4e-02) | 1.7e-03 (6.1e-03) | 4.3e-04 (1.5e-03) | 1.1e-04 (3.8e-04) |
| layers, rotated (5) | 2.3e-02 (5.7e-02) | 2.2e-03 (1.4e-02) | 4.7e-04 (3.5e-03) | 1.1e-04 (8.6e-04) | 2.9e-05 (2.2e-04) |
| **a4 (12)** | 2.8e-02 (7.3e-02) | 5.1e-03 (1.8e-02) | 3.2e-04 (4.5e-03) | 3.5e-05 (1.1e-03) | 4.3e-06 (2.8e-04) |
| a4-pal (24) | 3.3e-02 (7.3e-02) | 5.7e-03 (1.8e-02) | 7.7e-04 (4.5e-03) | 4.6e-05 (1.1e-03) | 4.6e-06 (2.8e-04) |
| A_5 palindrome (120) | 3.8e-02 (9.9e-02) | 7.5e-03 (2.5e-02) | 2.1e-03 (6.1e-03) | 3.9e-04 (1.5e-03) | 1.1e-04 (3.8e-04) |

- **a4 against plain Strang (max leak).**
  - 11 modes (A): 0.29× at δt = 0.4, 0.48× at 0.2, 0.78× at 0.1, **3.2× better at 0.05 and 14× better at 0.025**.
  - 11 modes (B): 0.11×, 0.22×, 0.27×, **3.2×, 7.3×**.
  - 5 modes: 1.0×, 1.3×, 5.4×, 12×, 25×.
- **Scaling.** The a4 leak falls as δt³ once inside the resonance window: 8.2× (5 modes) and 9.2–17× (11 modes) per halving. Plain Strang falls as δt² (4.0×).
- **Layers, rotated (K = 5).** It does not cancel (residual 0.45), so it stays ∝ δt² and gains only 2–4× at small δt. It is the best schedule at δt = 0.1 on 11 modes ((A) 1.5×, (B) 1.0×).
- **a4-pal.** Never better than a4, and 2–4× worse at δt = 0.05 on 11 modes (24 steps, so a narrower resonance window).
- **err_A.** Plain Strang and the A_5 palindrome share it to 2 digits (both use the lexicographic step). For a4 see the recommendation: 1.5× in (B), 1.0× in (A), 0.73× on 5 modes. The layered order costs 1.8× in (B).


## N = 6

Script: `n6_theory.out/json`. Random physical-class models, n = 7.

- **Visible rank.** 319 of 840 features; the same visible space for two models (kA = 2, 3).
- **Invariant steps.** By section 2, the invariance group of a step has order ≤ 2, so no layer trick.
- **What subgroup averages leave** (dimension of the H-average image):
  - order ≤ 12: 25–165 (C2 165, C3 103, C5 63, C6 53, D6 31, C3×C3 31, A4 25);
  - order 20–24: F20 17, A4×C2 14, S4 23;
  - A5 (fixes a register) and PSL(2,5) (transitive), both of order 60: 5.
- **Annealing over base orders (J = 1, 2), for every listed H with |H| ≤ 24.** No exact cancellation; best |ΣX|/|X(lex)| = 0.9–3.2.
  - This is not conclusive: the 15-pair order space is large, and at N = 5 the annealing also needed the group structure to succeed.
- **PSL(2,5), J = 1.** Exact cancellation found at once: 2.5e-14, and 2.4e-14 on the second model. It is not generic: random base orders leave 2.6–9× |X(lex)|. Shipped as `"psl25"` (60 steps).
- **A5 point stabilizer, J = 1.** Not found (0.68).
- **Layered orders.** The 120 layer permutations of the round-robin 1-factorization all have |X| = 2.18 |X(lex)|.
  - The best multisets of K = 1, 2, 3 leave r = 2.18, 0.98, 0.69; the 5 rotations leave 0.66.
  - The N = 4 mechanism does not extend.
- **Dynamics.** Not run: a 60-step cycle is far outside the resonance window at any useful δt.


## Limits and open points

- **K < 12 at N = 5** for unstructured multisets with K = 3, 6, 9 is not excluded. Exact search there needs an ILP or meet-in-the-middle over 10! orders.
- **Higher order.** The δt⁴ term of the non-palindromic cycle is not cancelled. The palindrome cancels it, but at twice the cycle length, which costs more in the resonance window than it gains.
- **err_A** depends on the base order (step 4 choice ignored it): it is identical for all 720 A_4 solutions. Lowering it would need a different family (larger H, or mixtures).

