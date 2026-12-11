# L1f: leak bound for the pairwise product (Strang + relabeling twirl)

This is option 3 of the (B) decision C6f. For gap-clustered energy windows (ΔE_tol > 0), no diagonal-phase twirl exists, so the leak-free collective step of C6 does not apply. Treatment (B) therefore uses the pairwise product, and its leak is measured and bounded here.

Code:
- `qnu/pairwise.py`: `PairwiseProduct` (tensor-based pairwise product), `relabel_cycle`;
- tests: `tests/test_pairwise.py`.

Scripts:
- `leak_bound.py`: writes `leak_bound.json` and `leak_bound.out`;
- `plot.py`: draws `l1f_leak.png/.pdf`.

## Scheme

- **Pairwise product.** One step applies the kinetic factor to every register and the exact factor exp(-i τ h_ij) to every register pair. Here h_ij is `H_nunu(dE_tol)` on registers (i, j).
- **Order 2 (Strang).** The pair sequence is palindromic, with the kinetic factor split in half at both ends.
- **Relabeling twirl.** Step k uses the pair order relabeled by σ_k. The σ_k run through the palindromic cycle G + reversed(G), with G = A_N:
  - N = 3: C3, cycle length 6;
  - N = 4: A_4, cycle length 24.
- **Cost of the twirl.** It changes only which register pair each gate addresses, so it costs **no gates** wherever every register pair is addressable.

## Setup

Parameters: μ = 0.3, dm21 = 0.3, dm31 = 1.0; t ∈ [0, 6]; exact reference from the Fock sector (`nbody.sector_H` + `first_quantized_isometry`). Each run checks the Hamiltonian against the sector Hamiltonian; they agree to ≤ 4e-15.

- **N = 3, 11 modes.** Three Slater states (e e e, e e μ, (e+μ)/√2 orbitals) on the modes (1,−1), (1,1), (2,0), which lie in sector Z = (4,0) of dim 243.
  - Treatments: (A), and (B) at ΔE_tol = 0, 0.3, 1.
  - Why not the M1 sector: the M1 states lie in Z = (3,0), where (B) at all three windows gives the same sector Hamiltonian. That sector cannot distinguish the windows (first run, discarded).
  - On the 5-mode grid, (B) = (A) identically.
- **N = 4, 11 modes.** The state e e e e on (1,−1), (1,0), (1,1), (3,0), in sector Z = (6,0) of dim 1776. Treatments (A) and (B) at ΔE_tol = 0.3.

**Metrics.**
- leak = ‖(1 − P_A)ψ‖, taken as the max over t ∈ [0, 6] and over states;
- err_A = ‖P_A ψ(6) − ψ_exact(6)‖.

## Results

**N = 3.** Max leak over [0, 6], with the error in A at t = 6 in parentheses:

| treatment | δt | order 2 | order 2 + twirl | err_A (either) |
|---|---|---|---|---|
| (B) ΔE_tol = 0 | 0.2 | 2.2e-3 | 1.3e-4 | 2.5e-3 |
| | 0.1 | 5.5e-4 | 1.6e-5 | 6.3e-4 |
| | 0.05 | 1.4e-4 | 1.9e-6 | 1.6e-4 |
| (B) ΔE_tol = 0.3 | 0.2 | 2.7e-3 | 2.9e-4 | 4.1e-3 |
| | 0.1 | 6.8e-4 | 3.3e-5 | 1.0e-3 |
| | 0.05 | 1.7e-4 | 4.0e-6 | 2.6e-4 |
| (B) ΔE_tol = 1 | 0.2 | 8.2e-3 | 2.2e-3 | 2.0e-2 |
| | 0.1 | 2.1e-3 | 2.0e-4 | 5.0e-3 |
| | 0.05 | 5.1e-4 | 2.4e-5 | 1.2e-3 |
| (A) | 0.2 | 1.1e-2 | 1.1e-2 | 7.2e-2 |
| | 0.1 | 2.8e-3 | 5.2e-4 | 1.8e-2 |
| | 0.05 | 7.0e-4 | 5.6e-5 | 4.4e-3 |

Fitted slopes of the max leak against δt (δt = 0.05–0.4):

| scheme | slope |
|---|---|
| order 1 | 1.0 |
| order 1 + twirl | 2.1–2.5 |
| order 2 | 2.0 |
| order 2 + twirl | 3.1–3.8 |

**N = 4** (Z = (6,0), dim 1776), max leak:

| treatment | δt | order 2 | order 2 + twirl | err_A |
|---|---|---|---|---|
| (B) ΔE_tol = 0.3 | 0.2 | 4.0e-3 | 3.1e-3 | 1.1e-2 |
| | 0.1 | 1.0e-3 | 3.8e-4 | 2.8e-3 |
| | 0.05 | 2.5e-4 | 2.4e-5 | 6.9e-4 |
| (A) | 0.2 | 1.7e-2 | 2.7e-2 | 8.2e-2 |
| | 0.1 | 4.3e-3 | 5.8e-3 | 2.1e-2 |
| | 0.05 | 1.1e-3 | 9.9e-4 | 5.1e-3 |

## Findings

- **The twirled leak does not accumulate.** Within each cycle it rises and then returns near zero, so its envelope is flat in t (Fig. (b)). Without the twirl it grows and then saturates. Max leak over the window is therefore the right bound, and it does not grow with t.
- **Strang alone:** leak ≈ c·δt², flat in t after a transient. For (B) at ΔE_tol = 0.3, c ≈ 0.07 at N = 3 and 0.10 at N = 4.
- **Strang + twirl, N = 3:** leak ≈ δt³ to δt^3.8.
  - It is 2–4% of err_A at δt = 0.1 for (B) at ΔE_tol ≤ 0.3, and ≤ 4% at δt ≤ 0.1 for every treatment.
  - The twirl leaves err_A unchanged to 3 digits.
- **Strang + twirl, N = 4:** the cycle is 24 steps long, so the twirl needs 24 δt ‖H‖ ≲ 1.
  - (B) at ΔE_tol = 0.3: it gains 2.6× at δt = 0.1 and 10× at δt = 0.05, where the leak is 3% of err_A.
  - (A): no gain at δt ≥ 0.05. The (A) interaction is stronger, and the cycle averages nothing. For (A), use the C6 collective step anyway.
- **Large steps:** the twirl makes the leak worse at δt = 0.4 (N = 3) and at δt ≥ 0.1 for (A) at N = 4. It should be used only in the small-step regime.
- **Recommendation for (B):** Strang + twirl at δt ≤ 0.1 (N = 3) or δt ≤ 0.05 (N = 4). Report the measured leak alongside the error; it is a few percent of the Trotter error at no gate cost.

## Open

- **Shorter cycles for N ≥ 4.** Candidates are a subgroup, or a random relabeling per step. Random relabeling was tested in the design round: 4–9× worse than the cycle for N = 3.
- **Leak at larger N.** N ≥ 5 needs a big-memory machine (T9).
- **Projection of observables onto A** (post-selection by measuring the antisymmetrizer), as an alternative to bounding the leak.
