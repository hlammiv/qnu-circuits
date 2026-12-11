# C6e: second-order Trotter error of the collective step vs N, and group ordering

![error at t = 6 vs dt, and ratio to pairwise vs N](c6e_order2.png)

*Treatment (A), μ = 0.3, dm21 = 0.3, dm31 = 1.0, t = 6, order 2 (palindromic Strang).*
- *(a)–(d) State error at t = 6 against the exact Fock-sector evolution, for N = 2, 3, 4 (11 modes) and N = 4 (5-mode grid).*
  - *Collective step: four orderings of the 3L groups.*
  - *Pairwise product: the error of P_Aψ, in the lexicographic and in the layered (L1h) pair order.*
- *(e) Ratio of each error to the pairwise error in A at δt = 0.1, vs N.*

Code: no library change. The script reorders `EV._Collective.groups` in place; `qnu/evolution.py` is untouched.

Scripts:
- `order2.py [n2] [n3] [n4s] [n4] [n2pw ...]` writes `order2.json`. Its logs are `order2_n2.out`, `order2_n3_n4s.out` and `order2_pw_n4.out`;
- `plot.py` draws the figure.

**Group orderings.** The kinetic half-steps are outermost in every case.
- **kg**: k outer, g inner. This is the default of `trotter_evolve_collective`.
- **gk**: g outer, k inner. All L twirl points of group type 0, then of type 1, then of type 2.
- **stride**: k ↦ s·k mod L, with s = 9 for L = 28 and s = 3 for L = 8; g inner.
- **random**: a fixed random permutation of the 3L groups (seed 0).

**States** (all Slater determinants):
- N = 2: e e, e μ and (e+μ)/√2 orbitals on (1,−1), (1,1);
- N = 3: the three L1f states, Z = (4,0), dim 243;
- N = 4, 5 modes: e e e e on (1,0), (2,1), (1,−1), (2,0), Z = (6,0), dim 126, L = 8 (24 groups);
- N = 4, 11 modes: e e e e on (1,−1), (1,0), (1,1), (3,0), Z = (6,0), dim 1776, L = 28 (84 groups).

## Summary

- **Order 2 holds for every ordering and N.** err/δt² is constant to within 9% over δt = 0.4–0.05. The collective leak stays at round-off (≤ 4e-14).
- **No growth with N in the collective error.** The error constant is set by the state and the grid, not by N.
  - Relative to the pairwise error in A at equal δt, the collective step (best ordering) is:
    - 1.01× at N = 2,
    - 0.57× at N = 3,
    - 0.39× at N = 4 (11 modes);
    - 0.70× at N = 4 (5 modes).
  - With the best ordering it is never worse than 1.01× pairwise, and it is exactly leak-free. With the default kg ordering it is 3.0× worse at N = 4 (5 modes).
  - **On the 11-mode grid, the collective advantage grows with N.** With gk the ratio to pairwise is 1.01 → 0.62 → 0.39 for N = 2 → 3 → 4. Its error constant err/δt² is flat (0.86, 1.09, 0.80), while the pairwise constant grows (0.85, 1.77, 2.05).
  - **Caveat.** This trend rests on one state per N.
- **Group ordering matters, and the default kg is the worst or second worst.**
  - At N = 4, kg is **1.68×** worse than gk on 11 modes, and **4.1×** worse on 5 modes. On 5 modes kg is 3.0× worse than pairwise, and the other three orderings agree within 6%.
  - At N = 3, kg is 1.23× gk, and random is best (0.92× gk).
  - At N = 2 all orderings agree within 1.22×.
  - **Recommendation (corrected by L1c):** gk is never worse than 1.09× the best ordering tested for the *classical* product, where each factor is one basis change plus one diagonal. As a *circuit* it costs 2.93× kg per step: in kg one W/flag layer serves the three groups of a point, in gk each group needs its own (`analysis/l1c`). At equal accuracy kg is ≈ 2.3–2.6× cheaper, so the default stays kg; gk is available as `ordering="gk"`.
- **The layered pairwise order of L1h.**
  - **5 modes:** it is the most accurate product at N = 4. err_A is 2.6e-4 at δt = 0.1, against 6.6–6.9e-4 for the collective step (non-kg orderings) and 9.3e-4 for lexicographic pairwise.
  - **11 modes:** it gains only 1.19× over lexicographic pairwise (1.72e-2 vs 2.05e-2), and collective gk is 2.2× better still (7.9e-3).
  - It still leaks (L1h).
  - At N = 2 and N = 3 the layered order is identical to the lexicographic one.

## Results

err at t = 6. For pairwise this is the error of P_Aψ. Its leak is listed in `order2.json`; the collective leak is ≤ 4e-14 throughout.

**N = 2, 11 modes:**

| product | δt = 0.4 | 0.2 | 0.1 | 0.05 | err/δt² (0.05) |
|---|---|---|---|---|---|
| collective kg | 1.55e-1 | 3.73e-2 | 9.25e-3 | 2.31e-3 | 0.92 |
| collective gk | 1.45e-1 | 3.47e-2 | 8.59e-3 | 2.14e-3 | 0.86 |
| collective stride | 1.73e-1 | 4.23e-2 | 1.05e-2 | 2.62e-3 | 1.05 |
| collective random | 1.53e-1 | 3.70e-2 | 9.16e-3 | 2.28e-3 | 0.91 |
| pairwise | 1.43e-1 | 3.43e-2 | 8.48e-3 | 2.11e-3 | 0.85 |

**N = 3, 11 modes:**

| product | δt = 0.4 | 0.2 | 0.1 | 0.05 | err/δt² (0.05) |
|---|---|---|---|---|---|
| collective kg | 2.28e-1 | 5.44e-2 | 1.34e-2 | 3.35e-3 | 1.34 |
| collective gk | 1.85e-1 | 4.42e-2 | 1.09e-2 | 2.72e-3 | 1.09 |
| collective stride | 2.41e-1 | 5.80e-2 | 1.44e-2 | 3.58e-3 | 1.43 |
| collective random | 1.73e-1 | 4.07e-2 | 1.00e-2 | 2.50e-3 | 1.00 |
| pairwise | 2.94e-1 | 7.15e-2 | 1.77e-2 | 4.42e-3 | 1.77 |

**N = 4, 5 modes:**

| product | δt = 0.4 | 0.2 | 0.1 | 0.05 | err/δt² (0.05) |
|---|---|---|---|---|---|
| collective kg | 4.49e-2 | 1.13e-2 | 2.84e-3 | 7.10e-4 | 0.284 |
| collective gk | 1.11e-2 | 2.77e-3 | 6.94e-4 | 1.74e-4 | 0.069 |
| collective stride | 1.11e-2 | 2.78e-3 | 6.95e-4 | 1.74e-4 | 0.069 |
| collective random | 1.05e-2 | 2.63e-3 | 6.57e-4 | 1.64e-4 | 0.066 |
| pairwise | 1.49e-2 | 3.73e-3 | 9.33e-4 | 2.33e-4 | 0.093 |
| pairwise, layered order | 4.19e-3 | 1.05e-3 | 2.62e-4 | 6.55e-5 | 0.026 |

**N = 4, 11 modes** (about 11 s per collective step; δt ≥ 0.1 only):

| product | δt = 0.4 | 0.2 | 0.1 | err/δt² (0.1) |
|---|---|---|---|---|
| collective kg | 2.26e-1 | 5.39e-2 | 1.33e-2 | 1.33 |
| collective gk | 1.39e-1 | 3.24e-2 | 7.95e-3 | 0.79 |
| pairwise | 3.28e-1 | 8.20e-2 | 2.05e-2 | 2.05 |
| pairwise, layered order | 2.85e-1 | 6.94e-2 | 1.72e-2 | 1.72 |

The pairwise rows reproduce the err_A of L1h / L1f to 3 digits. The pairwise leak is 4.2e-3 at δt = 0.1.

## N-dependence of the error constant

Ratio of the collective error to the pairwise error in A, at δt = 0.1:

| N (grid) | kg | gk | stride | random | pairwise layered |
|---|---|---|---|---|---|
| 2 (11) | 1.09 | 1.01 | 1.24 | 1.08 | 1.00 |
| 3 (11) | 0.76 | 0.62 | 0.81 | 0.57 | 1.00 |
| 4 (5) | 3.04 | 0.74 | 0.75 | 0.70 | 0.28 |
| 4 (11) | 0.65 | **0.39** | — | — | 0.84 |

- **The absolute constants are state dependent** (0.07–2.1 here), so they cannot be compared across N directly. The ratio to pairwise is the meaningful comparison.
  - It shows no growth with N for gk / stride / random.
  - On 11 modes it falls with N: the pairwise product gets relatively worse.
- **Why one might expect growth.** The collective step has 3L = 84 non-commuting factors on 11 modes, against C(N,2) pair factors. Its Strang error comes from commutators among the groups, which act on all N particles at once, while the pair terms of the pairwise product touch only 2. Neither effect shows up as an N-dependent penalty at N ≤ 4.
- **Caveats.**
  - Only N ≤ 4, with one sector and initial state per N (three states for N = 2, 3), and treatment (A) only.
  - N = 4 on 11 modes is limited to δt ≥ 0.1 (run time) and to the kg and gk orderings. (B) needs a twirl, which exists only at ΔE_tol = 0 (L = 92, 276 groups; not run).
  - The N = 4 comparison on 5 modes uses a small L = 8.
