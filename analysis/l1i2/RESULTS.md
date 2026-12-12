# L1i2: are there 3-, 6- or 9-step cancelling cycles at N = 5?

Open item from L1i: the integrality bound (`../l1i/lattice.py`) only says 3 | K for a cycle of K pair orders that cancels the δt³ leak at N = 5. The shortest known cycle is `"a4"` (K = 12). Annealing found nothing at K = 3, 6, 9.

**Result.**
- **K = 3: no cycle** (exhaustive enumeration, plus two independent integer programs).
- **K = 6: no cycle** (computer proof: an orbit-split integer relaxation removes 4502 of the 4524 cases, and an exact integer program removes the remaining 22).
- **K = 9: not settled.**
  - Every symmetric 9-cycle is excluded (any 9-multiset with a nontrivial relabeling symmetry), as are all cycles built from the relabelings of one order and of its reverse (any multiplicities).
  - The general case is out of reach with the available solvers (HiGHS, GLPK): the exact program for one of the 4524 cases gave no verdict in 40 min, and no relaxation or polyhedral argument tried here separates K = 9 (section 5).
  - A Gaussian counting estimate is no guide either way: it predicts about 10^4 3-cycles and 19 6-cycles, and there are none.
- So a cancelling cycle shorter than `"a4"` (K = 12) would have to have K = 9 and no symmetry. No library change, and no new tests.

## Method

### 1. The condition as a finite zero-sum problem

- **Visible vectors.** A cycle w_1..w_K cancels the δt³ leak iff Σ_k c(w_k) = 0, where c(w) = R(12φ(w) − 12φ̄) ∈ Z^119 is the exact, model-independent leak-visible part of the order features (`../l1i/leakfeat.py`, `../l1i/lattice.py`).
- **Classes** (`classes.py` → `classes.out`; `classes.npz` is not committed, about 230 MB, regenerated in about 10 min).
  - The 10! pair orders give **542880 distinct c** (hash of c, collision-checked exactly).
  - That is exactly the number of acyclic orientations of the overlap graph L(K_5) (chromatic polynomial at −1). So c separates the commutation classes of the step and identifies nothing else.
  - Under register relabeling they form **4524 S_5 orbits, all of size 120.** No order is relabeling-invariant (L1i, section 2).
- **Reversal.** Reversing an order acts linearly on c (affine fit residual 2e-11, zero offset) and commutes with relabeling. So the symmetry group of the problem is S_5 × Z_2: 26 orbits map to themselves, the others pair up.
- **WLOG.** Relabeling a cycle keeps it cancelling, and so does replacing an order by another one in the same class. So a K-cycle exists iff, for some orbit r, there is one containing the representative order of r.

### 2. K = 3: exhaustive

`search_k3.py` → `search_k3.out/json`.
- Method: c_1 runs over the 4524 orbit representatives and c_2 over all 542880 classes; −(c_1 + c_2) is looked up through a linear hash mod 2^64, and hits are checked exactly.
- Result: **0 hash candidates, 0 solutions** (424 s).
- Cross-checks, by integer programs that are exact (every feasible point is a real cycle):
  - `ilp_orders.py 3`: K orders as transitive tournaments plus linearised triple features. **Infeasible** in 6.8 s.
  - `ilp_exact.py 3`: region form, section 3. **Infeasible** in 251 s.

### 3. Region relaxation

`ilp_regions.py`.
- **Locality.** Every leak feature involves at most 4 registers. So Σ_k φ(w_k) is linear in the counts n_U(π) = #{k : w_k restricted to the 6 pairs inside the four-register set U is π} (5 sets U, 720 relative orders each).
- **Relaxation.** Integer n_U(π) ≥ 0 with Σ_π n_U(π) = K, equal marginals on the shared triangles, and the 119 visible equations: 3600 integer variables and 184 rows. Every real cycle satisfies it.

| relaxation | K = 3 | K = 6 | K = 9 | K = 12 |
|---|---|---|---|---|
| pair-level, 3 pairs at a time (`ilp_local.py 3`) | feasible | feasible | feasible | feasible |
| region `reg4` | **infeasible** (21 s) | feasible | feasible | feasible |
| `reg4` + every 3-pair set spanning 5 registers | **infeasible** | feasible | | |

- **Fixing one order makes the relaxation much stronger:** n_U(w_r|U) ≥ 1 for the representative w_r of orbit r. Controls:
  - with an `"a4"` order fixed, K = 12 stays feasible;
  - with an `"a4"` order fixed, K = 6 and K = 3 are infeasible;
  - with a fixed order, K = 6 is often infeasible already as an LP (4 of 5 spot checks);
  - with a fixed order, K = 9 is feasible even as an integer program.

### 4. K = 6: orbit split, then exact

- **Relaxation per orbit.** `orbit_relax.py 6 reg4 0 4524` → `orbit_relax_K6_reg4_0_4524.jsonl`: the region relaxation with the representative of orbit r fixed, for all 4524 orbits.
  - **4502 are infeasible**, 22 survive (0.2 s each).
  - Independent check with GLPK through Sage (`orbit_relax_glpk.py`, all 4524 orbits, run in three ranges and merged): **the same 22 survivors, no disagreement.**
- **Exact program on the survivors.** `orbit_exact.py` → `orbit_exact_K6.jsonl`.
  - Unknowns per order: 45 transitive comparisons and 5 × 720 region indicators linked to them. The visible equations are linear in the indicators. Order 1 is fixed, and the others are sorted by the rank of pair (0,1).
  - This program is exact.
  - **All 22 survivors are infeasible** (11–518 s each).
- **Conclusion: no 6-step cancelling cycle exists.**
- Solver: HiGHS 1.8 (scipy 1.16; `highs_direct.py` sets options scipy does not expose). Infeasibility is a floating-point branch-and-bound verdict, not an exact certificate. GLPK agrees on the relaxation stage, and K = 3 agrees with exhaustive enumeration.

### 5. K = 9: what is excluded, and why the rest is out of reach

- **Symmetric cycles: none.**
  - Suppose a 9-multiset is invariant under a nontrivial H ≤ S_5. H acts freely on classes, so the multiset is a union of H-orbits of size |H|, and |H| divides 9. Hence H = C_3, and all C_3 are conjugate.
  - `search_groups.py` → `search_groups.out/json`: exhaustive search over 3 base orders × C_3 = ⟨(012)⟩ (first base canonical under the normaliser). **0 solutions.**
  - The same search at K = 6 for C_2 = ⟨(01)⟩ and ⟨(01)(23)⟩ also finds nothing, consistent with section 4.
- **One order and its relabelings, any multiset:** none (`single_orbit.py` → `single_orbit.out`, `single_orbit_K3_6_9_12.json`).
  - Method: for each orbit, an exact integer program over its 120 relabelings, with multiplicities summing to K and vector sum 0.
  - Results: none for K = 3, 6, 9. For K = 12 there are 5 orbits, the A_4 solutions (control).
- **One order, its reverse, and all their relabelings:** none (`single_orbit_rev.py` → `single_orbit_rev.out`, `single_orbit_rev_K9_*.json`).
  - Method: 240 columns per orbit pair {r, reverse(r)}, 2275 pairs, exact integer program, at most 120 s each.
  - K = 3: none. K = 9: none, and no instance hit the time limit.
  - This covers multisets invariant under a reversal-type symmetry (σ, rev) whenever they come from one base order.
- **No probabilistic argument** (`expected_count.py` → `expected_count.out/json`).
  - A local-CLT estimate E_K ≈ (M^K/K!) covol(L) N(0; Kμ, KΣ), with μ, Σ the class mean and covariance and L the lattice of class differences (covolume 10^234), gives E_3 ≈ 10^4.1, E_6 ≈ 10^1.3, E_9 ≈ 10^5.3 and E_12 ≈ 10^12.
  - The true counts are 0 at K = 3 and 6. So the c are far from equidistributed, and the estimate says nothing about K = 9.
- **Why the general case is out of reach.**
  - The fixed-order region relaxation is feasible for every orbit tried (24 of 24), so it does not filter K = 9.
  - Polyhedral certificates (`lp_cert.py`) also fail. These are integer u with u·c_r + 8 max u·c_i < 0 over the orbits ≥ r (minimal-orbit convention), checked exactly in int64. They exclude only 49 of the 457 orbits tried (r = 2262–2718, `lp_cert_K9_2262_4524.jsonl`). In a scratch test against a random 5% of the orbits, they excluded only 3 of 12.
  - The exact per-orbit program (section 4 form, 8 free orders, about 29000 binaries after presolve) hit its 40 min limit for r = 0 with default settings: no solution and no infeasibility proof. Another 10 min with heuristics off also gave no verdict. A tournament-form program for all of K = 9 had explored 0.00% of its tree after 6 min. In scratch runs (scripts not kept), the class programs over orbits ≥ r took from 12 s (r = 4400, 14880 columns) to more than 10 min (r = 4401).
  - The class programs over all 542880 integer columns (dense or sparse region form; scratch) did not get through the root LP in 13–20 min.
  - At these rates the 4524 cases would take weeks.

### 6. Things that do not obstruct

- The 4-dimensional isotypic component of c (`dp4.py` → `dp4.out/json`; 3401 distinct values) has zero sums of length 3, 6 and 9. No obstruction there.
- More generally, low-dimensional projections fill their range quickly.

## Files

Run from the repository root as `python3 analysis/l1i2/<script>.py ...` (usage in each docstring). Inputs are found relative to the script.
- `classes.npz`, which most scripts read, comes first from `PYTHONPATH=analysis/l1i python3 analysis/l1i2/classes.py`.
- The heavy runs used one thread per process.

| file | what |
|---|---|
| `classes.py`, `classes.out` | distinct visible vectors, S_5 action, orbits |
| `search_k3.py`, `search_k3.out/json` | exhaustive K = 3 |
| `ilp_orders.py`, `ilp_orders_K3.json` | exact tournament-form program (K = 3 check) |
| `ilp_exact_K3.json` | exact region-form program, K = 3 |
| `ilp_local.py`, `ilp_local_s3.json` | pair-level local relaxation (too weak) |
| `ilp_regions.py`, `ilp_regions_reg4_K3_6_9_12.json`, `ilp_regions_reg4+L3_K3_6.json` | region relaxation |
| `ilp_exact.py`, `highs_direct.py` | exact region-form program; HiGHS bindings |
| `orbit_relax.py`, `orbit_relax_K6_reg4_0_4524.jsonl`, `orbit_relax_K9_reg4_0_4524.jsonl` | relaxation per orbit (K = 6 all orbits; K = 9 first 24) |
| `orbit_relax_glpk.py`, `orbit_relax_glpk_K6_0_4524.jsonl` | GLPK check of the K = 6 orbit relaxation |
| `orbit_exact.py`, `orbit_exact_K6.jsonl` | exact program on the 22 K = 6 survivors |
| `search_groups.py`, `search_groups.out/json` | C_2 × 3 (K = 6), C_3 × 3 (K = 9) |
| `single_orbit.py`, `single_orbit.out`, `single_orbit_K3_6_9_12.json` | one-orbit multisets |
| `single_orbit_rev.py`, `single_orbit_rev.out`, `single_orbit_rev_K9_*.json` | one orbit plus its reverse (K = 9 run in two orbit ranges) |
| `lp_cert.py`, `lp_cert_K9_2262_4524.jsonl` | polyhedral certificates (K = 9, partial) |
| `expected_count.py`, `expected_count.out/json` | accidental-count estimate |
| `dp4.py`, `dp4.out/json` | zero sums in the 4-dim component |
