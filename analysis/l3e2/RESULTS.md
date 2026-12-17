# L3e2: Trotter constant K for (B) at N = 7

*11 modes, μ = 0.3, dm21 = 0.3, dm31 = 1.0, t = 6, order 2 (Strang), cycle layers-cyclic, ΔE_tol = 0.3. K = err_A(6) / δt², with err_A = ‖P_A ψ(6) − ψ_exact(6)‖ in the Fock sector (as l3e). The states are the l3e N = 7 states: the chain state (Z = (12,0)) and the second, y-symmetric state (Z = (10,0)).*

This fills the "(B) at N ≥ 7: infeasible" row of `analysis/l3e/RESULTS.md` for N = 7. N = 8 is still out of reach (about 3e10 amplitudes).

Code: no change to `qnu/` or to other analysis folders. `l3e2.py` imports `analysis/l3e/l3e.py` for the states, constants, `fit`, and (only in `check`) `BlockSectorPairwise`.

Scripts (from the `qnu-circuits` root):
- `l3e2.py check [N ...]`: the lean kernel against l3e's `BlockSectorPairwise` (full vectors after 3 steps), both dtypes. Writes `parts/check.json`.
- `l3e2.py run N dt[,dt...] [alt] [c128]` writes `parts/B_N<N>[alt][_c128]_dt<dt>.json`. While it runs, a `.progress` file next to it shows the step and the ETA.
- `l3e2.py time N [alt] [nsteps]`: setup and per-step timing only.
- `l3e2.py merge` writes `l3e2.json`. It holds the K fits, the comparison against the l3e / c6e2 err_A, and complex64 vs complex128.
- Threads come from `NUMBA_NUM_THREADS`.

## Kernel

- **Layout.** A product-space basis state is (mode tuple, flavor tuple). The mode tuples with total momentum Z are enumerated once: 455 980 (chain) and 358 267 (second state) at N = 7. The state is `v[c, f]`, with f the base-3 flavor code (3^7 = 2187). This set is exactly the product-space momentum sector: 9.97e8 and 7.84e8 amplitudes.
- **Kinetic factor.** h1 is diagonal in the mode, so the factor is one 3 × 3 flavor matrix per register, chosen by that register's mode. All N registers are applied in one in-place pass; they commute, so this is exact.
- **Pair factor.**
  - H_nunu(ΔE_tol = 0.3) on two registers splits exactly, by its nonzero pattern, into 429 connected blocks of the 1089 pair states. The largest block has 8 states, and each block sits inside one pair momentum.
  - So exp(−iτ h2) is block-diagonal with blocks of size ≤ 8, not the dense d_P ≤ 90 blocks l3e used.
  - For a register pair (i, j), the mode tuples are grouped by (other modes, pair momentum). For every block and every flavor of the other N − 2 registers, the kernel gathers ≤ 8 amplitudes, multiplies them by the block, and scatters them back in place.
  - Partner indices are computed on the fly (numba, parallel over groups, dynamic scheduling). The only stored maps are over mode tuples: about 4.6e5 int32 per register pair, a few MB in total.
- **Memory.** One state vector and nothing else of state size. The factor blocks are complex128, and the arithmetic is done in complex128.
  - The state can be stored as complex64 or complex128. Because the update is in place, complex128 fits the memory cap (14.9 GB chain / 11.7 GB second state), so the N = 7 production runs use complex128.
  - The y-reflection symmetry is not needed and is not used.
- **P_A and leak.** f = Q†ψ is computed on the fly: for each Fock-sector determinant, a sum over the N! register orders. leak² = ‖ψ‖² − Σ_supp|ψ|² + Σ_supp|ψ − Qf|², where supp is the set of product states with N distinct orbitals. Everything is accumulated in float64.
- **Exact reference:** `nbody.sector_H` + `expm_multiply`, as l3e. At N = 7, Fock dims are 120 723 (chain) and 88 878 (second state). Split check ≤ 1e-14.

## Checks

- **Lean kernel vs l3e `BlockSectorPairwise`** (`parts/check.json`; N = 4, 5 and 5-second-state; 3 Strang steps of δt = 0.2; full product-space vectors):

  | | max \|Δψ\| | \|f − f_l3e\| | leak vs l3e |
  |---|---|---|---|
  | complex128 | ≤ 4.4e-16 | ≤ 3.9e-15 | equal to 7 digits |
  | complex64 | ≤ 7.6e-8 | ≤ 5.5e-8 | rel. ≤ 6e-5 |

- **Full runs vs the stored l3e / c6e2 err_A** (`l3e2.json`, `vs_l3e`):

  | | complex128: rel. diff of err_A | complex64: rel. diff of err_A |
  |---|---|---|
  | N = 4, 5 (both states), δt = 0.2 / 0.1 / 0.05 | ≤ 1.3e-11 | 3e-9 – 4.5e-4 |
  | N = 6 chain, δt = 0.2 / 0.1 / 0.05 | ≤ 4.2e-12 | 2.1e-7 / 6.7e-6 / 1.3e-6 |
  | N = 6 second state, δt = 0.2 | 1.7e-13 | 5.3e-7 |

  - The complex128 kernel reproduces l3e to rounding.
- **complex64 bias.** complex64 changes err_A by up to 4.5e-4 relative at δt = 0.05 (N = 4, 5; ≤ 3.7e-5 at N = 6): about 2e-7 in absolute terms, from rounding the stored state over about 6600 factor applications. That is harmless for K at the 3-digit level, but it is above the 1e-6 target. **The N = 7 numbers are therefore complex128.** Norm deviation: complex128 ≤ 5e-13; complex64 ≤ 1.5e-7.
- **New at N = 6 (this kernel):** second state δt = 0.1 and 0.05 (l3e had only 0.2): K = 0.8107, 0.8087.

## Cost (shared run machine, 8 numba threads, complex128, N = 7 chain)

- Setup: 3 s. The exact reference takes 10 s.
- Each Strang step (41 pair factors and 2 fused kinetic passes): **92 s**. One pair factor is about 1 s at 8 threads, about 2.5× faster with dynamic than with static scheduling.
- Measuring P_A takes about 50 s.
- Peak RSS: 15.3 GB (chain). The second state is expected at about 12 GB.
- complex64: about 100 s per step before the scheduling fix, at 7.9 GB.
- N = 6: 6 s per step on 2 threads (l3e: 95–165 s per step on 1 thread).

## Results

**K = err_A(6) / δt²** (`l3e2.json`, `fits`; complex128). K(δt) is listed from the largest δt down.

| N | state | K(δt = 0.2) | K(0.1) | K(0.05) | leak at the smallest δt |
|---|---|---|---|---|---|
| 6 | chain (check; l3e 0.5330 / 0.5292 / 0.5284) | 0.5330 | 0.5292 | 0.5284 | 1.25e-4 |
| 6 | second | 0.8198 | 0.8107 | 0.8087 | 3.27e-4 |
| 7 | chain | 1.0045 | 0.9891 | 0.9864 | 4.5e-4 (δt 0.05) |
| 7 | second | 6.2362 | 6.3727 | **6.2290** | 5.3e-4 (δt 0.05) |

## Caveats

- Two states per N, as in l3e. The K for L3 at N = 7 would be the max over these two states, not a worst case.
- K at δt = 0.2 is within about 1% of the small-δt value at N = 5, 6 (spread of err/δt² ≤ 1.2%). The same is expected at N = 7 once δt = 0.1 / 0.05 are in.
- N = 8 (about 3e10 amplitudes, about 230 GB per complex64 vector) stays out of reach with this kernel.

## N = 7 result

- **K(7) = 6.23 for the second (y-symmetric, Z = (10,0)) state and 0.99 for the chain state.** Both are clean δt² (log-log slopes 2.001 / 2.013; err/δt² spread ≤ 2%), complex128, leak ≤ 5.3e-4 at δt = 0.05.
- **The second state jumps 7.7× from N = 6** (0.81 → 6.23), while the chain state grows smoothly (0.21, 0.53, 0.99 at N = 5, 6, 7). It also exceeds (A) at N = 7 (3.11). Since the error scales exactly as δt² and the exact reference passes the split check, this looks like a genuine state-dependent Trotter error, not a numerical artifact; its cause (e.g. a near-resonant class at ΔE_tol = 0.3 that this state populates) is **not yet understood**.
- **Not yet propagated to L3.** With the max-over-states rule K(7) = 6.23, which would change the (B) fit K = bN (0.134 N gives 0.94 at N = 7) and raise (B) step counts at N ≥ 7 by up to ≈ 2.6×. Held pending a diagnosis.
- The remote run directory has been deleted.
