# Baseline profile of the dynamics paths (before optimisation)

The package measured here is commit `02f3822` (`git archive HEAD qnu`), unmodified. The script is `benchmarks/bench_dynamics.py`, and the raw data are in `results_ab_base.json` and `results_baseline.json`.

## How it was measured

Every case runs in its own subprocess, one after another, under `ulimit -v 3500000`.

- **wall / CPU**: the best of up to 3 runs. Long cases are run once.
- **peak RSS**: `ru_maxrss` of the case process. This includes about 60 MiB of interpreter, numpy and scipy, plus the untimed setup (grid, H, psi).
- **tracemalloc peak**: one extra run of the timed call under tracemalloc. numpy buffers are included.

**Machine load.** The machine was shared with four unrelated multi-threaded jobs, with a load average of 30-90 on 20 cores. With `OPENBLAS_NUM_THREADS=4`, one dense `eigh` of dimension 1089 took over 60 s of wall time because BLAS threads were oversubscribed. All benchmarks therefore use `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1`, and CPU time is the primary metric.

The table below is the "before" half of an **interleaved** A/B run: each case ran against the baseline and then against the new code, back to back, so both saw the same load (30-35). An earlier baseline-only run under heavier load (70-90) is in `results_baseline.json`. Its CPU times are 1-3x larger, but the hot spots are the same.

Time grids:

- `evo_grid_*`: `H_full`, `Params(mu=0.3)`, 100 points in t in [0, 20].
- `evo_csy_*`: `Params.csy(Tbar=1e3)`, 100 points with t = Tbar*tbar. tbar runs over [0, 10] on 11 modes and over [0, 2] on 28/35 modes, where expm_multiply is slow.
- `exactU_per_t_20pts`: only 20 points. Its cost is linear in the number of points.

## N = 3

N = 3 is **not supported**. `hamiltonians` builds only two-body first-quantized operators on the (3M)^2 product space: `two_body_from_one` and `H_nunu = 2 mu G (x) Pi_sym`. Only `embedding.isometry(mode_list, n_neutrinos=3)` exists. On the 11-mode grid an N = 3 product space would have dimension 33^3 = 35937, or C(33,3) = 5456 antisymmetric states. Total momentum is still conserved, so the same block decomposition would apply.

## Results (baseline, load ~30, 1 BLAS thread)

| case | wall [s] | CPU [s] | peak RSS [MiB] | tracemalloc peak [MiB] |
|---|---:|---:|---:|---:|
| build_Hkin_11 | 0.00333 | 0.00152 | 62 | 0.3 |
| build_Hnunu_11 | 0.0119 | 0.0119 | 63 | 1.0 |
| build_Heff1_11_dE0 | 0.0195 | 0.0195 | 62 | 0.8 |
| build_Heff1_11_dE0.3 | 0.0165 | 0.0165 | 63 | 0.8 |
| build_Heff1_11_dE1 | 0.022 | 0.0218 | 63 | 1.1 |
| build_Hfull_11 | 0.0124 | 0.0124 | 63 | 1.2 |
| build_Hkin_28 | 0.00739 | 0.0044 | 65 | 1.7 |
| build_Hnunu_28 | 0.0856 | 0.0436 | 80 | 12.9 |
| build_Heff1_28_dE0 | 0.113 | 0.107 | 71 | 5.6 |
| build_Heff1_28_dE0.3 | 0.125 | 0.125 | 71 | 6.1 |
| build_Heff1_28_dE1 | 0.0602 | 0.0602 | 79 | 11.7 |
| build_Hfull_28 | 0.0686 | 0.0685 | 81 | 13.7 |
| build_Hkin_35 | 0.00741 | 0.00442 | 67 | 2.7 |
| build_Hnunu_35 | 0.0618 | 0.0616 | 100 | 26.7 |
| build_Heff1_35_dE0 | 0.287 | 0.211 | 75 | 8.5 |
| build_Heff1_35_dE0.3 | 0.126 | 0.126 | 80 | 12.6 |
| build_Heff1_35_dE1 | 0.0942 | 0.0938 | 96 | 23.4 |
| build_Hfull_35 | 0.0719 | 0.0719 | 102 | 28.0 |
| evo_grid_11_exactU_per_t_20pts | 70.8 | 61.3 | 158 | n/a (run > 60 s) |
| evo_grid_11_eigh_once | 2.47 | 2.08 | 156 | 36.2 |
| evo_grid_11_evolve_times | 0.358 | 0.236 | 65 | 2.5 |
| evo_csy_11_evolve_times | 14 | 11.1 | 65 | 2.6 |
| evolve_single_11_t2 | 0.00686 | 0.00686 | 63 | 0.8 |
| evo_grid_28_evolve_times | 4.29 | 3.23 | 87 | 20.7 |
| evo_csy_28_evolve_times | 18.7 | 17.8 | 86 | 19.7 |
| evolve_single_28_t2 | 0.503 | 0.47 | 81 | 13.6 |
| evo_grid_35_evolve_times | 6.79 | 4.85 | 107 | 36.1 |
| evo_csy_35_evolve_times | 142 | 108 | 109 | n/a (run > 60 s) |
| evolve_single_35_t2 | 0.272 | 0.247 | 94 | 19.1 |
| evo_csy_11_eigh_once | 2.24 | 1.82 | 155 | 36.2 |
| exactU_11_Hfull | 3.66 | 2.94 | 157 | 90.5 |
| blockwise_expm_11_Hfull | 0.0265 | 0.0264 | 70 | 3.7 |
| blockwise_expm_28_Hfull | 0.385 | 0.32 | 131 | 62.1 |
| blockwise_expm_35_Hfull | 0.726 | 0.715 | 200 | 127.6 |
| trotter_err_dense_11_o1_n4 | 12.7 | 9.32 | 194 | 108.8 |
| trotter_err_dense_11_o2_n4 | 11.8 | 9.12 | 194 | 108.8 |
| trotter_err_dense_11_o1_n8 | 9.83 | 8.33 | 194 | 108.8 |
| trotter_err_dense_11_o2_n8 | 18.1 | 13.2 | 194 | 108.8 |
| trotter_err_dense_11_o1_n16 | 12.9 | 9.79 | 194 | 108.8 |
| trotter_err_dense_11_o2_n16 | 15.3 | 11.6 | 212 | 108.8 |
| trotter_err_dense_11_o1_n32 | 13.5 | 9.65 | 194 | 108.8 |
| trotter_err_dense_11_o2_n32 | 16.7 | 12.6 | 194 | 108.8 |
| trotter_U_11_o2_n16 | 8.96 | 6.57 | 194 | 108.6 |
| trotter_err_psi_11_o2_n8 | 0.132 | 0.126 | 65 | 1.4 |
| trotter_err_psi_11_o2_n32 | 0.163 | 0.102 | 65 | 1.4 |
| trotter_err_psi_28_o2_n8 | 1.05 | 0.946 | 87 | 16.9 |
| trotter_err_psi_28_o2_n32 | 1.11 | 0.919 | 87 | 16.9 |
| trotter_err_psi_35_o2_n8 | 1.13 | 0.824 | 105 | 30.5 |
| trotter_err_psi_35_o2_n32 | 1.32 | 1.22 | 105 | 30.5 |
| U_pair_11 | 0.0661 | 0.0613 | 64 | 1.1 |
| U_pair_rank1_11 | 0.0147 | 0.0147 | 62 | 1.0 |
| U_pair_rank1_11_dE0.3 | 0.0176 | 0.0168 | 62 | 0.8 |
| pair_term_target_11_all | 0.102 | 0.0985 | 62 | 1.1 |
| U_pair_28 | 0.298 | 0.253 | 79 | 14.7 |
| U_pair_rank1_28 | 0.0623 | 0.0504 | 73 | 11.9 |
| U_pair_rank1_28_dE0.3 | 0.122 | 0.115 | 68 | 5.8 |
| pair_term_target_28_all | 1.63 | 1.21 | 81 | 19.1 |
| U_pair_35 | 0.602 | 0.343 | 95 | 29.9 |
| U_pair_rank1_35 | 0.104 | 0.0912 | 85 | 23.9 |
| U_pair_rank1_35_dE0.3 | 0.214 | 0.114 | 74 | 11.4 |
| pair_term_target_35_all | 2.23 | 1.94 | 99 | 36.2 |
| compare_2nu_11 | 0.0405 | 0.0257 | 66 | 3.1 |
| compare_2nu_28 | 0.0318 | 0.0318 | 69 | 5.3 |
| compare_2nu_35 | 0.733 | 0.651 | 301 | 220.0 |

## Hot spots (cProfile, sorted by cumulative time)

1. **Dense `eigh` of the full 1089-dimensional matrix** in `exact_U`, which `trotter_U` and `trotter_error(psi=None)` both call.
   - Profile of `trotter_error(order=2, n=32)` on 11 modes: 31.1 s in total. Of that:
     - 18.3 s is 3 x `numpy.linalg.eigh` (one per Strang factor, plus the exact U);
     - 5.9 s is 5 dense 1089^2 matmuls in `matrix_power`;
     - 1.3 s is the SVD for the spectral norm;
     - about 5.5 s is the dense 1089^2 products inside `exact_U` and `trotter_U` (`(V e^{-iwt}) V^dag` and the step products).
   - Peak traced memory is 109 MiB.
   - Every `exact_U` call re-diagonalises H. The naive "`exact_U(H, t) @ psi` per time" loop costs 3 s CPU **per time point**.
   - All of this ignores that every qnu Hamiltonian is block diagonal in total momentum. On 11 modes, `H_full` has 48 blocks of at most 72 states.
2. **`expm_multiply` for long times.**
   - Profile of `evolve_times` on 28 modes with CSY Tbar = 1e3 (t up to 2e3): 63 s in total.
     - 43.6 s is in 24,750 `csr_matvec` calls (about 250 per time step);
     - 10 s is in the norm estimates inside expm_multiply.
   - The cost grows linearly with `||H|| t`. The CSY regression times (t = Tbar*tbar up to 1e4) are the expensive regime: 100 points take about 100 s CPU on 35 modes, even with tbar capped at 2.
3. **`pair_term_target` sweeps** (one chunk target per non-null Z).
   - Profile on 35 modes: 7.5 s in total. Of that, 5.4 s is 226 calls to `weights.z_blocks`, two per target. Each call recomputes `f` (`cmath.exp`/`atan2`) for all 1225 ordered pairs.
4. **Not hot.**
   - Hamiltonian construction (`H_kin`, `H_nunu`, `H_eff1`, `H_full`) takes at most 0.2 s CPU on every grid.
   - `U_pair_rank1` takes at most 0.12 s.
   - `compare_on_physical` on the two-neutrino register takes at most 0.65 s, and is dominated by the 3^14-amplitude register vectors on 35 modes (220 MiB traced).
   - These were left alone.
