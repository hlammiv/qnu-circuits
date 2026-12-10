# Dynamics benchmarks: before vs after

**Setup.** The method is the same as in `BASELINE.md`.

- Each case ran in its own subprocess, with 1 BLAS thread, under `ulimit -v 3500000`.
- The runs were **interleaved**: baseline package, then new package, case by case. The load average was 28-35 for both halves, caused by other jobs.
- Speedups are ratios of CPU times.
- Cases that did not change still vary by **about +-25%** between the two halves. Speedups inside 0.75x-1.3x are noise.
- The rows `blockwise_expm_*`, `U_pair*`, `pair_term_target_*` and `trotter_err_psi_*` were re-measured, again interleaved, after the final change to sparse assembly (direct CSR) and to the exact reference used by `trotter_error(psi=...)`.
- The raw data are `results_ab_base.json` and `results_ab_new.json`. Regenerate them with:

```bash
bash -c 'ulimit -v 3500000; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 7200 \
  python3 benchmarks/bench_dynamics.py --all --base-root <dir containing the baseline qnu/> \
  --out benchmarks/results_ab.json'
python3 benchmarks/bench_dynamics.py --table benchmarks/results_ab_base.json benchmarks/results_ab_new.json
```

## Headline: exact evolution over a time grid (old API path vs new `BlockEvolver` path)

| scenario | old path | old CPU [s] | new: `evolve_times(..., method="blocks")` CPU [s] | speedup | RSS old/new [MiB] | tracemalloc old/new [MiB] |
|---|---|---:|---:|---:|---:|---:|
| 11 modes, exact_U per t (20 pts) -> BlockEvolver (100 pts) | `evo_grid_11_exactU_per_t_20pts` | 61.3 | 0.0235 | 2605x | 158 / 72 | n/a / 3.5 |
| 11 modes, t in [0,20], 100 pts | `evo_grid_11_evolve_times` | 0.236 | 0.0235 | 10x | 65 / 72 | 2.5 / 3.5 |
| 11 modes, CSY Tbar=1e3, t up to 1e4 | `evo_csy_11_evolve_times` | 11.1 | 0.0147 | 756x | 65 / 70 | 2.6 / 3.1 |
| 28 modes, t in [0,20] | `evo_grid_28_evolve_times` | 3.23 | 0.3 | 11x | 87 / 126 | 20.7 / 28.2 |
| 28 modes, CSY, t up to 2e3 | `evo_csy_28_evolve_times` | 17.8 | 0.155 | 115x | 86 / 111 | 19.7 / 21.1 |
| 35 modes, t in [0,20] | `evo_grid_35_evolve_times` | 4.85 | 0.717 | 7x | 107 / 173 | 36.1 / 44.8 |
| 35 modes, CSY, t up to 2e3 | `evo_csy_35_evolve_times` | 108 | 0.266 | 408x | 109 / 142 | n/a / 30.3 |

All results agree with the reference to <= 1e-10. `tests/test_block_evolution.py` checks this on 11 and 28 modes, and on 35 modes in the slow set. With the block path, the cost per time point no longer depends on `||H|| t`. The remaining cost is one batched `eigh` per block size plus O(sum_b k_b^2) work per time point.

**Memory.**

- On 28 and 35 modes, peak RSS grows by 25-65 MiB. The extra memory holds the block eigenvectors (sum_b k_b^2 complex numbers: 0.7 M on 28 modes and 1.45 M on 35 modes, i.e. 11 and 23 MiB) and the `(times x dim)` output with its temporaries.
- On 11 modes, peak RSS shrinks against the dense path (158 -> 72 MiB).

## What was tried

| change | where | kept? | effect (CPU) |
|---|---|---|---|
| `BlockEvolver`: one batched `eigh` per block size of the sparsity components (= Z blocks or finer), reused for all times | `evolution.BlockEvolver`, `block_structure` | **kept** | 7x-11x for 100 points with `||H|| t` <= 20, 115x-760x for CSY-length runs, 2600x against a per-t `exact_U` loop |
| `evolve_times` / `evolve` option `method="blocks"` | `evolution` | **kept** (opt-in; default stays `"expm"`) | as above |
| `exact_U(method="auto")`: block path when H has more than one component | `evolution.exact_U` | **kept** (default; `method="eigh"` = old path) | 183x on 11 modes (2.9 s -> 0.016 s); RSS 157 -> 120 MiB, tracemalloc 90 -> 20 MiB |
| `trotter_U` / `trotter_error(psi=None)` computed per common block, including the spectral norm as a max over blocks | `evolution._trotter_blocks` | **kept** | 160x-310x (about 10 s -> 0.04 s); RSS 194 -> 68 MiB, tracemalloc 109 -> 3 MiB. The existing `test_trotter_scaling` drops from about 8 s to under 1 s |
| `blockwise_expm` via `BlockEvolver` (batched eigh), first with COO assembly | `evolution.blockwise_expm` | **revised**: with COO assembly speed was unchanged and memory went **up** by 13-25 MiB RSS (tracemalloc 128 -> 150 MiB on 35 modes) | -- |
| ... then with direct CSR assembly (`_BlockLayout.to_sparse`) | same | **kept** | about the same speed on `H_full` (1.0-1.8x, near noise); memory **down**: RSS 200 -> 161 MiB and tracemalloc 128 -> 76 MiB on 35 modes; `U_pair` (many small blocks) 2-3x |
| `trotter_error(psi=...)`: exact reference from `BlockEvolver` instead of expm_multiply (falls back to expm_multiply if a block fails the guard) | `evolution.trotter_error` | **kept**, modest | 11 modes 3-4x, 28 modes 2.4x, 35 modes 1.2-1.4x; costs about 20 MiB more traced memory on 35 modes |
| Cache `weights.z_blocks` per grid (last 8 grids; returns fresh copies) | `weights.z_blocks` | **kept** | `pair_term_target` sweep 2x-5x (35 modes: 1.94 -> 0.39 s); first (cold) call included |
| Vectorise Hamiltonian construction | `hamiltonians` | **not done** | construction is at most 0.2 s CPU on every grid (see table); nothing to gain |
| expm_multiply over a time grid in one call (`start/stop/num`) | `evolve_times` | **not done** | the block path makes the default path irrelevant for the qnu Hamiltonians; scipy's grid mode needs uniform grids and still scales with `||H|| t` |
| complex64 opt-in | -- | **not done** | after the block path no dynamics case is above 1 s; not worth the loss of accuracy |

## Full before/after table

| case | before wall [s] | before CPU [s] | after wall [s] | after CPU [s] | speedup (CPU) | RSS before [MiB] | RSS after [MiB] | tm before [MiB] | tm after [MiB] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| build_Hkin_11 | 0.00333 | 0.00152 | 0.00146 | 0.00146 | 1.04x | 62 | 62 | 0.3 | 0.3 |
| build_Hnunu_11 | 0.0119 | 0.0119 | 0.0105 | 0.0105 | 1.14x | 63 | 62 | 1.0 | 1.0 |
| build_Heff1_11_dE0 | 0.0195 | 0.0195 | 0.0203 | 0.02 | 0.976x | 62 | 63 | 0.8 | 0.8 |
| build_Heff1_11_dE0.3 | 0.0165 | 0.0165 | 0.0231 | 0.0231 | 0.713x | 63 | 63 | 0.8 | 0.8 |
| build_Heff1_11_dE1 | 0.022 | 0.0218 | 0.0289 | 0.0143 | 1.52x | 63 | 63 | 1.1 | 1.1 |
| build_Hfull_11 | 0.0124 | 0.0124 | 0.0247 | 0.0125 | 0.991x | 63 | 63 | 1.2 | 1.2 |
| build_Hkin_28 | 0.00739 | 0.0044 | 0.00315 | 0.00316 | 1.39x | 65 | 65 | 1.7 | 1.7 |
| build_Hnunu_28 | 0.0856 | 0.0436 | 0.0857 | 0.0399 | 1.09x | 80 | 80 | 12.9 | 12.9 |
| build_Heff1_28_dE0 | 0.113 | 0.107 | 0.114 | 0.11 | 0.965x | 71 | 71 | 5.6 | 5.5 |
| build_Heff1_28_dE0.3 | 0.125 | 0.125 | 0.0915 | 0.0885 | 1.42x | 71 | 71 | 6.1 | 6.1 |
| build_Heff1_28_dE1 | 0.0602 | 0.0602 | 0.0849 | 0.0834 | 0.721x | 79 | 79 | 11.7 | 11.7 |
| build_Hfull_28 | 0.0686 | 0.0685 | 0.047 | 0.047 | 1.46x | 81 | 82 | 13.7 | 13.7 |
| build_Hkin_35 | 0.00741 | 0.00442 | 0.00547 | 0.00443 | 0.997x | 67 | 67 | 2.7 | 2.7 |
| build_Hnunu_35 | 0.0618 | 0.0616 | 0.102 | 0.0568 | 1.08x | 100 | 100 | 26.7 | 26.7 |
| build_Heff1_35_dE0 | 0.287 | 0.211 | 0.284 | 0.19 | 1.11x | 75 | 75 | 8.5 | 8.5 |
| build_Heff1_35_dE0.3 | 0.126 | 0.126 | 0.123 | 0.102 | 1.23x | 80 | 81 | 12.6 | 12.6 |
| build_Heff1_35_dE1 | 0.0942 | 0.0938 | 0.0558 | 0.0558 | 1.68x | 96 | 96 | 23.4 | 23.4 |
| build_Hfull_35 | 0.0719 | 0.0719 | 0.0789 | 0.0789 | 0.911x | 102 | 102 | 28.0 | 28.0 |
| evo_grid_11_exactU_per_t_20pts | 70.8 | 61.3 | 0.361 | 0.319 | 192x | 158 | 85 | n/a | 19.9 |
| evo_grid_11_eigh_once | 2.47 | 2.08 | 2.78 | 2.16 | 0.962x | 156 | 156 | 36.2 | 36.2 |
| evo_grid_11_evolve_times | 0.358 | 0.236 | 0.281 | 0.243 | 0.971x | 65 | 65 | 2.5 | 2.5 |
| evo_grid_11_blocks_new | n/a | n/a | 0.0235 | 0.0235 |  | n/a | 72 | n/a | 3.5 |
| evo_csy_11_evolve_times | 14 | 11.1 | 14.6 | 10.8 | 1.03x | 65 | 65 | 2.6 | 2.6 |
| evo_csy_11_blocks_new | n/a | n/a | 0.0207 | 0.0147 |  | n/a | 70 | n/a | 3.1 |
| evolve_single_11_t2 | 0.00686 | 0.00686 | 0.00694 | 0.00695 | 0.988x | 63 | 63 | 0.8 | 0.8 |
| evo_grid_28_evolve_times | 4.29 | 3.23 | 4.28 | 4.2 | 0.77x | 87 | 87 | 20.7 | 20.8 |
| evo_grid_28_blocks_new | n/a | n/a | 0.446 | 0.3 |  | n/a | 126 | n/a | 28.2 |
| evo_csy_28_evolve_times | 18.7 | 17.8 | 19.4 | 18.2 | 0.976x | 86 | 86 | 19.7 | 19.7 |
| evo_csy_28_blocks_new | n/a | n/a | 0.157 | 0.155 |  | n/a | 111 | n/a | 21.1 |
| evolve_single_28_t2 | 0.503 | 0.47 | 0.474 | 0.457 | 1.03x | 81 | 81 | 13.6 | 13.6 |
| evo_grid_35_evolve_times | 6.79 | 4.85 | 6.14 | 4.61 | 1.05x | 107 | 108 | 36.1 | 36.2 |
| evo_grid_35_blocks_new | n/a | n/a | 0.751 | 0.717 |  | n/a | 173 | n/a | 44.8 |
| evo_csy_35_evolve_times | 142 | 108 | 125 | 99.6 | 1.09x | 109 | 110 | n/a | n/a |
| evo_csy_35_blocks_new | n/a | n/a | 0.308 | 0.266 |  | n/a | 142 | n/a | 30.3 |
| evolve_single_35_t2 | 0.272 | 0.247 | 0.437 | 0.303 | 0.815x | 94 | 93 | 19.1 | 19.1 |
| evo_csy_11_eigh_once | 2.24 | 1.82 | 3.42 | 2.15 | 0.847x | 155 | 155 | 36.2 | 36.2 |
| exactU_11_Hfull | 3.66 | 2.94 | 0.0161 | 0.0161 | 183x | 157 | 120 | 90.5 | 19.5 |
| blockwise_expm_11_Hfull | 0.0265 | 0.0264 | 0.0344 | 0.0144 | 1.83x | 70 | 68 | 3.7 | 2.4 |
| blockwise_expm_28_Hfull | 0.385 | 0.32 | 0.277 | 0.277 | 1.16x | 131 | 112 | 62.1 | 38.3 |
| blockwise_expm_35_Hfull | 0.726 | 0.715 | 0.807 | 0.617 | 1.16x | 200 | 161 | 127.6 | 76.1 |
| trotter_err_dense_11_o1_n4 | 12.7 | 9.32 | 0.0538 | 0.0418 | 223x | 194 | 68 | 108.8 | 3.1 |
| trotter_err_dense_11_o2_n4 | 11.8 | 9.12 | 0.0441 | 0.0441 | 207x | 194 | 67 | 108.8 | 3.1 |
| trotter_err_dense_11_o1_n8 | 9.83 | 8.33 | 0.101 | 0.0531 | 157x | 194 | 68 | 108.8 | 3.1 |
| trotter_err_dense_11_o2_n8 | 18.1 | 13.2 | 0.0428 | 0.0428 | 308x | 194 | 68 | 108.8 | 3.1 |
| trotter_err_dense_11_o1_n16 | 12.9 | 9.79 | 0.0619 | 0.0439 | 223x | 194 | 68 | 108.8 | 3.1 |
| trotter_err_dense_11_o2_n16 | 15.3 | 11.6 | 0.0959 | 0.0447 | 259x | 212 | 67 | 108.8 | 3.1 |
| trotter_err_dense_11_o1_n32 | 13.5 | 9.65 | 0.0558 | 0.0558 | 173x | 194 | 67 | 108.8 | 3.1 |
| trotter_err_dense_11_o2_n32 | 16.7 | 12.6 | 0.0446 | 0.0446 | 283x | 194 | 68 | 108.8 | 3.1 |
| trotter_U_11_o2_n16 | 8.96 | 6.57 | 0.0296 | 0.0293 | 225x | 194 | 85 | 108.6 | 18.9 |
| trotter_err_psi_11_o2_n8 | 0.132 | 0.126 | 0.0299 | 0.0297 | 4.24x | 65 | 66 | 1.4 | 1.6 |
| trotter_err_psi_11_o2_n32 | 0.163 | 0.102 | 0.0329 | 0.03 | 3.41x | 65 | 66 | 1.4 | 1.6 |
| trotter_err_psi_28_o2_n8 | 1.05 | 0.946 | 0.408 | 0.385 | 2.46x | 87 | 97 | 16.9 | 25.1 |
| trotter_err_psi_28_o2_n32 | 1.11 | 0.919 | 0.525 | 0.392 | 2.35x | 87 | 97 | 16.9 | 25.1 |
| trotter_err_psi_35_o2_n8 | 1.13 | 0.824 | 0.709 | 0.673 | 1.23x | 105 | 128 | 30.5 | 51.2 |
| trotter_err_psi_35_o2_n32 | 1.32 | 1.22 | 0.939 | 0.848 | 1.44x | 105 | 130 | 30.5 | 51.2 |
| U_pair_11 | 0.0661 | 0.0613 | 0.0265 | 0.0246 | 2.49x | 64 | 63 | 1.1 | 1.0 |
| U_pair_rank1_11 | 0.0147 | 0.0147 | 0.0164 | 0.0164 | 0.9x | 62 | 62 | 1.0 | 1.0 |
| U_pair_rank1_11_dE0.3 | 0.0176 | 0.0168 | 0.0178 | 0.0173 | 0.971x | 62 | 62 | 0.8 | 0.8 |
| pair_term_target_11_all | 0.102 | 0.0985 | 0.0467 | 0.0462 | 2.13x | 62 | 63 | 1.1 | 1.2 |
| U_pair_28 | 0.298 | 0.253 | 0.119 | 0.119 | 2.13x | 79 | 75 | 14.7 | 12.9 |
| U_pair_rank1_28 | 0.0623 | 0.0504 | 0.0582 | 0.0577 | 0.873x | 73 | 74 | 11.9 | 11.8 |
| U_pair_rank1_28_dE0.3 | 0.122 | 0.115 | 0.209 | 0.112 | 1.03x | 68 | 68 | 5.8 | 5.8 |
| pair_term_target_28_all | 1.63 | 1.21 | 0.336 | 0.248 | 4.88x | 81 | 81 | 19.1 | 19.0 |
| U_pair_35 | 0.602 | 0.343 | 0.199 | 0.197 | 1.75x | 95 | 90 | 29.9 | 26.7 |
| U_pair_rank1_35 | 0.104 | 0.0912 | 0.0978 | 0.0878 | 1.04x | 85 | 85 | 23.9 | 23.9 |
| U_pair_rank1_35_dE0.3 | 0.214 | 0.114 | 0.134 | 0.122 | 0.93x | 74 | 74 | 11.4 | 11.3 |
| pair_term_target_35_all | 2.23 | 1.94 | 0.487 | 0.386 | 5.03x | 99 | 99 | 36.2 | 36.0 |
| compare_2nu_11 | 0.0405 | 0.0257 | 0.0327 | 0.0323 | 0.797x | 66 | 66 | 3.1 | 3.1 |
| compare_2nu_28 | 0.0318 | 0.0318 | 0.0314 | 0.0313 | 1.02x | 69 | 69 | 5.3 | 5.3 |
| compare_2nu_35 | 0.733 | 0.651 | 0.901 | 0.551 | 1.18x | 301 | 301 | 220.0 | 220.0 |

Notes on the table:

- `*_new` rows are new APIs that did not exist in the baseline ("n/a" before).
- `evo_*_evolve_times`, `evolve_single_*` and `*_eigh_once` use the unchanged default expm_multiply path or hand-written dense code. Their ratios show the noise level.
- `build_*` and `compare_2nu_*` are unchanged code. They are not hot, and their ratios are noise.
- `blockwise_expm_28_Hfull` and `blockwise_expm_35_Hfull`: speed is within noise of the baseline, and memory is lower.

## Remaining bottlenecks and recommendations

- **Default `evolve_times` is still expm_multiply.** It was kept for backward compatibility; the old test asserts bitwise `S[0] == psi` and the stepping semantics. For the qnu Hamiltonians, prefer `BlockEvolver(H)` or `method="blocks"`. When many observables are needed at many times, build one `BlockEvolver` and reuse it.
- **`compare_on_physical` on the 35-mode two-neutrino register** is dominated by 3^14 = 4.8 M-amplitude register vectors: 76 MiB each, 220 MiB traced, and about 300 MiB RSS. This is the largest memory consumer in the benchmark, and it is not a dynamics path.
- **N = 3 is not implemented.** `hamiltonians` builds only two-body operators on the (3M)^2 product space. An N = 3 extension on 11 modes has a product dimension of 35,937 (5,456 antisymmetric states). The same total-momentum block structure applies, so the `BlockEvolver` approach carries over directly.
  - In the **product** basis, blocks would be about 27 x (number of triples with a given Z).
  - It is better to work in the **antisymmetric** sector (`antisym_isometry` generalised to N = 3), and to split further by exchange symmetry or flavor quantum numbers where H conserves them.
  - What limits N = 3, and larger grids, is the size of the largest Z block, because the dense `eigh` per block is O(k^3) with O(k^2) memory. For N = 2 on 35 modes it is 270 states. For N = 3 it would be several thousand in the product basis, so the antisymmetric reduction will be needed to stay under `MAX_DENSE_DIM`.
- **3D grids** would grow the blocks the same way. If a block exceeds `MAX_DENSE_DIM`, `BlockEvolver` raises `DenseTooLargeError` and the expm_multiply path remains the fallback.
- **Trotter error on 28 and 35 modes.** The operator-norm Trotter error is now cheap there with `trotter_error(..., allow_large=True)`, because only the blocks are dense. Without the flag it still raises `DenseTooLargeError`, to keep the old guard semantics.
