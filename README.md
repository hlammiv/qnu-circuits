# qnu-circuits

Circuit development and classical reference code for qutrit simulations of neutrino dynamics.
Companion to the Overleaf notes repo `Q_Nu_simulations`.

## Purpose

`qnu` is the **classical reference** for the circuit chunks C1-C10 of the qutrit neutrino project. The project follows Cirigliano-Sen-Yamauchi (arXiv:2404.16690), extended to three flavors and a qutrit register. Every circuit chunk is validated against an exact target from this package:

- a Hamiltonian;
- an exact (or Trotter-product) unitary;
- an embedded physical state.

All validation uses `embedding.compare_on_physical` and `embedding.leakage`. The code is pure numpy/scipy, with no qiskit or cirq.

All conventions (units, the CSY mapping, phase conventions, register encoding, basis orderings, the `H_nunu` normalisation and the one-body-term decision) are in **[CONVENTIONS.md](CONVENTIONS.md)**.

## Layers

| layer | module | contents |
|---|---|---|
| grid and weights | `qnu.grid`, `qnu.weights` | 2D Cartesian modes (11/28/35-mode grids); balanced-ternary register layout; `f`, `g`; total-momentum blocks (rank one); gap-based energy classes |
| Hamiltonians | `qnu.hamiltonians` | `Params` (PMNS, `Params.csy` mapping); `h_kin_1`, `H_kin`, `H_nunu` (bare / `dE_tol`), `H_full`, `H_eff1`; symmetry operators; antisymmetric isometry; independent Fock-space `fock_H` (cross-check) |
| exact unitaries | `qnu.evolution` | `exact_U` (guarded dense); `evolve`/`evolve_times` (expm_multiply, or `method="blocks"`); `BlockEvolver` and `block_structure` (one eigh per total-momentum block, reused for all times); `blockwise_expm`; per-term targets `U_kin_1`, `U_kin`, `U_pair`, `U_pair_rank1` (notes eq:pair-evolution, Householder `W`; `blocks=` selects Z / (Z, class) terms); single-term chunk target `pair_term_target(modes, params, t, Z, cls)` |
| Trotter reference | `qnu.evolution` | `trotter_U` (dense; order 1 or 2 Strang), `trotter_evolve` (statevector), `trotter_error` |
| register embedding | `qnu.qutrit_sim`, `qnu.embedding` | statevector qutrit simulator (gates, controlled gates, permutations, `Circuit`); sparse isometries `V1`, `V2`; `leakage`; `compare_on_physical` (streams test states: one register vector alive at a time) |
| memory guard | `qnu._guard` | `MAX_DENSE_DIM = 4096`, `check_dense`, `DenseTooLargeError` |

`legacy/` holds verbatim copies of the exploratory scripts that `grid`/`weights` port (see `legacy/README.md`). The tests import only the function definitions from `legacy/t6_dictionary.py`; do not run the script itself.

## Running the tests

Memory is shared with other jobs, so always use a virtual-memory cap and a thread limit:

```bash
# default suite (excludes @slow): ~50 s, peak RSS ~0.3 GB
bash -c 'ulimit -v 3500000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 1200 python3 -m pytest -q'

# slow set (35-mode two-neutrino space, large-grid Fock checks): ~45 s, peak RSS ~0.3 GB
bash -c 'ulimit -v 3500000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 1200 python3 -m pytest -q -m slow'
```

`pyproject.toml` registers the `slow` marker and sets `addopts = "-m 'not slow'"`. A test is marked slow if it takes more than about 20 s or uses the 35-mode two-neutrino space.

| file | covers |
|---|---|
| `tests/test_grid.py` | mode counts/order (vs legacy), balanced ternary round trip, register layout, negation permutation, guard |
| `tests/test_weights.py` | f/g convention and symmetries, rank one on 11/28/35, energy classes (tol=0: exact shells; tol=inf: one class per Z; gap rule), legacy partner counts (3.3) |
| `tests/test_hamiltonians.py` | Hermiticity, total momentum, particle exchange; F = Pi_sym; two-flavor limit = notes eq:Hkin-2flavor; `H_eff1` limits and kinetic-energy conservation; one-body piece; Fock cross-check (11 modes, plus 28/35 in the slow set) |
| `tests/test_block_evolution.py` | block paths (`BlockEvolver`, `evolve_times(method="blocks")`, `exact_U` methods, `blockwise_expm`, `trotter_U`/`trotter_error`) vs verbatim copies of the old algorithms to `1e-10`; guards; 28 modes (35 in the slow set) |
| `tests/test_evolution.py` | rank-one pair unitary == expm == blockwise; Trotter order 1 and 2 scaling; expm_multiply vs dense; guard; 28/35-mode sparse paths |
| `tests/test_csy_regression.py` | CSY `|c20|^2` and KL numbers on the 11-mode grid (see CONVENTIONS.md section 1) |
| `tests/test_qutrit_sim.py`, `tests/test_embedding.py` | gates, circuits vs dense unitary, controlled ops, isometries, negation circuit, two-neutrino register comparisons, zero leakage |

## Fast time evolution (block structure)

Every Hamiltonian here conserves the total momentum `Z = z1 + z2`, so it is block diagonal. The blocks are the connected components of its sparsity graph. Each has at most `9 * (pairs with that Z)` states. For `H_full` the largest block has 72 states on the 11-mode grid (48 blocks), 252 on 28 modes (153 blocks) and 270 on 35 modes (188 blocks). `qnu.evolution` uses this structure:

- `BlockEvolver(H)` diagonalises every block once, with one batched `eigh` per block size. After that:
  - `.evolve_times(psi, times)` returns the states at all times (any order or sign);
  - `.evolve(psi, t)` returns one state;
  - `.U(t)` returns the sparse unitary;
  - `.dense_U(t)` returns the dense unitary, guarded on the full dimension.

  The cost per time point does not depend on `||H|| t`, so long CSY runs (`t = Tbar * tbar` up to `1e4`) cost the same as short ones. With `expm_multiply`, the cost grows linearly in `||H|| t`.
- `evolve_times(H, psi, times, method="blocks")` and `evolve(H, psi, t, method="blocks")` are the same thing through the old interface. The default stays `method="expm"` (expm_multiply), so existing results are unchanged.
- `exact_U(H, t, method="auto")` is the new default. It uses the block path when `H` has more than one block, and otherwise does one dense `eigh`. `method="eigh"` forces the old full dense `eigh`.
- `blockwise_expm`, `U_pair`, `U_kin_1`, `trotter_U` and `trotter_error` (operator norm) now compute block by block on the common block structure of their terms (`block_structure(*H_terms)`).
- `trotter_error(..., psi=psi)` gets its exact reference state from `BlockEvolver` when every block passes the guard. Otherwise it falls back to `expm_multiply`.
- `weights.z_blocks` caches the blocks of the last few grids and returns fresh copies on every call. Repeated calls such as `pair_term_target` sweeps and `H_nunu` builds no longer recompute `f` for every pair.
- No complex64 option was added, and it was not benchmarked. With the block path every benchmarked dynamics case runs in under a second, so it would cost accuracy for little gain.
- The block paths agree with the reference paths to rounding. `tests/test_block_evolution.py` checks the agreement to `1e-10` against verbatim copies of the old algorithms.

Guard semantics are unchanged. Every block must pass `check_dense`. Functions that return a dense full-space matrix (`exact_U`, `trotter_U`, `BlockEvolver.dense_U`) still guard the full dimension, and so does `trotter_error(psi=None)`. On block-diagonal terms, `trotter_error(..., allow_large=True)` only ever forms the small blocks, so the operator-norm Trotter error is affordable on the 28- and 35-mode grids.

Benchmarks are in `benchmarks/`. `bench_dynamics.py` holds the cases, `BASELINE.md` has the profile before this change and `RESULTS.md` the before/after comparison.

## Memory policy

- Never form a dense matrix with dimension above `qnu.MAX_DENSE_DIM = 4096`. Every dense routine goes through `check_dense` and raises `DenseTooLargeError` unless you pass `allow_large=True` explicitly.
- Above 4096, use `scipy.sparse` and `expm_multiply` (`evolution.evolve`), `blockwise_expm`, or `trotter_evolve` on statevectors.
- Dense register-space unitaries are allowed only up to 7 qutrits (`3^7 = 2187`). Two-neutrino registers (3^10 or more) are statevector only.
- Run one heavy Python process at a time, without multiprocessing.

## Known gaps

- The second-order term of notes `eq:Heff` is not implemented. `H_eff1` is first order.
- The CSY off-grid toy model (real-valued momenta) is not supported, because `grid.kinetic_energy` casts components to `int`.
- The two-neutrino register comparison uses the ordered product basis. A fermionic projector or isometry on the register is not provided yet; `hamiltonians.antisym_isometry` works on the physical product space.
- The notes `eq:Hnunu-cart-bare` and `eq:pair-evolution` still need the prefactor `2 mu` (see CONVENTIONS.md section 5).
