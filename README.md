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
| exact unitaries | `qnu.evolution` | `exact_U` (guarded dense); `evolve`/`evolve_times` (expm_multiply); `blockwise_expm`; per-term targets `U_kin_1`, `U_kin`, `U_pair`, `U_pair_rank1` (notes eq:pair-evolution, Householder `W`; `blocks=` selects Z / (Z, class) terms); single-term chunk target `pair_term_target(modes, params, t, Z, cls)` |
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
| `tests/test_evolution.py` | rank-one pair unitary == expm == blockwise; Trotter order 1 and 2 scaling; expm_multiply vs dense; guard; 28/35-mode sparse paths |
| `tests/test_csy_regression.py` | CSY `|c20|^2` and KL numbers on the 11-mode grid (see CONVENTIONS.md section 1) |
| `tests/test_qutrit_sim.py`, `tests/test_embedding.py` | gates, circuits vs dense unitary, controlled ops, isometries, negation circuit, two-neutrino register comparisons, zero leakage |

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
