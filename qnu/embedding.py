"""Embedding of the physical neutrino Hilbert space into the qutrit register.

Physical one-neutrino basis (dimension 3M for M grid modes): |alpha, z> with
index ``alpha * M + i_z`` (flavor outer, mode inner, modes in grid order) --
exactly the order of :func:`qnu.grid.physical_indices`.

Register (see :mod:`qnu.grid` and :mod:`qnu.qutrit_sim`): one neutrino =
``[flavor, zx trits (LSB first), zy trits (LSB first)]``, 1 + d*n qutrits,
qutrit 0 most significant.  Balanced-ternary trit t is stored as level t mod 3.

* ``V1`` : sparse isometry 3**(1+d n) x 3M, V1 e_j = e_{register_index(alpha_j, z_j)}.
* ``V2 = kron(V1, V1)`` : two-neutrino isometry on the product register
  ``[nu1 | nu2]`` (neutrino 1 = most significant half).  Its physical basis is
  the ordered product basis, index ``j1 * 3M + j2`` (no (anti)symmetrisation;
  fermionic states are just particular vectors in it).

Everything here is statevector / sparse.  No dense register-space operator is
ever formed.  A dense *physical-space* target unitary is accepted only if it
passes :func:`qnu._guard.check_dense`.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
import scipy.sparse as sp

from . import grid
from ._guard import check_dense


# ----------------------------------------------------------------------------
# physical basis and isometries
# ----------------------------------------------------------------------------
def physical_basis(mode_list: Sequence[tuple]) -> list[tuple[int, tuple]]:
    """Labels (alpha, z) of the physical one-neutrino basis, alpha outer."""
    return [(a, tuple(z)) for a in range(grid.N_FLAVORS) for z in mode_list]


def physical_index(alpha: int, z: Sequence[int], mode_list: Sequence[tuple],
                   _cache: dict | None = None) -> int:
    """Index of |alpha, z> in the physical one-neutrino basis."""
    mi = grid.mode_index(mode_list) if _cache is None else _cache
    return int(alpha) * len(mode_list) + mi[tuple(z)]


def default_n(mode_list: Sequence[tuple], n: int | None = None) -> int:
    nmin = grid.n_trits_needed(mode_list)
    if n is None:
        return nmin
    if n < nmin:
        raise ValueError(f"n={n} trits cannot hold the grid (need {nmin})")
    return int(n)


def isometry_one(mode_list: Sequence[tuple], n: int | None = None) -> sp.csr_matrix:
    """Sparse V1 (3**(1+2n) x 3M) mapping physical |alpha,z> to the register."""
    n = default_n(mode_list, n)
    rows = grid.physical_indices(mode_list, n)
    m = rows.size
    return sp.csr_matrix((np.ones(m, dtype=complex), (rows, np.arange(m))),
                         shape=(grid.register_dim(n), m))


def isometry_two(mode_list: Sequence[tuple], n: int | None = None) -> sp.csr_matrix:
    """Sparse V2 = kron(V1, V1) on the two-neutrino register [nu1 | nu2]."""
    V1 = isometry_one(mode_list, n)
    return sp.kron(V1, V1, format="csr")


def isometry(mode_list: Sequence[tuple], n_neutrinos: int = 1,
             n: int | None = None) -> sp.csr_matrix:
    """V_N = V1^{(x) N} (sparse); N=1,2 are the intended uses."""
    V1 = isometry_one(mode_list, n)
    V = V1
    for _ in range(n_neutrinos - 1):
        V = sp.kron(V, V1, format="csr")
    return V


def register_qutrits(V: sp.spmatrix) -> int:
    """Number of register qutrits for an isometry V (rows = 3**k)."""
    rows = V.shape[0]
    k = 0
    while 3 ** k < rows:
        k += 1
    if 3 ** k != rows:
        raise ValueError("isometry row count is not a power of 3")
    return k


# ----------------------------------------------------------------------------
# states
# ----------------------------------------------------------------------------
def embed_state(phys: np.ndarray, V: sp.spmatrix) -> np.ndarray:
    """Register statevector V @ phys (flat, length 3**k)."""
    phys = np.asarray(phys, dtype=complex).reshape(-1)
    if phys.size != V.shape[1]:
        raise ValueError(f"physical state has length {phys.size}, isometry expects {V.shape[1]}")
    return np.asarray(V @ phys).reshape(-1)


def extract_physical(reg: np.ndarray, V: sp.spmatrix) -> np.ndarray:
    """Physical components V^dag @ reg (accepts flat or (3,)*k register states)."""
    reg = np.asarray(reg, dtype=complex).reshape(-1)
    if reg.size != V.shape[0]:
        raise ValueError(f"register state has length {reg.size}, isometry expects {V.shape[0]}")
    return np.asarray(V.conj().T @ reg).reshape(-1)


def leakage_of(reg: np.ndarray, V: sp.spmatrix) -> float:
    """Norm of the component of a register state outside range(V)."""
    reg = np.asarray(reg, dtype=complex).reshape(-1)
    inside = np.asarray(V @ (V.conj().T @ reg)).reshape(-1)
    return float(np.linalg.norm(reg - inside))


def random_physical_states(dim: int, n_states: int, seed: int | None = 0) -> np.ndarray:
    """(n_states, dim) array of normalised Gaussian random complex vectors."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_states, dim)) + 1j * rng.normal(size=(n_states, dim))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _as_callable(circuit_fn) -> Callable[[np.ndarray], np.ndarray]:
    if hasattr(circuit_fn, "apply"):
        return circuit_fn.apply
    if callable(circuit_fn):
        return circuit_fn
    raise TypeError("circuit_fn must be callable or have .apply(state)")


def leakage(circuit_fn, states: np.ndarray, V: sp.spmatrix, *,
            return_all: bool = False):
    """Leakage of a register circuit out of the physical subspace.

    ``states`` : physical vectors, shape (dim_phys,) or (n_states, dim_phys).
    For each, the circuit is applied to V @ state and the norm of the
    component outside range(V) is computed.  Returns the max (or the array
    if ``return_all``).
    """
    fn = _as_callable(circuit_fn)
    S = np.atleast_2d(np.asarray(states, dtype=complex))
    out = np.array([leakage_of(fn(embed_state(s, V)), V) for s in S])
    return out if return_all else float(out.max())


def _target_apply(U_target) -> Callable[[np.ndarray], np.ndarray]:
    """Turn a physical-space target into a vector map (dense guarded)."""
    if sp.issparse(U_target) or hasattr(U_target, "matvec"):
        return lambda v: np.asarray(U_target @ v).reshape(-1)
    if callable(U_target):
        return U_target
    U = np.asarray(U_target)
    check_dense(U.shape[0], what="physical-space target unitary")
    return lambda v: U @ v


def compare_on_physical(circuit_fn, U_target, V: sp.spmatrix, *,
                        n_random_states: int = 8, seed: int | None = 0,
                        align_global_phase: bool = False,
                        include_basis_states: Sequence[int] = (),
                        return_details: bool = False):
    """Max over test states of || C V psi - V U_target psi ||.

    ``circuit_fn`` : register map (a :class:`qnu.qutrit_sim.Circuit`, or a
        callable on flat register statevectors).
    ``U_target``  : physical-space operator: dense ndarray (guarded),
        scipy sparse matrix / LinearOperator, or a callable on vectors.
    Test states are ``n_random_states`` Haar-ish random physical vectors plus
    any physical basis states listed in ``include_basis_states``.  The error
    includes leakage automatically (V U psi lies in range(V)).

    ``align_global_phase`` : a SINGLE common phase e^{i chi} (the same for
    all test states, i.e. a global phase of the operator) is fitted,
    chi = arg sum_s <V U psi_s | C V psi_s>, and removed before computing the
    errors.  Per-state phases are never fitted (that would hide relative
    phase errors).

    Returns max error (float), or a dict with 'max_err', 'errors', 'phase',
    'max_leakage' if ``return_details``.

    Memory: the test states are STREAMED.  At most one circuit output (plus
    O(1) register-sized temporaries) is alive at a time; per state only the
    physical-space vectors p = V^dag C V psi and u = U_target psi (dimension
    V.shape[1]) and the leakage norm are kept.  Since V is an isometry,
    || C V psi - ph V u ||^2 = || p - ph u ||^2 + || C V psi - V p ||^2,
    both terms computed directly (no cancellation-prone norm differences).
    """
    fn = _as_callable(circuit_fn)
    tgt = _target_apply(U_target)
    dim = V.shape[1]
    nb = len(include_basis_states)
    if n_random_states + nb == 0:
        raise ValueError("no test states")
    R = random_physical_states(dim, n_random_states, seed) if n_random_states else None

    def states():
        for k in range(n_random_states):
            yield R[k]
        for j in include_basis_states:
            e = np.zeros(dim, dtype=complex)
            e[int(j)] = 1.0
            yield e

    Vh = V.conj().T.tocsr()
    ps, us, leaks = [], [], []
    for s in states():
        o = np.asarray(fn(embed_state(s, V)), dtype=complex).reshape(-1)
        if o.size != V.shape[0]:
            raise ValueError(f"circuit output has length {o.size}, isometry expects {V.shape[0]}")
        p = np.asarray(Vh @ o).reshape(-1)
        o = o - np.asarray(V @ p).reshape(-1)       # out-of-subspace component (no in-place:
        leaks.append(float(np.linalg.norm(o)))      # fn may return a caller-owned array)
        del o
        ps.append(p)
        us.append(np.asarray(tgt(s), dtype=complex).reshape(-1))
    ph = 1.0 + 0j
    if align_global_phase:
        ov = sum(np.vdot(u, p) for u, p in zip(us, ps))
        if abs(ov) > 1e-14:
            ph = ov / abs(ov)
    leaks = np.array(leaks)
    errs = np.array([math.hypot(float(np.linalg.norm(p - ph * u)), lk)
                     for p, u, lk in zip(ps, us, leaks)])
    if not return_details:
        return float(errs.max())
    return {"max_err": float(errs.max()), "errors": errs, "phase": complex(ph),
            "max_leakage": float(leaks.max())}


__all__ = [
    "physical_basis", "physical_index", "default_n", "isometry_one", "isometry_two",
    "isometry", "register_qutrits", "embed_state", "extract_physical", "leakage_of",
    "random_physical_states", "leakage", "compare_on_physical",
]
