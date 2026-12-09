"""Minimal statevector simulator for registers of k qutrits.

Conventions
-----------
* A state is a complex ndarray of length 3**k (flat) or of shape (3,)*k.
  Every function returns a state of the same shape as its input.
* Qutrit 0 is the MOST significant: basis index
  ``idx = sum_q level_q * 3**(k-1-q)`` (numpy C-order of the (3,)*k tensor).
  This is the same Kronecker order as :func:`qnu.grid.levels_to_index`, so a
  one-neutrino register ``[flavor, zx trits (LSB first), zy trits (LSB first)]``
  occupies qutrits ``0 .. 2n`` in that order, and a two-neutrino register is
  ``[neutrino 1 | neutrino 2]`` = ``kron(nu1, nu2)``.
* A gate ``U`` acting on ``targets = (t_0, ..., t_{m-1})`` is a 3**m x 3**m
  matrix whose row/column index is ``sum_j level(t_j) * 3**(m-1-j)``, i.e. the
  first listed target is most significant inside the gate.

Memory: gates are applied by tensor contraction on the statevector; nothing
register-sized and dense (dim x dim) is ever formed except in
:func:`circuit_unitary`, which is guarded (k <= 7 by default, via
:func:`qnu._guard.check_dense`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from ._guard import check_dense

OMEGA = np.exp(2j * np.pi / 3)

# ----------------------------------------------------------------------------
# standard gates
# ----------------------------------------------------------------------------
#: X_{+1}: |j> -> |j+1 mod 3>
X_PLUS = np.roll(np.eye(3, dtype=complex), 1, axis=0)
#: X_{-1}: |j> -> |j-1 mod 3>
X_MINUS = X_PLUS.conj().T.copy()
#: clock Z: |j> -> omega^j |j>
Z_CLOCK = np.diag([1.0, OMEGA, OMEGA ** 2]).astype(complex)
#: generalized Hadamard (qutrit Fourier): F|j> = sum_k omega^{jk} |k> / sqrt3
HADAMARD = np.array([[OMEGA ** (j * k) for j in range(3)] for k in range(3)],
                    dtype=complex) / np.sqrt(3)


def _perm_matrix(f: Callable[[int], int], m: int) -> np.ndarray:
    """Permutation matrix on m qutrits for basis map idx -> f(idx)."""
    dim = 3 ** m
    P = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        P[f(i), i] = 1.0
    return P


#: SUM: |a,b> -> |a, a+b mod 3> (first target = control a)
SUM = _perm_matrix(lambda i: 3 * (i // 3) + ((i // 3) + (i % 3)) % 3, 2)
#: SUM^dagger: |a,b> -> |a, b-a mod 3>
SUM_DAG = SUM.conj().T.copy()
#: SWAP: |a,b> -> |b,a>
SWAP = _perm_matrix(lambda i: 3 * (i % 3) + i // 3, 2)


def level_swap(j: int, k: int) -> np.ndarray:
    """Single-qutrit transposition |j> <-> |k> (other level fixed).
    ``level_swap(1, 2)`` is balanced-ternary negation of one trit."""
    if j == k or not (0 <= j < 3 and 0 <= k < 3):
        raise ValueError("need two distinct levels in {0,1,2}")
    P = np.eye(3, dtype=complex)
    P[[j, k]] = P[[k, j]]
    return P


#: |1> <-> |2>  (negates a balanced-ternary trit: +1 <-> -1)
X12 = level_swap(1, 2)


def givens(j: int, k: int, theta: float, phi: float = 0.0) -> np.ndarray:
    """Two-level (Givens) rotation in the {|j>,|k>} subspace:

        R_{jk}(theta, phi) = exp[-i theta/2 (cos phi s_x^{jk} + sin phi s_y^{jk})]
                           = exp[-i theta/2 (e^{-i phi}|j><k| + e^{+i phi}|k><j|)].

    Explicitly R|j> = cos(theta/2)|j> - i e^{i phi} sin(theta/2)|k>, and
    R|k> = cos(theta/2)|k> - i e^{-i phi} sin(theta/2)|j>; the third level is
    untouched.
    """
    if j == k or not (0 <= j < 3 and 0 <= k < 3):
        raise ValueError("need two distinct levels in {0,1,2}")
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    R = np.eye(3, dtype=complex)
    R[j, j] = c
    R[k, k] = c
    R[j, k] = -1j * np.exp(-1j * phi) * s
    R[k, j] = -1j * np.exp(1j * phi) * s
    return R


def phase(levels_phases: Sequence[float]) -> np.ndarray:
    """Diagonal single-qutrit gate diag(e^{i a_0}, e^{i a_1}, e^{i a_2})."""
    a = np.asarray(levels_phases, dtype=float)
    if a.shape != (3,):
        raise ValueError("need three phases")
    return np.diag(np.exp(1j * a))


#: projector onto the symmetric subspace of two qutrits, (1 + SWAP)/2
PI_SYM = 0.5 * (np.eye(9, dtype=complex) + SWAP)


def exp_pi_sym(theta: float) -> np.ndarray:
    """exp(-i theta Pi_sym) on two qutrits, Pi_sym = (1+SWAP)/2 (a projector),
    so the exponential is 1 + (e^{-i theta} - 1) Pi_sym."""
    return np.eye(9, dtype=complex) + (np.exp(-1j * theta) - 1.0) * PI_SYM


# ----------------------------------------------------------------------------
# state helpers
# ----------------------------------------------------------------------------
def num_qutrits(state: np.ndarray) -> int:
    """k such that state.size == 3**k (raises otherwise)."""
    size = int(np.asarray(state).size)
    k = 0
    while 3 ** k < size:
        k += 1
    if 3 ** k != size:
        raise ValueError(f"state size {size} is not a power of 3")
    return k


def basis_state(levels: Sequence[int]) -> np.ndarray:
    """Flat computational basis state |levels[0], levels[1], ...>."""
    k = len(levels)
    psi = np.zeros(3 ** k, dtype=complex)
    idx = 0
    for l in levels:
        if l not in (0, 1, 2):
            raise ValueError(f"bad level {l}")
        idx = 3 * idx + int(l)
    psi[idx] = 1.0
    return psi


def random_state(k: int, rng: np.random.Generator | None = None, *,
                 seed: int | None = 0) -> np.ndarray:
    """Normalised Gaussian random k-qutrit statevector.  Reproducible by default:
    without ``rng`` it uses default_rng(seed), seed=0 (as
    :func:`qnu.embedding.random_physical_states`); pass seed=None for fresh
    randomness or an explicit Generator as ``rng``."""
    rng = np.random.default_rng(seed) if rng is None else rng
    v = rng.normal(size=3 ** k) + 1j * rng.normal(size=3 ** k)
    return v / np.linalg.norm(v)


def random_unitary(dim: int, rng: np.random.Generator | None = None, *,
                   seed: int | None = 0) -> np.ndarray:
    """Haar-random unitary (QR of a Ginibre matrix); guarded by check_dense.
    Seeding as in :func:`random_state` (default seed=0, seed=None for fresh)."""
    check_dense(dim, what="random unitary")
    rng = np.random.default_rng(seed) if rng is None else rng
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    Q, R = np.linalg.qr(A)
    d = np.diag(R)
    return Q * (d / np.abs(d))


def _check_targets(targets: Sequence[int], k: int, others: Sequence[int] = ()) -> tuple:
    t = tuple(int(x) for x in targets)
    allq = t + tuple(int(x) for x in others)
    if len(set(allq)) != len(allq):
        raise ValueError(f"repeated qutrit in targets/controls {allq}")
    for q in allq:
        if not 0 <= q < k:
            raise ValueError(f"qutrit {q} out of range for k={k}")
    return t


def _apply_tensor(psi: np.ndarray, U: np.ndarray, targets: tuple, k: int) -> np.ndarray:
    """Apply U to axes ``targets`` of tensor psi of shape (3,)*k + batch."""
    m = len(targets)
    Ut = U.reshape((3,) * (2 * m))
    # contract U's input axes (m..2m-1) with psi's target axes
    out = np.tensordot(Ut, psi, axes=(list(range(m, 2 * m)), list(targets)))
    # out axes: U outputs (m) then remaining psi axes in order; move back
    return np.moveaxis(out, list(range(m)), list(targets))


def _as_tensor(state: np.ndarray, k: int | None = None):
    state = np.asarray(state)
    if k is None:
        k = num_qutrits(state)
    return state.reshape((3,) * k), k


def _gate_matrix(U: np.ndarray, m: int) -> np.ndarray:
    U = np.asarray(U, dtype=complex)
    if U.shape != (3 ** m, 3 ** m):
        raise ValueError(f"gate shape {U.shape} does not match {m} target qutrit(s)")
    return U


def apply_gate(state: np.ndarray, U: np.ndarray, targets: Sequence[int]) -> np.ndarray:
    """Return U (on ``targets``) applied to ``state`` (flat or (3,)*k)."""
    psi, k = _as_tensor(state)
    t = _check_targets(targets, k)
    U = _gate_matrix(U, len(t))
    return _apply_tensor(psi, U, t, k).reshape(np.shape(state))


def apply_controlled(state: np.ndarray, U: np.ndarray, controls: Sequence[int],
                     control_values: Sequence[int], targets: Sequence[int]) -> np.ndarray:
    """Apply U on ``targets`` iff every control qutrit c_i is in level
    ``control_values[i]`` (qutrit-valued controls: 0, 1 or 2)."""
    psi, k = _as_tensor(state)
    controls = tuple(int(c) for c in controls)
    cv = tuple(int(v) for v in control_values)
    if len(controls) != len(cv):
        raise ValueError("controls and control_values differ in length")
    if any(v not in (0, 1, 2) for v in cv):
        raise ValueError(f"bad control values {cv}")
    t = _check_targets(targets, k, controls)
    U = _gate_matrix(U, len(t))
    out = _apply_controlled_tensor(psi, U, controls, cv, t, k)
    return out.reshape(np.shape(state))


def _apply_controlled_tensor(psi, U, controls, cv, t, k):
    out = np.array(psi, dtype=complex, copy=True)
    idx = [slice(None)] * psi.ndim
    for c, v in zip(controls, cv):
        idx[c] = v
    sub = out[tuple(idx)]  # copy-free view with controlled axes removed
    # renumber target axes after removing control axes
    removed = sorted(controls)
    t_sub = tuple(q - sum(1 for c in removed if c < q) for q in t)
    out[tuple(idx)] = _apply_tensor(sub, U, t_sub, k - len(controls))
    return out


def apply_permutation(state: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Basis permutation |i> -> |perm[i]> on the full register (index array,
    e.g. :func:`qnu.grid.negation_permutation`)."""
    flat = np.asarray(state).reshape(-1)
    perm = np.asarray(perm)
    if perm.shape != flat.shape:
        raise ValueError("permutation length does not match state")
    out = np.empty_like(flat, dtype=complex)
    out[perm] = flat
    return out.reshape(np.shape(state))


# ----------------------------------------------------------------------------
# circuits
# ----------------------------------------------------------------------------
@dataclass
class Op:
    """One circuit operation.  kind = 'gate' (U on targets, optionally
    controlled) or 'perm' (full-register basis permutation |i> -> |perm[i]>)."""
    kind: str
    U: np.ndarray | None = None
    targets: tuple = ()
    controls: tuple = ()
    control_values: tuple = ()
    perm: np.ndarray | None = None
    label: str = ""

    def inverse(self) -> "Op":
        if self.kind == "perm":
            inv = np.empty_like(self.perm)
            inv[self.perm] = np.arange(self.perm.size)
            return Op("perm", perm=inv, label=self.label + "^-1")
        return Op("gate", U=self.U.conj().T.copy(), targets=self.targets,
                  controls=self.controls, control_values=self.control_values,
                  label=self.label + "^dag" if self.label else "")


@dataclass
class Circuit:
    """A list of operations on ``k`` qutrits (k may be None = inferred from the
    state at apply time).  Builder methods return ``self`` for chaining."""
    k: int | None = None
    ops: list = field(default_factory=list)

    # -- builders -----------------------------------------------------------
    def gate(self, U, targets, label: str = "") -> "Circuit":
        t = tuple(int(x) for x in np.atleast_1d(targets))
        self.ops.append(Op("gate", U=_gate_matrix(U, len(t)), targets=t, label=label))
        return self

    def controlled(self, U, controls, control_values, targets, label: str = "") -> "Circuit":
        t = tuple(int(x) for x in np.atleast_1d(targets))
        c = tuple(int(x) for x in np.atleast_1d(controls))
        v = tuple(int(x) for x in np.atleast_1d(control_values))
        if len(c) != len(v):
            raise ValueError("controls and control_values differ in length")
        self.ops.append(Op("gate", U=_gate_matrix(U, len(t)), targets=t, controls=c,
                           control_values=v, label=label))
        return self

    def permutation(self, perm, label: str = "") -> "Circuit":
        self.ops.append(Op("perm", perm=np.asarray(perm, dtype=np.int64), label=label))
        return self

    def extend(self, other: "Circuit") -> "Circuit":
        self.ops.extend(other.ops)
        return self

    def __len__(self) -> int:
        return len(self.ops)

    # -- semantics ----------------------------------------------------------
    def inverse(self) -> "Circuit":
        return Circuit(self.k, [op.inverse() for op in reversed(self.ops)])

    def _apply_tensor(self, psi: np.ndarray, k: int) -> np.ndarray:
        """psi has shape (3,)*k + batch."""
        for op in self.ops:
            if op.kind == "perm":
                sh = psi.shape
                flat = psi.reshape((3 ** k,) + sh[k:])
                out = np.empty_like(flat)
                out[op.perm] = flat
                psi = out.reshape(sh)
            elif op.controls:
                t = _check_targets(op.targets, k, op.controls)
                psi = _apply_controlled_tensor(psi, op.U, op.controls, op.control_values, t, k)
            else:
                t = _check_targets(op.targets, k)
                psi = _apply_tensor(psi, op.U, t, k)
        return psi

    def apply(self, state: np.ndarray) -> np.ndarray:
        """Apply the circuit to a statevector (flat or (3,)*k)."""
        psi, k = _as_tensor(state, None)
        if self.k is not None and k != self.k:
            raise ValueError(f"circuit on {self.k} qutrits applied to {k}-qutrit state")
        psi = np.asarray(psi, dtype=complex)
        return self._apply_tensor(psi, k).reshape(np.shape(state))

    __call__ = apply


def circuit_unitary(circuit: Circuit, k: int, *, allow_large: bool = False) -> np.ndarray:
    """Dense 3**k x 3**k unitary of ``circuit`` (column i = circuit|i>).
    Guarded: raises DenseTooLargeError for 3**k > MAX_DENSE_DIM (k >= 8)."""
    dim = check_dense(3 ** k, allow_large=allow_large, what=f"{k}-qutrit circuit unitary")
    if circuit.k is not None and circuit.k != k:
        raise ValueError(f"circuit has k={circuit.k}, asked for k={k}")
    psi = np.eye(dim, dtype=complex).reshape((3,) * k + (dim,))
    return circuit._apply_tensor(psi, k).reshape(dim, dim)


__all__ = [
    "OMEGA", "X_PLUS", "X_MINUS", "Z_CLOCK", "HADAMARD", "SUM", "SUM_DAG", "SWAP",
    "X12", "PI_SYM", "level_swap", "givens", "phase", "exp_pi_sym",
    "num_qutrits", "basis_state", "random_state", "random_unitary",
    "apply_gate", "apply_controlled", "apply_permutation",
    "Op", "Circuit", "circuit_unitary",
]
