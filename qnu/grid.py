"""Momentum grid, mode indexing and the balanced-ternary register encoding.

Conventions (agreed; do not change)
-----------------------------------
* Units: momenta in units of 2*pi/L, so a mode is an integer vector z and its
  kinetic energy is |z| (massless, ultra-relativistic).
* Grid: 2D Cartesian, z in Z^2 with 0 < |z| <= zmax; optional flux restriction
  z_x > 0.  Mode ordering is that of ``t6_dictionary.cart_modes`` (z_x outer
  loop ascending, z_y inner loop ascending).  Counts: zmax=3 flux -> 11,
  zmax=3 full -> 28, zmax=5 flux -> 35.
* 3+1d (task C10d, additive): ``d=3`` gives z in Z^3 with the same ball cutoff
  and flux cut, ordered z_x outer, z_y, z_z inner (ascending).  The z_z = 0
  slice of the 3D grid is the 2D grid in the same order.  Register layout
  ``[flavor, z_x trits, z_y trits, z_z trits]``.  d = 2 stays the default.
* Cutoff (C10b): ``cutoff="ball"`` (default) keeps |z| <= zmax;
  ``cutoff="box"`` keeps max_a |z_a| <= zmax (comparison only).  z = 0 is
  always excluded.
* Register encoding (one neutrino): qutrits ``[flavor, z_x trits..., z_y trits...]``.
  Each momentum component uses ``n`` balanced-ternary trits t in {-1,0,+1},
  LEAST significant trit first; trit t is stored as qutrit level ``t mod 3``
  (0->0, +1->1, -1->2).  Flavor e,mu,tau -> levels 0,1,2.
  Negation of a component = swap levels 1<->2 on every one of its trits.
* Basis-index convention for the register Hilbert space (used by
  :func:`register_index`): standard Kronecker ordering with qutrit 0 (the
  flavor qutrit) MOST significant, i.e. index = sum_k level_k * 3**(N-1-k),
  N = qutrits_per_neutrino(n, d).  Qutrit k is the k-th tensor factor in
  ``np.kron(q0, q1, ...)``.
"""
from __future__ import annotations

import itertools
import math
from typing import Iterable, Sequence

import numpy as np

Mode = tuple  # tuple[int, ...]

N_FLAVORS = 3
FLAVOR_LABELS = ("e", "mu", "tau")


# ----------------------------------------------------------------------------
# modes
# ----------------------------------------------------------------------------
SUPPORTED_D = (2, 3)


def _check_d(d: int) -> None:
    if d not in SUPPORTED_D:
        raise NotImplementedError(f"only d=2 and d=3 are implemented (got d={d})")


def modes(zmax: int, flux: bool = False, d: int = 2, cutoff: str = "ball") -> list[Mode]:
    """Integer modes z with 0<|z|<=zmax (and z_x>0 if ``flux``), in
    ``t6_dictionary.cart_modes`` order (z_x outer, ..., last component inner,
    all ascending).  ``d`` = 2 (default) or 3; ``cutoff`` = "ball" (default,
    |z| <= zmax) or "box" (max |z_a| <= zmax)."""
    _check_d(d)
    if cutoff not in ("ball", "box"):
        raise ValueError(f"cutoff must be 'ball' or 'box' (got {cutoff!r})")
    rng = range(-zmax, zmax + 1)
    out = []
    for z in itertools.product(rng, repeat=d):
        if not any(z):
            continue
        if cutoff == "ball" and sum(c * c for c in z) > zmax * zmax:
            continue
        if flux and z[0] <= 0:
            continue
        out.append(tuple(z))
    return out


def mode_index(mode_list: Sequence[Mode]) -> dict:
    """Map mode -> position in ``mode_list``."""
    idx = {tuple(m): i for i, m in enumerate(mode_list)}
    if len(idx) != len(mode_list):
        raise ValueError("duplicate modes")
    return idx


def check_modes(mode_list: Sequence[Mode]) -> dict:
    """Validate a user-supplied mode list: every z must be a nonzero integer
    2-vector (|z| = 0 has no kinetic energy 1/|z| or azimuth), and no mode may
    repeat.  Returns :func:`mode_index` of the list.  :func:`modes` always
    satisfies this; the Hamiltonian builders call it on arbitrary lists."""
    for z in mode_list:
        _check_d(len(z))
        if all(int(c) == 0 for c in z):
            raise ValueError("mode list contains z=0 (|z| = 0: kinetic term 1/|z| and "
                             "azimuth undefined)")
    return mode_index(mode_list)


def kinetic_energy(z: Sequence[int]) -> float:
    """|z| (energy in units of 2*pi/L)."""
    return math.sqrt(sum(int(c) * int(c) for c in z))


def kinetic_energies(mode_list: Sequence[Mode]) -> np.ndarray:
    return np.array([kinetic_energy(z) for z in mode_list], dtype=float)


# ----------------------------------------------------------------------------
# balanced ternary
# ----------------------------------------------------------------------------
def bt_range(n: int) -> int:
    """Largest |v| representable with n balanced-ternary trits: (3**n-1)/2."""
    return (3 ** n - 1) // 2


def bt_encode(v: int, n: int) -> list[int]:
    """Balanced-ternary trits of integer v (values in {-1,0,1}), LSB first."""
    v = int(v)
    if abs(v) > bt_range(n):
        raise ValueError(f"{v} not representable with {n} balanced trits (max {bt_range(n)})")
    trits = []
    for _ in range(n):
        r = v % 3            # 0,1,2
        t = r if r < 2 else -1
        trits.append(t)
        v = (v - t) // 3
    assert v == 0
    return trits


def bt_decode(trits: Iterable[int]) -> int:
    """Inverse of :func:`bt_encode` (LSB first)."""
    return sum(int(t) * 3 ** k for k, t in enumerate(trits))


def trit_to_level(t: int) -> int:
    if t not in (-1, 0, 1):
        raise ValueError(f"bad trit {t}")
    return t % 3


def level_to_trit(l: int) -> int:
    if l not in (0, 1, 2):
        raise ValueError(f"bad level {l}")
    return l if l < 2 else -1


def encode_levels(v: int, n: int) -> list[int]:
    """Qutrit levels (LSB first) encoding integer v."""
    return [trit_to_level(t) for t in bt_encode(v, n)]


def decode_levels(levels: Iterable[int]) -> int:
    return bt_decode(level_to_trit(l) for l in levels)


def negate_levels(levels: Iterable[int]) -> list[int]:
    """Negation on trits: swap levels 1<->2 (0 fixed) on every trit."""
    return [(-int(l)) % 3 for l in levels]


def n_trits_needed(mode_list: Sequence[Mode]) -> int:
    """Minimal n with (3**n-1)/2 >= max |component| over the grid."""
    m = max(abs(int(c)) for z in mode_list for c in z) if len(mode_list) else 0
    n = 1
    while bt_range(n) < m:
        n += 1
    return n


# ----------------------------------------------------------------------------
# one-neutrino register layout
# ----------------------------------------------------------------------------
def qutrits_per_neutrino(n: int, d: int = 2) -> int:
    """1 flavor qutrit + d*n momentum trits."""
    _check_d(d)
    return 1 + d * n


def register_dim(n: int, d: int = 2) -> int:
    return 3 ** qutrits_per_neutrino(n, d)


def register_slices(n: int, d: int = 2) -> dict:
    """Positions of the sub-registers inside one neutrino register."""
    _check_d(d)
    out = {"flavor": slice(0, 1), "zx": slice(1, 1 + n), "zy": slice(1 + n, 1 + 2 * n)}
    if d == 3:
        out["zz"] = slice(1 + 2 * n, 1 + 3 * n)
    return out


def register_levels(alpha: int, z: Sequence[int], n: int) -> list[int]:
    """Qutrit levels [flavor, zx trits (LSB first), zy trits (LSB first)
    (, zz trits for d = 3)]."""
    if alpha not in (0, 1, 2):
        raise ValueError(f"bad flavor {alpha}")
    _check_d(len(z))
    out = [int(alpha)]
    for c in z:
        out += encode_levels(c, n)
    return out


def levels_to_index(levels: Sequence[int]) -> int:
    """Kronecker index, first qutrit most significant."""
    idx = 0
    for l in levels:
        idx = 3 * idx + int(l)
    return idx


def index_to_levels(idx: int, nq: int) -> list[int]:
    out = []
    for _ in range(nq):
        out.append(idx % 3)
        idx //= 3
    if idx:
        raise ValueError("index out of range")
    return out[::-1]


def register_index(alpha: int, z: Sequence[int], n: int) -> int:
    """Basis index of |alpha, z> in the 3**(1+d n)-dim one-neutrino register."""
    return levels_to_index(register_levels(alpha, z, n))


def register_decode(idx: int, n: int, d: int = 2) -> tuple[int, Mode]:
    """Inverse of :func:`register_index`: returns (alpha, z)."""
    lv = index_to_levels(idx, qutrits_per_neutrino(n, d))
    alpha = lv[0]
    z = tuple(decode_levels(lv[1 + k * n: 1 + (k + 1) * n]) for k in range(d))
    return alpha, z


def physical_indices(mode_list: Sequence[Mode], n: int) -> np.ndarray:
    """Register indices of all physical states, ordered (alpha outer, mode inner)."""
    return np.array([register_index(a, z, n) for a in range(N_FLAVORS) for z in mode_list],
                    dtype=np.int64)


def negation_permutation(n: int, d: int = 2) -> np.ndarray:
    """Permutation perm of the one-neutrino register basis implementing z -> -z
    (levels 1<->2 on all momentum trits, flavor untouched): the operator maps
    basis state |i> to |perm[i]>.  Returned as an index array (never dense)."""
    nq = qutrits_per_neutrino(n, d)
    dim = 3 ** nq
    perm = np.empty(dim, dtype=np.int64)
    for i in range(dim):
        lv = index_to_levels(i, nq)
        perm[i] = levels_to_index([lv[0]] + negate_levels(lv[1:]))
    return perm
