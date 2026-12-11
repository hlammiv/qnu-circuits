"""Doubly value-controlled single-qutrit gate (notes task C0a.1).

    CC_{v1 v2}(U) : |c1, c2, t>  ->  |c1, c2> U^{[c1 = v1][c2 = v2]} |t>

for any U in U(3), from single-qutrit gates and SUM / SUM^dagger, no ancilla.
C1c (CC-X^{+-1}, :func:`qnu.arith.cc_x`) is the case U = X^{+-1}.

Construction
------------
1. Diagonalise U = V diag(e^{i lam_0}, e^{i lam_1}, e^{i lam_2}) V^dag (Schur;
   V = F for the shifts X^{+-1}).  The eigenphases are chosen with
   sum lam = arg det U in (-pi, pi], so sum lam = 0 exactly when det U = 1.
2. Then CC(U) = (1 x 1 x V) D (1 x 1 x V^dag) with the three-qutrit diagonal
   D = exp(i phi), phi(c, t) = [c = v] lam(t).
3. Split phi = phi_0(c) + phi_1(c, t), phi_0 the mean over t:
   * phi_1 has zero mean in t.  Its Fourier transform on Z_3^3 lives on
     frequencies (k, k_t), k_t != 0; grouping k with -k gives one line
     l = k / k_t in Z_3^2 and phi_1 = sum_l theta_l(t + l.c).  For a
     non-scalar U every one of the 9 lines is present, because
     [c = v] = (1/9) sum_k omega^{k.(c - v)} has all 9 frequencies.
   * The target walks through the values t + l.c of the lines on the
     shortest closed walk on the torus Z_3^2 (:func:`qnu.arith.shift_walk`),
     one SUM or SUM^dag from c1 or c2 per step, with diag(e^{i theta_l}) at each
     line.  The 9 points need a closed walk of 9 steps: **9 SUM-type gates**.
     This is the walk of :func:`qnu.arith.multiplexed_shift`.
   * phi_0(c) = [c = v] (sum lam)/3 is a phase on the controls only
     (a doubly-controlled global phase of U).  It vanishes iff det U = 1, and
     otherwise is the two-qutrit diagonal :func:`qnu.arith_bcrs.diagonal_2q`
     on (c1, c2), whose two lines c1 + c2, c1 + 2 c2 are both present: 3 SUM.

Two-qutrit cost: **9 SUM for det U = 1** (SU(3), and X^{+-1}, so C1c), **12 SUM**
otherwise.  9 is optimal within this phase-walk family (all 9 lines are needed).
It is not proven optimal over all circuits.  The SUM depth equals the count (one
target).  With one control (:func:`ccu` with a single control) the same
construction gives the 3-SUM C_v(U) of :func:`qnu.arith_bcrs.controlled_u_native`
(plus a free single-qutrit phase on the control when det U != 1).
"""
from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np

from . import qutrit_sim as qs
from .qutrit_sim import Circuit, SUM, SUM_DAG, HADAMARD, X_PLUS, X_MINUS
from . import arith as ar
from . import arith_bcrs as bc

__all__ = ["ccu_target", "eig_phases", "ccu", "ccu_count", "line_phases"]


def ccu_target(U: np.ndarray, values: Sequence[int] = (1, 1)) -> np.ndarray:
    """Dense target (3^(m+1) square, wires (c_1..c_m, t)): U on t iff every
    control c_i = values[i]."""
    U = np.asarray(U, dtype=complex)
    m = len(values)
    out = np.eye(3 ** (m + 1), dtype=complex)
    idx = 0
    for v in values:
        idx = 3 * idx + int(v)
    out[3 * idx:3 * idx + 3, 3 * idx:3 * idx + 3] = U
    return out


def eig_phases(U: np.ndarray, tol: float = 1e-10) -> tuple:
    """(V, lam) with U = V diag(e^{i lam}) V^dag, V unitary, and
    sum(lam) = arg det U in (-pi, pi] (0 for det U = 1).  The shifts
    X^{+-1} use V = F (Clifford)."""
    U = np.asarray(U, dtype=complex)
    if not np.allclose(U @ U.conj().T, np.eye(3), atol=1e-10):
        raise ValueError("U is not unitary")
    V = None
    for X in (X_PLUS, X_MINUS):
        if np.allclose(U, X, atol=tol):
            V = HADAMARD
    if V is None:
        from scipy.linalg import schur
        Tm, V = schur(U, output="complex")
    lam = np.angle(np.diag(V.conj().T @ U @ V))
    s = float(np.angle(np.linalg.det(U)))
    lam[0] += s - lam.sum()          # shift by a multiple of 2 pi
    return V, lam


def line_phases(phi: np.ndarray, tol: float = 1e-10) -> tuple:
    """Split a phase table phi[c_1, .., c_m, t] into phi_0[c] (mean over t)
    and lines {l: theta_l} with phi - phi_0 = sum_l theta_l[(t + l.c) mod 3]."""
    phi = np.asarray(phi, dtype=float)
    m = phi.ndim - 1
    phi0 = phi.mean(axis=-1)
    ph = np.fft.fftn(phi - phi0[..., None]) / 3 ** (m + 1)
    w = np.exp(2j * np.pi / 3)
    lines = {}
    for k in itertools.product(range(3), repeat=m + 1):
        if abs(ph[k]) <= tol:
            continue
        if k[m] == 0:
            raise AssertionError("t-independent part left after removing the mean")
        inv = 1 if k[m] == 1 else 2
        lines.setdefault(tuple((inv * kk) % 3 for kk in k[:m]), None)
    out = {}
    for l in lines:
        th = np.zeros(3)
        for mult in (1, 2):
            k = tuple((mult * li) % 3 for li in l) + (mult,)
            th = th + np.real(ph[k] * w ** (mult * np.arange(3)))
        out[l] = th
    return phi0, out


def ccu(U: np.ndarray, controls: Sequence[int], target: int,
        values: Sequence[int] = (1, 1), k: int | None = None, *,
        tol: float = 1e-10) -> Circuit:
    """C0a.1: U on ``target`` iff the controls are at ``values`` (one or two
    controls), native gates only (single-qutrit + SUM / SUM^dag).  9 SUM-type
    gates for det U = 1, 12 otherwise (two controls); 3 for one control."""
    controls = [int(c) for c in controls]
    values = [int(v) % 3 for v in values]
    m = len(controls)
    if m not in (1, 2) or len(values) != m:
        raise ValueError("one or two controls, one value each")
    V, lam = eig_phases(U)
    phi = np.zeros((3,) * (m + 1))
    phi[tuple(values)] = lam
    phi0, thetas = line_phases(phi, tol)
    C = Circuit(k)
    if thetas:
        C.gate(V.conj().T, [target], label="V^dag")
        path = ar.shift_walk(list(thetas), m)
        done = set()
        for i, p in enumerate(path):
            if i > 0:
                prv = path[i - 1]
                j = next(jj for jj in range(m) if prv[jj] != p[jj])
                if (p[j] - prv[j]) % 3 == 1:
                    C.gate(SUM, [controls[j], target], label="SUM")
                else:
                    C.gate(SUM_DAG, [controls[j], target], label="SUM^dag")
            if p in thetas and p not in done:
                C.gate(qs.phase(thetas[p]), [target], label=f"Ph{p}")
                done.add(p)
        C.gate(V, [target], label="V")
    if np.max(np.abs(phi0 - phi0.flat[0])) > tol or abs(phi0.flat[0]) > tol:
        if m == 1:
            C.gate(qs.phase(phi0), [controls[0]], label="Ph_c")
        else:
            C.extend(bc.diagonal_2q(phi0, controls[0], controls[1], k))
    return C


def ccu_count(U: np.ndarray, m: int = 2) -> int:
    """SUM-type gate count of :func:`ccu` (0 for scalar U with det 1)."""
    from . import resources as R
    C = ccu(U, list(range(m)), m, (1,) * m, m + 1)
    return R.nearterm_counts(C)["n2"]
