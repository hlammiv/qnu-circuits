"""ANU2b: count-register layer for the nu-nubar pair diagonals of the collective
step (opt-in; nothing else in ``qnu`` imports this module).

In group (m, n) of a twirl point (:func:`qnu.antinu.nb_point_pieces`) every
(nu i, nubar j) pair gets the diagonal phase

    hc(f_i, x_i, f_j, x_j) = -ang * h_m[b(f_i), x_i, b(f_j), x_j],
    h_m = (gamma_m - delta_{b b'} / 2) * delta_{x x'} / 2   (b, b' in V, else 0),

with f the flag qutrit (level 1 -> b = 0, 2 -> b = 1, 0 -> outside V) and x the
flavor qutrit in MUB n.  With q = bal(f)^2 (1 inside V) and
delta_{b b'} = (1 + bal(f) bal(f')) / 2 inside V,

    sum_{i in nu, j in nubar} hc = sum_x [ cA * A_x Abar_x + cd * d_x dbar_x ],
    A_x = #{i in nu: f_i != 0, x_i = x},    d_x = sum_{i in nu: x_i = x} bal(f_i),
    cA = -ang (gamma_m - 1/4) / 2,          cd = +ang / 8,

and the same for nubar (Abar_x, dbar_x).  The default split NB_GAMMA =
(1/2, 1/4, 1/4) has cA = 0 for m = 1, 2, so those groups need only the d
counts.  The layer, per flavor x and per term present:

* t += g(f_i, x_i) on a temporary qutrit (g = [x_i = x] q_i for A, [x_i = x]
  bal(f_i) for d; :func:`qnu.arith.multiplexed_shift`, NT), the single-trit
  increment of the count register by t (:func:`qnu.countpair._incr`, the C6h
  increments), t -= g; over all nu registers into one count register, all
  nubar registers into another;
* the bilinear phase exp(i c v vbar) on the two balanced count registers:
  sum over trit pairs (a, b) of exp(i c 3^(a+b) bal(t_a) bal(s_b)), one
  two-qutrit diagonal each (:func:`qnu.arith_bcrs.diagonal_2q`);
* the increments in reverse.

The pair phase is then a function of the counts for any rotation angle, as in
C6h.

FT (``mode='ft'``): every piece is exact Clifford+T with measurement-based
uncompute (:mod:`qnu.ftmbu`).

* d term: g = [x = x0] f = f - f (x - x0)^2 over F_3 is cubic with one product,
  so t += g is :func:`qnu.ftmbu.shift2` (ancilla wa).
* A term: [x = x0] f^2 has an f^2 x^2 term, so first q = f^2 into a clean qutrit
  (C'(X)), then t += [x = x0] q = q - q (x - x0)^2 by :func:`qnu.ftmbu.shift2`
  on (q, x).
* t is cleared by Fourier measurement with the correction w^{-m g}
  (:func:`qnu.ftmbu.phase2`, unitary inside the correction), q by Fourier
  measurement with a Clifford correction (as :func:`qnu.countpair._square_clear`).
* increments: :func:`qnu.countpair._incr` in FT mode (the C6h FT adders).

Wires (appended after the point layout): count v (w_nu trits), count vbar
(w_nb trits), carries (max(w) - 2), temporary t, adder ancilla wa, and in FT
the square qutrit q.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from . import arith as ar
from . import arith_bcrs as bc
from . import countpair as CP
from .qutrit_sim import Circuit

__all__ = ["NbCountWires", "nb_count_wires", "n_nb_count_wires", "nb_count_layer",
           "nb_layer_target_phase", "bilinear_phase", "nb_count_layout", "nb_point_pieces_count"]


@dataclass
class NbCountWires:
    """Wires of the nu-nubar count layer (LSB first).  ``carry`` and ``wa`` have the
    names :func:`qnu.countpair._incr` reads."""
    v: list
    vb: list
    carry: list
    t: int
    wa: int
    q: int | None = None

    @property
    def all(self) -> list:
        return (list(self.v) + list(self.vb) + list(self.carry) + [self.t, self.wa]
                + ([] if self.q is None else [self.q]))


def n_nb_count_wires(n_nu: int, n_nb: int, mode: str = "nt") -> int:
    w1, w2 = CP.count_width(max(n_nu, 1)), CP.count_width(max(n_nb, 1))
    return w1 + w2 + max(max(w1, w2) - 2, 0) + 2 + (1 if mode == "ft" else 0)


def nb_count_wires(n_nu: int, n_nb: int, start: int, mode: str = "nt") -> NbCountWires:
    w1, w2 = CP.count_width(max(n_nu, 1)), CP.count_width(max(n_nb, 1))
    nc = max(max(w1, w2) - 2, 0)
    r = list(range(start, start + n_nb_count_wires(n_nu, n_nb, mode)))
    return NbCountWires(r[:w1], r[w1:w1 + w2], r[w1 + w2:w1 + w2 + nc], r[w1 + w2 + nc],
                        r[w1 + w2 + nc + 1], (r[w1 + w2 + nc + 2] if mode == "ft" else None))


def bilinear_phase(reg1: Sequence[int], reg2: Sequence[int], c: float, k: int,
                   label: str = "rot:count", tol: float = 1e-14) -> Circuit:
    """exp(i c v1 v2) on two balanced registers v = sum_a 3^a bal(t_a)."""
    C = Circuit(k)
    if abs(c) < tol:
        return C
    for a, wa_ in enumerate(reg1):
        for b, wb_ in enumerate(reg2):
            psi = np.array([[c * 3 ** (a + b) * ar.bal(x) * ar.bal(y) for y in range(3)]
                            for x in range(3)])
            D = bc.diagonal_2q(psi, wa_, wb_, k)
            for op in D.ops:
                if len(op.targets) == 1 and op.kind == "gate" and not op.controls:
                    op.label = label
                C.ops.append(op)
    return C


def _temp(f: int, x: int, t: int, x0: int, term: str, k: int) -> Circuit:
    """t += g(f, x): A: [x = x0] f^2; d: [x = x0] f (levels mod 3)."""
    if term == "A":
        g = (lambda ff, xx: (ff * ff) % 3 if xx == x0 else 0)
    else:
        g = (lambda ff, xx: ff % 3 if xx == x0 else 0)
    return ar.multiplexed_shift(g, [f, x], t, k, native=True, label=f"Tg{term}")


def _temp_ft(f: int, x: int, cw: NbCountWires, x0: int, term: str, k: int) -> tuple:
    """(compute, clear) of t = g(f, x) in exact Clifford+T (module docstring, FT)."""
    from . import ftmbu as FM
    g = (lambda a, b: (a - a * (b - x0) ** 2) % 3)          # [b = x0] a over F_3
    if term == "d":
        src = f
        pre, post = Circuit(k), Circuit(k)
    else:
        src = cw.q
        pre = bc.cprime_x_p9(f, cw.q, k)                    # q = f^2
        post = FM.mbu_clear(cw.q, lambda mm: Circuit(k).gate(
            FM._wdiag(lambda v: -mm * v * v), [f], label="fix:mbu"), k)
    comp = Circuit(k)
    comp.extend(pre)
    comp.extend(FM.shift2(g, src, x, cw.t, k, w=cw.wa, mbu=True))
    clr = FM.mbu_clear(cw.t, lambda mm: FM.phase2(g, src, x, -mm, k, w=cw.wa, mbu=False), k)
    clr.extend(post)
    return comp, clr


def _count_into(C: Circuit, fw, xw, reg, cw: NbCountWires, x0: int, term: str, k: int,
                inverse: bool = False, mode: str = "nt") -> None:
    order = list(range(len(fw)))
    if inverse:
        order = order[::-1]
    for j in order:
        n = CP.count_width(j + 1)
        if mode == "ft":
            comp, clr = _temp_ft(fw[j], xw[j], cw, x0, term, k)
        else:
            comp = _temp(fw[j], xw[j], cw.t, x0, term, k)
            clr = comp.inverse()
        C.extend(comp)
        C.extend(CP._incr(cw.t, reg, cw, n, mode, k, inverse=inverse))
        C.extend(clr)


def nb_count_layer(fw_nu, xw_nu, fw_nb, xw_nb, m: int, angle: float, k: int,
                   cw: NbCountWires, mode: str = "nt", gamma=None) -> Circuit:
    """exp(i sum_{i in nu, j in nubar} hc) on the flag / flavor wires through count
    registers (module docstring); ``angle`` = dt (-4 mu) weight as in
    :func:`qnu.antinu.nb_point_pieces` (hc = -angle h_m)."""
    from . import antinu as AN
    if mode not in ("nt", "ft"):
        raise ValueError(mode)
    if mode == "ft" and cw.q is None:
        raise ValueError("FT needs nb_count_wires(..., mode='ft') (square qutrit q)")
    gamma = AN.NB_GAMMA if gamma is None else gamma
    C = Circuit(k)
    if not fw_nu or not fw_nb:
        return C
    cA = -angle * (gamma[m] - 0.25) / 2.0
    cd = angle / 8.0
    w1, w2 = CP.count_width(len(fw_nu)), CP.count_width(len(fw_nb))
    for x0 in range(3):
        for term, c in (("A", cA), ("d", cd)):
            if abs(c) < 1e-15:
                continue
            _count_into(C, fw_nu, xw_nu, cw.v, cw, x0, term, k, mode=mode)
            _count_into(C, fw_nb, xw_nb, cw.vb, cw, x0, term, k, mode=mode)
            C.extend(bilinear_phase(cw.v[:w1], cw.vb[:w2], c, k))
            _count_into(C, fw_nb, xw_nb, cw.vb, cw, x0, term, k, inverse=True, mode=mode)
            _count_into(C, fw_nu, xw_nu, cw.v, cw, x0, term, k, inverse=True, mode=mode)
    return C


def nb_layer_target_phase(flags: np.ndarray, flavors: np.ndarray, n_nu: int, m: int,
                          angle: float, gamma=None) -> np.ndarray:
    """Reference: sum over (nu, nubar) pairs of hc for rows of flag / flavor levels (n, N)."""
    from . import antinu as AN
    gamma = AN.NB_GAMMA if gamma is None else gamma
    h = AN.nb_group_phase(m, gamma)
    lab = AN._FLAG_TO_LAB
    flags, flavors = np.asarray(flags), np.asarray(flavors)
    N = flags.shape[1]
    out = np.zeros(len(flags))
    for i in range(n_nu):
        for j in range(n_nu, N):
            out += -angle * h[lab[flags[:, i]], flavors[:, i], lab[flags[:, j]], flavors[:, j]]
    return out


def nb_count_layout(L0, n_nu: int, n_nb: int, mode: str = "nt") -> tuple:
    """(layout with the count wires appended and registered as clean ancillas, so
    :func:`qnu.twirl.decode_rows` counts them as leak if dirty; NbCountWires)."""
    cw = nb_count_wires(n_nu, n_nb, L0.k, mode)
    L = dataclasses.replace(L0, k=L0.k + n_nb_count_wires(n_nu, n_nb, mode),
                            anc=list(L0.anc) + [cw.all])
    return L, cw


def nb_point_pieces_count(tw, params, dt: float, n_nu: int, n_nb: int, mode: str = "nt", *,
                          Wd=None, gamma=None) -> tuple:
    """:func:`qnu.antinu.nb_point_pieces` with every pair diagonal piece D{m}{n}
    replaced by :func:`nb_count_layer` (same operator).  Returns (pieces, layout, WData,
    NbCountWires)."""
    from . import antinu as AN
    gamma = AN.NB_GAMMA if gamma is None else gamma
    pieces, L0, Wd = AN.nb_point_pieces(tw, params, dt, n_nu, n_nb, mode, Wd=Wd, gamma=gamma)
    L, cw = nb_count_layout(L0, n_nu, n_nb, mode)
    N = n_nu + n_nb
    fw = [L0.flag_wires(r)[1] for r in range(N)]
    xw = [L0.regs[r][0] for r in range(N)]
    ang = dt * (-4.0) * params.mu * tw.weight
    out = []
    for name, P in pieces:
        if name.startswith("D") and len(name) == 3 and name[1:].isdigit():
            m = int(name[1])
            P = nb_count_layer(fw[:n_nu], xw[:n_nu], fw[n_nu:], xw[n_nu:], m, ang, L.k, cw,
                               mode, gamma)
        out.append((name, P))
    return out, L, Wd, cw
