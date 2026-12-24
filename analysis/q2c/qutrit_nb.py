"""Q2c: a qutrit nu-nubar pair diagonal that uses the flavor structure.

The pair table of group (m, n) in its own basis is h[b, x, b', x'] = c_m(b, b') delta_{x x'}
(qnu.antinu.nb_group_phase).  qnu.antinu.pair_diag_4q walks every Fourier line of the
generic 4-qutrit table.  Here a SUM^dag first sets x' <- x' - x (Clifford), so the table
depends on (b, b', d = x' - x) only; the 3-qutrit table is walked by the same
pair_diag_4q (with the x wire carrying no lines), its one-body part on (b', d) is applied
inside the SUM sandwich, and the one on b is merged over pairs as before.
"""
from __future__ import annotations

import numpy as np

from qnu import antinu as AN
from qnu import twirl as TW
from qnu.qutrit_sim import Circuit, SUM, SUM_DAG


def pair_diag_sum(phi4, wires, k):
    """exp(i phi4[b, x, b', x']) for a table of the form c(b, b') f(x' - x); returns
    (Circuit, one_i) with one_i a (3, 3) table on (b, x) still to be applied."""
    phi4 = np.asarray(phi4, float).reshape(3, 3, 3, 3)
    t = np.zeros((3, 3, 3, 3))
    for x in range(3):
        for d in range(3):
            t[:, x, :, d] = phi4[:, x, :, (x + d) % 3]
    if np.abs(t - t[:, :1, :, :]).max() > 1e-12:
        raise ValueError("table is not of the form c(b, b') f(x' - x)")
    bi, xi, bj, xj = (int(w) for w in wires)
    C = Circuit(k)
    C.gate(SUM_DAG, [xi, xj], label="clif:sum")
    P, oi, oj = AN.pair_diag_4q(t, wires, k)
    C.extend(P)
    if np.abs(oj).max() > 1e-15:
        C.extend(AN._onebody_2q(oj, bj, xj, k))
    C.gate(SUM, [xi, xj], label="clif:sum")
    return C, oi


def nb_point_pieces_sum(tw, params, dt, n_nu, n_nb, mode="ft", *, Wd=None):
    """qnu.antinu.nb_point_pieces with every pair diagonal replaced by pair_diag_sum."""
    pieces, L, Wd = AN.nb_point_pieces(tw, params, dt, n_nu, n_nb, mode, Wd=Wd)
    N = n_nu + n_nb
    k = L.k
    fw = [L.flag_wires(r)[1] for r in range(N)]
    xw = [L.regs[r][0] for r in range(N)]
    ang = dt * (-4.0) * params.mu * tw.weight
    lab = AN._FLAG_TO_LAB
    out = []
    for name, C in pieces:
        if name.startswith("D") and len(name) == 3:
            m = int(name[1])
            h = AN.nb_group_phase(m)
            hc = -ang * h[lab[:, None, None, None], np.arange(3)[None, :, None, None],
                          lab[None, None, :, None], np.arange(3)[None, None, None, :]]
            C = Circuit(k)
            one = [np.zeros((3, 3)) for _ in range(N)]
            for i in range(n_nu):
                for j in range(n_nu, N):
                    P, oi = pair_diag_sum(hc, [fw[i], xw[i], fw[j], xw[j]], k)
                    C.extend(P)
                    one[i] += oi
            for r in range(N):
                if np.abs(one[r]).max() > 1e-15:
                    C.extend(AN._onebody_2q(one[r], fw[r], xw[r], k))
        out.append((name, C))
    return out, L, Wd


# ----------------------------------------------------------------------------
# structured pair diagonal: one exact indicator and one diagonal per (pair, group)
# ----------------------------------------------------------------------------
def pair_diag_ind(cvals, fi, xi, fj, xj, q, t, w, k):
    """exp(i cvals[u]) on [x_i = x_j], u = f_i f_j mod 3 (flag levels 1, 2 = the two
    group columns, 0 = outside V; same column <=> u = 1, different <=> u = 2):
      x_j -= x_i (SUM^dag);  q = f_i f_j (shift2, quadratic: Clifford + T);
      t = q (1 - d^2) (shift2, cubic, ancilla w);  diag(1, e^{i c1}, e^{i c2}) on t;
      clear t, q by measurement (Clifford/3-T phase corrections);  x_j += x_i.
    Exact for every input (the table is c(u) [d = 0] with c(0) = 0)."""
    from qnu import ftmbu as FM
    fq = (lambda a, b: a * b % 3)
    ft = (lambda a, b: (a - a * b * b) % 3)
    C = Circuit(k)
    C.gate(SUM_DAG, [xi, xj], label="clif:sum")
    C.extend(FM.shift2(fq, fi, fj, q, k, mbu=True))
    C.extend(FM.shift2(ft, q, xj, t, k, w=w, mbu=True))
    C.gate(np.diag(np.exp(1j * np.array([0.0, cvals[1], cvals[2]]))), [t], label="rot:pairind")
    C.extend(FM.mbu_clear(t, lambda mm: FM.phase2(ft, q, xj, -mm, k, w=w, mbu=False), k))
    C.extend(FM.mbu_clear(q, lambda mm: FM.phase2(fq, fi, fj, -mm, k, mbu=False), k))
    C.gate(SUM, [xi, xj], label="clif:sum")
    return C


def nb_point_pieces_ind(tw, params, dt, n_nu, n_nb, mode="ft", *, Wd=None):
    """qnu.antinu.nb_point_pieces with every pair diagonal replaced by pair_diag_ind
    (3 extra clean qutrits q, t, w at the end).  Returns (pieces, layout, Wd)."""
    import dataclasses
    if mode != "ft":
        raise ValueError("FT only")
    pieces, L, Wd = AN.nb_point_pieces(tw, params, dt, n_nu, n_nb, mode, Wd=Wd)
    N = n_nu + n_nb
    k0 = L.k
    k = k0 + 3
    q, t, w = k0, k0 + 1, k0 + 2
    fw = [L.flag_wires(r)[1] for r in range(N)]
    xw = [L.regs[r][0] for r in range(N)]
    ang = dt * (-4.0) * params.mu * tw.weight
    out = []
    for name, C in pieces:
        if name.startswith("D") and len(name) == 3:
            m = int(name[1])
            g = AN.NB_GAMMA[m]
            # flag level 1 <-> column b = 0, level 2 <-> b = 1 (qnu.antinu._FLAG_TO_LAB)
            cv = (0.0, -ang * 0.5 * (g - 0.5), -ang * 0.5 * g)
            C = Circuit(k)
            for i in range(n_nu):
                for j in range(n_nu, N):
                    C.extend(pair_diag_ind(cv, fw[i], xw[i], fw[j], xw[j], q, t, w, k))
        else:
            C = Circuit(k, list(C.ops))
        out.append((name, C))
    return out, dataclasses.replace(L, k=k), Wd
