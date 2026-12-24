"""Cheaper balanced-ternary compressor cells (built from counter_search forms).

A carry f(x_1..x_k) of k balanced digits is written f = Q(w_1..w_p, x) with
w_i = u_i(x)^2 and Q quadratic over F_3 (counter_search.py).  Circuit, all exact:
  compute:   w_i += u_i^2          (u_i put on one wire by SUMs, one C'(X): 3 T each)
             t += Q(w, x)          (quadratic part diagonalized over F_3, one
                                    C'(X)^{+-1} per square: 3 T each; linear by SUM,
                                    constant by X)
             sum digit: x_k += x_1 + ... + x_{k-1}   (SUM, Clifford)
  uncompute: x_k -= ..., then t cleared by Fourier measurement with correction
             w^{-m Q(w, x)} (Clifford: quadratic phase), then each w_i cleared by
             Fourier measurement with correction w^{-m u_i^2} (Clifford).
The w_i stay alive between compute and uncompute (p extra qutrits per cell), so the
uncompute costs 0 T.  3:2 cell: 12 T (two half carries with recomputed w: 24 T).
"""
from __future__ import annotations

import itertools

import numpy as np

import counter_search as CS

from qnu import arith_bcrs as bc
from qnu import ftmbu as FM
from qnu.qutrit_sim import Circuit, SUM, SUM_DAG, X_PLUS, X12


# ----------------------------------------------------------------------------
# forms
# ----------------------------------------------------------------------------
def carry_values(k):
    P = CS.points(k)
    t = CS.BAL[P].sum(1)
    return P, np.round(t / 3).astype(int) % 3


# u_i found by counter_search.py (parts/counter_search.json, parts/carry4_p3.json)
HINTS = {(2, 1): [[1, 2]], (3, 2): [[0, 1, 2], [1, 2, 2]],
         (4, 3): [[0, 0, 1, 2], [0, 1, 2, 2], [1, 2, 2, 2]]}


def _solve_us(f, P, us, rng):
    k = P.shape[1]
    W = [((P @ np.array(u)) % 3) ** 2 % 3 for u in us]
    V = [P[:, j] for j in range(k)] + W
    n = len(V)
    mons = CS.monomials(n)
    A = np.array([np.prod([V[i] for i in mo], axis=0) if mo else np.ones(len(P), int)
                  for mo in mons]).T % 3
    x0, ker = CS.solve3(A, f % 3)
    if x0 is None:
        return None
    r, c = CS.best_rank(x0, ker, mons, n, rng)
    return dict(p=len(us), rank=r, u=[list(u) for u in us], c=list(c))


def find_form(k, p, seed=0):
    """Least-rank form with exactly p squares for the k-digit carry (or None);
    the u_i from HINTS if known, else searched."""
    P, f = carry_values(k)
    rng = np.random.default_rng(seed)
    if (k, p) in HINTS:
        r = _solve_us(f, P, HINTS[(k, p)], rng)
    else:
        r = CS.search(f, P, p, rng, pmin=p)
        r = r[0] if r else None
    if not r:
        return None
    n = k + p
    mons = CS.monomials(n)
    c = np.array(r["c"], int) % 3
    M = np.zeros((n, n), int)
    lin = np.zeros(n, int)
    c0 = 0
    for cf, mo in zip(c, mons):
        if not cf:
            continue
        if len(mo) == 0:
            c0 = (c0 + cf) % 3
        elif len(mo) == 1:
            lin[mo[0]] = (lin[mo[0]] + cf) % 3
        elif mo[0] == mo[1]:
            M[mo[0], mo[0]] = (M[mo[0], mo[0]] + cf) % 3
        else:
            i, j = mo
            M[i, j] = (M[i, j] + 2 * cf) % 3
            M[j, i] = (M[j, i] + 2 * cf) % 3
    sq = diag_quad(M)
    form = dict(k=k, p=p, u=[np.array(u, int) for u in r["u"]], sq=sq, lin=lin, c0=c0,
                T=3 * (p + len(sq)))
    check_form(form)
    return form


def diag_quad(M):
    """v^T M v = sum d (l . v)^2 over F_3 (Lagrange); returns [(d, l)]."""
    M = np.array(M, int) % 3
    n = len(M)
    out = []
    while M.any():
        a = None
        for i in range(n):
            if M[i, i]:
                a = np.eye(n, dtype=int)[i]
                break
        if a is None:
            i, j = next((i, j) for i in range(n) for j in range(n) if M[i, j])
            a = np.zeros(n, int)
            a[i] = a[j] = 1
        q = int(a @ M @ a) % 3
        l = (M @ a) % 3
        d = q                                           # q^{-1} = q over F_3
        M = (M - d * np.outer(l, l)) % 3
        out.append((d, l))
    return out


def eval_form(form, x):
    x = np.asarray(x, int)
    w = [int(u @ x) % 3 for u in form["u"]]
    w = [v * v % 3 for v in w]
    v = np.concatenate([x, np.array(w, int)])
    val = form["c0"] + int(form["lin"] @ v)
    for d, l in form["sq"]:
        val += d * int(l @ v) ** 2
    return val % 3


def check_form(form):
    P, f = carry_values(form["k"])
    for x, fx in zip(P, f):
        if eval_form(form, x) != fx:
            raise AssertionError("form does not reproduce the carry")


# ----------------------------------------------------------------------------
# circuits
# ----------------------------------------------------------------------------
def _put(l, wires, k):
    """Circuit putting l . v on one wire (returns (circuit, wire))."""
    l = np.asarray(l, int) % 3
    j = int(np.nonzero(l)[0][0])
    C = Circuit(k)
    if l[j] == 2:
        C.gate(X12, [wires[j]], label="X12")
    for i, cf in enumerate(l):
        if i != j and cf:
            C.gate(SUM if cf == 1 else SUM_DAG, [wires[i], wires[j]],
                   label="SUM" if cf == 1 else "SUM^dag")
    return C, wires[j]


def _shift_Q(C, form, v, t, k, sign=1):
    """t += sign Q(v)."""
    for d, l in form["sq"]:
        F, j = _put(l, v, k)
        C.extend(F)
        C.extend(bc.cprime_x_p9(j, t, k, inverse=((sign * d) % 3 == 2)))
        C.extend(F.inverse())
    for i, cf in enumerate(form["lin"]):
        cf = (sign * cf) % 3
        if cf:
            C.gate(SUM if cf == 1 else SUM_DAG, [v[i], t], label="SUM" if cf == 1 else "SUM^dag")
    c0 = (sign * form["c0"]) % 3
    if c0:
        C.gate(np.linalg.matrix_power(X_PLUS, c0), [t], label="X")


def _phase_Q(form, v, c, k):
    """w^{c Q(v)} (Clifford)."""
    C = Circuit(k)
    c %= 3
    if not c:
        return C
    for d, l in form["sq"]:
        F, j = _put(l, v, k)
        C.extend(F)
        C.gate(FM._wdiag(lambda y, s=(c * d) % 3: s * y * y), [j], label="fix:Q")
        C.extend(F.inverse())
    for i, cf in enumerate(form["lin"]):
        if (c * cf) % 3:
            C.gate(FM._wdiag(lambda y, s=(c * cf) % 3: s * y), [v[i]], label="fix:lin")
    return C


def cell_compute(C, form, xs, t, ws, k):
    """Carry of the digits xs into the clean t, kept squares in the clean ws; the
    sum digit is left on xs[-1]."""
    for u, w in zip(form["u"], ws):
        F, j = _put(u, xs, k)
        C.extend(F)
        C.extend(bc.cprime_x_p9(j, w, k))
        C.extend(F.inverse())
    _shift_Q(C, form, list(xs) + list(ws), t, k)
    for x in xs[:-1]:
        C.gate(SUM, [x, xs[-1]], label="SUM")


def cell_uncompute(C, form, xs, t, ws, k):
    for x in reversed(xs[:-1]):
        C.gate(SUM_DAG, [x, xs[-1]], label="SUM^dag")
    v = list(xs) + list(ws)
    C.extend(FM.mbu_clear(t, lambda m: _phase_Q(form, v, -m, k), k))
    for u, w in reversed(list(zip(form["u"], ws))):
        def corr(m, u=u):
            D = Circuit(k)
            F, j = _put(u, xs, k)
            D.extend(F)
            D.gate(FM._wdiag(lambda y: -m * y * y), [j], label="fix:mbu")
            D.extend(F.inverse())
            return D
        C.extend(FM.mbu_clear(w, corr, k))
