"""Q2c: qubit-native nu-nubar point (the three-flavor annihilation term).

Register (nu or nubar): binary momentum code (qubit_w.py; s = qubit 0), two flavor
qubits (mass-basis index 0, 1, 2; code 3 unused), a flag qubit a_r.  The point is the
qutrit nu-nubar point (qnu.antinu.nb_point_pieces) on these registers:
  W^dag, flags, for each momentum group m: U_m^dag on s, for each flavor group g:
  flavor frame V_g^dag (nubar: conj), the pair diagonals for every (nu i, nubar j),
  V_g, then U_m; flags^dag, W, T^dag.
Two flavor-group sets (both give F_nunubar = (1 + 3|Phi><Phi|)/2 summed over groups):
  * 'mub': the 4 qutrit MUBs (as the qutrit circuit, 12 groups per point).  On qubits each
    merged frame is a generic unitary on the 3 used codes: two-level (Givens) factors,
    each a singly controlled 2 x 2 (A CX B CX C, Nielsen-Chuang 4.3), plus a diagonal.
    The MUB entries 1/sqrt3 and e^{2 pi i/3} are not in Z[1/sqrt2, i], so these frames
    are synthesized rotations.  Checked against qnu.antinu.nb_point_apply.
  * 'c2': 7 flavor groups, exact Clifford+T on qubits:
        1 + 3|Phi><Phi| = sum_x (1 + delta) |x><x| (x) |x><x|
                        + sum_{a<b} 1/2 (X_ab (x) X_ab - Y_ab (x) Y_ab)
    (X_ab, Y_ab: Pauli X, Y on the two-level space {a, b}).  Group (a, b, X): basis
    (|a> +- |b>)/sqrt2, |c>; group (a, b, Y): (|a> +- i|b>)/sqrt2, |c>.  In each group
    the flavor table is e(x, x') = 1/2 sigma(x) sigma(x') (sigma = +-1 on the two
    two-level states, 0 on |c>); group 0 has e = 1 + delta.  21 groups per point.  The
    frame is a code permutation (CNOTs) and a controlled H (Y: then a controlled S).
    Checked against its own exact group exponentials, and the 7-group sum against
    1 + 3|Phi><Phi|.
Pair diagonal (pairwise) of group (m, g): -ang (gamma_m - delta_{s s'} / 2) / 2 *
e_g(x, x') * a_i a_j; built from temporary ANDs (a_i a_j and the flavor predicate)
and one small diagonal on (AND, s_i, s_j [, parity bits]).
"""
from __future__ import annotations

import collections
import itertools
import math

import numpy as np

import qubit_w as QW
import qubit_step as QS

GAMMA = (0.5, 0.25, 0.25)
SQ = math.sqrt(0.5)


# ----------------------------------------------------------------------------
# flavor frames
# ----------------------------------------------------------------------------
def _zyz(u):
    """u = e^{i ph} Rz(al) Ry(th) Rz(be) (Rz(t) = diag(e^{-it/2}, e^{it/2}))."""
    ph = np.angle(np.linalg.det(u)) / 2
    v = u * np.exp(-1j * ph)
    a, b = v[0, 0], v[1, 0]
    th = 2 * math.atan2(abs(b), abs(a))
    if abs(a) < 1e-12:
        apb, amb = 0.0, 2 * np.angle(b)
    elif abs(b) < 1e-12:
        apb, amb = -2 * np.angle(a), 0.0
    else:
        apb, amb = -2 * np.angle(a), 2 * np.angle(b)
    al, be = (apb + amb) / 2, (apb - amb) / 2
    return ph, al, th, be


def ctrl_u(u, c, cv, t):
    """Controlled-u (control c at value cv), N&C Cor. 4.2 form; gates in time order."""
    ph, al, th, be = _zyz(u)
    G = []
    if cv == 0:
        G.append(("x", c))
    C = [("rz", t, (be - al) / 2)]
    B = [("rz", t, -(al + be) / 2), ("ry", t, -th / 2)]
    A = [("ry", t, th / 2), ("rz", t, al)]
    G += C + [("cx", c, t)] + B + [("cx", c, t)] + A
    G.append(("rz", c, ph))                      # diag(1, e^{i ph}) on c, global phase dropped
    if cv == 0:
        G.append(("x", c))
    return [g for g in G if not (g[0] in ("rz", "ry") and abs(math.remainder(g[2], 4 * math.pi)) < 1e-13)]


def embed3(U3, q0, q1):
    """A 3 x 3 unitary on codes 0, 1, 2 of qubits (q0 = bit 0, q1 = bit 1); code 3 fixed.
    Two-level elimination G3 G2 G1 U = D, so U = G1^dag G2^dag G3^dag D."""
    U = np.array(U3, complex)
    facs = []
    for (p, q), col in (((0, 1), 0), ((0, 2), 0), ((1, 2), 1)):
        x, y = U[p, col], U[q, col]
        r = math.hypot(abs(x), abs(y))
        if abs(y) < 1e-13:
            continue
        G = np.array([[np.conj(x), np.conj(y)], [-y, x]]) / r
        Gf = np.eye(3, dtype=complex)
        Gf[np.ix_([p, q], [p, q])] = G
        U = Gf @ U
        facs.append(((p, q), G))
    d = np.diag(U)
    gates = QS.diag_gates([q0, q1], np.concatenate([np.angle(d), [0.0]]), free=[3])[0]
    # time order: D first, then G3^dag, G2^dag, G1^dag
    for (p, q), G in reversed(facs):
        u = G.conj().T
        if (p, q) == (0, 1):
            gates += ctrl_u(u, q1, 0, q0)
        elif (p, q) == (0, 2):
            gates += ctrl_u(u, q0, 0, q1)
        else:                                     # codes 1 (01), 2 (10): CX q0 -> q1 maps 1 -> 3
            X = np.array([[0, 1], [1, 0]])
            gates += [("cx", q0, q1)] + ctrl_u(X @ u @ X, q1, 1, q0) + [("cx", q0, q1)]
    return gates


def mubs():
    w = np.exp(2j * np.pi / 3)
    out = [np.eye(3, dtype=complex)]
    for a in range(3):
        out.append(np.array([[w ** ((a * j * j + x * j) % 3) for x in range(3)] for j in range(3)])
                   / math.sqrt(3))
    return out


# 'c2' groups: (pair (a, b), kind) ; group 0 = computational
C2_GROUPS = [None] + [((a, b), kd) for (a, b) in ((0, 1), (0, 2), (1, 2)) for kd in ("X", "Y")]


def c2_matrix(grp, conj=False):
    """3 x 3 frame V_g: column 0 = first two-level state (sigma = +1), column 1 = second
    (sigma = -1), column 2 = the third code; group 0: identity."""
    if grp is None:
        return np.eye(3, dtype=complex)
    (a, b), kd = grp
    c = 3 - a - b
    ph = 1.0 if kd == "X" else 1j
    V = np.zeros((3, 3), complex)
    V[a, 0], V[b, 0] = SQ, SQ * ph
    V[a, 1], V[b, 1] = SQ, -SQ * ph
    V[c, 2] = 1.0
    return V.conj() if conj else V


def c2_frame_gates(grp, q0, q1, conj=False):
    """Gates of V_g^dag (labels <- physical): code permutation a -> 0, b -> 1, c -> 2
    (CNOT / X words), then the inverse two-level basis on codes (0, 1) controlled on
    bit 1 = 0.  Exact Clifford+T."""
    if grp is None:
        return []
    (a, b), kd = grp
    G = []
    if (a, b) == (0, 2):                         # swap codes 1 <-> 2: SWAP bits
        G += [("cx", q0, q1), ("cx", q1, q0), ("cx", q0, q1)]
    elif (a, b) == (1, 2):                       # S01 then S12
        G += [("x", q1), ("cx", q1, q0), ("x", q1)]
        G += [("cx", q0, q1), ("cx", q1, q0), ("cx", q0, q1)]
    # two-level basis B2 on codes 0, 1 (bit 0), cols (|0> +- ph|1>)/sqrt2 ; apply B2^dag
    ph = 1.0 if kd == "X" else (1j if not conj else -1j)
    B2 = SQ * np.array([[1, 1], [ph, -ph]])
    G += [("cu", q1, 0, q0, B2.conj().T)]
    return G


# ----------------------------------------------------------------------------
# point
# ----------------------------------------------------------------------------
class NbLayout:
    def __init__(self, n, n_nu, n_nb):
        self.n, self.N, self.n_nu = n, n_nu + n_nb, n_nu
        N = self.N
        self.mom = [list(range(r * n, (r + 1) * n)) for r in range(N)]
        q = N * n
        self.fl = [[q + 2 * r, q + 2 * r + 1] for r in range(N)]
        q += 2 * N
        self.flag = list(range(q, q + N))
        q += N
        self.scr = list(range(q, q + max(n - 3, 0)))
        q += len(self.scr)
        self.pa = list(range(q, q + 3))           # pair temporaries: a_i a_j, flavor test, product
        q += 3
        self.k = q


def _cu_expand(gates):
    out = []
    for g in gates:
        if g[0] == "cu":
            out += ctrl_u(g[4], g[1], g[2], g[3])
        else:
            out.append(g)
    return out


def pair_gates(L, i, j, m, grp, ang, groupset):
    """Pair diagonal of group (m, g) on (nu i, nubar j)."""
    ai, aj = L.flag[i], L.flag[j]
    si, sj = L.mom[i][0], L.mom[j][0]
    xi, xj = L.fl[i], L.fl[j]
    p_and, p_f, p_g = L.pa
    gm = GAMMA[m]

    def coef(ss):
        return -ang * (gm - 0.5 * ss) / 2

    G = [("and", ai, aj, p_and, 1, 1)]
    if groupset == "mub" or grp is None:
        # flavor equality: x_j ^= x_i, test x_j == 0
        pre = [("cx", xi[0], xj[0]), ("cx", xi[1], xj[1]), ("and", xj[0], xj[1], p_f, 0, 0),
               ("and", p_and, p_f, p_g, 1, 1)]
        ph = np.zeros(8)
        for x in range(8):
            gg, ssi, ssj = x & 1, (x >> 1) & 1, (x >> 2) & 1
            ph[x] = coef(ssi == ssj) * gg
        body = QS.diag_gates([p_g, si, sj], ph)[0]
        G += pre + body + QS.inverse(pre)
        if grp is None and groupset == "c2":      # group 0 also has the "1" part: e = 1 + delta
            ph = np.zeros(8)
            for x in range(8):
                gg, ssi, ssj = x & 1, (x >> 1) & 1, (x >> 2) & 1
                ph[x] = coef(ssi == ssj) * gg
            G += QS.diag_gates([p_and, si, sj], ph)[0]
        G += [("unand", ai, aj, p_and, 1, 1)]
        return G
    # c2 two-level group: labels after the frame: in-subspace iff bit1 = 0, sigma = (-1)^bit0
    pre = [("and", xi[1], xj[1], p_f, 0, 0), ("and", p_and, p_f, p_g, 1, 1)]
    ph = np.zeros(32)
    for x in range(32):
        gg, ssi, ssj, bi, bj = x & 1, (x >> 1) & 1, (x >> 2) & 1, (x >> 3) & 1, (x >> 4) & 1
        ph[x] = coef(ssi == ssj) * gg * 0.5 * (-1) ** (bi ^ bj)
    body = QS.diag_gates([p_g, si, sj, xi[0], xj[0]], ph)[0]
    G += pre + body + QS.inverse(pre) + [("unand", ai, aj, p_and, 1, 1)]
    return G


def nb_point_gates(tw, Wq, L, ang, groupset="mub", _pairs=True):
    enc = Wq["enc"]
    n = enc["n"]
    N, nn = L.N, L.n_nu
    pieces = []
    Wr = [QS.remap(Wq["gates"], {q: L.mom[r][q] for q in range(n)}) for r in range(N)]
    pieces.append(("W^dag", sum((QS.inverse(x) for x in Wr), [])))
    F = [QS.flag_gates(L, r) for r in range(N)]
    pieces.append(("flags", sum(F, [])))
    if groupset == "mub":
        B = mubs()
        nflav = 4
    else:
        nflav = len(C2_GROUPS)
    prev_fl = [np.eye(3, dtype=complex) for _ in range(N)]     # mub: pending frame to merge
    for m in range(3):
        Un = QS.ug2(m)
        Ub = Un.conj()
        pieces.append((f"U{m}^dag", [("u", L.mom[r][0], (Un if r < nn else Ub).conj().T, "U")
                                     for r in range(N)]))
        for f in range(nflav):
            fr = []
            for r in range(N):
                cj = r >= nn
                if groupset == "mub":
                    Bf = B[f].conj() if cj else B[f]
                    M3 = Bf.conj().T @ prev_fl[r]
                    if np.abs(M3 - np.eye(3)).max() > 1e-12:
                        fr += embed3(M3, *L.fl[r])
                    prev_fl[r] = Bf
                else:
                    fr += _cu_expand(c2_frame_gates(C2_GROUPS[f], *L.fl[r], conj=cj))
            pieces.append((f"V{m}{f}^dag", fr))
            D = []
            for i in range(nn if _pairs else 0):
                for j in range(nn, N):
                    D += pair_gates(L, i, j, m, None if groupset == "mub" else C2_GROUPS[f],
                                    ang, groupset)
            pieces.append((f"D{m}{f}", D))
            if groupset == "c2":
                pieces.append((f"V{m}{f}", QS.inverse(sum((_cu_expand(c2_frame_gates(
                    C2_GROUPS[f], *L.fl[r], conj=r >= nn)) for r in range(N)), []))))
        pieces.append((f"U{m}", [("u", L.mom[r][0], Un if r < nn else Ub, "U") for r in range(N)]))
    if groupset == "mub":
        fin = []
        for r in range(N):
            if np.abs(prev_fl[r] - np.eye(3)).max() > 1e-12:
                fin += embed3(prev_fl[r], *L.fl[r])
        pieces.append(("V_end", fin))
    pieces.append(("flags^dag", sum((QS.inverse(f) for f in reversed(F)), [])))
    pieces.append(("W", sum(Wr, [])))
    pieces.append(("T^dag", sum((QS.T_gates(tw, enc, L, r) for r in range(N)), [])))
    return pieces


# ----------------------------------------------------------------------------
# exact targets
# ----------------------------------------------------------------------------
def c2_flavor_sum():
    """sum over the 7 groups of e_g(x, x') P_x (x) conj P_x' (9 x 9); should be 1 + 3 Phi Phi."""
    E = np.zeros((9, 9), complex)
    for grp in C2_GROUPS:
        V = c2_matrix(grp)
        for x in range(3):
            for xp in range(3):
                e = c2_table(grp)[x, xp]
                if e == 0:
                    continue
                P1 = np.outer(V[:, x], V[:, x].conj())
                P2 = np.outer(V[:, xp], V[:, xp].conj()).conj()
                E += e * np.kron(P1, P2)
    return E


def c2_table(grp):
    if grp is None:
        return np.ones((3, 3)) + np.eye(3)
    sg = np.array([1.0, -1.0, 0.0])
    return 0.5 * np.outer(sg, sg)


def c2_point_apply(tw, dt, mu, n_nu, n_nb, psi):
    """Exact product of the 21 'c2' group exponentials of point k = 0 (real frame), then
    T_1^dag, on ((3M)^N, batch) product states (index flavor * M + mode)."""
    import qnu.twirl as TW
    M = tw.M
    n_sp = 3 * M
    N = n_nu + n_nb
    psi = np.asarray(psi, complex)
    batch = psi.shape[1:]
    T = psi.reshape((n_sp,) * N + batch)
    ang = dt * (-4.0) * mu * tw.weight
    nus, nbs = list(range(n_nu)), list(range(n_nu, N))
    s = np.arange(n_sp)
    xx, cc = s // M, s % M
    bb = np.where(cc < 2, cc, 2)
    for m in range(3):
        Rn = TW._complete(tw.columns(0, m, "real"))
        Rb = TW._complete(tw.columns(0, m, "real").conj())
        for grp in C2_GROUPS:
            Vn, Vb = c2_matrix(grp), c2_matrix(grp, conj=True)
            An, Ab = np.kron(Vn, Rn), np.kron(Vb, Rb)
            e = c2_table(grp)
            hb = np.zeros((3, 3))
            hb[:2, :2] = [[GAMMA[m] - 0.5, GAMMA[m]], [GAMMA[m], GAMMA[m] - 0.5]]
            Phi = 0.5 * hb[bb[:, None], bb[None, :]] * e[xx[:, None], xx[None, :]]
            E = np.zeros((n_sp,) * N)
            for i in nus:
                for j in nbs:
                    shp = [1] * N
                    shp[i], shp[j] = n_sp, n_sp
                    E = E + Phi.reshape(shp)
            from qnu.antinu import _apply_axes
            T = _apply_axes(T, An.conj().T, nus)
            T = _apply_axes(T, Ab.conj().T, nbs)
            T = T * np.exp(-1j * ang * E).reshape(E.shape + (1,) * len(batch))
            T = _apply_axes(T, An, nus)
            T = _apply_axes(T, Ab, nbs)
    from qnu.antinu import _apply_axes
    d = np.tile(np.exp(-2j * np.pi * tw.ell / tw.L), 3)
    T = _apply_axes(T, np.diag(d), range(N))
    return T.reshape(psi.shape)


# ----------------------------------------------------------------------------
# count-register pair layers
# ----------------------------------------------------------------------------
# For one group the pair coefficient is coef(s = s') E_g(x, x') with
#   coef(s = s') = A + B shat shat',  A = -ang (gamma - 1/4) / 2,  B = ang / 8,  shat = +-1,
# and E_g = delta (mub), 1 + delta (c2 group 0) or sigma sigma' / 2 (c2 two-level groups).
# So the layer phase is sum_c K_c C_c Cb_c over a few counters, each C_c = sum_i a_i w_c(s_i, x_i)
# with w in {0, +-1}: per flavor class [x = x0] (A part) and shat [x = x0] (B part), and the
# class "all" for the 1 in 1 + delta, or sigma and shat sigma.  A = 0 for m = 1, 2.
# Counters with negative weights are two's complement; increments and decrements are
# controlled by one-hot helper bits (temporary ANDs); the bilinear phase on the binary
# counters is ZZ and Z rotations.
class NbCountLayout(NbLayout):
    NCNT = 8
    NTMP = 13

    def __init__(self, n, n_nu, n_nb):
        super().__init__(n, n_nu, n_nb)
        q = self.k - 3                                # drop the pairwise temporaries
        self.pa = []
        self.w = max(1, n_nu.bit_length()) + 1, max(1, n_nb.bit_length()) + 1
        self.cnt = []
        for side in range(2):
            regs = []
            for _ in range(self.NCNT):
                regs.append(list(range(q, q + self.w[side])))
                q += self.w[side]
            self.cnt.append(regs)
        self.car = list(range(q, q + max(self.w) - 1))
        q += len(self.car)
        self.tmp = list(range(q, q + self.NTMP))
        q += self.NTMP
        self.k = q


def counter_specs(m, grp, groupset, ang):
    """[(name, [(helper, sign)], K, signed)] for group (m, flavor group).  Helpers:
    'e0', 'e1', 'e2' ([x = 0, 1, 2] a), 'a', 'u*' / 't*' (the same with s = 0 / s = 1)."""
    g = GAMMA[m]
    A, B = -ang * (g - 0.25) / 2, ang / 8
    out = []
    if groupset == "mub" or grp is None:
        cls = [(f"{x}", f"e{x}") for x in range(3)]
        if groupset == "c2":                       # E = 1 + delta: add the class 'all'
            cls.append(("all", "a"))
        for nm, h in cls:
            if abs(A) > 1e-15:
                out.append(("n" + nm, [(h, 1)], A, False))
            out.append(("S" + nm, [("u" + h, 1), ("t" + h, -1)], B, True))
        return out
    if abs(A) > 1e-15:
        out.append(("sig", [("e0", 1), ("e1", -1)], A / 2, True))
    out.append(("ssig", [("ue0", 1), ("te0", -1), ("ue1", -1), ("te1", 1)], B / 2, True))
    return out


def _helpers(L, r, need):
    """(compute gates, name -> qubit) for the helper bits of register r."""
    a, s = L.flag[r], L.mom[r][0]
    x0, x1 = L.fl[r]
    T = list(L.tmp)
    hq = {"a": a}
    G = []
    d0 = T.pop()
    G += [("and", a, x1, d0, 1, 0)]                       # d0 = a [x1 = 0]
    hq["e0"] = T.pop()
    G += [("and", d0, x0, hq["e0"], 1, 0)]
    hq["e1"] = T.pop()
    G += [("cx", d0, hq["e1"]), ("cx", hq["e0"], hq["e1"])]
    if "e2" in need or "ue2" in need or "te2" in need:
        hq["e2"] = T.pop()
        G += [("and", a, x1, hq["e2"], 1, 1)]
    for h in ("e0", "e1", "e2", "a"):
        if "t" + h in need:
            t, u = T.pop(), T.pop()
            G += [("and", hq[h], s, t, 1, 1), ("cx", hq[h], u), ("cx", t, u)]
            hq["t" + h], hq["u" + h] = t, u
    return G, hq


def _count_side(L, regs, counters, specs):
    need = {h for _, hs, _, _ in specs for h, _ in hs}
    G = []
    for r in regs:
        pre, hq = _helpers(L, r, need)
        body = []
        for (nm, hs, K, sg), reg in zip(specs, counters):
            for h, sgn in hs:
                inc = QS._incr(hq[h], reg, L.car)
                body += inc if sgn > 0 else QS.inverse(inc)
        G += pre + body + QS.inverse(pre)
    return G


def _bit_weights(reg, signed):
    w = [2 ** k for k in range(len(reg))]
    if signed:
        w[-1] = -w[-1]
    return w


def bilinear_gates(pairs):
    """exp(i sum K C Cb) for [(regA, regB, K, signed)], up to a global phase
    (b_u b_v = (1 - Z_u - Z_v + Z_u Z_v) / 4)."""
    single = collections.defaultdict(float)
    G = []
    for ra, rb, K, sg in pairs:
        wa, wb = _bit_weights(ra, sg), _bit_weights(rb, sg)
        for u, x in zip(ra, wa):
            for v, y in zip(rb, wb):
                c = K * x * y / 4
                single[u] -= c
                single[v] -= c
                G += [("cx", u, v), ("rz", v, -2 * c), ("cx", u, v)]
    for q, wq in single.items():
        if abs(math.remainder(wq, 2 * math.pi)) > 1e-15:
            G.append(("rz", q, -2 * wq))
    return G


def count_pair_gates(L, m, grp, groupset, ang):
    specs = counter_specs(m, grp, groupset, ang)
    if len(specs) > L.NCNT:
        raise ValueError("too many counters")
    nus, nbs = list(range(L.n_nu)), list(range(L.n_nu, L.N))
    A = [L.cnt[0][i][:L.w[0] - (0 if sp[3] else 1)] for i, sp in enumerate(specs)]
    B = [L.cnt[1][i][:L.w[1] - (0 if sp[3] else 1)] for i, sp in enumerate(specs)]
    C = _count_side(L, nus, A, specs) + _count_side(L, nbs, B, specs)
    return C + bilinear_gates([(a, b, sp[2], sp[3]) for a, b, sp in zip(A, B, specs)]) + QS.inverse(C)


def group_matrix(m, grp, groupset, ang):
    """(kind, M): the pair coefficient on categories (s, flavor class), for the checks."""
    g = GAMMA[m]

    def coef(same):
        return -ang * 0.5 * (g - 0.5 * same)

    if groupset == "mub" or grp is None:
        E = np.eye(3) if groupset == "mub" else np.ones((3, 3)) + np.eye(3)
        M = np.zeros((6, 6))
        for sv in (0, 1):
            for svp in (0, 1):
                M[3 * sv:3 * sv + 3, 3 * svp:3 * svp + 3] = coef(sv == svp) * E
        return "x3", M
    sg = (1.0, -1.0)
    M = np.zeros((4, 4))
    for sv in (0, 1):
        for svp in (0, 1):
            for b in (0, 1):
                for bp in (0, 1):
                    M[2 * sv + b, 2 * svp + bp] = coef(sv == svp) * 0.5 * sg[b] * sg[bp]
    return "sig", M


def nb_point_gates_count(tw, Wq, L, ang, groupset="mub"):
    """nb_point_gates with every pair piece D{m}{f} replaced by its count layer."""
    pieces = nb_point_gates(tw, Wq, L, ang, groupset, _pairs=False)
    out = []
    for name, G in pieces:
        if name.startswith("D") and len(name) == 3:
            m, f = int(name[1]), int(name[2])
            grp = None if groupset == "mub" else C2_GROUPS[f]
            G = count_pair_gates(L, m, grp, groupset, ang)
        out.append((name, G))
    return out


# ----------------------------------------------------------------------------
# classical check of diagonal layers on basis inputs
# ----------------------------------------------------------------------------
def classical_run(gates, k, bits):
    """Run a gate list made of x / cx / and / unand / rz on basis rows ``bits`` (B, k)
    (vectorized); returns (bits, phase).  Raises on non-diagonal-classical gates."""
    b = np.array(bits, dtype=bool).copy()
    ph = np.zeros(len(b))
    for g in gates:
        kk = g[0]
        if kk == "x":
            b[:, g[1]] ^= True
        elif kk == "cx":
            b[:, g[2]] ^= b[:, g[1]]
        elif kk in ("and", "unand"):
            b[:, g[3]] ^= (b[:, g[1]] == bool(g[4])) & (b[:, g[2]] == bool(g[5]))
        elif kk == "rz":
            ph += np.where(b[:, g[1]], g[2] / 2, -g[2] / 2)
        else:
            raise ValueError(kk)
    return b, ph


def pair_target(L, inputs, m, grp, groupset, ang):
    """Reference pair phase on inputs (B, N, 3) = (a, s, x label)."""
    kind, M = group_matrix(m, grp, groupset, ang)
    out = np.zeros(len(inputs))
    for i in range(L.n_nu):
        for j in range(L.n_nu, L.N):
            ai, si, xi = inputs[:, i, 0], inputs[:, i, 1], inputs[:, i, 2]
            aj, sj, xj = inputs[:, j, 0], inputs[:, j, 1], inputs[:, j, 2]
            if kind == "x3":
                v = M[3 * si + xi, 3 * sj + xj]
            else:
                ok = (xi < 2) & (xj < 2)
                v = np.where(ok, M[2 * si + np.minimum(xi, 1), 2 * sj + np.minimum(xj, 1)], 0.0)
            out += ai * aj * v
    return out
