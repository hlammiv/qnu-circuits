"""Q2c: the qubit-native collective point and kinetic step on the binary encoding.

Encoding of one register: the qubit_w.py mode code (s = qubit 0, the mirror-pair
index m above it; generic grids: code with c1 = 0, c2 = 1).  The special states
c1, c2 are "m = 0" with s = 0, 1.  Flavor is not touched by the point (the flavor
factor drops on the antisymmetric space); the kinetic step uses 2 flavor qubits
(mass index 0, 1, 2; code 3 unused).

One twirl point, pieces in time order (as qnu.twirl.point_pieces):
  W^dag     qubit_w W inverted, every register
  flags     a_r = [m_r = 0]: AND ladder of the negated m bits (temporary ANDs, 4 T each;
            uncompute by measurement, 0 T).  The V qubit is s_r itself (no move).
  D1        pair layer of group 1
  U2^dag, D2, U3^dag U2, D3, U3   the group frames on s_r: the 2 x 2 blocks of
            qnu.twirl._ug with W phases 0, which are H and S H type (Clifford).  They
            act on every s_r unconditionally: a register with a_r = 0 sees no pair
            phase, and its frames multiply to 1.
  flags^dag, W
  T^dag     diag(e^{-2 pi i ell(p) / L}) over the mode codes of each register.
Pair layer of group g, exp(-i ang sum_{i<j} phi_g(s_i, s_j) a_i a_j):
  pairwise  one diagonal on (a_i, a_j, s_i, s_j) per pair;
  count     n0 = #{a = 1, s = 0}, n1 = #{a = 1, s = 1} in binary counters (per register
            t = AND(a, s), u = a XOR t, controlled increments by t and u: carry chain of
            temporary ANDs, 4 T per carry), then the phase
            -ang [phi00 C(n0, 2) + phi11 C(n1, 2) + phi01 n0 n1] as one diagonal on the
            two counters, then the counters uncomputed.
Diagonals: Walsh form, one parity rotation (CNOT ladder + Rz) per nonzero coefficient;
the phases on unused codes are free and are chosen to zero as many coefficients as
possible (``diag_gates``).  The global phase is dropped.

Costs: rotations (Rz / Ry angles that are not multiples of pi/4), T (temporary ANDs
4 T, CH 2 T, odd multiples of pi/4 1 T), CNOT, qubits.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

import qubit_w as QW

TOL = 1e-10
SQ = math.sqrt(0.5)
XM = np.array([[0, 1], [1, 0]], dtype=complex)


# ----------------------------------------------------------------------------
# simulator: state tensor (2,)*n, axis j <-> qubit n-1-j (flat index = sum bit_q 2^q)
# ----------------------------------------------------------------------------
class Sim:
    def __init__(self, n, psi=None):
        self.n = n
        self.psi = (np.zeros((2,) * n, complex) if psi is None
                    else np.asarray(psi, complex).reshape((2,) * n).copy())

    def _ax(self, q):
        return self.n - 1 - q

    def one(self, U, t, ctrls=()):
        sl = [slice(None)] * self.n
        for c, v in ctrls:
            sl[self._ax(c)] = int(v)
        sub = self.psi[tuple(sl)]
        ta = self._ax(t) - sum(1 for c, _ in ctrls if self._ax(c) < self._ax(t))
        sub[...] = np.moveaxis(np.tensordot(U, sub, axes=([1], [ta])), 0, ta)

    def diag1(self, q, d0, d1):
        sl0 = [slice(None)] * self.n
        sl1 = [slice(None)] * self.n
        sl0[self._ax(q)], sl1[self._ax(q)] = 0, 1
        self.psi[tuple(sl0)] *= d0
        self.psi[tuple(sl1)] *= d1

    def mcz0(self, qs_):
        sl = [slice(None)] * self.n
        for q in qs_:
            sl[self._ax(q)] = 0
        self.psi[tuple(sl)] *= -1

    def run(self, gates):
        for g in gates:
            k = g[0]
            if k == "ry":
                self.one(QW._ry(g[2]), g[1])
            elif k == "rz":
                self.diag1(g[1], np.exp(-0.5j * g[2]), np.exp(0.5j * g[2]))
            elif k == "cx":
                self.one(XM, g[2], [(g[1], 1)])
            elif k == "x":
                self.one(XM, g[1])
            elif k == "u":
                self.one(g[2], g[1])
            elif k == "mch":
                self.one(QW.H1, g[2], g[1])
            elif k in ("and", "unand"):
                self.one(XM, g[3], [(g[1], g[4]), (g[2], g[5])])
            elif k == "mcz0":
                self.mcz0(g[1])
            elif k == "mcx":
                self.one(XM, g[2], g[1])
            elif k == "pzz":                     # Rz(phi) if the pattern matches, else Rz(-phi)
                self.diag1(g[2], np.exp(0.5j * g[3]), np.exp(-0.5j * g[3]))
                self.one(np.diag([np.exp(-1j * g[3]), np.exp(1j * g[3])]), g[2], g[1])
            else:
                raise ValueError(k)
        return self


# ----------------------------------------------------------------------------
# gate-list helpers
# ----------------------------------------------------------------------------
def remap(gates, wm):
    out = []
    for g in gates:
        k = g[0]
        if k in ("ry", "rz", "x"):
            out.append((k, wm[g[1]]) + tuple(g[2:]))
        elif k == "u":
            out.append((k, wm[g[1]], g[2]) + tuple(g[3:]))
        elif k == "cx":
            out.append((k, wm[g[1]], wm[g[2]]))
        elif k == "mch":
            out.append((k, [(wm[c], v) for c, v in g[1]], wm[g[2]]))
        elif k in ("and", "unand"):
            out.append((k, wm[g[1]], wm[g[2]], wm[g[3]], g[4], g[5]))
        elif k == "mcz0":
            out.append((k, [wm[q] for q in g[1]]))
        elif k in ("mcx", "pzz"):
            out.append((k, [(wm[c], v) for c, v in g[1]], wm[g[2]]) + tuple(g[3:]))
        else:
            raise ValueError(k)
    return out


def inverse(gates):
    out = []
    for g in reversed(gates):
        k = g[0]
        if k in ("ry", "rz"):
            out.append((k, g[1], -g[2]))
        elif k == "u":
            out.append((k, g[1], g[2].conj().T) + tuple(g[3:]))
        elif k == "and":
            out.append(("unand",) + tuple(g[1:]))
        elif k == "unand":
            out.append(("and",) + tuple(g[1:]))
        elif k == "pzz":
            out.append((k, g[1], g[2], -g[3]))
        else:
            out.append(g)
    return out


def _walsh(ph):
    n = int(round(math.log2(len(ph))))
    Hm = np.array([[(-1) ** bin(S & x).count("1") for x in range(len(ph))] for S in range(len(ph))])
    return Hm @ ph / len(ph), Hm


def diag_gates(qubits, phases, free=()):
    """exp(i phases[x]) on ``qubits`` (x = sum bit_i 2^i over the list), up to a global
    phase; entries listed in ``free`` may take any value (chosen to zero Walsh
    coefficients, highest weight first).  Returns (gates, phases used)."""
    ph = np.array(phases, float)
    n = len(qubits)
    free = sorted(set(free))
    w, Hm = _walsh(ph)
    if free:
        E = Hm[:, free] / len(ph)                  # d w / d free
        cand = sorted(range(1, len(ph)), key=lambda S: -bin(S).count("1"))
        Z = []
        for S in cand:
            trial = Z + [S]
            if np.linalg.matrix_rank(E[trial], 1e-9) == len(trial):
                Z = trial
            if len(Z) == len(free):
                break
        if Z:
            f = np.linalg.lstsq(E[Z], -w[Z], rcond=None)[0]
            ph = ph.copy()
            ph[free] += f
            w, _ = _walsh(ph)
    gates = []
    for S in range(1, len(ph)):
        if abs(math.remainder(w[S], 2 * math.pi)) < TOL:
            continue
        bits = [qubits[i] for i in range(n) if (S >> i) & 1]
        ladder = [("cx", bits[i], bits[i + 1]) for i in range(len(bits) - 1)]
        # exp(i w (-1)^{parity}) = Rz(-2 w) on the last bit after the ladder
        gates += ladder + [("rz", bits[-1], -2.0 * w[S])] + ladder[::-1]
    return gates, ph


# ----------------------------------------------------------------------------
# the point
# ----------------------------------------------------------------------------
class Layout:
    def __init__(self, n, N, w=0, count=False):
        self.n, self.N = n, N
        self.mom = [list(range(r * n, (r + 1) * n)) for r in range(N)]
        q = N * n
        self.flag = list(range(q, q + N))
        q += N
        self.scr = list(range(q, q + max(n - 3, 0)))   # AND-ladder scratch (shared)
        q += len(self.scr)
        self.count = count
        if count:
            self.w = w
            self.n0 = list(range(q, q + w))
            self.n1 = list(range(q + w, q + 2 * w))
            self.t, self.u = q + 2 * w, q + 2 * w + 1
            self.car = list(range(q + 2 * w + 2, q + 2 * w + 2 + max(w - 1, 0)))
            q = q + 2 * w + 2 + max(w - 1, 0)
        self.k = q


def flag_gates(L, r):
    """a_r = AND of the negated m bits (m bits = mom qubits 1..n-1): a ladder of
    temporary ANDs through the scratch qubits, the last one into a_r, then the scratch
    uncomputed (measured, 0 T)."""
    m = L.mom[r][1:]
    a = L.flag[r]
    if len(m) == 1:
        return [("x", m[0]), ("cx", m[0], a), ("x", m[0])]
    G, prev, pv = [], m[0], 0
    for i in range(1, len(m)):
        tgt = a if i == len(m) - 1 else L.scr[i - 1]
        G.append(("and", prev, m[i], tgt, pv, 0))
        prev, pv = tgt, 1
    up = [g for g in G if g[3] != a]
    return G + inverse(up)


def ug2(g):
    U = np.eye(2, dtype=complex)
    if g == 1:
        U = SQ * np.array([[1, 1], [1, -1]], dtype=complex)
    elif g == 2:
        U = SQ * np.array([[1, 1], [1j, -1j]], dtype=complex)
    return U


PHI = (np.array([[0.0, 0.5], [0.5, 0.0]]),
       np.array([[-0.25, 0.25], [0.25, -0.25]]),
       np.array([[-0.25, 0.25], [0.25, -0.25]]))


def pair_pairwise(L, g, ang):
    gates = []
    for i in range(L.N):
        for j in range(i + 1, L.N):
            qs_ = [L.flag[i], L.flag[j], L.mom[i][0], L.mom[j][0]]
            ph = np.zeros(16)
            for x in range(16):
                ai, aj, si, sj = (x >> 0) & 1, (x >> 1) & 1, (x >> 2) & 1, (x >> 3) & 1
                ph[x] = -ang * PHI[g][si, sj] * ai * aj
            gates += diag_gates(qs_, ph)[0]
    return gates


def _incr(ctrl, reg, car):
    """reg += ctrl (one bit) on a w-bit register: carries c_1..c_{w-1} by temporary ANDs."""
    w = len(reg)
    cs = [ctrl] + list(car[:w - 1])
    G = []
    for k in range(1, w):
        G.append(("and", cs[k - 1], reg[k - 1], cs[k], 1, 1))
    for k in range(w - 1, 0, -1):
        G.append(("cx", cs[k], reg[k]))
        G.append(("unand", cs[k - 1], reg[k - 1], cs[k], 1, 1))
    G.append(("cx", ctrl, reg[0]))
    return G


def _counts(L):
    G = []
    for r in range(L.N):
        a, s = L.flag[r], L.mom[r][0]
        tu = [("and", a, s, L.t, 1, 1), ("cx", a, L.u), ("cx", L.t, L.u)]
        G += tu + _incr(L.t, L.n1, L.car) + _incr(L.u, L.n0, L.car) + inverse(tu)
    return G


def pair_count(L, g, ang):
    w = L.w
    qs_ = L.n0 + L.n1
    ph = np.zeros(2 ** (2 * w))
    free = []
    for x in range(2 ** (2 * w)):
        n0, n1 = x % (2 ** w), x >> w
        if n0 + n1 > L.N:
            free.append(x)
            continue
        ph[x] = -ang * (PHI[g][0, 0] * n0 * (n0 - 1) / 2 + PHI[g][1, 1] * n1 * (n1 - 1) / 2
                        + PHI[g][0, 1] * n0 * n1)
    C = _counts(L)
    return C + diag_gates(qs_, ph, free)[0] + inverse(C)


def free_codes(enc):
    used = set(enc["code"].values())
    return [x for x in range(2 ** enc["n"]) if x not in used]


def T_gates(tw, enc, L, r, sign=-1):
    ph = np.zeros(2 ** enc["n"])
    for i, z in enumerate(tw.modes):
        ph[enc["code"][tuple(int(v) for v in z)]] = sign * 2 * np.pi * float(tw.ell[i]) / tw.L_inner
    return diag_gates(L.mom[r], ph, free_codes(enc))[0]


def point_gates(tw, Wq, L, ang, pairs="pairwise"):
    enc = Wq["enc"]
    n = enc["n"]
    pieces = []
    Wr = [remap(Wq["gates"], {q: L.mom[r][q] for q in range(n)}) for r in range(L.N)]
    pieces.append(("W^dag", sum((inverse(x) for x in Wr), [])))
    F = [flag_gates(L, r) for r in range(L.N)]
    pieces.append(("flags", sum(F, [])))
    layer = pair_pairwise if pairs == "pairwise" else pair_count
    U2, U3 = ug2(1), ug2(2)
    pieces.append(("D1", layer(L, 0, ang)))
    for name, U in (("U2^dag", U2.conj().T), ("D2", 1), ("U3^dag U2", U3.conj().T @ U2),
                    ("D3", 2), ("U3", U3)):
        if isinstance(U, int):
            pieces.append((name, layer(L, U, ang)))
        else:
            pieces.append((name, [("u", L.mom[r][0], U, "clifford") for r in range(L.N)]))
    pieces.append(("flags^dag", sum((inverse(f) for f in reversed(F)), [])))
    pieces.append(("W", sum(Wr, [])))
    pieces.append(("T^dag", sum((T_gates(tw, enc, L, r) for r in range(L.N)), [])))
    return pieces


def kinetic_gates(tw, params, tau, enc, mom, fl):
    """exp(i phi[i, m]) on (mom code, mass index) of one register (qnu.kinetic phases)."""
    from qnu import kinetic as KN
    phi = KN.kinetic_phases(tw.modes, params, tau)        # (3, M)
    n = enc["n"]
    qs_ = list(mom) + list(fl)
    ph = np.zeros(2 ** (n + 2))
    used = set()
    for i in range(3):
        for mi, z in enumerate(tw.modes):
            x = enc["code"][tuple(int(v) for v in z)] + (i << n)
            ph[x] = phi[i, mi]
            used.add(x)
    free = [x for x in range(len(ph)) if x not in used]
    return diag_gates(qs_, ph, free)[0]


# ----------------------------------------------------------------------------
# costs
# ----------------------------------------------------------------------------
def _angle_kind(th):
    r = math.remainder(th, 2 * math.pi)
    if abs(math.remainder(r, math.pi / 2)) < TOL:
        return "clifford"
    if abs(math.remainder(r, math.pi / 4)) < TOL:
        return "T"
    return "rot"


def cost(gates) -> dict:
    c = dict(rotations=0, T=0, cnot=0)
    for g in gates:
        k = g[0]
        if k in ("ry", "rz"):
            kind = _angle_kind(g[2])
            if kind == "rot":
                c["rotations"] += 1
            elif kind == "T":
                c["T"] += 1
        elif k == "cx":
            c["cnot"] += 1
        elif k == "and":
            c["T"] += 4
            c["cnot"] += 3
        elif k == "unand":
            c["cnot"] += 1                       # measured: X-basis measure + CZ fix
        elif k == "mch":
            kk = len(g[1])
            c["T"] += 4 * max(kk - 1, 0) + 2
            c["cnot"] += 3 * max(kk - 1, 0) + 2
        elif k == "mcz0":
            kk = len(g[1]) - 1
            c["T"] += 4 * max(kk - 1, 0)
            c["cnot"] += 3 * max(kk - 1, 0) + 1
        elif k == "mcx":                         # AND ladder (k - 1 temporary ANDs) + CNOT
            kk = len(g[1])
            c["T"] += 4 * max(kk - 1, 0)
            c["cnot"] += 4 * max(kk - 1, 0) + 1
        elif k == "pzz":                         # indicator by an AND ladder, ZZ rotation
            kk = len(g[1])
            kind = _angle_kind(g[3])
            if kind == "rot":
                c["rotations"] += 1
            elif kind == "T":
                c["T"] += 1
            c["T"] += 4 * max(kk - 1, 0)
            c["cnot"] += 4 * max(kk - 1, 0) + 2
    return c


def merge_rot(gates):
    """Peephole: fuse Rz on the same qubit when only gates diagonal on that qubit lie
    between (other-qubit gates, CNOT / AND controls, mcz0, Rz); likewise Ry when only
    other-qubit gates lie between.  Drops fused angles that vanish mod 4 pi.  Exact."""
    out = []
    pend = {}                                   # q -> (kind, index in out)

    def touch(q, diag_ok):
        p = pend.get(q)
        if p is not None and not (diag_ok and p[0] == "rz"):
            pend.pop(q)

    for g in gates:
        k = g[0]
        if k in ("rz", "ry"):
            q = g[1]
            p = pend.get(q)
            if p is not None and p[0] == k:
                i = p[1]
                out[i] = (k, q, out[i][2] + g[2])
                continue
            out.append(g)
            pend[q] = (k, len(out) - 1)
            continue
        if k == "cx":
            touch(g[1], True)
            touch(g[2], False)
        elif k in ("and", "unand"):
            touch(g[1], True)
            touch(g[2], True)
            touch(g[3], False)
        elif k == "mcz0":
            for q in g[1]:
                touch(q, True)
        elif k == "mch":
            for c, _ in g[1]:
                touch(c, True)
            touch(g[2], False)
        elif k in ("x", "u"):
            touch(g[1], False)
        elif k in ("mcx", "pzz"):
            for c, _ in g[1]:
                touch(c, True)
            touch(g[2], k == "pzz")
        else:
            raise ValueError(k)
        out.append(g)
    return [g for g in out if not (g[0] in ("rz", "ry") and abs(math.remainder(g[2], 4 * math.pi)) < 1e-13)]
