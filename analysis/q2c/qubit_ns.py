"""Q2c-NS: the near-shell pair term natively on qubits (near-term CNOT count).

The qutrit pair term (paper Sec. pairterm, analysis/c10h) is

    exp(-i H^(ij) t) = A^dag W U_F W^dag A,

with A the adder |z1>|z2> -> |z1>|P>, W a P-multiplexed state preparation
W|P, 0> = e^{i alpha_P} |P, fhat_P>, and U_F = exp(-i theta_P Pi_sym) on the two
flavors, controlled on z1 = 0 and multiplexed on P.  This module builds the same
operator on qubits and counts CNOT gates (single-qubit gates free, as in qubit_nt).

Encoding of one register: flavor on 2 qubits (codes 0, 1, 2), then
x' = x - x_min (nx bits, LSB first) and y' = y - y_min (ny bits).

Pieces, each chosen on the CNOT count:
  * A: per component an in-place ripple adder b <- a + b (Gidney's form).  The carries
    are relative-phase ANDs (3 CNOT), undone inside A by their inverse (3 CNOT).
    If P' = x1' + x2' needs one more bit than x', the final carry is kept on an extra
    wire by an exact Toffoli (6 CNOT).  Otherwise P is stored modulo 2^nx.  The final
    carry is dropped whenever P' mod 2^n is injective on the values that occur.
  * Flavor frame: per flavor qubit pair, CNOT(a -> b) and H(a), which maps the singlet
    to |11>.  Then SWAP = (-1)^(a0 b0 + a1 b1) and Pi_sym = [q = 0] with
    q = a0 b0 xor a1 b1, computed once per pair term (2 ANDs and 1 CNOT, undone at
    the end).  W never touches flavor, so the frame stays in place throughout.
  * Classes: layered.  Class layer c holds, for every P, the c-th non-null energy class
    of P (if there is one).  Different layers act on orthogonal states, so
    the pair term is
        A^dag Psi(P) [prod_c W_c D_c W_c^dag] A,
    where each W_c prepares its class from z1 = 0.
  * W_c = Phi Tree_c.  Tree_c is a binary state-preparation tree on the z1 bits.
    Each level is a uniformly controlled Ry on one z1 bit, with the P bits and the
    z1 bits already set as controls.  The angle is fitted only on the nodes
    (P, prefix) that carry weight, and every other node is a don't-care.  The fit
    is a sparse Walsh expansion: terms are taken low weight first, while they
    raise the rank on the constrained nodes, and are applied in a Hamming walk,
    one CNOT per step.  An orthogonal matching pursuit over all Walsh terms
    (value-aware: the angles take few distinct values) is tried too.  The cheapest
    of the two fits and the full Mottonen multiplexor (2^k CNOT) is kept.  The z1-bit order is the cheapest one, found by a DP
    over subsets, since a level's cost depends only on the set of bits already set.
    Phi is one phase diagonal on (P, z1).  It is fitted on the support of every
    class with one free phase per (P, c) block.  It is shared by all layers, so
    between W_c and W_{c+1}^dag the diagonals cancel and only Phi^dag (first) and
    Phi (last) remain.
  * D_c: g = [z1 = 0] and [q = 0] by an AND ladder.  The scratch stays alive and
    g is only a control of diagonal gates, so the relative phases cancel.  Then a
    P-multiplexed Rz(-theta_{P,c}) acts on g, fitted on the P values that occur,
    with theta = 0 where P has no class c.  The ladder is then undone.  The leftover
    P-only phase -theta_{P,c}/2 of every layer goes into one diagonal Psi(P),
    which commutes with everything between the adders.

  * Optional (``sym="y"``), as the qutrit sym="y": a reflection S, with f = [P_y < 0]
    and P_y, z1_y negated under control of f (controlled constant adders).  Inside S
    the trees, D_c and Psi see only P_y >= 0, since |fhat| is reflection invariant.  Phi
    stays outside S.
  * ``frame_search``: a greedy CNOT frame on z1 (from z1 and P bits), scored by tree
    nodes.  It found no gain on 11 modes and is off by default.

Everything is checked against qnu.evolution.U_pair_rank1 on all physical columns
with a sparse batched simulator (``verify``).  As in qubit_nt, AND gates are simulated
as exact Toffolis, and the relative-phase forms change only the count.
"""
from __future__ import annotations

import itertools
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from qnu import evolution as EV, hamiltonians as HM, weights as Wt  # noqa: E402
import qubit_nt as QN  # noqa: E402
import qubit_step as QS  # noqa: E402
import qubit_w as QW  # noqa: E402

TOL = 1e-10
NF = 3
USE_OMP = True
OMP_MAX_K = 14


def _nb(v: int) -> int:
    return max(1, int(v).bit_length())


def _pc(x: int) -> int:
    return bin(x).count("1")


# ----------------------------------------------------------------------------
# layout
# ----------------------------------------------------------------------------
class Layout:
    def __init__(self, modes):
        self.modes = [tuple(int(c) for c in z) for z in modes]
        xs = [z[0] for z in self.modes]
        ys = [z[1] for z in self.modes]
        self.xmin, self.ymin = min(xs), min(ys)
        self.nx, self.ny = _nb(max(xs) - self.xmin), _nb(max(ys) - self.ymin)
        # P' = z1' + z2' per component; bits so that P' mod 2^nP is injective
        self.npx = self._np(self.nx, [x1 + x2 - 2 * self.xmin for x1 in xs for x2 in xs])
        self.npy = self._np(self.ny, [y1 + y2 - 2 * self.ymin for y1 in ys for y2 in ys])
        w = itertools.count()
        self.a1 = [next(w), next(w)]
        self.z1x = [next(w) for _ in range(self.nx)]
        self.z1y = [next(w) for _ in range(self.ny)]
        self.a2 = [next(w), next(w)]
        self.z2x = [next(w) for _ in range(self.nx)]
        self.z2y = [next(w) for _ in range(self.ny)]
        self.Px = self.z2x + [next(w) for _ in range(self.npx - self.nx)]
        self.Py = self.z2y + [next(w) for _ in range(self.npy - self.ny)]
        self.n_reg = 2 * (2 + self.nx + self.ny)          # register qubits of the pair
        self.anc0 = next(w)
        self.z1 = self.z1x + self.z1y
        self.P = self.Px + self.Py
        # ancilla pool: carries, flavor (t1, t2), flag ladder scratch + g
        self.n_car = max(self.nx, self.ny) - 1
        self.t1, self.t2 = self.anc0, self.anc0 + 1
        self.lad = list(range(self.anc0 + 2, self.anc0 + 2 + len(self.z1)))   # len(z1)+1 ctrls
        self.car = list(range(self.anc0 + 2, self.anc0 + 2 + self.n_car))     # reuse (A only)
        self.nq = self.anc0 + 2 + max(len(self.z1), self.n_car)
        # reflection S (sym="y"): flag f, a constant register and carries (only during S)
        self.f = self.nq
        self.sconst = list(range(self.nq + 1, self.nq + 1 + self.npy))
        self.scar = list(range(self.nq + 1 + self.npy, self.nq + 2 * self.npy))
        self.nq_sym = self.nq + 2 * self.npy

    @staticmethod
    def _np(n, vals):
        for m in range(n, n + 2):
            if len({v % (1 << m) for v in vals}) == len(set(vals)):
                return m
        raise ValueError("needs more than one carry bit")

    def zcode(self, z):
        return (z[0] - self.xmin) | ((z[1] - self.ymin) << self.nx)

    def pcode(self, Z):
        px = (Z[0] - 2 * self.xmin) % (1 << self.npx)
        py = (Z[1] - 2 * self.ymin) % (1 << self.npy)
        return px | (py << self.npx)

    def key(self, a1, z1, a2, z2):
        """Basis index of |a1, z1>|a2, z2> (before the adder)."""
        k = 0
        c1, c2 = self.zcode(z1), self.zcode(z2)
        for i, q in enumerate(self.a1):
            k |= ((a1 >> i) & 1) << q
        for i, q in enumerate(self.z1):
            k |= ((c1 >> i) & 1) << q
        for i, q in enumerate(self.a2):
            k |= ((a2 >> i) & 1) << q
        for i, q in enumerate(self.z2x + self.z2y):
            k |= ((c2 >> i) & 1) << q
        return k


# ----------------------------------------------------------------------------
# adder, flavor frame, flag ladder
# ----------------------------------------------------------------------------
def adder(a, b, cars):
    """In place b <- a + b (len(b) = len(a): mod 2^n; len(a) + 1: final carry kept)."""
    n = len(a)
    keep = len(b) == n + 1
    c = [None] + list(cars[:n - 1])
    g = []
    for i in range(n):
        last = i == n - 1
        if last and not keep:
            break
        tgt = b[n] if last else c[i + 1]
        if c[i] is not None:
            g += [("cx", c[i], a[i]), ("cx", c[i], b[i])]
        g.append(("mcx", [(a[i], 1), (b[i], 1)], tgt) if last else ("and", a[i], b[i], tgt, 1, 1))
        if c[i] is not None:
            g.append(("cx", c[i], tgt))
    for i in reversed(range(n)):
        if i == n - 1:
            if c[i] is not None:
                g.append(("cx", c[i], a[i] if keep else b[i]))
            g.append(("cx", a[i], b[i]))
        else:
            if c[i] is not None:
                g.append(("cx", c[i], c[i + 1]))
            g.append(("unand", a[i], b[i], c[i + 1], 1, 1))
            if c[i] is not None:
                g.append(("cx", c[i], a[i]))
            g.append(("cx", a[i], b[i]))
    return g


def adder_gates(L: Layout):
    return adder(L.z1x, L.Px, L.car) + adder(L.z1y, L.Py, L.car)


def q_gates(L: Layout):
    g = []
    for k in range(2):
        g += [("cx", L.a1[k], L.a2[k]), ("u", L.a1[k], QW.H1, "clifford")]
    g += [("and", L.a1[0], L.a2[0], L.t1, 1, 1), ("and", L.a1[1], L.a2[1], L.t2, 1, 1),
          ("cx", L.t2, L.t1)]
    return g


def neg_const(bits, c, f, const, cars):
    """bits <- (c - bits) mod 2^n, controlled on f: NOT (n CNOT from f), then add
    f (c + 1) by loading it into ``const`` and an adder mod 2^n."""
    n = len(bits)
    K = (c + 1) % (1 << n)
    g = [("cx", f, b) for b in bits]
    load = [("cx", f, const[i]) for i in range(n) if (K >> i) & 1]
    return g + load + adder(const[:n], bits, cars) + load


def less_than(bits, T, f):
    """f ^= [bits < T] as an XOR of disjoint cubes (exact multi-controlled X)."""
    n = len(bits)
    g = []
    for i in reversed(range(n)):
        if (T >> i) & 1:
            ctrls = [(bits[j], (T >> j) & 1) for j in range(i + 1, n)] + [(bits[i], 0)]
            g.append(("cx", ctrls[0][0], f) if len(ctrls) == 1 and ctrls[0][1] == 1 else
                     ("mcx", ctrls, f))
    return g


def sym_gates(L: Layout):
    """S: f = [P_y < 0]; P_y -> -P_y and z1_y -> -z1_y under control of f."""
    T = (-2 * L.ymin) % (1 << L.npy)
    g = less_than(L.Py, T, L.f)
    g += neg_const(L.Py, (-4 * L.ymin) % (1 << L.npy), L.f, L.sconst, L.scar)
    g += neg_const(L.z1y, (-2 * L.ymin) % (1 << L.ny), L.f, L.sconst, L.scar)
    return g


def reflect_layers(L: Layout, layers, occ):
    """Data seen inside S: blocks with P_y < 0 reflected onto P_y > 0 (|amp| only)."""
    out = []
    for layer in layers:
        d = {}
        for pc, (lam, amp) in layer.items():
            py = ((pc >> L.npx) + 2 * L.ymin)            # true P_y (codes never wrap here)
            if py < 0:
                pcr = (pc & ((1 << L.npx) - 1)) | (((-py) - 2 * L.ymin) << L.npx)
                ar = {}
                for c, a in amp.items():
                    y = (c >> L.nx) + L.ymin
                    ar[(c & ((1 << L.nx) - 1)) | (((-y) - L.ymin) << L.nx)] = abs(a)
                if pcr in d:
                    assert abs(d[pcr][0] - lam) < 1e-9 and set(d[pcr][1]) == set(ar)
                    assert all(abs(abs(d[pcr][1][k]) - ar[k]) < 1e-9 for k in ar)
                    continue
                d[pcr] = (lam, ar)
            else:
                if pc in d:
                    continue
                d[pc] = (lam, {c: abs(a) for c, a in amp.items()})
        out.append(d)
    occr = set()
    for pc in occ:
        py = (pc >> L.npx) + 2 * L.ymin
        occr.add(pc if py >= 0 else (pc & ((1 << L.npx) - 1)) | (((-py) - 2 * L.ymin) << L.npx))
    return out, sorted(occr)


def ladder(ctrls, scratch):
    """AND ladder; returns (gates, wire holding the AND of all ctrls (q, v))."""
    (q0, v0), (q1, v1) = ctrls[0], ctrls[1]
    g = [("and", q0, q1, scratch[0], v0, v1)]
    cur = scratch[0]
    for i, (q, v) in enumerate(ctrls[2:]):
        g.append(("and", cur, q, scratch[i + 1], 1, v))
        cur = scratch[i + 1]
    return g, cur


# ----------------------------------------------------------------------------
# sparse Walsh fits
# ----------------------------------------------------------------------------
_POP8 = np.array([_pc(i) for i in range(256)], np.int64)


def _parity(x):
    x = np.asarray(x, np.int64)
    p = np.zeros(x.shape, np.int64)
    while np.any(x):
        p += _POP8[x & 255]
        x = x >> 8
    return p & 1


def _chi(S, pts):
    return 1.0 - 2.0 * _parity(np.int64(S) & np.asarray(pts, np.int64))


def walsh_fit(k, pts, vals, free_cols=None, skip_empty=False):
    """Fewest-low-weight Walsh terms reproducing vals on pts (plus free columns).
    Returns {S: coef}."""
    pts = np.asarray(pts, int)
    vals = np.asarray(vals, float)
    m = len(pts)
    Q = np.zeros((m, 0))
    if free_cols is not None and free_cols.shape[1]:
        Qf, Rf = np.linalg.qr(free_cols)
        Q = Qf[:, np.abs(np.diag(Rf)) > 1e-9]
    sel = []
    cols = []

    def resid():
        return vals - Q @ (Q.T @ vals)

    if np.linalg.norm(resid()) < 1e-9:
        return {}
    for S in sorted(range(1 << k), key=lambda s: (_pc(s), s)):
        if skip_empty and S == 0:
            continue
        v = _chi(S, pts)
        r = v - Q @ (Q.T @ v)
        nr = np.linalg.norm(r)
        if nr < 1e-7:
            continue
        Q = np.hstack([Q, (r / nr)[:, None]])
        sel.append(S)
        cols.append(v)
        if np.linalg.norm(resid()) < 1e-9:
            break
    X = np.array(cols).T
    if free_cols is not None and free_cols.shape[1]:
        X = np.hstack([X, free_cols])
    coef = np.linalg.lstsq(X, vals, rcond=None)[0]
    out = {S: float(c) for S, c in zip(sel, coef[:len(sel)])}
    res = X @ coef - vals
    assert np.max(np.abs(res)) < 1e-8, np.max(np.abs(res))
    return out


def walsh_omp(k, pts, vals, free_cols=None, skip_empty=False):
    """Orthogonal matching pursuit over all Walsh columns (value-aware: structured
    angle tables get much sparser exact fits than the rank-greedy fit).  Ties go to
    lower weight.  Returns {S: coef} (exact) or None."""
    pts = np.asarray(pts, np.int64)
    vals = np.asarray(vals, float)
    m = len(pts)
    K = 1 << k
    Ss = np.arange(K, dtype=np.int64)
    X = 1.0 - 2.0 * _parity(pts[:, None] & Ss[None, :])          # m x K
    wt = np.array([_pc(int(S)) for S in Ss], float)
    Q = np.zeros((m, 0))
    if free_cols is not None and free_cols.shape[1]:
        Qf, Rf = np.linalg.qr(free_cols)
        Q = Qf[:, np.abs(np.diag(Rf)) > 1e-9]
    G = Q.T @ X                                                     # rank x K
    r = vals - Q @ (Q.T @ vals)
    sel = []
    banned = np.zeros(K, bool)
    if skip_empty:
        banned[0] = True
    while np.linalg.norm(r) > 1e-9:
        if len(sel) >= m + 1:
            return None
        nrm2 = m - np.sum(G * G, axis=0)
        ok = (nrm2 > 1e-7) & ~banned
        if not ok.any():
            return None
        score = np.where(ok, np.abs(X.T @ r) / np.sqrt(np.maximum(nrm2, 1e-12)), -1.0)
        best = score.max()
        cand = np.nonzero(score >= best * (1 - 1e-9) - 1e-12)[0]
        S = int(cand[np.argmin(wt[cand])])
        v = X[:, S] - Q @ G[:, S]
        v /= np.linalg.norm(v)
        Q = np.hstack([Q, v[:, None]])
        G = np.vstack([G, v @ X])
        r = r - v * (v @ r)
        sel.append(S)
        banned[S] = True
    Xs = X[:, sel]
    if free_cols is not None and free_cols.shape[1]:
        Xs = np.hstack([Xs, free_cols])
    coef = np.linalg.lstsq(Xs, vals, rcond=None)[0]
    if np.max(np.abs(Xs @ coef - vals)) > 1e-8:
        return None
    return {S: float(c) for S, c in zip(sel, coef[:len(sel)])}


def walk(masks):
    """Greedy nearest-neighbour Hamming walk from 0 back to 0, then 2-opt.
    Returns (order, CNOT count)."""
    rest = list(masks)
    order, cur = [], 0
    while rest:
        j = min(range(len(rest)), key=lambda i: (_pc(rest[i] ^ cur), rest[i]))
        cur = rest.pop(j)
        order.append(cur)
    p = [0] + order + [0]
    improved = True
    while improved and len(order) > 2:
        improved = False
        for i in range(1, len(p) - 2):
            for j in range(i + 1, len(p) - 1):
                d = (_pc(p[i - 1] ^ p[j]) + _pc(p[i] ^ p[j + 1])
                     - _pc(p[i - 1] ^ p[i]) - _pc(p[j] ^ p[j + 1]))
                if d < 0:
                    p[i:j + 1] = p[i:j + 1][::-1]
                    improved = True
    order = p[1:-1]
    return order, sum(_pc(p[i] ^ p[i + 1]) for i in range(len(p) - 1))


def mux_gates(kind, ctrls, t, terms):
    """Uniformly controlled Ry / Rz on t: angle(c) = sum_S terms[S] chi_S(c)."""
    order, _ = walk([S for S in terms if S])
    g = []
    if 0 in terms and abs(terms[0]) > TOL:
        g.append((kind, t, terms[0]))
    cur = 0
    for S in order + [0]:
        for i in range(len(ctrls)):
            if ((S ^ cur) >> i) & 1:
                g.append(("cx", ctrls[i], t))
        cur = S
        if S:
            g.append((kind, t, terms[S]))
    return g


def mux_best(kind, ctrls, t, pts, vals):
    """Cheaper of the sparse fit and the full Mottonen multiplexor (don't-cares
    zeroing Walsh angles); returns (gates, CNOT)."""
    k = len(ctrls)
    terms = walsh_fit(k, pts, vals)
    gs = mux_gates(kind, ctrls, t, terms)
    cs = QN.cost(gs)
    if USE_OMP and k <= OMP_MAX_K:
        to = walsh_omp(k, pts, vals)
        if to is not None:
            go = mux_gates(kind, ctrls, t, to)
            if QN.cost(go) < cs:
                gs, cs = go, QN.cost(go)
    if k <= 12 and (1 << k) < cs:
        import qubit_w2 as QW2
        al = np.zeros(1 << k)
        al[np.asarray(pts, int)] = vals
        free = sorted(set(range(1 << k)) - set(int(p) for p in pts))
        gm, _ = QW2.mux_free(list(ctrls), t, list(al), free, 0)
        if kind == "rz":
            gm = [("rz",) + x[1:] if x[0] == "ry" else x for x in gm]
        if QN.cost(gm) < cs:
            return gm, QN.cost(gm)
    return gs, cs


def diag_gates(qubits, terms):
    """exp(i sum_S terms[S] chi_S(x)) up to a global phase.  Each term goes to the
    target in S that minimises the summed walk lengths (greedy over a few rules)."""
    best = None
    k = len(qubits)
    rules = [lambda S: S.bit_length() - 1, lambda S: (S & -S).bit_length() - 1]
    for rule in rules:
        groups = {}
        for S, b in terms.items():
            if S == 0:
                continue
            t = rule(S)
            groups.setdefault(t, {})[S & ~(1 << t)] = b
        g = []
        for t, d in groups.items():
            order, _ = walk([m for m in d if m])
            if 0 in d:
                g.append(("rz", qubits[t], -2.0 * d[0]))
            cur = 0
            for m in order + [0]:
                for i in range(k):
                    if ((m ^ cur) >> i) & 1:
                        g.append(("cx", qubits[i], qubits[t]))
                cur = m
                if m:
                    g.append(("rz", qubits[t], -2.0 * d[m]))
        if best is None or QN.cost(g) < QN.cost(best):
            best = g
    return best


# ----------------------------------------------------------------------------
# the pair term
# ----------------------------------------------------------------------------
def class_layers(L: Layout, dE_tol):
    """layers[c] = {pcode: (theta-free lam, {z1code: amp})}; also all occurring pcodes."""
    layers = []
    occ = set()
    for b in Wt.z_blocks(L.modes):
        pc = L.pcode(b.Z)
        occ.add(pc)
        if b.null:
            continue
        classes = [list(range(b.size))] if dE_tol is None else Wt.energy_classes(b.energies, dE_tol)
        j = 0
        for c in classes:
            lam, fh = (b.lam, b.fhat) if dE_tol is None else Wt.class_vectors(b, c)
            if lam <= 0:
                continue
            amp = {}
            for i, a in zip(c, fh):
                if abs(a) > 1e-12:
                    amp[L.zcode(b.pairs[i][0])] = complex(a)
            while len(layers) <= j:
                layers.append({})
            layers[j][pc] = (float(lam), amp)
            j += 1
    return layers, sorted(occ)


def tree_level(L, layer, prev, b):
    """Constrained nodes of the level that sets z1 bit b after the set ``prev``."""
    nP = len(L.P)
    pb = [q for q in range(len(L.z1)) if (prev >> q) & 1]
    nodes = {}
    for pc, (_, amp) in layer.items():
        acc = {}
        for code, a in amp.items():
            pre = sum(((code >> q) & 1) << i for i, q in enumerate(pb))
            w = acc.setdefault(pre, [0.0, 0.0])
            w[(code >> b) & 1] += abs(a) ** 2
        for pre, (w0, w1) in acc.items():
            nodes[pc | (pre << nP)] = 2.0 * math.atan2(math.sqrt(w1), math.sqrt(w0))
    ctrls = L.P + [L.z1[q] for q in pb]
    return ctrls, sorted(nodes), [nodes[p] for p in sorted(nodes)]


def build_tree(L, layer):
    nz = len(L.z1)
    memo = {}

    def lev(prev, b):
        key = (prev, b)
        if key not in memo:
            ctrls, pts, vals = tree_level(L, layer, prev, b)
            memo[key] = mux_best("ry", ctrls, L.z1[b], pts, vals)
        return memo[key]

    dp = {0: (0, [])}
    for S in sorted(range(1, 1 << nz), key=_pc):
        best = None
        for b in range(nz):
            if (S >> b) & 1:
                prev = S & ~(1 << b)
                c = dp[prev][0] + lev(prev, b)[1]
                if best is None or c < best[0]:
                    best = (c, dp[prev][1] + [b])
        dp[S] = best
    cost, order = dp[(1 << nz) - 1]
    gates, prev, levels = [], 0, []
    for b in order:
        g, c = lev(prev, b)
        gates += g
        levels.append({"bit": b, "cnot": c, "nodes": len(tree_level(L, layer, prev, b)[1])})
        prev |= 1 << b
    return gates, {"cnot": cost, "order": order, "levels": levels}


def build_phase(L, layers):
    """Phi on (P, z1): phases of every class on its support, one free phase per block."""
    nP = len(L.P)
    pts, vals, blk = [], [], []
    for c, layer in enumerate(layers):
        for pc, (_, amp) in layer.items():
            for code, a in amp.items():
                pts.append(pc | (code << nP))
                vals.append(float(np.angle(a)))
                blk.append((c, pc))
    ub = sorted(set(blk))
    F = np.zeros((len(pts), len(ub)))
    for i, bk in enumerate(blk):
        F[i, ub.index(bk)] = 1.0
    terms = walsh_fit(nP + len(L.z1), pts, vals, free_cols=F, skip_empty=True)
    g = diag_gates(L.P + L.z1, terms)
    if USE_OMP and nP + len(L.z1) <= OMP_MAX_K:
        to = walsh_omp(nP + len(L.z1), pts, vals, free_cols=F, skip_empty=True)
        if to is not None:
            go = diag_gates(L.P + L.z1, to)
            if QN.cost(go) < QN.cost(g):
                g, terms = go, to
    return g, len(terms)


def frame_map(L, frame, code, pc):
    """z1 code after the CNOT frame (list of (src, j): src = ('z', i) or ('P', i))."""
    for (kind, i), j in frame:
        bit = (code >> i) & 1 if kind == "z" else (pc >> i) & 1
        code ^= bit << j
    return code


def frame_gates(L, frame):
    return [("cx", L.z1[i] if kind == "z" else L.P[i], L.z1[j]) for (kind, i), j in frame]


def apply_frame(L, layers, frame):
    if not frame:
        return layers
    return [{pc: (lam, {frame_map(L, frame, c, pc): a for c, a in amp.items()})
             for pc, (lam, amp) in layer.items()} for layer in layers]


def tree_proxy(L, layer):
    """DP over bit orders of sum_levels (constrained nodes, or 0 if all angles are equal)."""
    nz = len(L.z1)
    pcs, codes, w = [], [], []
    for pc, (_, amp) in layer.items():
        for c, a in amp.items():
            pcs.append(pc)
            codes.append(c)
            w.append(abs(a) ** 2)
    pcs, codes, w = np.array(pcs, np.int64), np.array(codes, np.int64), np.array(w)
    lev = {}
    for prev in range(1 << nz):
        key = (pcs << nz) | (codes & prev)
        u, inv = np.unique(key, return_inverse=True)
        tot = np.bincount(inv, w, len(u))
        for b in range(nz):
            if (prev >> b) & 1:
                continue
            w1 = np.bincount(inv, w * ((codes >> b) & 1), len(u))
            fr = w1 / tot
            lev[(prev, b)] = 0 if np.ptp(fr) < 1e-12 else len(u)
    dp = {0: 0}
    for S in sorted(range(1, 1 << nz), key=_pc):
        dp[S] = min(dp[S & ~(1 << b)] + lev[(S & ~(1 << b), b)] for b in range(nz) if (S >> b) & 1)
    return dp[(1 << nz) - 1]


def frame_search(L, layers, max_cx=12, log=None):
    """Greedy CNOT frame on z1 (sources: z1 bits and P bits), scored by
    2 * sum_c tree_proxy + 2 * len(frame)."""
    frame = []
    cur = 2 * sum(tree_proxy(L, ly) for ly in layers)
    cands = [(("z", i), j) for i in range(len(L.z1)) for j in range(len(L.z1)) if i != j]
    cands += [(("P", i), j) for i in range(len(L.P)) for j in range(len(L.z1))]
    hist = [cur]
    while len(frame) < max_cx:
        best = None
        for cnd in cands:
            f = frame + [cnd]
            sc = 2 * sum(tree_proxy(L, ly) for ly in apply_frame(L, layers, f)) + 2 * len(f)
            if best is None or sc < best[0]:
                best = (sc, cnd)
        if best[0] >= cur + 2 * len(frame):
            break
        frame.append(best[1])
        cur = best[0] - 2 * len(frame)
        hist.append(cur)
        if log:
            log(f"frame {len(frame)}: {best[1]} proxy {cur}")
    return frame, hist


def pair_term(modes, params, t, dE_tol=0.3, frame=None, sym=None):
    L = Layout(modes)
    layers, occ = class_layers(L, dE_tol)
    if frame == "search":
        frame, _ = frame_search(L, layers)
    frame = list(frame or [])
    Ph, nph = build_phase(L, apply_frame(L, layers, frame))
    Sg = []
    if sym == "y":
        if frame:
            raise NotImplementedError("frame with sym")
        layers, occ = reflect_layers(L, layers, occ)
        Sg = sym_gates(L)
    layers = apply_frame(L, layers, frame)
    parts = {}
    A = adder_gates(L) + frame_gates(L, frame)
    Q = q_gates(L)
    body = []
    psi = {pc: 0.0 for pc in occ}
    trees = []
    ctrls_g = [(q, 0) for q in L.z1] + [(L.t1, 0)]
    for c, layer in enumerate(layers):
        Tg, info = build_tree(L, layer)
        trees.append(info)
        lad, gw = ladder(ctrls_g, L.lad)
        th = {pc: 2.0 * params.mu * layer[pc][0] * t if pc in layer else 0.0 for pc in occ}
        for pc in occ:
            psi[pc] += -th[pc] / 2.0
        Rg, _ = mux_best("rz", L.P, gw, occ, [-th[pc] for pc in occ])
        body += QS.inverse(Tg) + lad + Rg + QS.inverse(lad) + Tg
        parts.setdefault("trees", 0)
        parts["trees"] += 2 * QN.cost(Tg)
        parts.setdefault("flags", 0)
        parts["flags"] += 2 * QN.cost(lad)
        parts.setdefault("rz_g", 0)
        parts["rz_g"] += QN.cost(Rg)
    pterms = walsh_fit(len(L.P), occ, [psi[pc] for pc in occ])
    Psi = diag_gates(L.P, pterms)            # drops the S = 0 term: a global phase
    gates = (A + Q + QS.inverse(Ph) + Sg + body + Psi + QS.inverse(Sg) + Ph + QS.inverse(Q)
             + QS.inverse(A))
    parts.update(adder=2 * QN.cost(adder_gates(L)), frame=2 * len(frame), flavor_q=2 * QN.cost(Q),
                 sym=2 * QN.cost(Sg), phase_W=2 * QN.cost(Ph),
                 psi=QN.cost(Psi), phase_terms=nph)
    parts["total"] = QN.cost(gates)
    info = {"layout": {"nx": L.nx, "ny": L.ny, "npx": L.npx, "npy": L.npy,
                       "qubits": L.nq_sym if sym else L.nq,
                       "register_qubits": L.n_reg},
            "layers": len(layers), "terms": sum(len(x) for x in layers),
            "amps": sum(len(v[1]) for x in layers for v in x.values()),
            "occupied_P": len(occ), "trees": trees, "parts": parts, "frame": frame,
            "global_phase": float(pterms.get(0, 0.0))}
    return gates, L, info


# ----------------------------------------------------------------------------
# sparse batched simulator and verification
# ----------------------------------------------------------------------------
class SpSim:
    def __init__(self, keys, amps):
        self.k = np.asarray(keys, np.int64)
        self.a = np.asarray(amps, complex)

    def _bit(self, q):
        return (self.k >> q) & 1

    def _mask(self, ctrls):
        m = np.ones(len(self.k), bool)
        for q, v in ctrls:
            m &= self._bit(q) == v
        return m

    def _flip(self, m, t):
        self.k[m] ^= np.int64(1) << t

    def _one(self, U, t, ctrls=()):
        m = self._mask(ctrls)
        b = self._bit(t)[m]
        k0 = self.k[m] & ~(np.int64(1) << t)
        a = self.a[m]
        keys = np.concatenate([self.k[~m], k0, k0 | (np.int64(1) << t)])
        amps = np.concatenate([self.a[~m], U[0, b] * a, U[1, b] * a])
        u, inv = np.unique(keys, return_inverse=True)
        A = np.bincount(inv, amps.real, len(u)) + 1j * np.bincount(inv, amps.imag, len(u))
        keep = np.abs(A) > 1e-13
        self.k, self.a = u[keep], A[keep]

    def run(self, gates):
        for g in gates:
            k = g[0]
            if k == "x":
                self._flip(np.ones(len(self.k), bool), g[1])
            elif k == "cx":
                self._flip(self._bit(g[1]) == 1, g[2])
            elif k in ("and", "unand"):
                self._flip((self._bit(g[1]) == g[4]) & (self._bit(g[2]) == g[5]), g[3])
            elif k == "mcx":
                self._flip(self._mask(g[1]), g[2])
            elif k == "rz":
                b = self._bit(g[1])
                self.a *= np.where(b == 1, np.exp(0.5j * g[2]), np.exp(-0.5j * g[2]))
            elif k == "ry":
                self._one(QW._ry(g[2]), g[1])
            elif k == "u":
                self._one(np.asarray(g[2], complex), g[1])
            else:
                raise ValueError(k)
        return self


def verify(gates, L: Layout, params, t, dE_tol=0.3, gphase=0.0):
    """Max |circuit - U_pair_rank1| over all physical columns, and the max leak."""
    M = len(L.modes)
    U = EV.U_pair_rank1(L.modes, params, t, dE_tol=dE_tol).tocsc()
    cols, keys = [], []
    for a1 in range(NF):
        for m1 in range(M):
            for a2 in range(NF):
                for m2 in range(M):
                    cols.append((a1 * M + m1) * (NF * M) + (a2 * M + m2))
                    keys.append(L.key(a1, L.modes[m1], a2, L.modes[m2]))
    NQ = L.nq_sym
    S = SpSim([k | (i << NQ) for i, k in enumerate(keys)], np.ones(len(keys)))
    S.run(gates)
    back = {k: r for r, k in zip(cols, keys)}
    col_of = (S.k >> NQ).astype(int)
    low = S.k & ((np.int64(1) << NQ) - 1)
    a_all = S.a * np.exp(1j * gphase)
    err, leak = 0.0, np.zeros(len(cols))
    got = [dict() for _ in cols]
    for ci, lk, a in zip(col_of, low, a_all):
        r = back.get(int(lk))
        if r is None:
            leak[ci] += abs(a) ** 2
        else:
            got[ci][r] = a
    for i, c in enumerate(cols):
        col = U[:, c].toarray().ravel()
        rows = set(np.nonzero(np.abs(col) > 1e-14)[0].tolist()) | set(got[i])
        for r in rows:
            err = max(err, abs(got[i].get(r, 0.0) - col[r]))
    return {"max_err": float(err), "max_leak": float(np.sqrt(leak.max())), "columns": len(cols)}
