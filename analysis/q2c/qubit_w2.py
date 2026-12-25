"""Q2c-opt: a parameter-lean qubit W and a linear-phase T^dag (field encoding).

Encoding of one register (2D grids, flux or full):
  * qubit 0 = s, the sign of z_y (s = 1 iff z_y < 0; z_y = 0 has s = 0);
  * then the field X = z_x - z_x,min (nx bits, LSB first), then Y = |z_y| (ny bits);
  * code = s + 2 (X + 2^nx Y).  Unused codes are free.
  The twirl label is linear, ell = a . z, and z_y = (1 - 2 s) Y, so
  T^dag = exp(-2 pi i ell / L) is a sum of Z terms on the X bits, ZZ terms on (s, Y bit)
  and one Z on s: at most nx + ny + 1 rotations, independent of the grid density.
W (domain codes c1 = 0, c2 = 1, i.e. s = 0 / 1 with m = 0, so the flags test m = 0):
  chat ~ cos(phi/2) is even and shat ~ sin(phi/2) odd under z_y -> -z_y, except on the
  negative z_x axis (phi = pi, full grids only), where chat = 0 and shat carries an
  even part.  Hence W = F Y P:
  * P: on s = 0 prepare a(m) (sqrt2 chat(z+) on the pairs Y > 0, chat on Y = 0); on
    s = 1 prepare b(m) (sqrt2 shat(z+) on the pairs, shat on Y = 0).  One real
    state-preparation tree on the m bits multiplexed on s.  A node needs an angle only
    if both of its subtrees carry weight; empty subtrees are don't-cares.  Each level
    is built in the cheaper of two forms:
      - Mottonen multiplexor (2^k CNOT), its don't-cares chosen to zero Walsh angles;
      - indicator form: Ry = V Rz V^dag (V Clifford) and, per active node j,
        controlled-Rz(alpha_j) = Rz(alpha_j / 2) * [Rz(+-alpha_j / 2) by the node
        pattern], i.e. one ZZ rotation per node (pattern by an AND ladder, exact T)
        plus one Rz per level.  About (nodes with two non-empty subtrees) + (levels)
        rotations, close to the parameter count.
  * Y: H on s for the pairs (H on s, then a multi-controlled H on the Y = 0 codes
    that carry weight; disjoint cubes, empty codes are don't-cares).
  * F: X on s on the Y = 0 codes where b carries weight (negative z_x axis), moving them
    from s = 1 (not a mode code) to s = 0, where a is zero.
Gate kinds are those of qubit_step (plus 'mcx' and 'pzz').  Every W is checked by its
exact unitary (``verify``).
"""
from __future__ import annotations

import math

import numpy as np

import qubit_step as QS
import qubit_w as QW

TOL = 1e-12
SQ2 = math.sqrt(2.0)
_S = np.diag([1, 1j])
VCL = _S @ QW.H1                                  # Ry(a) = VCL Rz(a) VCL^dag


def _bits(x):
    return max(1, int(x).bit_length())


# ----------------------------------------------------------------------------
# encoding
# ----------------------------------------------------------------------------
def encoding(tw) -> dict:
    modes = [tuple(int(c) for c in z) for z in tw.modes]
    if len(modes[0]) != 2:
        raise NotImplementedError("2D grids only")
    xmin = min(z[0] for z in modes)
    xmax = max(z[0] for z in modes)
    ymax = max(abs(z[1]) for z in modes)
    nx, ny = _bits(xmax - xmin), _bits(ymax)
    code = {}
    for z in modes:
        s = 1 if z[1] < 0 else 0
        code[z] = s + 2 * ((z[0] - xmin) + (abs(z[1]) << nx))
    return {"kind": "field", "n": 1 + nx + ny, "nx": nx, "ny": ny, "xmin": xmin,
            "code": code, "c1": 0, "c2": 1}


def decode(enc, x):
    s, m = x & 1, x >> 1
    X, Y = m & ((1 << enc["nx"]) - 1), m >> enc["nx"]
    return s, X, Y, (X + enc["xmin"], (1 - 2 * s) * Y)


# ----------------------------------------------------------------------------
# helpers: cube covers and multiplexed rotations
# ----------------------------------------------------------------------------
def cubes(bits, target, forbid):
    """Disjoint patterns [(qubit, value)] over ``bits`` (LSB first) whose union contains
    every value in ``target`` and none in ``forbid`` (others free)."""
    out = []

    def rec(level, prefix, tset, fset):
        if not tset:
            return
        if not fset:
            out.append([(bits[b], v) for b, v in prefix])
            return
        b = level
        for v in (0, 1):
            rec(level - 1, prefix + [(b, v)],
                {x for x in tset if (x >> b) & 1 == v}, {x for x in fset if (x >> b) & 1 == v})

    rec(len(bits) - 1, [], set(target), set(forbid))
    return out


def _kind_cost(th, R):
    k = QS._angle_kind(th)
    return R if k == "rot" else (1 if k == "T" else 0)


def mux_free(ctrls, t, alphas, free, R):
    """Mottonen multiplexed Ry with don't-care entries ``free`` (indices) chosen to zero
    Walsh angles.  Returns (gates, score)."""
    k = len(ctrls)
    al = np.array(alphas, float)
    if k == 0:
        g = [("ry", t, float(al[0]))] if abs(al[0]) > TOL else []
        return g, sum(_kind_cost(x[2], R) for x in g)
    K = 2 ** k
    Mx = np.array([[(-1) ** bin(j & QW._gray(i)).count("1") for j in range(K)] for i in range(K)], float)
    free = sorted(set(free))
    if free:
        al[free] = 0.0
        th = Mx @ al / K
        E = Mx[:, free] / K
        cand = sorted(range(K), key=lambda i: -abs(th[i]))
        Z = []
        for i in cand:
            trial = Z + [i]
            if np.linalg.matrix_rank(E[trial], 1e-9) == len(trial):
                Z = trial
            if len(Z) == len(free):
                break
        f = np.linalg.lstsq(E[Z], -th[Z], rcond=None)[0]
        al[free] = f
    th = Mx @ al / K
    gates = []
    for i in range(K):
        if abs(math.remainder(th[i], 4 * math.pi)) > TOL:
            gates.append(("ry", t, float(th[i])))
        bit = int(math.log2(QW._gray(i) ^ QW._gray((i + 1) % K)))
        gates.append(("cx", ctrls[bit], t))
    return gates, sum(_kind_cost(g[2], R) for g in gates if g[0] == "ry")


def mux_ind(ctrls, t, nodes, R):
    """Indicator form: nodes = {pattern index j: alpha_j} (others 0 or free).
    Returns (gates, score)."""
    act = {j: a for j, a in nodes.items() if abs(math.remainder(a, 4 * math.pi)) > TOL}
    if not act:
        return [], 0
    k = len(ctrls)
    g = [("u", t, VCL.conj().T, "clifford")]
    score = 0
    tot = 0.0
    for j, a in act.items():
        pat = [(ctrls[i], (j >> i) & 1) for i in range(k)]
        g.append(("pzz", pat, t, a / 2))
        score += _kind_cost(a / 2, R) + 4 * max(k - 1, 0)
        tot += a / 2
    g.append(("rz", t, tot))
    score += _kind_cost(tot, R)
    g.append(("u", t, VCL, "clifford"))
    return g, score


def tree_sparse(vecs, mq, sq, R=83, score=None):
    """Real state preparation of vecs[s] (length 2^len(mq)) on the m qubits ``mq``
    (LSB first), multiplexed on the single qubit ``sq`` (s = 0, 1); level by level, the
    cheaper of mux_free / mux_ind (score = R per rotation + T, or ``score(gates)`` if
    given, e.g. the near-term CNOT count of qubit_nt)."""
    nd = len(mq)
    gates, report = [], []
    for lev in range(nd):
        tb = nd - 1 - lev                         # m bit being set
        higher = list(range(nd - 1, tb, -1))      # set bits, top first
        ctrls = [sq] + [mq[b] for b in reversed(higher)]   # ctrl index 0 = s, then low..high
        K = 2 ** (1 + lev)
        alphas, free, nodes = [], [], {}
        for j in range(K):
            sv, jh = j & 1, j >> 1
            v = np.asarray(vecs[sv], float)
            hv = {b: (jh >> i) & 1 for i, b in enumerate(reversed(higher))}
            sel = [x for x in range(2 ** nd) if all(((x >> b) & 1) == hv[b] for b in higher)]
            s0 = [x for x in sel if not (x >> tb) & 1]
            s1 = [x for x in sel if (x >> tb) & 1]
            if lev == nd - 1:
                x0, x1 = v[s0[0]], v[s1[0]]
                w0, w1 = abs(x0), abs(x1)
            else:
                x0, x1 = np.linalg.norm(v[s0]), np.linalg.norm(v[s1])
                w0, w1 = x0, x1
            if w0 + w1 < TOL:
                alphas.append(0.0)
                free.append(j)
                continue
            a = 2 * math.atan2(x1, x0)
            alphas.append(a)
            nodes[j] = a
        gA, sA = mux_free(ctrls, mq[tb], alphas, free, R)
        gB, sB = mux_ind(ctrls, mq[tb], nodes, R)
        if score is not None:
            sA, sB = score(gA), score(gB)
        use = "ind" if sB < sA else "mux"
        gates += gB if use == "ind" else gA
        report.append({"level": lev, "use": use, "nodes": len([a for a in nodes.values() if abs(a) > TOL]),
                       "score_mux": sA, "score_ind": sB})
    return gates, report


# ----------------------------------------------------------------------------
# W, T^dag
# ----------------------------------------------------------------------------
def build_W(tw, R=83, score=None) -> dict:
    enc = encoding(tw)
    n, nx = enc["n"], enc["nx"]
    nm = n - 1
    a, b = np.zeros(2 ** nm), np.zeros(2 ** nm)
    seen = {}
    for i, z in enumerate(tw.modes):
        z = tuple(int(c) for c in z)
        x = enc["code"][z]
        s, X, Y, _ = decode(enc, x)
        m = x >> 1
        if Y > 0:
            if s == 0:
                a[m] += SQ2 * tw.chat[i]
                b[m] += SQ2 * tw.shat[i]
            seen.setdefault(m, {})[s] = (tw.chat[i], tw.shat[i])
        else:
            a[m] = tw.chat[i]
            b[m] = tw.shat[i]
            if abs(tw.chat[i]) > 1e-12 and abs(tw.shat[i]) > 1e-12:
                raise ValueError(f"mode {z}: chat and shat both nonzero on z_y = 0")
    for m, d in seen.items():                      # parity of the pairs
        (c0, s0), (c1, s1) = d[0], d[1]
        if abs(c0 - c1) > 1e-10 or abs(s0 + s1) > 1e-10:
            raise ValueError("chat not even / shat not odd on a mirror pair")
    mq = list(range(1, n))
    ybits = [mq[nx + i] for i in range(enc["ny"])]
    P, rep = tree_sparse([a, b], mq, 0, R, score)
    y0 = [m for m in range(2 ** nm) if (m >> nx) == 0]
    keep = [m >> nx << nx for m in y0 if abs(a[m]) + abs(b[m]) > TOL]   # Y = 0 codes with weight
    Yg = [("u", 0, QW.H1, "clifford")]
    if keep:                                       # undo H where Y = 0: H controlled on Y bits = 0
        Yg.append(("mch", [(q, 0) for q in ybits], 0))
    flip = [m for m in y0 if abs(b[m]) > TOL]
    forbid = [m for m in y0 if abs(a[m]) > TOL]
    Fg = []
    for pat in cubes(mq, flip, forbid + [m for m in range(2 ** nm) if (m >> nx) != 0]):
        Fg.append(("mcx", pat, 0))
    return {"enc": enc, "gates": P + Yg + Fg, "levels": rep, "P_gates": len(P),
            "a": a, "b": b}


def verify_W(tw, Wq) -> dict:
    enc = Wq["enc"]
    n = enc["n"]
    ch, sh = QW.target_columns(tw, enc)
    U = np.zeros((2 ** n, 2), complex)
    for col, x in enumerate((enc["c1"], enc["c2"])):
        psi = np.zeros(2 ** n, complex)
        psi[x] = 1
        U[:, col] = QS.Sim(n, psi).run(Wq["gates"]).psi.reshape(-1)
    return {"err_c1": float(np.abs(U[:, 0] - ch).max()), "err_c2": float(np.abs(U[:, 1] - sh).max())}


def T_gates(tw, enc, qubits, sign=-1):
    """exp(sign 2 pi i ell / L) on the field code, with the linear extension of ell to
    every code (so the Walsh form has only the linear terms)."""
    a = np.asarray(tw.a, float)
    ph = np.zeros(2 ** enc["n"])
    for x in range(len(ph)):
        z = decode(enc, x)[3]
        ph[x] = sign * 2 * np.pi * float(a @ np.array(z, float)) / tw.L_inner
    return QS.diag_gates(qubits, ph)[0]


def verify_T(tw, enc) -> float:
    n = enc["n"]
    G = T_gates(tw, enc, list(range(n)))
    psi = np.zeros(2 ** n, complex)
    xs = [enc["code"][tuple(int(v) for v in z)] for z in tw.modes]
    psi[xs] = 1
    o = QS.Sim(n, psi).run(G).psi.reshape(-1)
    ref = np.exp(-2j * np.pi * np.asarray(tw.ell, float) / tw.L_inner)
    r = o[xs] / ref
    return float(np.abs(r / r[0] - 1).max())


def point_gates(tw, Wq, L, ang, pairs="count"):
    pieces = QS.point_gates(tw, Wq, L, ang, pairs)
    enc = Wq["enc"]
    out = []
    for name, G in pieces:
        if name == "T^dag":
            G = sum((T_gates(tw, enc, L.mom[r]) for r in range(L.N)), [])
        out.append((name, G))
    return out


def W_cost(Wq) -> dict:
    c = QS.cost(Wq["gates"])
    c["data_qubits"] = Wq["enc"]["n"]
    c["ancillas"] = max(0, Wq["enc"]["n"] - 2)
    return c
