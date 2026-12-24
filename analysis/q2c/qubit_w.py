"""Q2c: a qubit-native W for the collective step.

The qutrit W (qnu.twirl.build_W) is a fixed unitary on one momentum register with
W|c1> = chat, W|c2> = shat (real frame; any completion).  Here the register is
binary and W is built from qubit gates.

Encoding (grids symmetric under zy -> -zy, chat even, shat odd: the 11- and
20-mode grids):
  * mirror pairs (zx, +zy), (zx, -zy) with zy > 0 get a pair index m = 0..P-1 and a
    sign bit s (0: +zy, 1: -zy); the modes with zy = 0 get m = P..P+S-1 with s = 0;
  * (1, 1) is pair m = 0, so c1 = (m = 0, s = 0) and c2 = (m = 0, s = 1) differ only in s;
  * qubits: s (qubit 0) and m (n_m = ceil(log2(P + S)) bits, qubits 1..n_m, LSB first);
    basis index = s + 2 m.
  W = Y P, as the qutrit reflection split:
  * P (first): on s = 0 prepare a = half vector of chat on m (sqrt2 chat(m, +) for pairs,
    chat for zy = 0); on s = 1 prepare b = sqrt2 shat(m, +) on the pairs.  One real
    state-preparation tree on the m bits, every level a uniformly controlled Ry on the
    next m bit with controls s and the higher m bits (Mottonen et al.,
    quant-ph/0407010: 2^k Ry and 2^k CNOT for k controls, no T).
  * Y (second): H on s, controlled on [m < P].  The predicate is split into disjoint
    binary prefixes; each prefix is a multi-controlled H (AND ladder of temporary
    ANDs, 4 T each and 0 T to uncompute (Gidney, arXiv:1709.06648), then one CH,
    2 T).  For P a power of two it is one prefix.
Generic grids (no symmetry; the 28-mode grid): W = A R with A|0> = chat (tree) and
R = 1 - 2|w><w|, w = (|1> - A^T shat)/|.|, which fixes |0> and maps |1> -> A^T shat.
R = B (1 - 2|0><0|) B^T with B|0> = w (tree); 1 - 2|0><0| is a multi-controlled Z.

Costs counted (fault tolerant, qubits): fixed-angle Ry rotations (nonzero angles
after the Mottonen transform), CNOT, T (temporary ANDs 4 T, CH 2 T), qubits (data and
the AND ancillas).  The exact unitary of every circuit is built and checked against
chat / shat (``verify``).
"""
from __future__ import annotations

import math

import numpy as np

TOL = 1e-12


# ----------------------------------------------------------------------------
# a tiny qubit circuit: gates are tuples, exact unitaries by matrix products
# ----------------------------------------------------------------------------
def _ry(t):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -s], [s, c]])


H1 = np.array([[1, 1], [1, -1]]) / math.sqrt(2)


def _apply(U, gate, n):
    """Apply one gate to a (2^n, d) array of columns (qubit q = bit q of the index)."""
    kind = gate[0]
    dim = 2 ** n
    idx = np.arange(dim)
    out = U.copy()
    if kind in ("ry", "h", "mch", "mcry"):
        if kind == "ry":
            q, G, ctrls = gate[1], _ry(gate[2]), ()
        elif kind == "h":
            q, G, ctrls = gate[1], H1, ()
        elif kind == "mch":
            q, G, ctrls = gate[2], H1, gate[1]
        else:
            q, G, ctrls = gate[2], _ry(gate[3]), gate[1]
        ok = np.ones(dim, bool)
        for (c, v) in ctrls:
            ok &= ((idx >> c) & 1) == v
        lo = ok & (((idx >> q) & 1) == 0)
        i0 = idx[lo]
        i1 = i0 | (1 << q)
        a0, a1 = U[i0].copy(), U[i1].copy()
        out[i0] = G[0, 0] * a0 + G[0, 1] * a1
        out[i1] = G[1, 0] * a0 + G[1, 1] * a1
        return out
    if kind == "cx":
        c, t = gate[1], gate[2]
        sel = ((idx >> c) & 1) == 1
        i0 = idx[sel & (((idx >> t) & 1) == 0)]
        i1 = i0 | (1 << t)
        out[i0], out[i1] = U[i1].copy(), U[i0].copy()
        return out
    if kind == "mcz0":                 # -1 on the all-zero state of the given qubits
        qs_ = gate[1]
        sel = np.ones(dim, bool)
        for q in qs_:
            sel &= ((idx >> q) & 1) == 0
        out[sel] = -U[sel]
        return out
    raise ValueError(kind)


def unitary(gates, n):
    U = np.eye(2 ** n)
    for g in gates:
        U = _apply(U, g, n)
    return U


# ----------------------------------------------------------------------------
# uniformly controlled Ry (Mottonen)
# ----------------------------------------------------------------------------
def _gray(i):
    return i ^ (i >> 1)


def mux_ry(ctrls, t, alphas):
    """Uniformly controlled Ry on target t: angle alphas[j] when the controls read j
    (ctrls[0] = LSB of j).  Gates: 2^k (Ry, CNOT) pairs; returns the gate list."""
    k = len(ctrls)
    if k == 0:
        return [("ry", t, float(alphas[0]))] if abs(alphas[0]) > TOL else []
    K = 2 ** k
    M = np.array([[(-1) ** bin(j & _gray(i)).count("1") for j in range(K)] for i in range(K)])
    theta = M @ np.asarray(alphas, float) / K
    gates = []
    for i in range(K):
        if abs(theta[i]) > TOL:
            gates.append(("ry", t, float(theta[i])))
        bit = int(math.log2(_gray(i) ^ _gray((i + 1) % K)))
        gates.append(("cx", ctrls[bit], t))
    return gates


def tree_prep(vec_by_ctrl, data_qubits, extra_ctrls=()):
    """Real state preparation from |0> on ``data_qubits`` (LSB first), multiplexed on
    ``extra_ctrls``: vec_by_ctrl[j] is the target vector (length 2^len(data)) for
    control value j.  Levels from the top data bit down, each a uniformly controlled
    Ry with controls extra_ctrls + the higher data bits."""
    nd = len(data_qubits)
    ne = len(extra_ctrls)
    gates = []
    for lev in range(nd):
        tq = nd - 1 - lev                      # data bit index being set
        higher = list(range(nd - 1, tq, -1))   # already set bits, top first
        ctrls = list(extra_ctrls) + [data_qubits[b] for b in reversed(higher)]
        alphas = []
        for j in range(2 ** (ne + lev)):
            je, jh = j % (2 ** ne), j >> ne     # extra value, higher-bit value (LSB = lowest higher bit)
            v = np.asarray(vec_by_ctrl[je], float)
            hv = {b: (jh >> i) & 1 for i, b in enumerate(reversed(higher))}
            sel0, sel1 = [], []
            for x in range(2 ** nd):
                if all(((x >> b) & 1) == hv[b] for b in higher):
                    (sel1 if (x >> tq) & 1 else sel0).append(x)
            if lev == nd - 1:                    # leaf level: signed amplitudes
                x0, x1 = v[sel0[0]], v[sel1[0]]
            else:
                x0, x1 = np.linalg.norm(v[sel0]), np.linalg.norm(v[sel1])
            alphas.append(2 * math.atan2(x1, x0) if abs(x0) + abs(x1) > TOL else 0.0)
        gates += mux_ry(ctrls, data_qubits[tq], alphas)
    return gates


# ----------------------------------------------------------------------------
# encodings and W
# ----------------------------------------------------------------------------
def _nbits(x):
    return max(1, math.ceil(math.log2(x))) if x > 1 else 1


def symmetric(tw) -> bool:
    modes = [tuple(z) for z in tw.modes]
    for i, z in enumerate(modes):
        mz = (z[0], -z[1])
        if mz not in modes:
            return False
        j = modes.index(mz)
        if abs(tw.chat[i] - tw.chat[j]) > 1e-12 or abs(tw.shat[i] + tw.shat[j]) > 1e-12:
            return False
    return True


def encoding(tw) -> dict:
    """Binary codes of the modes (module docstring)."""
    modes = [tuple(int(c) for c in z) for z in tw.modes]
    if symmetric(tw):
        pos = sorted([z for z in modes if z[1] > 0], key=lambda z: (z != (1, 1), z))
        zero = sorted(z for z in modes if z[1] == 0)
        P, S = len(pos), len(zero)
        nm = _nbits(P + S)
        code = {}
        for m, z in enumerate(pos):
            code[z] = 2 * m
            code[(z[0], -z[1])] = 2 * m + 1
        for i, z in enumerate(zero):
            code[z] = 2 * (P + i)
        return {"kind": "mirror", "P": P, "S": S, "nm": nm, "n": nm + 1, "code": code,
                "c1": code[(1, 1)], "c2": code[(1, -1)]}
    n = _nbits(len(modes))
    order = sorted(modes, key=lambda z: (z not in ((1, 1), (1, -1)), z != (1, 1), z))
    code = {z: i for i, z in enumerate(order)}
    return {"kind": "generic", "n": n, "code": code, "c1": 0, "c2": 1}


def target_columns(tw, enc) -> tuple:
    n = enc["n"]
    ch, sh = np.zeros(2 ** n), np.zeros(2 ** n)
    for i, z in enumerate(tw.modes):
        c = enc["code"][tuple(int(v) for v in z)]
        ch[c], sh[c] = tw.chat[i], tw.shat[i]
    return ch, sh


def _prefixes_below(P, nm):
    """Disjoint binary prefixes (list of [(bit, value)], top bits) covering m < P."""
    out = []
    for b in range(nm - 1, -1, -1):
        if (P >> b) & 1:
            pre = [(bb, (P >> bb) & 1) for bb in range(nm - 1, b, -1)] + [(b, 0)]
            out.append(pre)
    return out


def build_qubit_W(tw) -> dict:
    """Gates (time order) and encoding of the qubit-native W."""
    enc = encoding(tw)
    ch, sh = target_columns(tw, enc)
    if enc["kind"] == "mirror":
        P, nm = enc["P"], enc["nm"]
        r2 = math.sqrt(2)
        a, b = np.zeros(2 ** nm), np.zeros(2 ** nm)
        for m in range(P):
            a[m] = r2 * ch[2 * m]
            b[m] = r2 * sh[2 * m]
        for m in range(P, P + enc["S"]):
            a[m] = ch[2 * m]
        mq = list(range(1, nm + 1))
        gates = tree_prep([a, b], mq, extra_ctrls=[0])
        ygates = []
        for pre in _prefixes_below(P, nm):
            ygates.append(("mch", [(mq[bit], v) for bit, v in pre], 0))
        return {"enc": enc, "gates": gates + ygates, "P_gates": len(gates), "Y": ygates}
    n = enc["n"]
    q = list(range(n))
    A = tree_prep([ch], q)
    UA = unitary(A, n)
    v = UA.T @ sh
    e1 = np.zeros(2 ** n)
    e1[1] = 1.0
    w = e1 - v
    if np.linalg.norm(w) < 1e-12:
        R = []
    else:
        w /= np.linalg.norm(w)
        B = tree_prep([w], q)
        Binv = [(g[0], g[1], -g[2]) if g[0] == "ry" else g for g in reversed(B)]
        R = Binv + [("mcz0", q)] + B
    return {"enc": enc, "gates": R + A, "P_gates": len(A), "Y": []}


def verify(tw, Wq) -> dict:
    enc = Wq["enc"]
    ch, sh = target_columns(tw, enc)
    U = unitary(Wq["gates"], enc["n"])
    e1 = float(np.abs(U[:, enc["c1"]] - ch).max())
    e2 = float(np.abs(U[:, enc["c2"]] - sh).max())
    unit = float(np.abs(U.T @ U - np.eye(len(U))).max())
    return {"err_c1": e1, "err_c2": e2, "unitarity": unit}


def cost(Wq) -> dict:
    """Fault-tolerant count of one W (W^dag: the same)."""
    rot = cx = T = anc = 0
    for g in Wq["gates"]:
        if g[0] == "ry":
            rot += 1
        elif g[0] == "cx":
            cx += 1
        elif g[0] == "mch":
            k = len(g[1])
            T += 4 * max(k - 1, 0) + 2           # AND ladder (k-1 ANDs) + CH
            cx += 2 * max(k - 1, 0) + 2
            anc = max(anc, max(k - 1, 0))
        elif g[0] == "mcz0":
            k = len(g[1]) - 1                     # C^k Z on k+1 qubits
            T += 4 * max(k - 1, 0)
            cx += 2 * max(k - 1, 0) + 1
            anc = max(anc, max(k - 1, 0))
    return {"rotations": rot, "cnot": cx, "T": T, "data_qubits": Wq["enc"]["n"],
            "ancillas": anc}
