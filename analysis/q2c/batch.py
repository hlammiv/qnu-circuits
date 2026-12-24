"""Batched rotations across registers (both encodings).

At a twirl point every register gets the same W, T^dag and frame gates with the same
angles.  N copies of one rotation can be applied together by counting:

Qubits (Hamming-weight phasing; Gidney arXiv:1709.06648 adders, Kivlichan et al.,
Quantum 4, 296 (2020)):
  prod_r Rz(phi) on bits x_r  =  global phase x  exp(i phi sum_r x_r).
  The sum is computed by a tree of full adders (3 bits of weight 2^j -> sum bit of
  weight 2^j, carry of weight 2^(j+1); one temporary AND, 4 T) and half adders (2 -> 1,
  one AND), until one bit is left per weight; then Rz(2^j phi) on each output bit; the
  tree is undone with measured ANDs (0 T).  N rotations -> about log2 N + 1 rotations
  and 4 (N - 1) T.
  A Ry is a Clifford-conjugated Rz; a 'pzz' (Rz(+-phi) by a control pattern) is Rz(-phi)
  on the parity of the target and the pattern indicator (indicator by an AND ladder per
  register, kept while the batch runs).

Qutrits (level counting):
  diag(phi_0, phi_1, phi_2) on x = phi_0 + alpha t + beta t^2 with t = bal(x) in
  {0, 1, -1}, alpha = (phi_1 - phi_2) / 2, beta = (phi_1 + phi_2) / 2 - phi_0.
  So prod_r D(x_r) = global x exp(i alpha sum t_r + i beta sum t_r^2).  s_r = x_r^2
  (one C'(X), 3 T; cleared by Fourier measurement, 0 T).  Each sum by a tree of
  balanced-ternary compressors: 3 digits -> sum digit (SUM, Clifford) + carry
  t = hc(a, b) + hc(a + b, c) (two ftmbu.shift2 half carries, 9 T each with MBU),
  half compressors 2 -> 1 + carry; the carries are cleared by Fourier measurement
  with cubic-phase corrections (ftmbu.phase2, 3 T per half carry).  Then
  diag(1, e^{i th}, e^{-i th}) with th = alpha 3^j (or beta 3^j) on each output digit.
  N diagonals -> about 2 log3(2N + 1) diagonals and about 50 N T (24 N if beta = 0).

Checks (``check_qubit``, ``check_qutrit``) are exact statevector comparisons against
the unbatched product, ancillas clean, up to a global phase.
"""
from __future__ import annotations

import math

import numpy as np

import qubit_step as QS
import qubit_w2 as QW2

from qnu import arith as ar
from qnu import ftmbu as FM
from qnu import qutrit_sim as qsim
from qnu import stateprep as SP
from qnu.qutrit_sim import Circuit, SUM, SUM_DAG

TOL = 1e-12


# ============================================================================
# qubits
# ============================================================================
class Anc:
    """Ancilla allocator (fresh indices from ``start``)."""

    def __init__(self, start):
        self.next = start
        self.top = start

    def take(self):
        q = self.next
        self.next += 1
        self.top = max(self.top, self.next)
        return q


def hw_tree(bits, anc):
    """Full / half adder tree on ``bits``.  Returns (gates, outputs [(qubit, j)])."""
    buckets = {0: list(bits)}
    gates, out = [], []
    j = 0
    while j in buckets:
        b = buckets[j]
        while len(b) >= 3:
            a, bb, c = b.pop(0), b.pop(0), b.pop(0)
            t = anc.take()
            gates += [("cx", c, a), ("cx", c, bb), ("and", a, bb, t, 1, 1), ("cx", c, t),
                      ("cx", a, c), ("cx", bb, c)]
            b.append(c)
            buckets.setdefault(j + 1, []).append(t)
        if len(b) == 2:
            a, bb = b.pop(0), b.pop(0)
            t = anc.take()
            gates += [("and", a, bb, t, 1, 1), ("cx", a, bb)]
            b.append(bb)
            buckets.setdefault(j + 1, []).append(t)
        if b:
            out.append((b[0], j))
        j += 1
    return gates, out


def hw_phase(bits, phi, anc):
    """prod Rz(phi) on ``bits`` up to a global phase."""
    if len(bits) == 1:
        return [("rz", bits[0], phi)]
    G, out = hw_tree(bits, anc)
    R = [("rz", q, phi * 2 ** j) for q, j in out]
    return G + R + QS.inverse(G)


def batch_piece(per_reg, phi_ok=lambda g: QS._angle_kind(g[2] if g[0] != "pzz" else g[3]) == "rot",
                anc=None):
    """Batch a single-register piece given as per_reg[r] = gate list of register r
    (same gate sequence on every register).  Rotations of kind 'rot' are applied by
    hw_phase; everything else per register.  Returns the batched gate list."""
    N = len(per_reg)
    L0 = per_reg[0]
    out = []
    for i, g0 in enumerate(L0):
        gs = [per_reg[r][i] for r in range(N)]
        k = g0[0]
        if k in ("ry", "rz", "pzz") and phi_ok(g0) and N > 1:
            save = anc.next                         # every ancilla below is returned clean
            pre, post, bits = [], [], []
            if k == "rz":
                bits = [g[1] for g in gs]
                phi = g0[2]
            elif k == "ry":
                for g in gs:
                    pre.append(("u", g[1], QW2.VCL.conj().T, "clifford"))
                    post.append(("u", g[1], QW2.VCL, "clifford"))
                bits = [g[1] for g in gs]
                phi = g0[2]
            else:                                   # pzz: Rz(-phi) on t xor [match]
                phi = -g0[3]
                for g in gs:
                    pat, t = g[1], g[2]
                    if len(pat) == 1:
                        (c, v), = pat
                        pre.append(("cx", c, t))
                        post.append(("cx", c, t))
                        if v == 0:
                            pre.append(("x", t))
                            post.insert(0, ("x", t))
                    else:
                        lad, a = _ladder(pat, anc)
                        pre += lad + [("cx", a, t)]
                        post = [("cx", a, t)] + QS.inverse(lad) + post
                    bits.append(t)
            out += pre + hw_phase(bits, phi, anc) + post
            anc.next = save
        else:
            out += gs
    return out


def _ladder(pat, anc):
    """AND ladder of a control pattern into fresh ancillas; returns (gates, final)."""
    (c0, v0), (c1, v1) = pat[0], pat[1]
    t = anc.take()
    G = [("and", c0, c1, t, v0, v1)]
    for c, v in pat[2:]:
        t2 = anc.take()
        G.append(("and", t, c, t2, 1, v))
        t = t2
    return G, t


def check_qubit(Nmax=7, seed=0):
    """hw_phase against direct rotations, N = 1..Nmax random states."""
    rng = np.random.default_rng(seed)
    errs = []
    for N in range(1, Nmax + 1):
        phi = float(rng.uniform(0.1, 3.0))
        anc = Anc(N)
        G = hw_phase(list(range(N)), phi, anc)
        n = anc.top
        v = rng.normal(size=2 ** N) + 1j * rng.normal(size=2 ** N)
        v /= np.linalg.norm(v)
        psi = np.zeros(2 ** n, complex)
        psi[:2 ** N] = v
        o = QS.Sim(n, psi).run(G).psi.reshape(-1)
        ref = QS.Sim(N, v).run([("rz", q, phi) for q in range(N)]).psi.reshape(-1)
        leak = float(np.linalg.norm(o[2 ** N:]))
        o = o[:2 ** N]
        ph = np.vdot(ref, o)
        ph /= abs(ph)
        errs.append(dict(N=N, err=float(np.abs(o / ph - ref).max()), leak=leak, **QS.cost(G)))
    return errs


# ============================================================================
# qutrits
# ============================================================================
def _hc(a, b):
    return ar.bt_carry(a, b)


def _hc_shift(a, b):                                   # hc(a, b - a) on wires (a, a + b)
    return ar.bt_carry(a, (b - a) % 3)


def _comp3(C, a, b, c, t, w, k):
    C.extend(FM.shift2(_hc, a, b, t, k, w=w, mbu=True))
    C.gate(SUM, [a, b], label="SUM")
    C.extend(FM.shift2(_hc, b, c, t, k, w=w, mbu=True))
    C.gate(SUM, [b, c], label="SUM")


def _uncomp3(C, a, b, c, t, w, k):
    C.gate(SUM_DAG, [b, c], label="SUM^dag")

    def corr(m):
        D = Circuit(k)
        D.extend(FM.phase2(_hc, b, c, -m, k, w=w, mbu=True))
        D.extend(FM.phase2(_hc_shift, a, b, -m, k, w=w, mbu=True))
        return D

    C.extend(FM.mbu_clear(t, corr, k))
    C.gate(SUM_DAG, [a, b], label="SUM^dag")


def _comp2(C, a, b, t, w, k):
    C.extend(FM.shift2(_hc, a, b, t, k, w=w, mbu=True))
    C.gate(SUM, [a, b], label="SUM")


def _uncomp2(C, a, b, t, w, k):
    C.extend(FM.mbu_clear(t, lambda m: FM.phase2(_hc_shift, a, b, -m, k, w=w, mbu=True), k))
    C.gate(SUM_DAG, [a, b], label="SUM^dag")


def tsum_tree(digits, anc, w, k):
    """Compressor tree on balanced digits; returns (compute, uncompute, outputs [(wire, j)])."""
    buckets = {0: list(digits)}
    comp, unc, out = Circuit(k), [], []
    j = 0
    while j in buckets:
        b = buckets[j]
        while len(b) >= 3:
            a, bb, c = b.pop(0), b.pop(0), b.pop(0)
            t = anc.take()
            _comp3(comp, a, bb, c, t, w, k)
            unc.append(("3", a, bb, c, t))
            b.append(c)
            buckets.setdefault(j + 1, []).append(t)
        if len(b) == 2:
            a, bb = b.pop(0), b.pop(0)
            t = anc.take()
            _comp2(comp, a, bb, t, w, k)
            unc.append(("2", a, bb, t))
            b.append(bb)
            buckets.setdefault(j + 1, []).append(t)
        if b:
            out.append((b[0], j))
        j += 1
    U = Circuit(k)
    for item in reversed(unc):
        if item[0] == "3":
            _uncomp3(U, *item[1:], w, k)
        else:
            _uncomp2(U, *item[1:], w, k)
    return comp, U, out


def _digit_phase(theta):
    return np.diag([1.0, np.exp(1j * theta), np.exp(-1j * theta)])


def batched_diag(xs, phases, anc, w, k):
    """prod_r diag(e^{i phases}) on the qutrits ``xs`` (global phase dropped)."""
    p0, p1, p2 = phases
    al, be = (p1 - p2) / 2, (p1 + p2) / 2 - p0
    C = Circuit(k)
    if len(xs) == 1:
        return C.gate(np.diag(np.exp(1j * np.array(phases))), [xs[0]], label="fix:D")
    ss = []
    if abs(math.remainder(be, 2 * math.pi)) > TOL:
        for x in xs:
            s = anc.take()
            SP._sq_into(C, x, 0, s, k)
            ss.append(s)
    trees = []
    for coef, dig in ((al, list(xs)), (be, ss)):
        if dig and abs(math.remainder(coef, 2 * math.pi)) > TOL:
            trees.append((coef,) + tsum_tree(dig, anc, w, k))
    for coef, comp, unc, out in trees:
        C.extend(comp)
    for coef, comp, unc, out in trees:
        for q, j in out:
            C.gate(_digit_phase(coef * 3 ** j), [q], label="fix:D")
    for coef, comp, unc, out in reversed(trees):
        C.extend(unc)
    for x, s in zip(reversed(xs), reversed(ss)):
        C.extend(FM.mbu_clear(s, lambda m, x=x: Circuit(k).gate(FM._wdiag(lambda v: -m * v * v), [x],
                                                              label="fix:mbu"), k))
    return C


def qutrit_layer(N, phases):
    """Batched diagonal on N data qutrits 0..N-1; returns (circuit, k)."""
    anc = Anc(N + 1)                                   # qutrit N = the shared product ancilla w
    C = batched_diag(list(range(N)), phases, anc, N, None)
    k = anc.top
    C.k = k
    return C, k


def check_qutrit(Nmax=3, seed=1):
    rng = np.random.default_rng(seed)
    errs = []
    for N in range(1, Nmax + 1):
        phases = rng.uniform(0.1, 3.0, size=3)
        C, k = qutrit_layer(N, phases)
        v = rng.normal(size=3 ** N) + 1j * rng.normal(size=3 ** N)
        v /= np.linalg.norm(v)
        psi = np.zeros(3 ** k, complex)
        psi.reshape((3 ** N, 3 ** (k - N)))[:, 0] = v
        o = C.apply(psi).reshape((3 ** N, 3 ** (k - N)))
        leak = float(np.linalg.norm(o[:, 1:]))
        o = o[:, 0]
        D = np.exp(1j * np.array(phases))
        ref = v.reshape((3,) * N).copy()
        for q in range(N):
            sh = [1] * N
            sh[q] = 3
            ref = ref * D.reshape(sh)
        ref = ref.reshape(-1)
        ph = np.vdot(ref, o)
        ph /= abs(ph)
        errs.append(dict(N=N, k=k, err=float(np.abs(o / ph - ref).max()), leak=leak))
    return errs


def qutrit_layer_cost(N, phases=(0.0, 0.7, 1.9)):
    """FT census of one batched diagonal layer on N registers (realized MBU branch)."""
    from qnu import twirl as TW
    C, k = qutrit_layer(N, phases)
    c = TW.census(FM.realize(C, 1))
    return {x: int(c[x]) for x in ("T", "zeta9", "single", "general", "nondiag", "sum")} | {"qutrits": k}
