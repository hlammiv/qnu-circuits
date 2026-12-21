"""Q1: qubit-compiled cross-check of one (B) Trotter step, N = 3, 11 modes.

The (B) order-2 step (C5j pair term, C10g wrapped Z label, walk kinetic,
layers-cyclic order; NT: native adder, FT: Clifford+T adder with MBU) is built
with the repo builders exactly as analysis/c10g (section step).  Every qutrit
gate is then translated into qubits under the standard embedding

    |0> -> |00>, |1> -> |01>, |2> -> |10>     (|11> never occupied),

qutrit wire w -> qubits (2w, 2w+1) = (hi, lo).  The step contains only SUM /
SUM^dag and single-qutrit gates (checked), so three translations suffice:

  SUM, SUM^dag   13 CNOT, 12 T: the three-Toffoli circuit (Toffoli count 3
                 is optimal over {X, CNOT, Toffoli}, BFS below) with every
                 Toffoli replaced by a Margolus (relative-phase) Toffoli
                 (3 CNOT, 4 T); the relative phases cancel exactly on the 9
                 embedded inputs.
  single qutrit  adjacent single-qutrit gates on a wire are multiplied first
                 (barrier: the MBU Fourier measurement), then
                 - diagonal: two phase gates (NT 0 CNOT).  FT: one of three
                   embeddings (none / CX(hi,lo) / CX(lo,hi) conjugation)
                   chosen so the two phase angles are any two of the three
                   level differences; an angle that is a multiple of pi/4 is
                   Clifford / T, else one synthesized rotation;
                 - monomial (permutation x phases): affine CNOT/X circuit for
                   the level permutation (0-3 CNOT, FT free) + the diagonal;
                 - otherwise: NT the fewest-CNOT template (0, 1 or 2 CNOT +
                   arbitrary 1q gates, fitted); 2 always suffice (Haar test).
                   FT the shortest sequence of two-qubit Pauli rotations
                   found by greedy deletion from the 11-rotation qutrit
                   emulation sequence, over the 6 level-permutation frames;
                   each Pauli rotation is one R_z up to Cliffords.
A gate on the embedded subspace is accepted only if it acts there as the
qutrit gate up to one global phase and has no amplitude from the subspace to
|11> (so nothing ever leaks back).

Sections (run from the qnu-circuits root, low memory):

  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 3600 \\
      python3 -W ignore analysis/q1/q1.py gates step e2e price > analysis/q1/q1.out'

  gates  verify the SUM / SUM^dag circuits, Toffoli-count optimality, the
         0/1/2-CNOT and 11-rotation Haar tests, diagonal and permutation
         circuits; the Turro et al. pair gate translated for reference.
  step   build the NT and FT steps, translate the R- and 2R-step circuits
         (R = 3 relabeling cycle), per step = (c(2R) - c(R)) / R as
         qnu.assembly_b.census_per_step; fits every distinct non-monomial
         single-qutrit gate (each fit checked to 1e-9).
  e2e    end-to-end check: the explicit qubit circuit of one whole step
         (NT and FT, realized MBU branch) simulated sparsely on embedded
         Slater-sorted basis rows against the qutrit circuit (qnu sim_sparse).
  price  FT pricing (Ross-Selinger 3 log2(1/d), RUS 9.2 + 3.82 log10(1/d),
         d = eps / (n rotations to t = 6)) and the qutrit Clifford+D numbers of
         analysis/l3cd; writes q1.json.

No change to qnu/ or to other analysis folders.
"""
import collections
import itertools
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
AN = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, "q1.json")
FITS = os.path.join(HERE, "q1_fits.json")      # fitted angles (explicit circuits), reused

from qnu import grid, hamiltonians as HM, assembly_b as AB, ftmbu as FM  # noqa: E402
from qnu import stateprep as SP, flavor as FL  # noqa: E402
from qnu.qutrit_sim import SUM, SUM_DAG  # noqa: E402

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
DT, DE, N = 0.1, 0.3, 3
T0 = time.time()
RNG = np.random.default_rng(11)


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def jload():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def jdump(R):
    with open(OUT + ".tmp", "w") as f:
        json.dump(R, f, indent=1, sort_keys=True, default=float)
    os.replace(OUT + ".tmp", OUT)


# ============================================================================ qubit primitives
I2 = np.eye(2, dtype=complex)
PAULI = dict(I=I2, X=np.array([[0, 1], [1, 0]], complex), Y=np.array([[0, -1j], [1j, 0]]),
             Z=np.diag([1, -1]).astype(complex))
CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], complex)   # ctrl first
XG = PAULI["X"]
EMB = [0, 1, 2]                        # qutrit level l -> 2-qubit index 2 hi + lo


def ry(t):
    return np.array([[math.cos(t / 2), -math.sin(t / 2)], [math.sin(t / 2), math.cos(t / 2)]], complex)


def pgate(t):
    return np.diag([1, np.exp(1j * t)])


def u3(t, p, l):
    return np.array([[np.cos(t / 2), -np.exp(1j * l) * np.sin(t / 2)],
                     [np.exp(1j * p) * np.sin(t / 2), np.exp(1j * (p + l)) * np.cos(t / 2)]])


def prot(P2, t):
    """exp(-i t P / 2) for a two-qubit Pauli string P2 (first letter = hi)."""
    Pm = np.kron(PAULI[P2[0]], PAULI[P2[1]])
    return math.cos(t / 2) * np.eye(4) - 1j * math.sin(t / 2) * Pm


def angle_kind(t):
    """Phase / rotation angle t: 'none' (0 mod 2pi), 'clifford' (k pi/2),
    'T' (odd multiple of pi/4), 'rot' (needs synthesis)."""
    r = t / (math.pi / 4)
    k = round(r)
    if abs(r - k) > 1e-9:
        return "rot"
    k %= 8
    return "none" if k == 0 else ("clifford" if k % 2 == 0 else "T")


# A qubit gate is (U, qubits, ft_kind); ft_kind in cx, x, clifford, T, rot, u (NT-only 1q).
def g_cx(c, t):
    return (CX, (c, t), "cx")


def embed_ok(Uq, U3, n_qutrits=1):
    """Uq on 2 n qubits acts on the embedded subspace as U3 up to a global phase
    and maps it into itself.  Returns the max deviation."""
    idx = [sum(EMB[l] << (2 * (n_qutrits - 1 - j)) for j, l in enumerate(ls))
           for ls in itertools.product(range(3), repeat=n_qutrits)]
    B = Uq[np.ix_(idx, idx)]
    ph = np.vdot(U3, B) / np.vdot(U3, U3)
    ph /= abs(ph)
    out = np.setdiff1d(np.arange(Uq.shape[0]), idx)
    return max(float(np.abs(B - ph * U3).max()), float(np.abs(Uq[np.ix_(out, idx)]).max()))


def local_matrix(gates, wires):
    """Dense matrix of a qubit gate list on the listed wires (first = most significant)."""
    n = len(wires)
    pos = {w: i for i, w in enumerate(wires)}
    U = np.eye(2 ** n, dtype=complex)
    for G, qs_, _ in gates:
        T = np.eye(2 ** n, dtype=complex).reshape((2,) * (2 * n))
        m = len(qs_)
        Gt = G.reshape((2,) * (2 * m))
        ax = [pos[q] for q in qs_]
        full = np.tensordot(Gt, T, axes=(list(range(m, 2 * m)), ax))
        full = np.moveaxis(full, list(range(m)), ax).reshape(2 ** n, 2 ** n)
        U = full @ U
    return U


# ============================================================================ SUM
def margolus(c1, c2, t):
    """Relative-phase Toffoli (3 CNOT, 4 Ry(+-pi/4) = 4 T)."""
    q = math.pi / 4
    return [(ry(q), (t,), "T"), g_cx(c2, t), (ry(q), (t,), "T"), g_cx(c1, t),
            (ry(-q), (t,), "T"), g_cx(c2, t), (ry(-q), (t,), "T")]


def sum_qubits(ahi, alo, bhi, blo, dag=False):
    """b += a (dag: b -= a) mod 3 on embedded qutrits.  Three-Toffoli form
    CCX(a1,b1->b0) [a1 := a1^a2] CCX(a1',b0->b1) ... CCX(a2,b1->b0) with
    a1 = 'a == 1' = lo bit, a2 = 'a == 2' = hi bit; SUM^dag swaps their roles."""
    a1, a2 = (alo, ahi) if not dag else (ahi, alo)
    b1, b0 = bhi, blo
    out = []
    out += margolus(b1, a1, b0)
    out.append(g_cx(a1, a2))
    out += margolus(b0, a2, b1)
    out.append(g_cx(a2, b0))
    out.append(g_cx(a1, a2))
    out.append(g_cx(a2, b1))
    out += margolus(b1, a2, b0)
    return out


def toffoli_count_search():
    """BFS over Toffoli count, affine (CNOT/X) circuits free, for SUM as a
    partial map of the 9 embedded inputs; classes modulo left affine maps
    (exact canonical form: 9 distinct images span F_2^4 affinely)."""
    def bit(v, q):
        return (v >> (3 - q)) & 1
    X9 = [(a << 2) | b for a in range(3) for b in range(3)]
    tgt = {"SUM": [(a << 2) | ((a + b) % 3) for a in range(3) for b in range(3)],
           "SUM^dag": [(a << 2) | ((b - a) % 3) for a in range(3) for b in range(3)]}
    mats = []
    for cols in itertools.product(range(1, 16), repeat=4):
        span = {0}
        ok = True
        for c in cols:
            if c in span:
                ok = False
                break
            span |= {s ^ c for s in span}
        if ok:
            mats.append(cols)

    def lin(cols, v):
        r = 0
        for i in range(4):
            if (v >> (3 - i)) & 1:
                r ^= cols[i]
        return r
    AFF = np.array([[lin(m, v) ^ c for v in range(16)] for m in mats for c in range(16)], np.int8)

    def canon(ys):
        y0 = ys[0]
        basis, span = [], {0}
        for y in ys:
            d = y ^ y0
            if d not in span:
                basis.append(d)
                span |= {s ^ d for s in span}
        for e in (8, 4, 2, 1):
            if len(basis) == 4:
                break
            if e not in span:
                basis.append(e)
                span |= {s ^ e for s in span}
        coord = {}
        for m in range(16):
            s = 0
            for i in range(4):
                if (m >> (3 - i)) & 1:
                    s ^= basis[i]
            coord[s] = m
        return tuple(coord[y ^ y0] for y in ys)
    T = np.array([v ^ (2 if bit(v, 0) and bit(v, 1) else 0) for v in range(16)], np.int8)
    seen = {}
    TA = T[AFF]
    for i in range(TA.shape[0]):
        k = canon(tuple(int(x) for x in TA[i]))
        seen.setdefault(k, i)
    reps = AFF[list(seen.values())]
    lvl = {canon(tuple(X9))}
    res = {"AGL(4,2)": int(AFF.shape[0]), "Toffoli_classes": len(reps), "reached": {}}
    for k in range(0, 3):
        if k > 0:
            nxt = set()
            for F in lvl:
                for row in T[reps[:, np.array(F)]]:
                    nxt.add(canon(tuple(int(x) for x in row)))
            lvl = nxt
        res["reached"][k] = {n: canon(tuple(t)) in lvl for n, t in tgt.items()}
        res[f"classes_{k}"] = len(lvl)
    return res


# ============================================================================ single-qutrit translation
def strip_phase(U):
    f = U.ravel()[np.argmax(np.abs(U.ravel()) > 1e-9)]
    return U * (abs(f) / f)


def ukey(U):
    V = strip_phase(U)
    return tuple(np.round(np.concatenate([V.real.ravel(), V.imag.ravel()]), 9) + 0.0)


def monomial(U):
    nz = np.abs(U) > 1e-9
    if not (nz.sum(0) == 1).all():
        return None
    perm = [int(np.argmax(nz[:, j])) for j in range(3)]      # j -> perm[j]
    ph = np.angle([U[perm[j], j] for j in range(3)])          # phase picked up by input j
    return perm, ph


def diag_gates(th, hi, lo, mode):
    """Gates for diag(e^{i th_0}, e^{i th_1}, e^{i th_2}) (global phase dropped)."""
    a, b, c = th
    opts = [((b - a, c - a), None), ((b - a, c - b), (hi, lo)), ((b - c, c - a), (lo, hi))]
    # option (t_lo, t_hi), conjugating CX (ctrl, tgt); see module docstring

    def cost(o):
        ks = [angle_kind(t) for t in o[0]]
        return (ks.count("rot"), ks.count("T"), 0 if o[1] is None else 1)
    o = opts[0] if mode == "nt" else min(opts, key=cost)
    (tlo, thi), cx = o
    gs = []
    if cx:
        gs.append(g_cx(*cx))
    for t, q in ((tlo, lo), (thi, hi)):
        k = angle_kind(t)
        if k != "none":
            gs.append((pgate(t), (q,), k))
    if cx:
        gs.append(g_cx(*cx))
    return gs


_PERM_CACHE = {}


def perm_gates(perm, hi, lo):
    """Fewest-CNOT {CX, X} circuit on (hi, lo) mapping level j to perm[j]."""
    key = tuple(perm)
    if key not in _PERM_CACHE:
        lib = [("cxhl", CX, (0, 1)), ("cxlh", CX, (1, 0)), ("xh", XG, (0,)), ("xl", XG, (1,))]
        tg = {EMB[j]: EMB[perm[j]] for j in range(3)}
        start = tuple(range(4))
        best = None
        frontier = [((), start)]
        seen = {start: 0}
        for depth in range(8):
            nxt = []
            for seq, st in frontier:
                if all(st[s] == t for s, t in tg.items()):
                    nc = sum(1 for s in seq if s.startswith("cx"))
                    if best is None or nc < best[0]:
                        best = (nc, seq)
                for name, G, q in lib:
                    M = local_matrix([(G, q, "")], [0, 1])
                    pm = [int(np.argmax(np.abs(M[:, v]))) for v in range(4)]
                    st2 = tuple(pm[s] for s in st)
                    nc = sum(1 for s in seq if s.startswith("cx")) + name.startswith("cx")
                    if st2 not in seen or seen[st2] > nc:
                        seen[st2] = nc
                        nxt.append((seq + (name,), st2))
            frontier = nxt
        _PERM_CACHE[key] = best
    nc, seq = _PERM_CACHE[key]
    m = {"cxhl": lambda: g_cx(hi, lo), "cxlh": lambda: g_cx(lo, hi),
         "xh": lambda: (XG, (hi,), "x"), "xl": lambda: (XG, (lo,), "x")}
    return [m[s]() for s in seq]


# ---- fits for non-monomial gates
def _resid(Uq, T):
    B = Uq[:3, :3]
    ph = np.vdot(T, B)
    d = B - ph / (abs(ph) + 1e-300) * T
    off = Uq[:3, 3]
    return np.concatenate([d.real.ravel(), d.imag.ravel(), off.real, off.imag])


def _nt_build(th, ncx):
    U = np.kron(u3(*th[0:3]), u3(*th[3:6]))
    for j in range(ncx):
        b = 6 + 6 * j
        U = np.kron(u3(*th[b:b + 3]), u3(*th[b + 3:b + 6])) @ CX @ U
    return U


def fit_nt(T, ncx, tries=25):
    for _ in range(tries):
        r = least_squares(lambda t: _resid(_nt_build(t, ncx), T), RNG.uniform(0, 2 * np.pi, 6 + 6 * ncx),
                          xtol=1e-15, ftol=1e-15, gtol=1e-15)
        if np.linalg.norm(r.fun) < 1e-10:
            return r.x
    return None


SEQ = "ZI IZ IY ZY YI YZ IZ IY ZY IZ ZI".split()     # qutrit emulation, 11 rotations


def _ft_build(seq, th):
    U = np.eye(4, dtype=complex)
    for s, t in zip(seq, th):
        U = prot(s, t) @ U
    return U


def fit_ft(T, seq, tries=12):
    for _ in range(tries):
        r = least_squares(lambda t: _resid(_ft_build(seq, t), T), RNG.uniform(0, 4 * np.pi, len(seq)),
                          xtol=1e-15, ftol=1e-15, gtol=1e-15)
        if np.linalg.norm(r.fun) < 1e-10:
            return r.x
    return None


PERMS = list(itertools.permutations(range(3)))


def permmat(p):
    M = np.zeros((3, 3))
    for j in range(3):
        M[p[j], j] = 1
    return M


def ft_minimize(T):
    """Greedy deletion from SEQ in each level-permutation frame: T = Pp^dag V Pp
    with V a Pauli-rotation sequence and Pp a free permutation circuit."""
    best = None
    for p in PERMS:
        Pm = permmat(p)
        V = Pm @ T @ Pm.T
        seq = list(SEQ)
        th = fit_ft(V, seq, tries=30)
        if th is None:
            continue
        changed = True
        while changed:
            changed = False
            for i in range(len(seq)):
                s2 = seq[:i] + seq[i + 1:]
                t2 = fit_ft(V, s2, tries=6)
                if t2 is not None:
                    seq, th, changed = s2, t2, True
                    break
        nrot = sum(angle_kind(t) == "rot" for t in th)
        if best is None or nrot < best["nrot"]:
            best = dict(perm=list(p), seq=seq, th=[float(x) for x in th], nrot=nrot)
    return best


class Translator:
    """Qutrit circuit -> explicit qubit gate list, mode 'nt' or 'ft'."""

    def __init__(self, mode):
        self.mode = mode
        self.fits = {}          # ukey -> fit record
        self.stats = collections.Counter()
        if os.path.exists(FITS):
            for f in json.load(open(FITS)).get(mode, []):
                T = np.array([[complex(x) for x in r] for r in f["U"]])
                self.fits[ukey(T)] = f

    def save(self):
        d = json.load(open(FITS)) if os.path.exists(FITS) else {}
        d[self.mode] = list(self.fits.values())
        with open(FITS + ".tmp", "w") as fh:
            json.dump(d, fh)
        os.replace(FITS + ".tmp", FITS)

    def nonmono(self, U, hi, lo):
        k = ukey(U)
        if k not in self.fits:
            T = strip_phase(U)
            if self.mode == "nt":
                for ncx in (0, 1, 2):
                    th = fit_nt(T, ncx)
                    if th is not None:
                        self.fits[k] = dict(ncx=ncx, th=[float(x) for x in th])
                        break
                else:
                    raise RuntimeError("no 2-CNOT fit")
            else:
                self.fits[k] = ft_minimize(T)
            self.fits[k]["U"] = [[str(complex(x)) for x in r] for r in T]
        f = self.fits[k]
        if self.mode == "nt":
            th = f["th"]
            gs = [(u3(*th[0:3]), (hi,), "u"), (u3(*th[3:6]), (lo,), "u")]
            for j in range(f["ncx"]):
                b = 6 + 6 * j
                gs += [g_cx(hi, lo), (u3(*th[b:b + 3]), (hi,), "u"), (u3(*th[b + 3:b + 6]), (lo,), "u")]
            return gs
        p = f["perm"]
        inv = [p.index(j) for j in range(3)]
        gs = perm_gates(p, hi, lo)
        for s, t in zip(f["seq"], f["th"]):
            gs.append((prot(s, t), (hi, lo), angle_kind(t)))
        return gs + perm_gates(inv, hi, lo)

    def one(self, U, w, label=""):
        hi, lo = 2 * w, 2 * w + 1
        m = monomial(U)
        if m is not None:
            perm, ph = m
            if perm == [0, 1, 2]:
                if np.allclose(ph - ph[0], 0, atol=1e-10):
                    self.stats["1q identity"] += 1
                    return []
                self.stats["1q diagonal"] += 1
                return diag_gates(ph, hi, lo, self.mode)
            pg = perm_gates(perm, hi, lo)
            if self.mode == "nt" and sum(g[2] == "cx" for g in pg) > 2:
                self.stats["1q monomial (fit)"] += 1
                return self.nonmono(U, hi, lo)
            self.stats["1q monomial"] += 1
            th = np.zeros(3)
            for j in range(3):
                th[perm[j]] = ph[j]          # U = D P, D on output levels
            return pg + diag_gates(th, hi, lo, self.mode)
        self.stats["1q MBU Fourier" if label.startswith("mbu:meas") else "1q non-monomial"] += 1
        return self.nonmono(U, hi, lo)

    def circuit(self, C):
        out = []
        pend = {}

        def flush(w):
            if w in pend:
                out.extend(self.one(pend.pop(w), w))
        for op in C.ops:
            if op.kind != "gate":
                raise ValueError("perm op")
            w = list(op.controls) + list(op.targets)
            if len(w) == 1:
                if op.label.startswith("mbu:meas"):
                    flush(w[0])
                    out.extend(self.one(op.U, w[0], op.label))
                    continue
                pend[w[0]] = op.U @ pend.get(w[0], np.eye(3))
                continue
            if op.controls or len(w) != 2:
                raise ValueError("unexpected multi-qutrit op " + op.label)
            for q in w:
                flush(q)
            if np.allclose(op.U, SUM) or np.allclose(op.U, SUM_DAG):
                a, b = op.targets
                self.stats["SUM-type"] += 1
                out.extend(sum_qubits(2 * a, 2 * a + 1, 2 * b, 2 * b + 1,
                                      dag=not np.allclose(op.U, SUM)))
            else:
                raise ValueError("unexpected two-qutrit gate " + op.label)
        for q in sorted(pend):
            flush(q)
        return out


def qcensus(gs):
    c = collections.Counter(g[2] for g in gs)
    t2 = {}
    depth = 0
    for G, q, k in gs:
        if k == "cx":
            d = 1 + max(t2.get(q[0], 0), t2.get(q[1], 0))
            t2[q[0]] = t2[q[1]] = d
            depth = max(depth, d)
    tt, tdep = {}, 0
    for G, q, k in gs:
        if k in ("T", "rot"):
            d = 1 + max(tt.get(x, 0) for x in q)
            for x in q:
                tt[x] = d
            tdep = max(tdep, d)
        elif len(q) == 2:
            d = max(tt.get(q[0], 0), tt.get(q[1], 0))
            tt[q[0]] = tt[q[1]] = d
    touched = {x for g in gs for x in g[1]}
    return dict(cnot=c["cx"], cnot_depth=depth, T=c["T"], rot=c["rot"], clifford_1q=c["clifford"] + c["x"],
                u1q=c["u"], nonclifford_depth=tdep, qubits_touched=len(touched), n_gates=len(gs))


# ============================================================================ builders
def build_asm(mode):
    c5j = os.path.join(AN, "c5j")
    ts = lambda sp: [(tuple(o_), f_) for o_, f_ in sp]          # noqa: E731
    o = json.load(open(os.path.join(c5j, f"search_order_{DE}_auto.json")))
    best = ([], o["spec"], o["sum"])
    for rec in json.load(open(os.path.join(c5j, f"search_frames_{DE}_auto_best.json"))).values():
        if rec["sum"] < best[2]:
            best = (rec["frame"], rec["spec"], rec["sum"])
    base = dict(sym="y", fit="best", order="search", flag="support", junction=True, inactive="auto")
    cand = {"both": dict(base, tree_spec=ts(o["spec"])),
            "c5j": dict(base, tree_spec=ts(best[1]), z1_frame=[tuple(x) for x in best[0]] or None)}
    ref = json.load(open(os.path.join(AN, "c10g", "parts", f"step_z3-flux_N{N}_{DE}.json")))
    var = ref[f"{mode}/wrapped"]["variant"]
    po = dict(cand[var], z_label="wrapped")
    if mode == "ft":
        po["ft_opt"] = "mbu"
    M = [tuple(z) for z in grid.modes(3, True)]
    asm = AB.build_assembly_b(M, P, N, DT, DE, mode=mode, pair_design="mux2", pair_opts=po)
    return asm, ref[f"{mode}/wrapped"], var


# ============================================================================ sections
def sec_gates(R):
    out = {}
    # SUM and SUM^dag
    for dag in (False, True):
        gs = sum_qubits(0, 1, 2, 3, dag)
        U = local_matrix(gs, [0, 1, 2, 3])
        err = embed_ok(U, SUM_DAG if dag else SUM, 2)
        c = qcensus(gs)
        out["SUM^dag" if dag else "SUM"] = dict(err=err, **c)
        log("SUM^dag" if dag else "SUM", "qubit circuit:", c["cnot"], "CNOT,", c["T"], "T, err", err)
        assert err < 1e-12
    # also with exact Toffolis (reference): 3 x 6 + 4 CNOT, 21 T
    out["toffoli_search"] = toffoli_count_search()
    log("Toffoli-count search", out["toffoli_search"])
    # Haar tests: min CNOT and 11-rotation sequence
    from scipy.stats import unitary_group
    hs = [unitary_group.rvs(3, random_state=RNG) for _ in range(20)]
    for ncx in (1, 2):
        ok = sum(fit_nt(T, ncx, tries=15) is not None for T in hs)
        out[f"haar_{ncx}cnot"] = f"{ok}/20"
        log(f"Haar single-qutrit gates reached with {ncx} CNOT: {ok}/20")
    ok = sum(fit_ft(T, SEQ, tries=30) is not None for T in hs)
    out["haar_11rot"] = f"{ok}/20"
    log(f"Haar single-qutrit gates reached with the 11-rotation sequence: {ok}/20")
    # diagonal and permutation circuits on random targets
    dmax = 0.0
    for _ in range(50):
        th = RNG.uniform(0, 2 * np.pi, 3)
        for mode in ("nt", "ft"):
            gs = diag_gates(th, 0, 1, mode)
            dmax = max(dmax, embed_ok(local_matrix(gs, [0, 1]), np.diag(np.exp(1j * th))))
    for th in ([0.7, 0.7 + np.pi / 4, 2.0], [1.1, 0.3, 1.1], [0.0, 0.4, 0.4 + np.pi / 2]):
        gs = diag_gates(np.array(th), 0, 1, "ft")
        dmax = max(dmax, embed_ok(local_matrix(gs, [0, 1]), np.diag(np.exp(1j * np.array(th)))))
    out["diag_err"] = dmax
    pc = {}
    for p in PERMS:
        gs = perm_gates(list(p), 0, 1)
        e = embed_ok(local_matrix(gs, [0, 1]), permmat(p))
        pc["".join(map(str, p))] = dict(cnot=sum(g[2] == "cx" for g in gs), err=e)
        dmax = max(dmax, e)
    out["perm"] = pc
    log("diagonal / permutation circuits: max err", dmax, "perm CNOTs", {k: v["cnot"] for k, v in pc.items()})
    assert dmax < 1e-12
    # single-level phases: one rotation for any level
    sl = {}
    for lev in range(3):
        th = np.zeros(3)
        th[lev] = 0.37
        gs = diag_gates(th, 0, 1, "ft")
        sl[lev] = qcensus(gs)["rot"]
    out["single_level_rot"] = sl
    log("single-level phase, rotations per level", sl)
    # qutrit T and zeta9 gates on qubits
    z = 2 * np.pi / 9
    for name, th in (("qutrit T diag(1,z9,z9^-1)", [0, z, -z]), ("D4 diag(1,1,z9)", [0, 0, z]),
                     ("qutrit S diag(1,1,w)", [0, 0, 3 * z]), ("Z diag(1,w,w^2)", [0, 3 * z, 6 * z])):
        c = qcensus(diag_gates(np.array(th), 0, 1, "ft"))
        out[name] = dict(rot=c["rot"], T=c["T"])
        log(f"{name}: {c['rot']} rotations, {c['T']} T on qubits")
    # qutrit Fourier (Clifford) and the Turro et al. pair gate G(theta)
    tr = Translator("ft")
    trn = Translator("nt")
    for name, U in (("qutrit DFT (Clifford)", FM.DFT), ("B12 (levels 1,2 Hadamard)", FL.B12),
                    ("Turro G(0.37)", FL.g_gate(0.37))):
        gs = tr.one(np.asarray(U, complex), 0)
        e = embed_ok(local_matrix(gs, [0, 1]), np.asarray(U, complex))
        gn = trn.one(np.asarray(U, complex), 0)
        en = embed_ok(local_matrix(gn, [0, 1]), np.asarray(U, complex))
        c, cn = qcensus(gs), qcensus(gn)
        out[name] = dict(rot=c["rot"], T=c["T"], cnot_nt=cn["cnot"], err=max(e, en))
        log(f"{name}: FT {c['rot']} rotations {c['T']} T; NT {cn['cnot']} CNOT; err {max(e, en):.1e}")
        assert max(e, en) < 1e-8
    R["gates"] = out


def sec_step(R):
    out = {}
    for mode in ("nt", "ft"):
        t0 = time.time()
        asm, ref, var = build_asm(mode)
        Rc = len(asm.orders)
        tr = Translator(mode)
        cs = {}
        for n in (Rc, 2 * Rc):
            C = FM.realize(asm.circuit(n, with_prep=False), 1)
            gs = tr.circuit(C)
            tr.save()
            cs[n] = qcensus(gs)
            cs[n]["stats"] = dict(tr.stats)
            tr.stats = collections.Counter()
        per = {k: (cs[2 * Rc][k] - cs[Rc][k]) / Rc for k in cs[Rc] if k not in ("stats", "qubits_touched")}
        stats = {k: (cs[2 * Rc]["stats"].get(k, 0) - cs[Rc]["stats"].get(k, 0)) / Rc
                 for k in set(cs[2 * Rc]["stats"]) | set(cs[Rc]["stats"])}
        # validate the fits once more on the stored unitaries
        fmax = 0.0
        for f in tr.fits.values():
            T = np.array([[complex(x) for x in r] for r in f["U"]])
            gs = tr.nonmono(T, 0, 1)
            fmax = max(fmax, embed_ok(local_matrix(gs, [0, 1]), T))
        assert fmax < 1e-8, fmax
        rec = dict(variant=var, qutrit_per_step=ref["per_step"], qutrits=asm.k, qubits=2 * asm.k,
                   qubits_touched=cs[Rc]["qubits_touched"], R=Rc, per_step=per,
                   gate_types_per_step=stats, n_fits=len(tr.fits), fit_max_err=fmax,
                   fits=[{k: v for k, v in f.items() if k != "th"} for f in tr.fits.values()],
                   s=round(time.time() - t0, 1))
        if mode == "ft":
            rec["nonmono_rot_hist"] = dict(collections.Counter(f["nrot"] for f in tr.fits.values()))
        out[mode] = rec
        log(mode, "per step:", per, "types:", stats, "fits", len(tr.fits), "max err", fmax)
        R["step"] = out
        jdump(R)


# ---- sparse simulators
def qubit_sim(gs, rows, amps, tol=1e-14):
    rows = np.array(rows, dtype=np.int8)
    amps = np.array(amps, dtype=complex)
    nq = rows.shape[1]
    last = 64
    for G, q, _ in gs:
        m = len(q)
        col = np.zeros(len(rows), dtype=np.int64)
        for x in q:
            col = 2 * col + rows[:, x]
        nz = np.abs(G) > 1e-15
        if (nz.sum(0) == 1).all():
            perm = np.argmax(nz, axis=0)
            amps = amps * G[perm, np.arange(2 ** m)][col]
            o = perm[col]
            for j, x in enumerate(q):
                rows[:, x] = (o >> (m - 1 - j)) & 1
            continue
        R2, A2 = [], []
        for o in range(2 ** m):
            a = amps * G[o, col]
            keep = np.abs(a) > tol
            r = rows[keep].copy()
            for j, x in enumerate(q):
                r[:, x] = (o >> (m - 1 - j)) & 1
            R2.append(r)
            A2.append(a[keep])
        rows = np.concatenate(R2)
        amps = np.concatenate(A2)
        if len(rows) < 2 * last:
            continue
        rows, amps = _merge(rows, amps, tol)
        last = max(len(rows), 64)
    return _merge(rows, amps, tol)


def _merge(rows, amps, tol):
    key = np.zeros(len(rows), dtype=np.int64)
    for j in range(rows.shape[1]):
        key = (key << 1) | rows[:, j]
    u, inv = np.unique(key, return_inverse=True)
    acc = np.zeros(len(u), dtype=complex)
    np.add.at(acc, inv, amps)
    first = np.zeros(len(u), dtype=np.int64)
    first[inv] = np.arange(len(inv))
    keep = np.abs(acc) > tol
    return rows[first[keep]], acc[keep]


def to_qubit_rows(rows):
    r = np.asarray(rows, dtype=np.int8)
    q = np.zeros((len(r), 2 * r.shape[1]), dtype=np.int8)
    q[:, 0::2] = r >> 1
    q[:, 1::2] = r & 1
    return q


def _compare(rq, aq, rb, ab):
    """Max amplitude difference (up to one global phase) of a qutrit and a qubit
    sparse state, and the weight of the qubit state outside the embedding."""
    d = {r.tobytes(): a for r, a in zip(to_qubit_rows(rq), aq)}
    emb = np.all((rb[:, 0::2] & rb[:, 1::2]) == 0, axis=1)
    leak = float(np.sum(np.abs(ab[~emb]) ** 2))
    db = {r.tobytes(): a for r, a in zip(rb[emb], ab[emb])}
    ks = list(set(d) | set(db))
    v1 = np.array([d.get(k, 0) for k in ks])
    v2 = np.array([db.get(k, 0) for k in ks])
    ph = np.vdot(v1, v2)
    ph /= abs(ph)
    return float(np.abs(v2 - ph * v1).max()), leak


def _project(rows, amps, keep):
    rows, amps = rows[keep], amps[keep]
    return rows, amps / np.linalg.norm(amps)


def sec_e2e(R):
    """Whole realized step, qutrit (sim_sparse) vs explicit qubit circuit.  The
    realized MBU branch is followed literally: at every Fourier measurement both
    states are projected on outcome 1 (the branch realize() keeps) and
    renormalized, and compared there and at the end.  The step is translated
    segment by segment between measurements (single-qutrit merging stops at
    segment ends; the counted circuit merges across them on other wires)."""
    out = R.get("e2e", {})
    M = [tuple(z) for z in grid.modes(3, True)]
    zi = {z: i for i, z in enumerate(M)}
    orb = tuple(sorted(zi[z] for z in [(1, -1), (1, 1), (2, 0)]))
    orbs = [orb, tuple(sorted(orb[:-1] + (len(M) + orb[-1],)))]     # as c10g's step check
    modes = os.environ.get("Q1_E2E_MODES", "nt,ft").split(",")
    for mode in modes:
        t0 = time.time()
        asm, _, _ = build_asm(mode)
        C = FM.realize(asm.circuit(1, with_prep=False), 1)
        tr = Translator(mode)
        segs, cur = [], []
        for op in C.ops:
            if op.label.startswith("mbu:meas"):
                segs.append((cur, op))
                cur = []
            else:
                cur.append(op)
        segs.append((cur, None))
        from qnu.qutrit_sim import Circuit
        worst, nq_gates = 0.0, 0
        for o in orbs:
            r0 = AB.sorted_rows_b(asm, [o])
            rq, aq = r0, np.ones(1, dtype=complex)
            rb, ab = to_qubit_rows(r0), np.ones(1, dtype=complex)
            errs = []
            nq_gates = 0
            for ops, meas in segs:
                Cs = Circuit(C.k, list(ops) + ([meas] if meas is not None else []))
                gs = tr.circuit(Circuit(C.k, list(ops)))
                if meas is not None:
                    gs = gs + tr.one(meas.U, meas.targets[0], meas.label)
                nq_gates += len(gs)
                rq, aq = SP.sim_sparse(Cs, rq, aq)[:2]
                rb, ab = qubit_sim(gs, rb, ab)
                if meas is not None:
                    w = meas.targets[0]
                    rq, aq = _project(rq, aq, rq[:, w] == 1)
                    rb, ab = _project(rb, ab, (rb[:, 2 * w] == 0) & (rb[:, 2 * w + 1] == 1))
                    errs.append(_compare(rq, aq, rb, ab))
            errs.append(_compare(rq, aq, rb, ab))
            err, leak = max(e[0] for e in errs), max(e[1] for e in errs)
            worst = max(worst, err, leak)
            log(f"e2e {mode} orbitals {o}: {len(rq)} final qutrit rows, {len(segs) - 1} measurements, "
                f"max |amp diff| {err:.2e}, max leak {leak:.1e}")
        tr.save()
        out[mode] = dict(orbitals=[list(o) for o in orbs], max_err=worst, n_qubit_gates=nq_gates,
                         n_measurements=len(segs) - 1, s=round(time.time() - t0, 1))
        R["e2e"] = out
        jdump(R)
        assert worst < 1e-8


def sec_price(R):
    L3 = json.load(open(os.path.join(AN, "l3", "l3.json")))["tables"]
    L3CD = json.load(open(os.path.join(AN, "l3cd", "l3cd.json")))
    st = R["step"]
    pr = {}
    for eps in (1e-2, 1e-3):
        row = [r for r in L3CD["rows"] if r["case"] == "(B) 11 walk" and r["N"] == N and r["eps"] == eps][0]
        n = row["n_steps"]
        # the step compiled here is the pre-C5k (B) step: price the qutrit side with l3cd's
        # B_FT_preC5k values (its headline (B) FT has the C5k2 pair term since its adoption)
        hd = dict(step_CD_meas=row["step_CD_meas"], Teq_CD_meas=row["Teq_CD_meas"])
        row = dict(row, **row.get("B_FT_preC5k", {}))
        q = st["ft"]["per_step"]
        nrot, nT = q["rot"], q["T"]
        d = eps / (n * nrot)
        rs = 3 * math.log2(1 / d)
        rus = 9.2 + 3.82 * math.log10(1 / d)
        rec = dict(n_steps=n, qubit_rot=nrot, qubit_T=nT, delta=d, T_per_rot_RS=rs, T_per_rot_RUS=rus,
                   qubit_step_RS=nT + nrot * rs, qubit_step_RUS=nT + nrot * rus)
        for m in ("CD_meas", "CD_unit", "CR_meas", "CR_unit"):
            rec[f"qutrit_step_{m}"] = row[f"step_{m}"]
            rec[f"qutrit_total_{m}_incl_prep"] = row[f"Teq_{m}"]
        rec["qutrit_delta_CD"] = row["delta_CD_meas"]
        rec["qutrit_Trz_CD_meas"] = row["Trz_CD_meas"]
        rec["qutrit_Tref_CD_meas"] = row["Tref_CD_meas"]
        rec["qubit_total_RS"] = n * rec["qubit_step_RS"]
        rec["qubit_total_RUS"] = n * rec["qubit_step_RUS"]
        rec["qutrit_total_CD_meas_steps"] = n * row["step_CD_meas"]
        rec["ratio_RS_over_CDmeas"] = rec["qubit_step_RS"] / row["step_CD_meas"]
        rec["ratio_RUS_over_CDmeas"] = rec["qubit_step_RUS"] / row["step_CD_meas"]
        rec["l3cd_headline_C5k2_step_CD_meas"] = hd["step_CD_meas"]
        rec["l3cd_headline_C5k2_total_CD_meas_incl_prep"] = hd["Teq_CD_meas"]
        pr[str(eps)] = rec
    turro = [r for r in L3["L3d"]["rows"] if r["N"] == N][0] if isinstance(L3.get("L3d"), dict) \
        and "rows" in L3["L3d"] else None
    R["price"] = dict(eps=pr, turro_L3d=turro)
    nt, ft = st["nt"], st["ft"]
    print("\n## Q1 summary (B) N = 3, 11 modes, one order-2 step")
    print(f"NT: qutrit {nt['qutrit_per_step']['sum']:.0f} SUM (depth2 {nt['qutrit_per_step']['depth2']:.0f}), "
          f"{nt['qutrits']} qutrits | qubit {nt['per_step']['cnot']:.0f} CNOT (depth {nt['per_step']['cnot_depth']:.0f}), "
          f"{nt['qubits']} qubits")
    print(f"FT: qutrit T {ft['qutrit_per_step']['T']:.0f}, zeta9 {ft['qutrit_per_step']['zeta9']:.0f}, rot single/general/"
          f"nondiag {ft['qutrit_per_step']['single']:.0f}/{ft['qutrit_per_step']['general']:.0f}/"
          f"{ft['qutrit_per_step']['nondiag']:.0f} | qubit T {ft['per_step']['T']:.0f}, rotations {ft['per_step']['rot']:.0f}")
    for e, r in pr.items():
        print(f"eps {e}: n {r['n_steps']}, qubit delta {r['delta']:.2e}: T/rot RS {r['T_per_rot_RS']:.1f} RUS "
              f"{r['T_per_rot_RUS']:.1f}; step T-eq qubit RS {r['qubit_step_RS']:.3e} RUS {r['qubit_step_RUS']:.3e} | "
              f"qutrit CD meas {r['qutrit_step_CD_meas']:.3e} unit {r['qutrit_step_CD_unit']:.3e}; ratio RS/CD "
              f"{r['ratio_RS_over_CDmeas']:.2f} RUS/CD {r['ratio_RUS_over_CDmeas']:.2f}; to t=6 (steps only) qubit RS "
              f"{r['qubit_total_RS']:.2e} RUS {r['qubit_total_RUS']:.2e} qutrit CD {r['qutrit_total_CD_meas_steps']:.2e}")


class _Tally(Translator):
    """Translator that reuses the stored fits (no re-fitting) and tallies the
    qubit cost by qutrit gate type."""

    def __init__(self, mode, fits):
        super().__init__(mode)
        self.stored = {ukey(np.array([[complex(x) for x in r] for r in f["U"]])): f for f in fits}
        self.split = collections.defaultdict(collections.Counter)
        self.cur = None

    def nonmono(self, U, hi, lo):
        f = self.stored[ukey(U)]
        if self.mode == "nt":
            return [g_cx(hi, lo)] * f["ncx"]
        return [(None, (hi, lo), "rot")] * f["nrot"]

    def one(self, U, w, label=""):
        before = dict(self.stats)
        gs = super().one(U, w, label)
        kind = [k for k in self.stats if self.stats[k] != before.get(k, 0)][0]
        c = collections.Counter(g[2] for g in gs)
        self.split[kind].update(dict(n=1, cnot=c["cx"], T=c["T"], rot=c["rot"]))
        return gs


def sec_split(R):
    """Per-step qubit cost by qutrit gate type (stored fits; ~1 min)."""
    out = {}
    for mode in ("nt", "ft"):
        asm, _, _ = build_asm(mode)
        Rc = len(asm.orders)
        sp = {}
        for n in (Rc, 2 * Rc):
            tr = _Tally(mode, R["step"][mode]["fits"])
            gs = tr.circuit(FM.realize(asm.circuit(n, with_prep=False), 1))
            nsum = tr.stats["SUM-type"]
            tr.split["SUM-type"].update(dict(n=nsum, cnot=13 * nsum, T=12 * nsum, rot=0))
            sp[n] = tr.split
            tot = qcensus([g for g in gs if g[0] is not None] + [g for g in gs if g[0] is None])
            assert tot["cnot"] == sum(v["cnot"] for v in tr.split.values()), (tot, tr.split)
        out[mode] = {k: {q: (sp[2 * Rc][k][q] - sp[Rc][k][q]) / Rc for q in ("n", "cnot", "T", "rot")}
                     for k in sp[2 * Rc]}
        log("split", mode, out[mode])
    R["split"] = out


SECTIONS = {"gates": sec_gates, "step": sec_step, "e2e": sec_e2e, "price": sec_price, "split": sec_split}

if __name__ == "__main__":
    R = jload()
    for s in (sys.argv[1:] or ["gates", "step", "e2e", "price"]):
        log("== section", s)
        SECTIONS[s](R)
        jdump(R)
