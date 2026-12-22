"""Resource counting for qutrit circuits in two cost models.

A. Near-term (:func:`nearterm_counts`): the native entangler is SUM / SUM^dag
   (equivalently a CZ-type gate dressed by Fourier gates); arbitrary
   single-qutrit gates are free but counted raw.  SWAP is not native: it costs 3
   SUM-type gates (:func:`qnu.arith_bcrs.swap_native`) and is counted as such.
   Two-qutrit depth is the ASAP depth over entangling gates (a SWAP takes 3
   layers on its pair).  :func:`peephole_sums` merges adjacent SUM-type gates on
   the same (control, target) pair (SUM.SUM = SUM^dag, SUM.SUM^dag = 1), which
   is exact.

B. Fault tolerant (:func:`ft_counts`): qutrit Clifford+T with
   T = diag(1, zeta, zeta^8), zeta = e^{2 pi i/9} (Howard & Vala, PRA 86,
   022316 (2012); Yeh & van de Wetering, arXiv:2204.00552, Def. 8).  BCRS's
   P9 = diag(zeta^-1, 1, zeta) = X T X^dag, so P9-count = T-count.  Clifford
   gates (SUM, SWAP, X, X12, F, S, Z, omega-phase diagonals, ...) are free.
   Every single-qutrit gate is classified by :func:`classify_1q`.

Single-qutrit diagonal classifier
---------------------------------
Write d = diag(e^{i th_0}, e^{i th_1}, e^{i th_2}) and, up to global phase,
(x, y) = (th_1 - th_0, th_2 - th_0) / (2 pi / 9).

* x, y integers, both = 0 mod 3: Clifford (T-count 0).
* x, y integers, x + y = 0 mod 3, not both = 0 mod 3: T-count exactly 1
  (d = Clifford-diagonal x T^{+-1}; e.g. T: (1, -1), P9: (1, 2)).
* x, y integers (or half-integers: entries in mu_18) otherwise: entries lie in
  Z[zeta_9] but d is *not* an ancilla-free single-qutrit Clifford+T word.
  Proof: with the phase conventions of Yeh-van de Wetering (S = zeta^8 diag(1,1,omega),
  H = -i F) every generator has det 1 and entries in Z[1/3, zeta_9], so every
  word does; a global phase lam with lam d such a word must be a root of unity of
  Q(zeta_9) (an S-unit, S = {(1 - zeta)}, with all conjugates of modulus 1),
  i.e. lam in mu_18, and det(lam d) = 1 then forces x + y = 0 mod 3 (and no
  -1 factor).  Such gates are exact with ancillas (Kalra et al.,
  arXiv:2405.08147: <= 2 ancillas for Z[1/3, zeta_9]; Glaudell-Ross-van de
  Wetering-Yeh, arXiv:2405.08136); no T-count is assigned here.
* anything else (e.g. angles in units of 2 pi/27): not exactly Clifford+T
  (entries outside Z[1/3, zeta_9], arXiv:2405.08136 Thm.), needs approximate
  synthesis.

The T-count-1 claim and the non-membership of the third class are checked by
brute force over Clifford+T words in tests/test_resources.py
(:func:`clifford_t_words`).
"""
from __future__ import annotations

import functools
import itertools

import numpy as np

from . import qutrit_sim as qs
from .qutrit_sim import Circuit, SUM, SUM_DAG, SWAP, HADAMARD, X_PLUS

__all__ = [
    "ZETA9", "T9", "is_sum_type", "is_swap", "peephole_sums", "nearterm_counts",
    "clifford_group_1q", "is_clifford_1q", "classify_diag", "classify_1q", "ft_counts",
    "clifford_t_words", "line_report", "z9_solvable", "shift_phase_polynomial_exists",
]

ZETA9 = np.exp(2j * np.pi / 9)
OMEGA = np.exp(2j * np.pi / 3)
T9 = np.diag([1.0, ZETA9, ZETA9 ** 8]).astype(complex)


# ----------------------------------------------------------------------------
# near-term metric
# ----------------------------------------------------------------------------
def _wires(op):
    return tuple(op.controls) + tuple(op.targets)


# Exact-bytes memo of the gate-matrix tests below (the census classifies every
# op of circuits with ~1e6 ops but only ~1e2 distinct matrices).  Keys are the
# shape, dtype and raw bytes of the matrix, so a hit returns exactly what the
# uncached test would; values are immutable (bool) or copied on the way out.
_MEMO_MAX = 1 << 18
_MEMO: dict = {}


def _mkey(tag: str, U: np.ndarray) -> tuple:
    return (tag, U.shape, U.dtype.str, U.tobytes())


def _memo_get(key):
    return _MEMO.get(key)


def _memo_put(key, val) -> None:
    if len(_MEMO) >= _MEMO_MAX:
        _MEMO.clear()
    _MEMO[key] = val


def clear_caches() -> None:
    """Empty the classification memo (only needed to bound memory)."""
    _MEMO.clear()


def is_identity_1q(U: np.ndarray, atol: float = 1e-13) -> bool:
    """np.allclose(U, 1_3, atol=atol), memoized on the exact matrix bytes."""
    U = np.asarray(U)
    key = _mkey(f"eye{atol!r}", U)
    r = _memo_get(key)
    if r is None:
        r = bool(np.allclose(U, np.eye(3), atol=atol))
        _memo_put(key, r)
    return r


def _two_q_uncontrolled(op) -> bool:
    return op.kind == "gate" and not op.controls and len(op.targets) == 2


def is_sum_type(op) -> bool:
    """SUM or SUM^dag on two target wires (either listed order is (ctrl, tgt))."""
    if not _two_q_uncontrolled(op):
        return False
    U = np.asarray(op.U)
    key = _mkey("sum", U)
    r = _memo_get(key)
    if r is None:
        r = bool(np.allclose(U, SUM) or np.allclose(U, SUM_DAG))
        _memo_put(key, r)
    return r


def is_swap(op) -> bool:
    if not _two_q_uncontrolled(op):
        return False
    U = np.asarray(op.U)
    key = _mkey("swap", U)
    r = _memo_get(key)
    if r is None:
        r = bool(np.allclose(U, SWAP))
        _memo_put(key, r)
    return r


def peephole_sums(C: Circuit) -> Circuit:
    """Merge SUM-type gates on the same ordered (control, target) pair when no
    gate in between touches either wire: SUM.SUM -> SUM^dag, SUM^dag.SUM^dag
    -> SUM, SUM.SUM^dag -> nothing.  Exact (only commuting ops are skipped)."""
    ops = []
    last = {}  # wire -> index in ops of the last op touching it
    for op in C.ops:
        if op.kind != "gate":
            raise ValueError("peephole needs gate ops")
        w = _wires(op)
        if is_sum_type(op):
            i0, i1 = last.get(w[0]), last.get(w[1])
            if i0 is not None and i0 == i1 and ops[i0] is not None and is_sum_type(ops[i0]) \
                    and tuple(ops[i0].targets) == tuple(op.targets):
                p = 1 if np.allclose(ops[i0].U, SUM) else 2
                q = 1 if np.allclose(op.U, SUM) else 2
                s = (p + q) % 3
                if s == 0:
                    ops[i0] = None
                    # wires now point to the op before: recompute lazily
                    for q_ in w:
                        last[q_] = _last_before(ops, q_, i0)
                else:
                    ops[i0] = qs.Op("gate", U=SUM if s == 1 else SUM_DAG, targets=op.targets,
                                    label="SUM" if s == 1 else "SUM^dag")
                continue
        ops.append(op)
        for q_ in w:
            last[q_] = len(ops) - 1
    return Circuit(C.k, [o for o in ops if o is not None])


def _last_before(ops, wire, idx):
    for j in range(idx - 1, -1, -1):
        o = ops[j]
        if o is not None and wire in _wires(o):
            return j
    return None


def nearterm_counts(C: Circuit, *, swap_cost: int = 3, peephole: bool = False) -> dict:
    """Near-term census.

    n2: SUM-type entanglers, SWAPs counted as ``swap_cost`` each; n_sum: SUM-type
    gates proper; n_swap: SWAPs; n2_other: other two-qutrit gates (not native);
    n_multi: gates on >= 3 wires; n1: single-qutrit gates (raw, not merged);
    depth2: ASAP two-qutrit depth (SWAP = swap_cost layers); native: no
    n2_other / n_multi."""
    if peephole:
        C = peephole_sums(C)
    n1 = nsum = nswap = noth = nmul = 0
    t2: dict = {}
    depth2 = 0
    for op in C.ops:
        if op.kind != "gate":
            raise ValueError("full-register permutations are not counted")
        w = _wires(op)
        if len(w) == 1:
            n1 += 1
            continue
        if len(w) > 2:
            nmul += 1
            lay = 1
        elif is_sum_type(op):
            nsum += 1
            lay = 1
        elif is_swap(op):
            nswap += 1
            lay = swap_cost
        else:
            noth += 1
            lay = 1
        d = lay + max(t2.get(q, 0) for q in w)
        for q in w:
            t2[q] = d
        depth2 = max(depth2, d)
    return {"n2": nsum + swap_cost * nswap, "n_sum": nsum, "n_swap": nswap,
            "n2_other": noth, "n_multi": nmul, "n1": n1, "depth2": depth2,
            "native": noth == 0 and nmul == 0}


# ----------------------------------------------------------------------------
# single-qutrit Clifford group and Clifford+T words
# ----------------------------------------------------------------------------
def _key(U: np.ndarray, dec: int = 7) -> tuple:
    """Hashable key of U modulo global phase."""
    U = np.asarray(U, dtype=complex)
    flat = U.ravel()
    i = int(np.argmax(np.abs(flat) > 1e-6))
    V = flat * (abs(flat[i]) / flat[i])
    v = np.round(V, dec) + 0.0  # drop -0.0
    return tuple(np.concatenate([v.real, v.imag]).tolist())


@functools.lru_cache(maxsize=1)
def clifford_group_1q() -> tuple:
    """The 216 single-qutrit Cliffords modulo phase (generated by F, S, X)."""
    S = np.diag([1, 1, OMEGA]).astype(complex)
    gens = (HADAMARD, S, X_PLUS)
    grp = {_key(np.eye(3)): np.eye(3, dtype=complex)}
    frontier = [np.eye(3, dtype=complex)]
    while frontier:
        nf = []
        for U in frontier:
            for g in gens:
                V = g @ U
                kk = _key(V)
                if kk not in grp:
                    grp[kk] = V
                    nf.append(V)
        frontier = nf
    return tuple(grp.values())


@functools.lru_cache(maxsize=1)
def _cliff_keys() -> frozenset:
    return frozenset(_key(U) for U in clifford_group_1q())


def is_clifford_1q(U: np.ndarray) -> bool:
    return _key(U) in _cliff_keys()


def clifford_t_words(max_t: int) -> list:
    """List of dicts W[k] = {key: U} of single-qutrit operators (mod phase) whose
    minimal T-count is exactly k, k = 0..max_t (breadth-first, C T C T ... C)."""
    C = clifford_group_1q()
    seen = {}
    W = [{_key(U): U for U in C}]
    seen.update(W[0])
    for _ in range(max_t):
        nxt = {}
        for U in W[-1].values():
            TU = T9 @ U
            for c in C:
                V = c @ TU
                kk = _key(V)
                if kk not in seen and kk not in nxt:
                    nxt[kk] = V
        seen.update(nxt)
        W.append(nxt)
    return W


# ----------------------------------------------------------------------------
# single-qutrit classifier (fault-tolerant metric)
# ----------------------------------------------------------------------------
def classify_diag(U_or_angles) -> dict:
    """Classify a single-qutrit diagonal gate (matrix or three angles).

    Returns {'kind', 't_count', 'x', 'y'} with kind in 'clifford' (T-count 0),
    'T' (T-count 1), 'zeta9' (entries in Z[zeta_9], not an ancilla-free
    Clifford+T gate; t_count None) or 'approx' (not exactly Clifford+T;
    t_count None).  (x, y) are the relative phases in units of 2 pi/9."""
    a = np.asarray(U_or_angles)
    if a.shape == (3, 3):
        if not np.allclose(a, np.diag(np.diag(a))):
            raise ValueError("not diagonal")
        th = np.angle(np.diag(a))
    else:
        th = np.asarray(a, dtype=float)
    x = (th[1] - th[0]) / (2 * np.pi / 9)
    y = (th[2] - th[0]) / (2 * np.pi / 9)

    def is_int(v, tol=1e-8):
        return abs(v - np.round(v)) < tol

    if is_int(x) and is_int(y):
        xi, yi = int(np.round(x)) % 9, int(np.round(y)) % 9
        if xi % 3 == 0 and yi % 3 == 0:
            return {"kind": "clifford", "t_count": 0, "x": xi, "y": yi}
        if (xi + yi) % 3 == 0:
            return {"kind": "T", "t_count": 1, "x": xi, "y": yi}
        return {"kind": "zeta9", "t_count": None, "x": xi, "y": yi}
    if is_int(2 * x) and is_int(2 * y):
        return {"kind": "zeta9", "t_count": None, "x": x, "y": y}
    return {"kind": "approx", "t_count": None, "x": x, "y": y}


def classify_1q(U: np.ndarray) -> dict:
    """Single-qutrit gate: Clifford (any, mod phase) -> 0; diagonal -> as
    :func:`classify_diag`; otherwise kind 'other' (non-Clifford, not handled).
    Memoized on the exact matrix bytes; every call returns a fresh dict."""
    U = np.asarray(U, dtype=complex)
    key = _mkey("c1q", U)
    r = _memo_get(key)
    if r is None:
        r = _classify_1q(U)
        _memo_put(key, r)
    return dict(r)


def _classify_1q(U: np.ndarray) -> dict:
    if is_clifford_1q(U):
        return {"kind": "clifford", "t_count": 0}
    if np.allclose(U, np.diag(np.diag(U))):
        return classify_diag(U)
    return {"kind": "other", "t_count": None}


def ft_counts(C: Circuit) -> dict:
    """Fault-tolerant census in Clifford+T.

    t_count: T/P9 gates (exact, T-count 1 each); t_depth: ASAP depth over those
    gates only (Cliffords take no time); n_zeta9 / n_approx: single-qutrit
    diagonals that are not ancilla-free Clifford+T (see module docstring);
    n_other: any other non-Clifford gate (non-Clifford single-qutrit
    non-diagonal, non-SUM/SWAP multi-qutrit gates); exact: all gates are
    Clifford or T-count-1 diagonals."""
    tc = nz = na = no = 0
    tt: dict = {}
    tdepth = 0
    for op in C.ops:
        if op.kind != "gate":
            raise ValueError("full-register permutations are not counted")
        w = _wires(op)
        if len(w) == 1:
            r = classify_1q(op.U)
            if r["kind"] == "T":
                tc += 1
                d = 1 + tt.get(w[0], 0)
                tt[w[0]] = d
                tdepth = max(tdepth, d)
            elif r["kind"] == "zeta9":
                nz += 1
            elif r["kind"] == "approx":
                na += 1
            elif r["kind"] == "other":
                no += 1
            continue
        if is_sum_type(op) or is_swap(op):
            d = max(tt.get(q, 0) for q in w)
            for q in w:
                tt[q] = d
            continue
        no += 1
    return {"t_count": tc, "t_depth": tdepth, "n_zeta9": nz, "n_approx": na,
            "n_other": no, "exact": nz == 0 and na == 0 and no == 0}


def line_report(f, m: int) -> list:
    """For the multiplexed shift T_f of :mod:`qnu.arith`: one row per line l
    with the phases theta_l (units of 2 pi, relative to level 0) and the
    classification of diag(exp(i theta_l))."""
    from . import arith as ar
    rows = []
    for l, th in sorted(ar._line_functions(f, m).items()):
        rel = (th - th[0]) / (2 * np.pi)
        rows.append({"line": l, "theta_over_2pi": rel, **classify_diag(th)})
    return rows


# ----------------------------------------------------------------------------
# can any phase lift make T_f exact?  (linear algebra over Z/9)
# ----------------------------------------------------------------------------
def _v3(x: int) -> int:
    x %= 9
    return 2 if x == 0 else (1 if x % 3 == 0 else 0)


def z9_solvable(G, b) -> bool:
    """Is G y = b (mod 9) solvable for an integer vector y?  Diagonalisation
    over the local ring Z/9 (pivot = entry of least 3-adic valuation)."""
    G = np.array(G, dtype=np.int64) % 9
    b = np.array(b, dtype=np.int64) % 9
    R, Cn = G.shape
    r = 0
    while r < min(R, Cn):
        sub = G[r:, r:]
        vals = np.vectorize(_v3)(sub)
        if vals.min() == 2:
            break
        i, j = np.unravel_index(np.argmin(vals), vals.shape)
        i += r
        j += r
        G[[r, i]] = G[[i, r]]
        b[[r, i]] = b[[i, r]]
        G[:, [r, j]] = G[:, [j, r]]
        p = int(G[r, r])
        vp = _v3(p)
        uinv = pow(p // 3 ** vp, -1, 9)
        for ii in range(R):
            if ii != r and G[ii, r] % 9:
                fac = (int(G[ii, r]) // 3 ** vp) * uinv % 9
                G[ii] = (G[ii] - fac * G[r]) % 9
                b[ii] = (b[ii] - fac * b[r]) % 9
        for jj in range(Cn):
            if jj != r and G[r, jj] % 9:
                fac = (int(G[r, jj]) // 3 ** vp) * uinv % 9
                G[:, jj] = (G[:, jj] - fac * G[:, r]) % 9
        r += 1
    for i in range(R):
        if i < r:
            if _v3(int(b[i])) < _v3(int(G[i, i])):
                return False
        elif b[i] % 9:
            return False
    return True


def _proj_forms(n: int) -> list:
    out = []
    for g in itertools.product(range(3), repeat=n):
        if any(g) and next(x for x in g if x) == 1:
            out.append(g)
    return out


def shift_phase_polynomial_exists(f, m: int, family: str = "T") -> bool:
    """Is the diagonal core omega^{-f(x) t} of T_f (any lift, any global phase)
    a product of single-qutrit diagonals on linear forms of (x, t), in units of
    2 pi/9?

    family='T': T-type single-qutrit phases (k * tau(g), tau = (0, 1, -1)) on
    any form g, plus Clifford two-qutrit/one-qutrit phases omega^{quadratic}:
    the ancilla-free Clifford+T phase-polynomial (SUM + T) form.
    family='zeta9': arbitrary Z[zeta_9]-valued single-qutrit diagonals on any form.
    family='zeta9-target': as 'zeta9' but only forms t + l.x (our walk)."""
    n = m + 1
    pts = list(itertools.product(range(3), repeat=n))
    from .arith import bal
    target = [(-3 * bal(f(*p[:m])) * p[m]) % 9 for p in pts]
    cols = [[1] * len(pts)]
    dot = lambda g, p: sum(a * c for a, c in zip(g, p)) % 3  # noqa: E731
    forms = _proj_forms(n)
    if family == "T":
        tau = (0, 1, -1)
        for g in forms:
            cols.append([tau[dot(g, p)] for p in pts])
        for i in range(n):
            cols.append([3 * p[i] for p in pts])
            for j in range(i, n):
                cols.append([3 * p[i] * p[j] for p in pts])
    elif family in ("zeta9", "zeta9-target"):
        for g in forms:
            if family == "zeta9-target" and g[-1] == 0:
                continue
            for v in range(3):
                cols.append([int(dot(g, p) == v) for p in pts])
    else:
        raise ValueError("family must be 'T', 'zeta9' or 'zeta9-target'")
    return z9_solvable(np.array(cols).T, target)
