"""C7b: the first-order (B) pair term with a class register.

Treatment (B) keeps the pair interaction only inside the gap-based energy
classes of each Z block (:func:`qnu.hamiltonians.H_nunu` with ``dE_tol``), one
rank-one term per non-null (Z, class).  C5 builds it either with the Givens W
(one unphysical reference per class) or, for the multiplexed-tree W, with one
W layer per class index ("mux-layered").  Here the class index is written
into an ancilla register instead:

    A^dag Lk^dag W [1 + sum_{(Z,l)} |Z,l,0><Z,l,0| (x) (U_F - 1)] W^dag Lk A,

* Lk: |z1, Z>|0>_lab -> |z1, Z>|lab(z1, Z)>_lab, a reversible truth table
  (sum of multi-controlled X^s shifts, so it is a permutation on ALL inputs);
* W: the Z-controlled preparation of :mod:`qnu.stateprep`, with the label
  register appended to the Z control register (one W, reference z1 = 0 for
  every class, no layering);
* the middle factor: the C5 flavor stage with the label appended to its label.

Which label each class gets is free, subject to one rule: the non-null classes
of one Z carry distinct labels.  Everything else is a don't-care, because in
the sector (Z, l) the middle factor is 1 + |fhat_{Z,l}><fhat_{Z,l}| (x) (U_F - 1)
on the whole z1 register:

* a state whose amplitude in fhat_{Z,c} is zero (f(z1, z2) = 0, a null class,
  a null Z, an unphysical code) is left alone whatever label it carries,
  because fhat_{Z,l} has no support on it;
* the class with the most support in each Z gets label 0, which costs no gate.

The inverse lookup then returns the label register to |0> on every input,
because W M W^dag only moves amplitude within the support of fhat_{Z,l}, all
of which carries label l.  Sectors (Z, l) with no term get flavor angle 0
(they are listed among the physical labels of the flavor stage), so W may do
anything there.

Lookup synthesis (:func:`cube_cover`): per label trit, a greedy cover of the
care points by cubes (fixed values on a subset of the input trits); every
care point in a cube must still need the same shift s, unphysical and
don't-care inputs may be anywhere.  Each cube is one multi-controlled X^s
(:func:`qnu.stateprep._ctrl_shift`): native SUM-type gates in mode 'nt',
exact Clifford+T in mode 'ft'.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Sequence

import numpy as np

from . import grid
from . import pairterm as PTm
from . import stateprep as SP
from . import weights as Wt
from .qutrit_sim import Circuit

__all__ = ["ClassRow", "class_table", "assign_labels", "n_label_trits", "label_code",
           "care_function", "cube_cover", "cover_cost", "optimize_labels", "lookup_circuit", "eval_covers", "check_lookup",
           "ClassRegPairTerm", "classreg_terms", "classreg_pair_term", "verify_columns", "piece_costs",
           "StepCircuit", "pairwise_step", "nreg_rows", "nreg_vector"]


# ----------------------------------------------------------------------------
# C7b.1 class table
# ----------------------------------------------------------------------------
@dataclass
class ClassRow:
    z1: tuple
    z2: tuple
    Z: tuple
    E: float
    cls: int            # index into weights.energy_classes order
    n_cls: int          # number of classes of this Z
    lam: float          # lambda of the class (0: null class)
    amp: complex        # fhat_{Z,c} entry of this pair (0 if f = 0 or null class)
    label: int = -1     # assigned register label (-1: no term, don't-care)

    @property
    def care(self) -> bool:
        return self.label >= 0 and abs(self.amp) > 1e-12


def class_table(modes, dE_tol, eq_tol: float = Wt.EQ_TOL, labels: dict | None = None) -> list:
    """One :class:`ClassRow` per ordered pair (z1, z2) of the grid (all M^2),
    sorted by (Z, z1).  ``labels``: {(Z, cls): label}; default
    :func:`assign_labels`."""
    if labels is None:
        labels = assign_labels(modes, dE_tol, eq_tol)
    rows = []
    for b in Wt.z_blocks(modes):
        classes = [list(range(b.size))] if dE_tol is None else \
            Wt.energy_classes(b.energies, dE_tol, eq_tol)
        for ci, c in enumerate(classes):
            lam, fh = (b.lam, b.fhat) if dE_tol is None else Wt.class_vectors(b, c)
            for i, a in zip(c, fh):
                z1, z2 = b.pairs[i]
                rows.append(ClassRow(z1=tuple(z1), z2=tuple(z2), Z=tuple(b.Z),
                                     E=float(b.energies[i]), cls=ci, n_cls=len(classes),
                                     lam=float(lam), amp=complex(a) if lam > 0 else 0j,
                                     label=labels.get((tuple(b.Z), ci), -1)))
    rows.sort(key=lambda r: (r.Z, r.z1))
    return rows


def assign_labels(modes, dE_tol, eq_tol: float = Wt.EQ_TOL) -> dict:
    """{(Z, cls): label} for every non-null class: per Z, classes sorted by
    the number of pairs with f != 0 (descending, then class index), labels
    0, 1, 2, ...  (label 0, the largest class, needs no lookup gate)."""
    out = {}
    for b in Wt.z_blocks(modes):
        if b.null:
            continue
        classes = [list(range(b.size))] if dE_tol is None else \
            Wt.energy_classes(b.energies, dE_tol, eq_tol)
        sz = []
        for ci, c in enumerate(classes):
            lam, fh = (b.lam, b.fhat) if dE_tol is None else Wt.class_vectors(b, c)
            if lam > 0:
                sz.append((-int(np.sum(np.abs(fh) > 1e-12)), ci))
        for l, (_, ci) in enumerate(sorted(sz)):
            out[(tuple(b.Z), ci)] = l
    return out


def n_label_trits(labels: dict) -> int:
    mx = max(labels.values()) if labels else 0
    r = 0
    while 3 ** r <= mx:
        r += 1
    return r


def label_code(l: int, r: int) -> tuple:
    """Label as r levels, least significant trit first."""
    return tuple((l // 3 ** j) % 3 for j in range(r))


def care_function(rows, input_code) -> dict:
    """{input code: label} over the care rows; ``input_code(row)`` gives the
    levels on the lookup's input wires.  Raises if two care rows collide."""
    out = {}
    for r in rows:
        if not r.care:
            continue
        key = tuple(int(x) for x in input_code(r))
        if key in out and out[key] != r.label:
            raise ValueError("input code not injective on care points")
        out[key] = r.label
    return out


# ----------------------------------------------------------------------------
# C7b.2 / C7b.3 lookup
# ----------------------------------------------------------------------------
def cube_cover(points: dict, m: int, *, max_lit: int | None = None) -> list:
    """Cover of a Z_3-valued function on care points by shifted cubes.

    points: {code (m levels): value in Z_3}.  Returns [(lits, s)] with lits a
    tuple of (position, level) and s in {1, 2}; for every care point x,
    sum of s over the cubes containing x = value(x) mod 3.  Greedy: take the
    first unresolved point p (residual s), the cube through p with the fewest
    literals all of whose care points have residual exactly s (ties: most
    points covered), subtract s."""
    if not points:
        return []
    P = np.array(list(points), dtype=np.int8).reshape(-1, m)
    res = np.array([points[tuple(map(int, p))] % 3 for p in P], dtype=np.int64)
    max_lit = m if max_lit is None else max_lit
    subsets = [S for w in range(0, max_lit + 1) for S in itertools.combinations(range(m), w)]
    cubes = []
    while np.any(res):
        i = int(np.flatnonzero(res)[0])
        s = int(res[i])
        p = P[i]
        best = None
        for S in subsets:
            if best is not None and len(S) > len(best[0]):
                break
            Sl = list(S)
            mask = np.all(P[:, Sl] == p[Sl], axis=1) if Sl else np.ones(len(P), bool)
            if np.all(res[mask] == s):
                cnt = int(mask.sum())
                if best is None or cnt > best[2]:
                    best = (S, mask, cnt)
        if best is None:
            raise RuntimeError("no cube (points not separable)")
        S, mask, _ = best
        res[mask] = 0
        cubes.append((tuple((q, int(p[q])) for q in S), s))
    return cubes


def cover_cost(func: dict, r: int, mode: str = "nt") -> int:
    """Two-qutrit (mode 'nt': SUM) or T (mode 'ft') cost of one lookup from
    the cube cover, without building it (stateprep._ctrl_cost per cube)."""
    if not func:
        return 0
    m = len(next(iter(func)))
    tot = 0
    for j in range(r):
        for lits, _ in cube_cover({x: label_code(l, r)[j] for x, l in func.items()}, m):
            tot += SP._ctrl_cost(len(lits), mode, "shift")
    return tot


def optimize_labels(modes, dE_tol, input_code, *, mode: str = "nt", sweeps: int = 2,
                    labels: dict | None = None, log=None) -> tuple:
    """Coordinate descent on the free label choice: for each Z with two or more
    non-null classes, try every injective relabeling of its classes (values
    < 3^r for <= 2 classes, < max(#classes, 3) otherwise; r fixed) and keep
    the one with the cheapest lookup (:func:`cover_cost`).  ``input_code(row)``
    as in :func:`care_function`.  Returns (labels, cost_before, cost_after)."""
    lab = dict(assign_labels(modes, dE_tol) if labels is None else labels)
    r = max(n_label_trits(lab), 1)

    def cost(L_):
        return cover_cost(care_function(class_table(modes, dE_tol, labels=L_), input_code), r, mode)
    c0 = best = cost(lab)
    byZ: dict = {}
    for (Z, ci) in lab:
        byZ.setdefault(Z, []).append(ci)
    for _ in range(sweeps):
        improved = False
        for Z, cis in byZ.items():
            if len(cis) < 2:
                continue
            vals = range(3 ** r) if len(cis) <= 2 else range(min(max(len(cis), 3), 3 ** r))
            for perm in itertools.permutations(vals, len(cis)):
                trial = dict(lab)
                for ci, l in zip(cis, perm):
                    trial[(Z, ci)] = l
                c = cost(trial)
                if c < best:
                    best, lab, improved = c, trial, True
            if log:
                log(f"  Z={Z}: {best}")
        if not improved:
            break
    return lab, c0, best


def lookup_circuit(func: dict, in_wires: Sequence[int], out_wires: Sequence[int], k: int,
                   pool: Sequence[int], mode: str = "nt") -> tuple:
    """|x>|0>_out -> |x>|lab(x)>_out on the care points of ``func`` ({x: label int}),
    a product of multi-controlled shifts (a permutation of every basis state).
    Returns (Circuit, info)."""
    r = len(out_wires)
    m = len(in_wires)
    C = Circuit(k)
    pl = SP._AncPool(pool)
    info = {"cubes": [], "lits": [], "covers": []}
    for j, ow in enumerate(out_wires):
        pts = {x: label_code(l, r)[j] for x, l in func.items()}
        cov = cube_cover(pts, m)
        for lits, s in cov:
            SP._ctrl_shift(C, [(in_wires[q], v) for q, v in lits], ow, s, mode, pl, k)
            info["lits"].append(len(lits))
        info["cubes"].append(len(cov))
        info["covers"].append(cov)
    info["max_anc"] = pl.used_max
    return C, info


def eval_covers(covers, x) -> int:
    """The label the lookup writes for input code x (any code, care or not)."""
    lab = 0
    for j, cov in enumerate(covers):
        v = sum(s for lits, s in cov if all(x[q] == lv for q, lv in lits)) % 3
        lab += v * 3 ** j
    return lab


def check_lookup(C: Circuit, func: dict, covers, in_wires, out_wires, k: int, *,
                 all_inputs: bool = True, all_labels: bool = True, batch: int = 50000) -> dict:
    """Exact sparse check that C is the truth-table permutation
    |x>|a>|0>_anc -> |x>|a + lab(x)>|0>_anc (trit-wise mod 3), lab = the cover
    function :func:`eval_covers`, on every input code x (all 3^m if
    ``all_inputs``, else the care points) and every initial label a (all 3^r
    if ``all_labels``, else a = 0); and that lab = func on every care point.
    Returns counts of failures (all 0 when ok)."""
    m, r = len(in_wires), len(out_wires)
    X = np.array(list(itertools.product(range(3), repeat=m)) if all_inputs else list(func),
                 dtype=np.int8).reshape(-1, m)
    A = np.array(list(itertools.product(range(3), repeat=r)) if all_labels else [(0,) * r],
                 dtype=np.int8).reshape(-1, r)
    wrong_care = sum(eval_covers(covers, x) != l for x, l in func.items())
    labs = np.array([label_code(eval_covers(covers, tuple(int(v) for v in x)), r) for x in X],
                    dtype=np.int64).reshape(-1, r)
    XA = [(xi, ai) for ai in range(len(A)) for xi in range(len(X))]
    bad = non_basis = 0
    for s0 in range(0, len(XA), batch):
        blk = XA[s0:s0 + batch]
        xi = np.array([b[0] for b in blk]); ai = np.array([b[1] for b in blk])
        rows0 = np.zeros((len(blk), k), dtype=np.int8)
        rows0[:, list(in_wires)] = X[xi]
        rows0[:, list(out_wires)] = A[ai]
        rows, amps, tags = SP.sim_sparse(C, rows0, np.ones(len(blk)), np.arange(len(blk)))
        if len(rows) != len(blk) or not np.allclose(amps, 1.0):
            non_basis += 1
            continue
        o = np.argsort(tags)
        rows = rows[o]
        exp = rows0.copy()
        exp[:, list(out_wires)] = (A[ai] + labs[xi]) % 3
        bad += int(np.sum(np.any(rows != exp, axis=1)))
    return {"n_inputs": len(X), "n_labels": len(A), "wrong_care": int(wrong_care),
            "bad_rows": bad, "non_basis": non_basis,
            "ok": wrong_care == 0 and bad == 0 and non_basis == 0}


# ----------------------------------------------------------------------------
# C7b.4 / C7b.5 pair term
# ----------------------------------------------------------------------------
@dataclass
class ClassRegPairTerm:
    circuit: Circuit
    layout: PTm.PairLayout
    lab: list
    pieces: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)


def classreg_terms(modes, dE_tol, n, zc, labels, r):
    """prep_terms with reference z1 = 0 and the label appended to the Z code."""
    terms = SP.prep_terms(modes, dE_tol, n=n, zcode=zc) if dE_tol is not None else \
        SP.prep_terms(modes, None, n=n, zcode=zc)
    for tm in terms:
        key = tm.key if dE_tol is not None else (tm.Z, 0)
        tm.ref = (0,) * (2 * n)
        tm.zcode = tuple(zc(tm.Z)) + label_code(labels[key], r)
    return terms


def classreg_pair_term(modes, params, t: float, dE_tol, *, design: str = "mux",
                       mode: str = "nt", adder: str = "ours", flavor: str = "fit",
                       lookup_on: str = "z1Z", n_pool: int = 12, W_cache=None,
                       labels: dict | None = None) -> ClassRegPairTerm:
    """Build A, Lk, W^dag, M, W, Lk^dag, A^dag (time order) for treatment (B).

    design: 'mux' (stateprep.build_W_mux on (Z, label)) or 'givens'
    (build_W_givens, flags='shared', ``mode``); flavor: 'fit' / 'c3_native' /
    'c3_ft' (:func:`qnu.pairterm.flavor_stage`); lookup_on: 'z1Z' (after the
    adder, inputs z1 and the 6 Z trits) or 'z1z2' (before it, inputs z1 and
    z2).  The lookup uses ``mode`` ('nt' native, 'ft' Clifford+T)."""
    n = grid.n_trits_needed(modes)
    L0 = PTm.make_layout(n, n_pool)
    if labels is None:
        labels = assign_labels(modes, dE_tol)
    r = max(n_label_trits(labels), 1)
    lab = L0.pool[:r]
    L = PTm.PairLayout(L0.n, L0.a1, L0.z1, L0.a2, L0.Zx, L0.Zy, L0.add_anc, L0.pool[r:], L0.k)
    zc = PTm.zcode_fn(adder, n)
    terms = classreg_terms(modes, dE_tol, n, zc, labels, r)
    rows = class_table(modes, dE_tol, labels=labels)
    if lookup_on == "z1Z":
        in_w = list(L.z1) + list(L.Z)
        func = care_function(rows, lambda rw: SP.z1_code(rw.z1, n) + tuple(zc(rw.Z)))
    elif lookup_on == "z1z2":
        in_w = list(L.z1) + list(L.z2)
        func = care_function(rows, lambda rw: SP.z1_code(rw.z1, n) + SP.z1_code(rw.z2, n))
    else:
        raise ValueError(lookup_on)
    Lk, linfo = lookup_circuit(func, in_w, lab, L.k, L.pool, mode=mode)
    lay = SP.Layout(list(L.z1), list(L.Z) + list(lab), list(L.pool), L.k)
    key = (tuple(map(tuple, modes)), dE_tol, design, mode, adder, r, n_pool,
           tuple(sorted(labels.items())))
    if W_cache is not None and key in W_cache:
        Wc, winfo = W_cache[key]
    else:
        if design == "mux":
            Wc, winfo = SP.build_W_mux(terms, lay)
        elif design == "givens":
            Wc, winfo = SP.build_W_givens(terms, lay, mode=mode, flags="shared",
                                          all_zcodes=[tm.zcode for tm in terms])
        else:
            raise ValueError(design)
        if W_cache is not None:
            W_cache[key] = (Wc, winfo)
    # sectors (Z, l) reached by physical inputs: the flavor angle must be 0 on
    # those without a term; every other (Z, l) is a don't-care
    if lookup_on == "z1Z":
        xcode = lambda rw: SP.z1_code(rw.z1, n) + tuple(zc(rw.Z))
    else:
        xcode = lambda rw: SP.z1_code(rw.z1, n) + SP.z1_code(rw.z2, n)
    reach = {tuple(zc(rw.Z)) + label_code(eval_covers(linfo["covers"], xcode(rw)), r)
             for rw in rows}
    phys_lab = sorted(reach | {tuple(tm.zcode) for tm in terms})
    FL = SimpleNamespace(Z=list(L.Z) + list(lab), z1=list(L.z1), a1=L.a1, a2=L.a2, k=L.k,
                         pool=list(L.pool))
    Mc, finfo = PTm.flavor_stage(terms, FL, params, t, phys_lab, flavor, True)
    A = PTm.adder_circuit(L, adder)
    C = Circuit(L.k)
    if lookup_on == "z1Z":
        seq = [("adder", A), ("lookup", Lk), ("W^dag", Wc.inverse()), ("flavor", Mc),
               ("W", Wc), ("lookup^dag", Lk.inverse()), ("adder^dag", A.inverse())]
    else:
        seq = [("lookup", Lk), ("adder", A), ("W^dag", Wc.inverse()), ("flavor", Mc),
               ("W", Wc), ("adder^dag", A.inverse()), ("lookup^dag", Lk.inverse())]
    for _, P in seq:
        C.extend(P)
    info = {"n_terms": len(terms), "r": r, "lookup": linfo, "W": winfo, "flavor": finfo,
            "n_care": len(func), "labels": labels, "terms": terms, "layout_W": lay}
    return ClassRegPairTerm(C, L, list(lab), dict(seq), info)


def verify_columns(circuit: Circuit, L: PTm.PairLayout, modes, U, cols=None) -> dict:
    """Columns of ``circuit`` on the physical product basis (pairterm.phys_rows
    order) vs the sparse target U (global phase included), and the norm
    leaked off the physical subspace or onto dirty ancillas / label wires."""
    M = len(modes)
    rows0 = PTm.phys_rows(modes, L)
    cols = np.arange(len(rows0)) if cols is None else np.asarray(cols)
    rows, amps, tags = SP.sim_sparse(circuit, rows0[cols], np.ones(len(cols)),
                                     np.arange(len(cols)))
    U = U.tocsc()
    code_to_m = {SP.z1_code(z, L.n): i for i, z in enumerate(modes)}
    n3 = 3 * M
    others = [w for w in range(L.k) if w not in [L.a1, L.a2] + L.z1 + L.z2]
    ok_anc = ~np.any(rows[:, others], axis=1)
    m1 = np.array([code_to_m.get(tuple(c), -1) for c in rows[:, L.z1]])
    m2 = np.array([code_to_m.get(tuple(c), -1) for c in rows[:, L.z2]])
    phys = ok_anc & (m1 >= 0) & (m2 >= 0)
    idx = np.where(phys, (rows[:, L.a1] * M + m1) * n3 + (rows[:, L.a2] * M + m2), -1)
    leak = np.zeros(len(cols))
    np.add.at(leak, tags[~phys], np.abs(amps[~phys]) ** 2)
    err = 0.0
    for ci, c in enumerate(cols):
        sel = (tags == ci) & phys
        got = np.zeros(n3 * n3, dtype=complex)
        np.add.at(got, idx[sel], amps[sel])
        err = max(err, float(np.max(np.abs(got - U[:, int(c)].toarray().ravel()))))
    return {"max_err": err, "max_leak": float(leak.max()), "n_cols": len(cols)}


def piece_costs(pieces: dict) -> dict:
    """{piece: stateprep.cost_summary} with adder/lookup/W pairs merged."""
    out = {}
    for name, C in pieces.items():
        base = name.replace("^dag", "")
        c = SP.cost_summary(C)
        acc = out.setdefault(base, {k: 0 for k in c})
        for k_, v in c.items():
            if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                acc[k_] += int(v)
    return out


# ----------------------------------------------------------------------------
# L1c: one pairwise product step for N registers in (B)
# ----------------------------------------------------------------------------
@dataclass
class StepCircuit:
    circuit: Circuit                 # frame_in, step, frame_out
    step: Circuit                    # the step alone (mass basis)
    frame_in: Circuit
    frame_out: Circuit
    regs: list                       # N registers [flavor, zx trits, zy trits]
    k: int
    pieces: list = field(default_factory=list)   # [(name, Circuit)] in time order


def _pair_wire_map(L: PTm.PairLayout, ri: list, rj: list, shared: list) -> dict:
    """Pair-term wires -> N-register wires: (a1, z1) -> register i, (a2, z2)
    -> register j, Z pads / adder ancillas / label / pool -> ``shared``."""
    n = L.n
    wmap = {L.a1: ri[0], L.a2: rj[0]}
    for q in range(2 * n):
        wmap[L.z1[q]] = ri[1 + q]
    for q, w in enumerate(L.z2):
        wmap[w] = rj[1 + q]
    rest = [w for w in range(L.k) if w not in wmap]
    if len(rest) > len(shared):
        raise ValueError("not enough shared ancillas")
    for w, s in zip(rest, shared):
        wmap[w] = s
    return wmap


def pairwise_step(modes, params, dt: float, dE_tol, N: int = 3, *, order: int = 2,
                  sigma=None, design: str = "mux", mode: str = "nt", adder: str = "ours",
                  flavor: str = "fit", lookup_on: str = "z1z2", kin_design: str = "walk",
                  n_pool: int = 12, W_cache=None, labels: dict | None = None) -> StepCircuit:
    """One step of :class:`qnu.pairwise.PairwiseProduct` (same factor sequence,
    :func:`qnu.pairwise.step_sequence`, relabeled by ``sigma``) as a circuit:
    every pair factor exp(-i w dt H_nunu(dE_tol)) on registers (i, j) is the
    class-register pair term (:func:`classreg_pair_term`), every K factor the
    C2 mass-basis kinetic diagonal on each register; the step runs in the mass
    basis (H_nunu is U (x) U invariant), with U_PMNS^dag / U_PMNS frames.
    All pair terms share one ancilla block (Z pads, adder ancillas, label,
    pool), clean between factors."""
    from . import kinetic as KN
    from . import pairwise as PW
    n = grid.n_trits_needed(modes)
    w = 1 + 2 * n
    regs = [list(range(r * w, (r + 1) * w)) for r in range(N)]
    L0 = PTm.make_layout(n, n_pool)
    n_sh = L0.k - 2 * w
    shared = list(range(N * w, N * w + n_sh))
    k = N * w + n_sh
    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    seq = PW.step_sequence(pairs, order, True)
    if sigma is not None:
        seq = PW.relabel(seq, sigma)
    cache = {} if W_cache is None else W_cache
    built: dict = {}
    pieces = []
    step = Circuit(k)
    for it in seq:
        if it[0] == "K":
            tau = it[1] * dt
            C = Circuit(k)
            for r in range(N):
                C.extend(KN.kinetic_step(modes, params, tau, n, design=kin_design, wires=regs[r],
                                         k=k, mass_basis=True))
            pieces.append((f"K({it[1]:g})", C))
        else:
            (i, j), frac = it[1], it[2]
            tau = frac * dt
            key = round(tau, 14)
            if key not in built:
                built[key] = classreg_pair_term(modes, params, tau, dE_tol, design=design,
                                                mode=mode, adder=adder, flavor=flavor,
                                                lookup_on=lookup_on, n_pool=n_pool,
                                                W_cache=cache, labels=labels)
            PT = built[key]
            C = SP.remap(PT.circuit, _pair_wire_map(PT.layout, regs[i], regs[j], shared), k)
            pieces.append((f"P{i}{j}({frac:g})", C))
        step.extend(pieces[-1][1])
    fin, fout = Circuit(k), Circuit(k)
    for r in range(N):
        fin.extend(KN.pmns_circuit(params, regs[r][0], k, dagger=True))
        fout.extend(KN.pmns_circuit(params, regs[r][0], k))
    full = Circuit(k).extend(fin).extend(step).extend(fout)
    return StepCircuit(full, step, fin, fout, regs, k, pieces)


def nreg_rows(psi: np.ndarray, modes, regs: list, k: int, tol: float = 1e-14):
    """Sparse register rows and amplitudes of a product-space vector
    (index sum_r s_r n^(N-1-r), s = alpha M + m)."""
    M = len(modes)
    nsp = 3 * M
    N = len(regs)
    n = (len(regs[0]) - 1) // 2
    codes = [SP.z1_code(z, n) for z in modes]
    nz = np.flatnonzero(np.abs(psi) > tol)
    rows = np.zeros((len(nz), k), dtype=np.int8)
    for t, idx in enumerate(nz):
        rem = int(idx)
        for r in range(N - 1, -1, -1):
            s = rem % nsp
            rem //= nsp
            rows[t, regs[r][0]] = s // M
            rows[t, regs[r][1:]] = codes[s % M]
    return rows, psi[nz]


def nreg_vector(rows, amps, modes, regs: list, k: int) -> tuple:
    """Inverse of :func:`nreg_rows`: (vector, leaked norm^2).  Rows with a
    dirty ancilla or an unphysical code count as leakage."""
    M = len(modes)
    nsp = 3 * M
    N = len(regs)
    n = (len(regs[0]) - 1) // 2
    cm = {SP.z1_code(z, n): i for i, z in enumerate(modes)}
    regw = [w for R in regs for w in R]
    others = [w for w in range(k) if w not in regw]
    out = np.zeros(nsp ** N, dtype=complex)
    leak = 0.0
    for rr, a in zip(rows, amps):
        if others and np.any(rr[others]):
            leak += abs(a) ** 2
            continue
        idx = 0
        ok = True
        for r in range(N):
            m = cm.get(tuple(int(x) for x in rr[regs[r][1:]]))
            if m is None:
                ok = False
                break
            idx = idx * nsp + int(rr[regs[r][0]]) * M + m
        if not ok:
            leak += abs(a) ** 2
            continue
        out[idx] += a
    return out, leak
