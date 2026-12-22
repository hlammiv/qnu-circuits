"""C6c: cheaper per-register basis change W for the collective twirl step.

Everything here is additive: the default circuits of :mod:`qnu.twirl` and
:mod:`qnu.assembly` (C6, M1) are unchanged unless a caller passes the WData
built here or ``fuse=True``.

What it offers
--------------
* :func:`fuse_sums` -- exact peephole on SUM-type gates.  Consecutive Givens
  steps of W on the same pivot end and start with SUM ladders controlled by the
  pivot (``lad^-1`` then ``lad'``); all of them commute (same control), so
  ``lad^-1 lad'`` collapses to one gate per target whose coefficient changes.
  The pass also merges SUM^a SUM^b on the same ordered pair across commuting
  gates (disjoint wires; SUMs that share only their control or only their
  target; diagonal single-qutrit gates on the shared control).
* :func:`flag_controls` -- the smallest set of non-pivot trits that separates
  the special codes c1, c2 from every code that a physical state can occupy in
  the W frame (the support D of W^dag on the physical codes).  The C6 flag
  tests all 2n - 1 non-pivot trits; on D fewer suffice (2 of 3 on 11 modes),
  which removes zero-test tree nodes.  Exact on the physical space.
* :func:`build_W_opt` -- W = Y P with

  - reflect 'general': P's columns are Y^dag chat and Y^dag shat for the fixed
    zy -> -zy split Y.  This is the C6 reflection on zy-symmetric grids and
    also works on the 28-mode grid, where the axis modes (-z, 0) are their own
    mirror (chat = 0 and shat != 0 there): their shat entries simply stay on
    the zy = 0 codes, which Y leaves alone;
  - a ladder-aware Givens elimination (:func:`synth_isometry_fused`): the step
    cost counts the SUMs that remain after :func:`fuse_sums`, with optional
    random tie-breaking for a seed search;
  - the pruned flag controls stored in ``WData.info['flag_ctrls']`` (read by
    :func:`qnu.twirl._flag_circuit`).
* :func:`search_W` -- seeds x special-code pairs (c1, c2), scored by the
  measured per-register cost of one point (2 W + 2 flags after fusion).

Merged junction W^dag T_1^dag W (C6c goal 1) is analysed in
``analysis/c6c``: the fixed junction is dense and far more expensive than the
two W it replaces, so it is not built here (see RESULTS.md there).
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from . import grid
from . import qutrit_sim as qs
from . import stateprep as SP
from . import twirl as TW
from .qutrit_sim import Circuit, SUM, SUM_DAG

__all__ = ["fuse_sums", "flag_controls", "W_matrix", "W_support", "synth_isometry_fused",
           "build_W_opt", "search_W", "register_cost", "pg_rot_estimate", "pg_W_estimate"]


# ----------------------------------------------------------------------------
# exact SUM fusion
# ----------------------------------------------------------------------------
def _sumpow(op) -> int:
    if op.kind != "gate" or op.controls or len(op.targets) != 2 or op.U.shape != (9, 9):
        return 0
    if np.array_equal(op.U, SUM) or np.allclose(op.U, SUM):
        return 1
    if np.array_equal(op.U, SUM_DAG) or np.allclose(op.U, SUM_DAG):
        return 2
    return 0


def _is_diag1(op) -> bool:
    if op.kind != "gate" or op.controls or len(op.targets) != 1:
        return False
    U = op.U
    return bool(np.all(np.abs(U - np.diag(np.diag(U))) < 1e-14))


def _commute(a, pa: int, b, pb: int) -> bool:
    """Sufficient condition for [a, b] = 0 (pa, pb: SUM powers, 0 if not SUM)."""
    wa = set(a.controls) | set(a.targets)
    wb = set(b.controls) | set(b.targets)
    if not (wa & wb):
        return True
    if pa and pb:
        (ca, ta), (cb, tb) = a.targets, b.targets
        return ta != cb and tb != ca          # shared control and/or shared target only
    if pa and _is_diag1(b):
        return b.targets[0] == a.targets[0]   # diagonal on the control
    if pb and _is_diag1(a):
        return a.targets[0] == b.targets[0]
    return False


def fuse_sums(C: Circuit, window: int = 64) -> Circuit:
    """Exact SUM fusion (see module docstring).  For each SUM-type gate, scan back
    over at most ``window`` commuting gates for a SUM-type gate on the same
    ordered (control, target) pair and multiply the powers (mod 3; 0 drops
    both).  Single-qutrit gates and every other gate are kept unchanged."""
    ops: list = []
    pw: list = []
    for op in C.ops:
        if op.kind != "gate":
            raise ValueError("permutation ops not supported")
        p = _sumpow(op)
        if p:
            j, n, hit = len(ops) - 1, 0, None
            while j >= 0 and n < window:
                o = ops[j]
                if o is None:
                    j -= 1
                    continue
                if pw[j] and tuple(o.targets) == tuple(op.targets):
                    hit = j
                    break
                if not _commute(o, pw[j], op, p):
                    break
                j -= 1
                n += 1
            if hit is not None:
                s = (pw[hit] + p) % 3
                if s == 0:
                    ops[hit], pw[hit] = None, 0
                else:
                    ops[hit] = qs.Op("gate", U=SUM if s == 1 else SUM_DAG, targets=op.targets,
                                     label="SUM" if s == 1 else "SUM^dag")
                    pw[hit] = s
                continue
        ops.append(op)
        pw.append(p)
    return Circuit(C.k, [o for o in ops if o is not None])


# ----------------------------------------------------------------------------
# W as a matrix, its support, flag controls
# ----------------------------------------------------------------------------
def W_matrix(Wd: TW.WData, nq: int) -> np.ndarray:
    """Dense 3^nq x 3^nq matrix of W on the momentum code space (from its steps)."""
    dim = 3 ** nq
    cols = list(np.eye(dim, dtype=complex).T)
    for st in Wd.steps:
        cols = TW._track(cols, st, nq)
    return np.stack(cols, axis=1)


def W_apply(Wd: TW.WData, vecs, nq: int, *, dagger: bool = False) -> list:
    """W (or W^dag) applied to a few dense code-space vectors, step by step
    (no 3^nq x 3^nq matrix).  ``W_apply(Wd, [e_c], nq)[0]`` is column c of
    :func:`W_matrix`, bit for bit."""
    vecs = [np.asarray(v, dtype=complex) for v in vecs]
    steps = [st.inverse() for st in reversed(Wd.steps)] if dagger else Wd.steps
    for st in steps:
        vecs = TW._track(vecs, st, nq)
    return vecs


def _basis_vec(code, nq: int) -> np.ndarray:
    v = np.zeros(3 ** nq, dtype=complex)
    v[TW._code_index(code)] = 1.0
    return v


def W_support(tw: TW.Twirl, Wd: TW.WData, nq: int | None = None) -> list:
    """Codes D on which W^dag puts amplitude of some physical state (sorted).
    W^dag is applied to the M physical code vectors only (inverse steps)."""
    n = grid.n_trits_needed(tw.modes)
    nq = len(tuple(tw.modes[0])) * n if nq is None else nq   # C10i: d n
    phys = W_apply(Wd, [_basis_vec(SP.z1_code(z, n), nq) for z in tw.modes], nq, dagger=True)
    allc = list(itertools.product(range(3), repeat=nq))
    rows = np.nonzero(np.abs(np.stack(phys, axis=1)).sum(axis=1) > 1e-11)[0]
    return [allc[i] for i in rows]


def steps_unitary(Wd: TW.WData, tol: float = 1e-10) -> bool:
    """Every step operator (ladder permutation x 3 x 3 pivot operator on a
    controlled line) is unitary to ``tol`` / (2 x number of steps), so W is
    unitary to ``tol`` entrywise; NaN fails."""
    t = tol / (2 * max(1, len(Wd.steps)))
    for st in Wd.steps:
        G = st.pivot_op()
        if not np.all(np.abs(G.conj().T @ G - np.eye(3)) < t):
            return False
    return True


def flag_controls(tw: TW.Twirl, Wd: TW.WData, D=None) -> list:
    """Smallest set of non-pivot positions on which every code of D (other than
    c1, c2) whose pivot level is that of c1 or c2 differs from c1."""
    n = grid.n_trits_needed(tw.modes)
    nq = len(tuple(tw.modes[0])) * n   # C10i: d n
    D = W_support(tw, Wd, nq) if D is None else D
    p = Wd.piv
    lv = (Wd.c1[p], Wd.c2[p])
    confl = [d for d in D if d not in (Wd.c1, Wd.c2) and d[p] in lv]
    ch = TW._min_ctrls(confl, list(Wd.c1), [q for q in range(nq) if q != p])
    if ch is None:
        raise RuntimeError("special codes not separable on the W support")
    return list(ch) if ch else [min(q for q in range(nq) if q != p)]


# ----------------------------------------------------------------------------
# ladder-aware Givens elimination
# ----------------------------------------------------------------------------
def _lad_trans(prev, new) -> int:
    """SUM count of lad_prev^-1 lad_new after fusion (prev, new: (pivot, lad))."""
    if prev is None:
        return len(new[1])
    if prev[0] != new[0]:
        return len(prev[1]) + len(new[1])
    a, b = dict(prev[1]), dict(new[1])
    return sum(1 for q in set(a) | set(b) if a.get(q, 0) != b.get(q, 0))


def pg_rot_estimate(n_ctrls: int, n_levels: int) -> float:
    """L3h: expected PG rotations of one Givens step with ``frames='pg'``
    (:func:`qnu.twirl._emit_pg`), before merges: no controls -> one gate word
    (3 interior + 2 boundary diagonals for a two-level gate, about 4 for a
    generic one); controls -> A and A^dag (2 interior each, plus a boundary
    diagonal for about half of the two-level columns)."""
    if n_ctrls == 0:
        return 5.0 if n_levels == 2 else 4.0
    return 5.0 if n_levels == 2 else 4.0


def pg_W_estimate(Wd: TW.WData) -> float:
    """Sum of :func:`pg_rot_estimate` over the steps of W (a quick screen for
    the W search; the measured count comes from :func:`register_cost`)."""
    tot = 0.0
    for st in Wd.steps:
        nlev = int(np.sum(np.abs(st.V[:, st.lvl]) > 1e-12))
        tot += pg_rot_estimate(len(st.ctrls), nlev)
    return tot


def synth_isometry_fused(cols, nq: int, mode: str = "nt", *, col_order=None, keep=None,
                         max_ctrls: int | None = None, rng=None, noise: float = 0.0,
                         rot_weight: float = 0.0, pg_sign: bool = False,
                         steps: str = "reflection", confine=None) -> tuple:
    """As :func:`qnu.twirl.synth_isometry`, but the greedy step cost counts the
    ladder SUMs left after :func:`fuse_sums` against the previous step (NT; FT
    adds the same ladder term to its T-weighted control cost), and ``rng`` with
    ``noise`` > 0 perturbs the greedy key multiplicatively for a seed search.
    ``rot_weight`` (L3h, default 0 = unchanged): add rot_weight x
    :func:`pg_rot_estimate` to the step cost, so that the greedy prefers steps
    that remove more amplitudes per PG rotation.  ``pg_sign`` (L3h): for a
    controlled step, take the Householder target -w instead of w (both give
    gamma = pi) when its frame column v needs fewer PG diagonals
    (:func:`qnu.phasegrad.df_column`); this flips the sign of the eliminated
    amplitude, so W changes but keeps its columns (up to the phases alpha).
    ``steps='axis'`` (L3h, FT with frames='pg' only): every step operator is a
    product of Clifford-axis rotations (:func:`qnu.phasegrad.axis_solve`) that
    sends the line vector to the pivot target, and keeps the third pivot level
    (up to a phase) whenever an occupied code of a controlled line sits there;
    the same lines, ladders and controls as the reflection steps.
    ``confine`` (L3i, default None = unchanged): a set of codes; only steps
    whose line (every code the step operator mixes on its levels, in the
    original coordinates) lies inside it are allowed, so amplitudes never leave
    the set.  Pass the same set as ``keep`` to keep every other code of the
    set in place.  Two-level steps between occupied codes always qualify.
    Returns (steps of W in time order, phases)."""
    starts = [tuple(int(x) for x in c) for c, _ in cols]
    vecs = [np.asarray(v, dtype=complex).copy() for _, v in cols]
    allc = list(itertools.product(range(3), repeat=nq))
    order = list(range(len(cols))) if col_order is None else list(col_order)
    keep_set = set() if keep is None else {tuple(int(x) for x in c) for c in keep}
    conf_set = None if confine is None else {tuple(int(x) for x in c) for c in confine}
    steps_out, finished = [], []
    prev = None
    for j in order:
        cj = starts[j]
        for _guard in range(10 * 3 ** nq):
            occ = [allc[i] for i in np.nonzero(np.abs(vecs[j]) > TW._TOL)[0]]
            if occ == [cj]:
                break
            occ_all = set(keep_set)
            for v in vecs:
                for i in np.nonzero(np.abs(v) > TW._TOL)[0]:
                    occ_all.add(allc[i])
            fin_codes = {starts[f] for f in finished}
            best = None
            for a in occ:
                if a == cj:
                    continue
                for b in sorted(set(occ) | {cj}):
                    if b == a:
                        continue
                    for p in range(nq):
                        if a[p] == b[p]:
                            continue
                        lad = SP._ladder(a, b, p)
                        ta = SP._apply_ladder(a, lad, p)
                        tb = SP._apply_ladder(b, lad, p)
                        pattern = list(ta)
                        img = {c: SP._apply_ladder(c, lad, p) for c in occ_all | {cj}}
                        for S in ((ta[p], tb[p]), (0, 1, 2)):
                            if conf_set is not None:
                                inv = [(q, (-cq) % 3) for q, cq in lad]
                                line = [SP._apply_ladder(tuple(ta[:p]) + (lv,) + tuple(ta[p + 1:]), inv, p)
                                        for lv in S]
                                if any(c not in conf_set for c in line):
                                    continue
                            on = [c for c, ic in img.items()
                                  if all(ic[q] == ta[q] for q in range(nq) if q != p)
                                  and ic[p] in S]
                            if any(c in fin_codes for c in on):
                                continue
                            if cj in on and b != cj:
                                continue
                            colj_on = [c for c in on if abs(vecs[j][TW._code_index(c)]) > TW._TOL]
                            red = len([c for c in colj_on if c != cj]) - (0 if b == cj else 1)
                            if red < 1:
                                continue
                            confl = [img[c] for c in occ_all if c not in on and img[c][p] in S]
                            cand = [q for q in range(nq) if q != p]
                            ch = TW._min_ctrls(confl, pattern, cand)
                            if ch is None or (max_ctrls is not None and len(ch) > max_ctrls):
                                continue
                            lcost = _lad_trans(prev, (p, lad)) + len(lad)
                            cost = SP._ctrl_cost(len(ch), mode, "phase") + \
                                (lcost if mode == "nt" else 0.25 * lcost)
                            if rot_weight and steps == "axis":
                                lvc = [l for l in range(3) if l not in S]
                                fixc = bool(lvc) and any(
                                    img[c][p] == lvc[0] and all(img[c][q] == pattern[q] for q in ch)
                                    for c in occ_all)
                                cost += rot_weight * (3.0 if fixc else 2.0)
                            elif rot_weight:
                                nlev = sum(1 for c in colj_on) + (0 if b in colj_on else 1)
                                cost += rot_weight * pg_rot_estimate(len(ch), min(3, nlev))
                            key0 = cost / red
                            if rng is not None and noise > 0:
                                key0 *= 1.0 + noise * rng.random()
                            key = (key0, cost, len(S), p, a, b)
                            if best is None or key < best[0]:
                                best = (key, p, lad, [(q, pattern[q]) for q in ch], S, on, b)
            if best is None:
                raise RuntimeError("no elimination step found")
            _, p, lad, ctrls, S, on, b = best
            x = np.zeros(3, dtype=complex)
            for c in on:
                x[SP._apply_ladder(c, lad, p)[p]] = vecs[j][TW._code_index(c)]
            lb = SP._apply_ladder(b, lad, p)[p]
            nx = np.linalg.norm(x)
            w = np.zeros(3, dtype=complex)
            w[lb] = nx * (x[lb] / abs(x[lb]) if abs(x[lb]) > TW._TOL else 1.0)
            if steps == "axis":
                from . import phasegrad as PGm
                lv = [l for l in range(3) if l not in S]
                fix = None
                if lv:
                    cpos = [q for q, _ in ctrls]
                    for c in occ_all:
                        ic = img[c]
                        if ic[p] == lv[0] and all(ic[q] == pattern[q] for q in cpos):
                            fix = lv[0]
                            break
                ops = PGm.axis_solve(x / nx, lb, fix=fix)
                G = PGm.axis_matrix(ops)
                st = TW._Step(p, lad, ctrls, np.eye(3, dtype=complex), 0, 0.0, "fix", G, ops)
                vecs = TW._track(vecs, st, nq)
                steps_out.append(st)
                prev = (p, lad)
                continue
            v, gam = SP.phase_reflection(x / nx, w / nx)
            if v is None:
                raise RuntimeError("degenerate elimination step")
            if pg_sign and ctrls:
                from . import phasegrad as PGm
                v2, gam2 = SP.phase_reflection(x / nx, -w / nx)
                if v2 is not None and abs(abs(gam2) - math.pi) < 1e-9 and \
                        PGm.word_counts(PGm.df_column(v2))["diag"] < \
                        PGm.word_counts(PGm.df_column(v))["diag"]:
                    v, gam = v2, gam2
            lvl = int(np.argmax(np.abs(v)))
            V = TW._frame(v, lvl, S)
            if not (np.all(np.isfinite(V)) and np.isfinite(gam)):
                raise RuntimeError("degenerate frame in elimination step")
            st = TW._Step(p, lad, ctrls, V, lvl, gam, "fix")
            vecs = TW._track(vecs, st, nq)
            steps_out.append(st)
            prev = (p, lad)
        else:
            raise RuntimeError("elimination did not converge")
        finished.append(j)
    phases = []
    for j, cj in enumerate(starts):
        a = vecs[j][TW._code_index(cj)]
        if abs(abs(a) - 1) > 1e-9:
            raise RuntimeError("elimination lost norm")
        phases.append(-float(np.angle(a)))
    wsteps = [st.inverse() for st in reversed(steps_out)]
    return wsteps, phases


# ----------------------------------------------------------------------------
# W = Y P with the general reflection, pruned flags
# ----------------------------------------------------------------------------
def _mirror_split(tw: TW.Twirl):
    """(cp, sm) = (Y^dag chat, Y^dag shat) as mode-indexed real vectors, or None
    if the grid is not closed under zy -> -zy."""
    modes = [tuple(z) for z in tw.modes]
    idx = {z: i for i, z in enumerate(modes)}
    if any((z[0], -z[1]) not in idx for z in modes):
        return None
    r = math.sqrt(0.5)
    out = []
    for v in (tw.chat, tw.shat):
        w = np.zeros(len(modes))
        for i, z in enumerate(modes):
            if z[1] == 0:
                w[i] = v[i]
            else:
                j = idx[(z[0], -z[1])]
                w[i] = r * (v[i] + v[j]) if z[1] > 0 else r * (v[j] - v[i])
        w[np.abs(w) < 1e-13] = 0.0
        out.append(w)
    return out


def _axis_split_steps(modes, n: int, cp, sm) -> list:
    """L3h: the zy -> -zy split of :func:`qnu.twirl._reflection_steps` with each
    two-level Hadamard replaced by axis rotations G (same pivot, ladder and
    controls) with G e_a ~ (e_a + e_b)/sqrt2, G e_b ~ (e_a - e_b)/sqrt2 (each
    up to a phase; G then keeps the third level up to a phase)."""
    from . import phasegrad as PGm
    Ysteps, _ = TW._reflection_steps(modes, n, [cp, sm])
    out = []
    r = math.sqrt(0.5)
    for st in Ysteps:
        lv = [l for l in range(3) if abs(st.V[l, st.lvl]) > 1e-12]
        ta = st.lvl
        tb = [l for l in lv if l != ta][0]
        e = np.eye(3, dtype=complex)
        ops = PGm.axis_solve_cols([(e[ta], r * (e[ta] + e[tb])), (e[tb], r * (e[ta] - e[tb]))])
        out.append(TW._Step(st.piv, st.lad, st.ctrls, np.eye(3, dtype=complex), 0, 0.0, "fix",
                            PGm.axis_matrix(ops), ops))
    return out


def build_W_opt(tw: TW.Twirl, mode: str = "nt", *, c1=None, c2=None, reflect="general",
                seed: int | None = None, noise: float = 0.0, fused: bool = True,
                prune_flags: bool = True, col_order=None, max_ctrls: int | None = None,
                rot_weight: float = 0.0, pg_sign: bool = False,
                steps: str = "reflection") -> TW.WData:
    """W with the same columns as :func:`qnu.twirl.build_W` (W|c1> = e^{i a1}
    chat, W|c2> = e^{i a2} shat), built with the options of the module
    docstring.  reflect: 'general' (Y^dag chat, Y^dag shat; any mirror-closed
    grid), or False (generic two-column elimination).  fused: ladder-aware
    greedy (else :func:`qnu.twirl.synth_isometry`).  prune_flags: store
    :func:`flag_controls` in info['flag_ctrls'].  ``rot_weight``, ``pg_sign``,
    ``steps`` (L3h): see :func:`synth_isometry_fused` (``steps='axis'`` needs
    ``fused`` and is emitted with frames='pg' in FT; the zy split Y keeps
    reflection steps).  The returned WData is checked against
    chat / shat (1e-10)."""
    step_kind = steps
    modes = tw.modes
    n = grid.n_trits_needed(modes)
    dm = len(tuple(modes[0]))   # C10i
    nq = dm * n
    code = {tuple(z): SP.z1_code(z, n) for z in modes}
    if dm == 3:   # C10i: complex 3D basis, no mirror split; default special codes
        reflect = False
        c1 = SP.z1_code((1, 1, 0), n) if c1 is None else c1
        c2 = SP.z1_code((1, -1, 0), n) if c2 is None else c2
    c1 = code[(1, 1)] if c1 is None else tuple(int(x) for x in c1)
    c2 = code[(1, -1)] if c2 is None else tuple(int(x) for x in c2)
    diff = [q for q in range(nq) if c1[q] != c2[q]]
    if len(diff) != 1:
        raise ValueError("c1 and c2 must differ in exactly one trit")
    piv = diff[0]
    dim = 3 ** nq

    def vec(amps):
        v = np.zeros(dim, dtype=complex)
        for z, a in zip(modes, amps):
            v[TW._code_index(code[tuple(z)])] = a
        return v

    ch, sh = vec(tw.chat), vec(tw.shat)
    rng = None if seed is None else np.random.default_rng(seed)

    def synth(cols):
        if fused:
            return synth_isometry_fused(cols, nq, mode, rng=rng, noise=noise, col_order=col_order,
                                        max_ctrls=max_ctrls, rot_weight=rot_weight,
                                        pg_sign=pg_sign, steps=step_kind)
        if step_kind != "reflection":
            raise ValueError("steps='axis' needs fused=True")
        return TW.synth_isometry(cols, nq, mode, col_order=col_order, max_ctrls=max_ctrls)

    info = {}
    split = _mirror_split(tw) if reflect else None
    if reflect and split is None:
        raise ValueError("reflect needs a grid closed under zy -> -zy")
    if split is not None and step_kind == "axis":
        # L3h: the split as axis steps (same lines and controls); P then
        # prepares whatever the inverse split makes of (chat, shat)
        cp, sm = vec(split[0]), vec(split[1])
        Ysteps = _axis_split_steps(modes, n, cp, sm)
        cols = [ch, sh]
        for st in reversed(Ysteps):
            cols = TW._track(cols, st.inverse(), nq)
        Psteps, alpha = synth([(c1, cols[0]), (c2, cols[1])])
        steps = Psteps + Ysteps
        info.update(n_P=len(Psteps), n_Y=len(Ysteps))
    elif split is not None:
        cp, sm = vec(split[0]), vec(split[1])
        Psteps, alpha = synth([(c1, cp), (c2, sm)])
        Ysteps, out = TW._reflection_steps(modes, n, [cp, sm])
        steps = Psteps + Ysteps
        for o, t in zip(out, (ch, sh)):
            if np.abs(o - t).max() > 1e-10:
                raise RuntimeError("reflection split does not reproduce chat/shat")
        info.update(n_P=len(Psteps), n_Y=len(Ysteps))
    else:
        steps, alpha = synth([(c1, ch), (c2, sh)])
        info.update(n_P=len(steps), n_Y=0)
    info["reflect"] = reflect if split is not None else False
    info["builder"] = "twirl_opt"
    info["seed"] = seed
    if rot_weight:
        info["rot_weight"] = rot_weight
    if pg_sign:
        info["pg_sign"] = True
    m_max = max([len(s.ctrls) for s in steps] + [0])
    n_anc = m_max if mode == "ft" else max(m_max - 2, 0)
    if any(s.G is not None for s in steps):
        n_anc = max([len(s.ctrls) + 1 for s in steps if s.G is not None and s.ctrls] + [n_anc])
        info["steps"] = step_kind
        info["n_axis"] = sum(1 for s in steps if s.G is not None)
        info["axis_rotations"] = sum(len(s.ops) for s in steps if s.G is not None)
    info["ctrl_hist"] = {}
    for s in steps:
        info["ctrl_hist"][len(s.ctrls)] = info["ctrl_hist"].get(len(s.ctrls), 0) + 1
    Wd = TW.WData(steps, c1, c2, piv, tuple(alpha), n_anc, info)
    # exact column check (the two columns only; no dense W, see W_apply)
    w1, w2 = W_apply(Wd, [_basis_vec(c1, nq), _basis_vec(c2, nq)], nq)
    e1 = w1 * np.exp(-1j * alpha[0])
    e2 = w2 * np.exp(-1j * alpha[1])
    err = max(np.abs(e1 - ch).max(), np.abs(e2 - sh).max())
    if not err <= 1e-10:                      # also catches NaN
        raise RuntimeError(f"W columns wrong ({err:.2e})")
    if not steps_unitary(Wd, 1e-10):
        raise RuntimeError("W not unitary")
    info["col_err"] = float(err)
    if prune_flags:
        info["flag_ctrls"] = flag_controls(tw, Wd)
    return Wd


# ----------------------------------------------------------------------------
# cost of the per-register part of one point, and the search
# ----------------------------------------------------------------------------
def register_cost(tw: TW.Twirl, Wd: TW.WData, mode: str = "nt", *, fuse: bool = True,
                  frames: str = "nondiag", sink: bool = False, parts: bool = True) -> dict:
    """Census (:func:`qnu.twirl.census` after :func:`qnu.twirl.merge_1q`) of the
    per-register part of one point, W^dag, flags, flags^dag, W, T^dag, on one
    register (N = 1 layout), with :func:`fuse_sums` if ``fuse``.  Also W alone
    and the flag circuit alone (``parts``; the searches skip them).  L3h
    options: ``frames`` (see :func:`qnu.twirl.W_circuit`) and ``sink``
    (:func:`qnu.twirl.sink_diagonals` before the census)."""
    n = grid.n_trits_needed(tw.modes)
    dm = len(tuple(tw.modes[0]))   # C10i
    nq = dm * n
    L = TW.make_layout(1, n, max(Wd.n_anc, 2 * n - 1)) if dm == 2 else \
        TW.make_layout(1, n, max(Wd.n_anc, dm * n - 1), d=dm)
    Wloc = TW.W_circuit(Wd, list(range(nq)), list(range(nq, nq + Wd.n_anc)), nq + Wd.n_anc, mode,
                        frames=frames)
    Wr = SP.remap(Wloc, {**{q: L.mom(0)[q] for q in range(nq)},
                         **{nq + i: L.anc[0][i] for i in range(Wd.n_anc)}}, L.k)
    F = TW._flag_circuit(Wd, L, 0, mode)
    C = Circuit(L.k).extend(Wr.inverse()).extend(F).extend(F.inverse()).extend(Wr) \
        .extend(TW._T_layer(tw, L, -1))
    f0 = fuse_sums if fuse else (lambda x: x)
    f = (lambda x: TW.sink_diagonals(f0(x))) if sink else f0
    out = {"point": TW.census(TW.merge_1q(f(C)))}
    if parts:
        out["W"], out["flags"] = TW.census(f(Wr)), TW.census(f(F))
    out.update(W_steps=len(Wd.steps), n_anc=Wd.n_anc)
    return out


def search_W(tw: TW.Twirl, mode: str = "nt", *, seeds=range(8), noise=0.3,
             pairs=None, max_pairs: int | None = None, metric=None, col_orders=((0, 1),),
             verbose: bool = False, procs: int = 1) -> tuple:
    """Search special-code pairs x column orders x noise levels x seeds for the
    cheapest per-register point cost (:func:`register_cost`).  ``procs`` > 1:
    the candidates run in a fork pool and are reduced in the serial order (same
    result as procs = 1; a metric lambda is fine, it is inherited).  ``pairs``: list
    of (c1, c2) (default: all pairs of physical codes differing in one trit,
    plus the C6 default); ``noise``: one value or a list; seed None = the
    deterministic greedy (run once per pair and order); ``metric``: census
    dict -> number (default NT: SUM; FT: T + 2 x units_ii).
    Returns (best WData, table of (cost, c1, c2, seed, noise, col_order))."""
    n = grid.n_trits_needed(tw.modes)
    dm = len(tuple(tw.modes[0]))   # C10i
    nq = dm * n
    if metric is None:
        metric = (lambda c: c["sum"]) if mode == "nt" else (lambda c: c["T"] + 2 * c["units_ii"])
    if pairs is None:
        codes = [SP.z1_code(z, n) for z in tw.modes]
        base = (SP.z1_code((1, 1), n), SP.z1_code((1, -1), n)) if dm == 2 else \
            (SP.z1_code((1, 1, 0), n), SP.z1_code((1, -1, 0), n))
        pairs = [base]
        for a in codes:
            for p in range(nq):
                for lv in range(3):
                    if lv == a[p]:
                        continue
                    b = list(a)
                    b[p] = lv
                    b = tuple(b)
                    if (a, b) not in pairs:
                        pairs.append((a, b))
        if max_pairs is not None:
            pairs = pairs[:max_pairs]
    noises = [noise] if np.isscalar(noise) else list(noise)
    runs = []
    for co in col_orders:
        for s in seeds:
            for nz in ([0.0] if s is None else noises):
                runs.append((s, nz, tuple(co)))
    tasks = [(c1, c2, s, nz, co) for c1, c2 in pairs for s, nz, co in runs]
    global _SW_CTX
    _SW_CTX = (tw, mode, metric)
    try:
        if procs > 1 and len(tasks) > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(min(procs, len(tasks))) as pool:
                results = pool.imap(_search_W_one, tasks, chunksize=1)
                results = list(results)
        else:
            results = (_search_W_one(t) for t in tasks)
        best, table = None, []
        for (c1, c2, s, nz, co), r in zip(tasks, results):   # serial order
            if r is None:
                continue
            val, Wd = r
            table.append((val, c1, c2, s, nz, co))
            if verbose:
                print(val, c1, c2, s, nz, co, flush=True)
            if best is None or val < best[0]:
                best = (val, Wd)
    finally:
        _SW_CTX = None
    if best is None:
        raise RuntimeError("no W found")
    return best[1], sorted(table, key=lambda r: r[0])


_SW_CTX = None


def _search_W_one(task):
    """One candidate of :func:`search_W`: (metric value, WData) or None."""
    tw, mode, metric = _SW_CTX
    c1, c2, s, nz, co = task
    try:
        Wd = build_W_opt(tw, mode, c1=c1, c2=c2, seed=s, noise=nz, col_order=list(co))
        c = register_cost(tw, Wd, mode, parts=False)
    except (RuntimeError, ValueError, FloatingPointError):
        return None
    return metric(c["point"]), Wd


# ----------------------------------------------------------------------------
# point circuits with the cheaper W, and their verification
# ----------------------------------------------------------------------------
def point_circuit_opt(tw: TW.Twirl, params, dt: float, N: int, mode: str = "nt", *,
                      Wd: TW.WData | None = None, fuse: bool = True, frames: str = "nondiag",
                      sink: bool = False) -> tuple:
    """One twirl point (:func:`qnu.twirl.point_circuit`) with ``Wd`` (default
    :func:`preset_W`) and, if ``fuse``, :func:`fuse_sums`.  L3h: ``frames``
    ('pg': Clifford + diagonal frames) and ``sink``
    (:func:`qnu.twirl.sink_diagonals` last).  Returns (Circuit, layout, WData)."""
    Wd = preset_W(tw, mode) if Wd is None else Wd
    C, L, Wd = TW.point_circuit(tw, params, dt, N, mode, Wd=Wd, frames=frames)
    C = fuse_sums(C) if fuse else C
    return (TW.sink_diagonals(C) if sink else C), L, Wd


def verify_point_opt(tw: TW.Twirl, params, dt: float, N: int, mode: str = "nt", *,
                     Wd: TW.WData | None = None, fuse: bool = True, inputs=None,
                     n_inputs: int | None = None, seed: int = 0,
                     all_inputs: bool = False, frames: str = "nondiag",
                     sink: bool = False) -> dict:
    """As :func:`qnu.twirl.verify_point` for :func:`point_circuit_opt`: the
    circuit against the exact group exponentials (global phase included) on
    every physical input (``all_inputs``) or every momentum combination with
    random flavors (``n_inputs`` subsamples), leak on dirty ancillas or
    unphysical codes."""
    C, L, Wd = point_circuit_opt(tw, params, dt, N, mode, Wd=Wd, fuse=fuse, frames=frames,
                                 sink=sink)
    M = tw.M
    rng = np.random.default_rng(seed)
    if inputs is None and all_inputs:
        inputs = np.array(list(itertools.product(range(3 * M), repeat=N)))
    if inputs is None:
        ms = np.array(list(itertools.product(range(M), repeat=N)))
        if n_inputs is not None and n_inputs < len(ms):
            ms = ms[np.sort(rng.choice(len(ms), n_inputs, replace=False))]
        inputs = rng.integers(0, 3, size=ms.shape) * M + ms
    out = TW.verify_circuit(C, tw, L, inputs, lambda e: TW.point_target_apply(tw, params, dt, N, e))
    out["k"] = L.k
    return out


# ----------------------------------------------------------------------------
# presets: the best W found by analysis/c6c/search.py
# ----------------------------------------------------------------------------
#: (number of modes, mode) -> keywords of build_W_opt
PRESETS: dict = {
    (11, "nt"): dict(c1=(2, 1, 1, 0), c2=(2, 1, 1, 2), seed=None, col_order=(1, 0)),
    (11, "ft"): dict(c1=(1, 0, 1, 0), c2=(1, 0, 1, 2), seed=19, noise=0.1, col_order=(1, 0)),
    (28, "nt"): dict(c1=(0, 2, 0, 0), c2=(1, 2, 0, 0), seed=None),
    (28, "ft"): dict(c1=(0, 0, 0, 2), c2=(0, 0, 0, 1), seed=2, noise=0.1, col_order=(0, 1)),
    (35, "nt"): dict(c1=(1, 1, 0, 2, 1, 0), c2=(1, 0, 0, 2, 1, 0), seed=None),
    (35, "ft"): dict(c1=(2, 1, 0, 2, 1, 0), c2=(2, 1, 0, 2, 0, 0), seed=None),
}


def preset_W(tw: TW.Twirl, mode: str = "nt") -> TW.WData:
    """The cheapest W found by ``analysis/c6c/search.py`` for this grid and
    target (:data:`PRESETS`); other grids: :func:`build_W_opt` defaults."""
    kw = PRESETS.get((tw.M, mode))
    if kw is None:
        return build_W_opt(tw, mode)
    kw = dict(kw)
    if "col_order" in kw:
        kw["col_order"] = list(kw["col_order"])
    s = kw.pop("seed")
    noise = kw.pop("noise", 0.3)
    return build_W_opt(tw, mode, seed=s, noise=0.0 if s is None else noise, **kw)
