"""NTA: near-term (SUM-count) beam search for the basis change W of the (A) step.

Additive and opt-in: nothing in :mod:`qnu.twirl`, :mod:`qnu.twirl_opt` or
:mod:`qnu.assembly` changes.  A WData built here is passed as ``Wd`` (as the C6c
W of :func:`qnu.twirl_opt.preset_W`).

* :func:`beam_isometry_nt` -- a beam search over the Givens eliminations of
  :func:`qnu.twirl_opt.synth_isometry_fused` (same moves: SUM ladder onto a pivot,
  a single-level phase controlled on a pruned set of trits; optional ``confine``
  set as in L3i), with the NT step key (control SUMs of
  :func:`qnu.stateprep._ctrl_cost` + ladder SUMs left after
  :func:`qnu.twirl_opt.fuse_sums`).  States are ranked by the SUM so far plus
  ``h`` per two amplitudes left.  The greedy of C6c keeps one state; the beam
  keeps ``width``.
* :func:`build_W_beam` -- W = Y P with the general zy split Y of C6c and P from
  the beam; of the cheapest finished eliminations it keeps the one with the
  lowest per-register point SUM (2 W + 2 flags, fused, pruned flags), as the C6c
  search scores.  Deterministic for given arguments.
* :data:`NT_BEAM_PRESETS` / :func:`beam_W` -- the best W found by
  ``analysis/nta`` (wbeam) per grid.
"""
from __future__ import annotations

import itertools

import numpy as np

from . import grid
from . import stateprep as SP
from . import twirl as TW
from . import twirl_opt as TO

__all__ = ["beam_isometry_nt", "build_W_beam", "NT_BEAM_PRESETS", "NT_BEAM_POINT", "beam_W"]


def _cands(vecs, j, cj, starts, finished, keep_set, conf_set, prev, nq, allc, rng, noise):
    occ = [allc[i] for i in np.nonzero(np.abs(vecs[j]) > TW._TOL)[0]]
    occ_all = set(keep_set)
    for v in vecs:
        for i in np.nonzero(np.abs(v) > TW._TOL)[0]:
            occ_all.add(allc[i])
    fin_codes = {starts[f] for f in finished}
    out = []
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
                pattern = list(ta)
                img = {c: SP._apply_ladder(c, lad, p) for c in occ_all | {cj}}
                for S in ((ta[p], SP._apply_ladder(b, lad, p)[p]), (0, 1, 2)):
                    if conf_set is not None:
                        inv = [(q, (-cq) % 3) for q, cq in lad]
                        line = [SP._apply_ladder(tuple(ta[:p]) + (lv,) + tuple(ta[p + 1:]), inv, p)
                                for lv in S]
                        if any(c not in conf_set for c in line):
                            continue
                    on = [c for c, ic in img.items()
                          if all(ic[q] == ta[q] for q in range(nq) if q != p) and ic[p] in S]
                    if any(c in fin_codes for c in on):
                        continue
                    if cj in on and b != cj:
                        continue
                    colj_on = [c for c in on if abs(vecs[j][TW._code_index(c)]) > TW._TOL]
                    red = len([c for c in colj_on if c != cj]) - (0 if b == cj else 1)
                    if red < 1:
                        continue
                    confl = [img[c] for c in occ_all if c not in on and img[c][p] in S]
                    ch = TW._min_ctrls(confl, pattern, [q for q in range(nq) if q != p])
                    if ch is None:
                        continue
                    cost = SP._ctrl_cost(len(ch), "nt", "phase") + TO._lad_trans(prev, (p, lad)) + len(lad)
                    key0 = (cost + 0.01) / red
                    if rng is not None and noise > 0:
                        key0 *= 1.0 + noise * rng.random()
                    out.append(((key0, cost, len(S), p, a, b), cost, red, p, lad,
                                [(q, pattern[q]) for q in ch], S, on, b))
    out.sort(key=lambda x: x[0])
    return out


def _apply(vecs, j, cand, nq):
    _, cost, red, p, lad, ctrls, S, on, b = cand
    x = np.zeros(3, dtype=complex)
    for c in on:
        x[SP._apply_ladder(c, lad, p)[p]] = vecs[j][TW._code_index(c)]
    lb = SP._apply_ladder(b, lad, p)[p]
    nx = np.linalg.norm(x)
    w = np.zeros(3, dtype=complex)
    w[lb] = nx * (x[lb] / abs(x[lb]) if abs(x[lb]) > TW._TOL else 1.0)
    v, gam = SP.phase_reflection(x / nx, w / nx)
    if v is None:
        return None
    lvl = int(np.argmax(np.abs(v)))
    V = TW._frame(v, lvl, S)
    if not (np.all(np.isfinite(V)) and np.isfinite(gam)):
        return None
    st = TW._Step(p, lad, ctrls, V, lvl, gam, "fix")
    return TW._track(vecs, st, nq), st


def beam_isometry_nt(cols, nq: int, col_order=(0, 1), *, width: int = 32, expand: int = 6,
                     rng=None, noise: float = 0.0, conf=None, keep=(), h: float = 3.0) -> list:
    """Beam search over the Givens elimination of the columns ``cols`` =
    [(start code, target vector)] (NT cost).  ``conf``: allowed codes (None: all);
    ``keep``: protected codes.  Returns the finished eliminations (lists of steps
    in elimination time order; W = their inverses reversed), cheapest first."""
    starts = [tuple(int(x) for x in c) for c, _ in cols]
    allc = list(itertools.product(range(3), repeat=nq))
    conf_set = None if conf is None else {tuple(int(x) for x in c) for c in conf}
    keep_set = {tuple(int(x) for x in c) for c in keep}
    order = list(col_order)

    def left(vecs, oi):
        return sum(int(np.sum(np.abs(vecs[j]) > TW._TOL)) - 1 for j in order[oi:])

    beam = [(0.0, [np.asarray(v, dtype=complex).copy() for _, v in cols], [], None, 0)]
    done = []
    for _guard in range(4 * 3 ** nq):
        if not beam:
            break
        children = []
        for g, vecs, steps, prev, oi in beam:
            j = order[oi]
            cj = starts[j]
            occ = np.nonzero(np.abs(vecs[j]) > TW._TOL)[0]
            if len(occ) == 1 and allc[occ[0]] == cj:
                if oi + 1 == len(order):
                    done.append((g, steps, vecs))
                else:
                    children.append((g + h * left(vecs, oi + 1) / 2, g, vecs, steps, prev, oi + 1))
                continue
            seen = 0
            for cand in _cands(vecs, j, cj, starts, order[:oi], keep_set, conf_set, prev, nq, allc,
                               rng, noise):
                if seen >= expand:
                    break
                r = _apply(vecs, j, cand, nq)
                if r is None:
                    continue
                nv, st = r
                seen += 1
                g2 = g + cand[1]
                children.append((g2 + h * left(nv, oi) / 2, g2, nv, steps + [st], (cand[3], cand[4]), oi))
        children.sort(key=lambda x: x[0])
        beam, fps = [], set()
        for f, g, vecs, steps, prev, oi in children:
            fp = (oi, tuple(np.round(np.abs(np.concatenate(vecs)), 7)))
            if fp in fps:
                continue
            fps.add(fp)
            beam.append((g, vecs, steps, prev, oi))
            if len(beam) >= width:
                break
    return [steps for g, steps, vecs in sorted(done, key=lambda x: x[0])
            if all(abs(abs(vecs[j][TW._code_index(starts[j])]) - 1) < 1e-9 for j in order)]


def _W_cols(tw, n, reflect=True):
    nq = 2 * n
    code = {tuple(z): SP.z1_code(z, n) for z in tw.modes}

    def vec(amps):
        v = np.zeros(3 ** nq, dtype=complex)
        for z, a in zip(tw.modes, amps):
            v[TW._code_index(code[tuple(z)])] = a
        return v
    ch, sh = vec(tw.chat), vec(tw.shat)
    split = TO._mirror_split(tw) if reflect else None
    if split is None:
        return [ch, sh], [], (ch, sh)
    cp, sm = vec(split[0]), vec(split[1])
    Ysteps, out = TW._reflection_steps(tw.modes, n, [cp, sm])
    for o, t in zip(out, (ch, sh)):
        if np.abs(o - t).max() > 1e-10:
            raise RuntimeError("reflection split does not reproduce chat/shat")
    return [cp, sm], Ysteps, (ch, sh)


def _W_from_elim(tw, n, c1, c2, elim, cols, Ysteps, target):
    nq = 2 * n
    vecs = [cols[0].copy(), cols[1].copy()]
    for st in elim:
        vecs = TW._track(vecs, st, nq)
    alpha = [-float(np.angle(vecs[j][TW._code_index(c)])) for j, c in enumerate((c1, c2))]
    steps = [st.inverse() for st in reversed(elim)] + list(Ysteps)
    piv = [q for q in range(nq) if c1[q] != c2[q]][0]
    m_max = max([len(s.ctrls) for s in steps] + [0])
    Wd = TW.WData(steps, tuple(c1), tuple(c2), piv, tuple(alpha), max(m_max - 2, 0),
                  {"builder": "ntbeam", "n_P": len(elim), "n_Y": len(Ysteps), "reflect": bool(Ysteps)})
    w1, w2 = TO.W_apply(Wd, [TO._basis_vec(c1, nq), TO._basis_vec(c2, nq)], nq)
    err = max(np.abs(w1 * np.exp(-1j * alpha[0]) - target[0]).max(),
              np.abs(w2 * np.exp(-1j * alpha[1]) - target[1]).max())
    if not err < 1e-10:
        raise RuntimeError(f"W columns wrong ({err:.1e})")
    Wd.info["col_err"] = float(err)
    Wd.info["flag_ctrls"] = TO.flag_controls(tw, Wd)
    return Wd


def build_W_beam(tw: TW.Twirl, c1, c2, col_order=(0, 1), *, width: int = 32, expand: int = 6,
                 noise: float = 0.0, seed: int | None = None, reflect: bool = True,
                 n_pick: int = 12) -> TW.WData:
    """NT W (columns as :func:`qnu.twirl.build_W`; c1, c2 differ in one trit) with P
    from :func:`beam_isometry_nt`; of the ``n_pick`` cheapest eliminations the one
    with the lowest per-register point SUM (:func:`qnu.twirl_opt.register_cost`,
    fused) is returned (ties: the cheaper elimination).  2D grids only."""
    n = grid.n_trits_needed(tw.modes)
    if len(tuple(tw.modes[0])) != 2:
        raise NotImplementedError("2D grids only")
    c1, c2 = tuple(int(x) for x in c1), tuple(int(x) for x in c2)
    cols, Ysteps, target = _W_cols(tw, n, reflect)
    rng = None if seed is None else np.random.default_rng(seed)
    sols = beam_isometry_nt([(c1, cols[0]), (c2, cols[1])], 2 * n, col_order, width=width,
                            expand=expand, rng=rng, noise=noise)
    best = None
    for elim in sols[:n_pick]:
        try:
            Wd = _W_from_elim(tw, n, c1, c2, elim, cols, Ysteps, target)
            val = TO.register_cost(tw, Wd, "nt", fuse=True, parts=False)["point"]["sum"]
        except (RuntimeError, ValueError):
            continue
        if best is None or val < best[0]:
            best = (val, Wd)
    if best is None:
        raise RuntimeError("no W found")
    best[1].info["point_sum"] = int(best[0])
    return best[1]


#: number of modes -> keywords of build_W_beam (analysis/nta wbeam; filled from its search)
NT_BEAM_PRESETS: dict = {
    4: dict(c1=(1, 0, 1, 0), c2=(1, 0, 2, 0), col_order=(0, 1), width=16, expand=4, noise=0.0, seed=None),
    11: dict(c1=(2, 1, 2, 1), c2=(2, 1, 2, 2), col_order=(1, 0), width=32, expand=6, noise=0.2, seed=502),
    20: dict(c1=(1, 0, 1, 2), c2=(1, 0, 1, 1), col_order=(1, 0), width=32, expand=6, noise=0.0, seed=None),
    28: dict(c1=(0, 0, 2, 1), c2=(0, 0, 2, 2), col_order=(0, 1), width=24, expand=6, noise=0.0, seed=None),
}
#: number of modes -> per-register point SUM of the preset (2 W + 2 flags, fused); C6c / c10f
#: default W: 26 / 116 / 254 / 404
NT_BEAM_POINT: dict = {4: 22, 11: 106, 20: 220, 28: 336}


def beam_W(tw: TW.Twirl) -> TW.WData:
    """The NT beam W of :data:`NT_BEAM_PRESETS` for this grid."""
    kw = NT_BEAM_PRESETS.get(tw.M)
    if kw is None:
        raise KeyError(f"no NT beam preset for {tw.M} modes")
    return build_W_beam(tw, **kw)
