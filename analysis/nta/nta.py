"""NTA: near-term (two-qutrit SUM) savings for the collective (A) step.

The NT (A) step (order 2, kg, C6c W, pairwise layers) costs a N + b C(N,2) SUM per step
(6503 / 501 on 11 modes).  Per register and point it is W^dag, flags, flags^dag, W (the
T^dag phases are single-qutrit, free in NT); per pair and point 3 x 3 SUM pair layers.
This script prices NT-targeted changes of that step:

  NT beam W (pays; qnu/ntbeam.py): the unshared C6c W (zy split Y, same columns, pruned
    flags) with the Givens elimination of P chosen by a beam search on the NT SUM, scored by
    the per-register point SUM (2 W + 2 flags, fused).

  shared W, NT objective (does not pay): the analysis/l3i frames (every frame confined to the M physical
    codes; junction G_k = Givens elimination of v_i = Phi_k T^{k+1} E_i to |c_i>), but every
    choice is made by the NT SUM count: an NT beam search over the eliminations (same moves
    as analysis/l3i/l3i2.py; step key = NT control cost + fused ladder SUMs, no per-step
    term), NT seeded greedy runs, an NT confined W', an NT special-pair screen, and the flag
    test recomputed on the physical codes.  One G_k (NT) replaces W, T^dag, W^dag.

Sections (run from the qnu-circuits root; one json per job in parts/):
  breakdown --grid=11          NT census of the pieces of the default step (W, flags, one pair
                               layer, kinetic), the law a N + b C(N,2) by piece
  pairs  --grid=11 --nj=3      NT screen of the physical special pairs (first nj junctions)
  sweep  --grid=11 --pair=auto NT sweep of all L - 1 junctions -> parts/sweep_<grid>_p<i>.json
                               (+ scratch pickle)
  step   --grid=11 --pair=auto --N=2,3   NT step census, shared vs default
  verify --grid=11 --pair=auto --N=2 [--cols=all|anti]  assembled NT circuit (frames, kinetic,
                               two order-2 steps at dt 0.2) vs the classical collective product
                               on every physical product column (or every antisymmetric basis state);
                               without --cols: randomized check on --probes=k (default 8) Gaussian
                               probes, --space=all|anti (probe_check; frob_est bounds every column error)
  wbeam  --grid=11             NT beam search for the (unshared) W: every special pair, both column
                               orders, deterministic + noisy beams, scored by the per-register point SUM
                               -> parts/wbeam_<grid><tag>.json (+ scratch pickle); --allpairs=1 every
                               code pair, --reflect=0 no zy split
  wstep  --grid=11 --N=2,3,4   NT step census with the best beam W vs default -> parts/wstep_<grid>.json
  wverify --grid=11 --N=2 [--cols=all|anti] [--stride=k]  one point vs the exact group exponentials, and the
                               assembled NT circuit with the beam W vs the classical collective product
                               (without --cols: the probe check, as verify)
  totals                       NT totals at eps = 1e-2, 1e-3 with the l3cd step counts and the
                               analysis/l3cd/derived.json (C10h) (B) -> nta.json
Options: --procs (default 2), --runs, --beams, --width, --expand, --wseeds, --tag, --wtag.
"""
import copy
import importlib.util
import itertools
import json
import math
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
PARTS = os.path.join(HERE, "parts")
SCR = os.path.join(HERE, "scratch")

_argv = sys.argv
sys.argv = [_argv[0]]
_spec = importlib.util.spec_from_file_location("l3i2", os.path.join(AN, "l3i", "l3i2.py"))
L2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L2)
sys.argv = _argv
L3 = L2.L3
TO, TW, SP, AY, EV, KN = L3.TO, L3.TW, L3.SP, L3.AY, L3.EV, L3.KN
grid, HM = L3.grid, L3.HM
from qnu.qutrit_sim import Circuit  # noqa: E402

P, DT, KEYS = L3.P, L3.DT, L3.KEYS
GRIDS = {"4": (2, True), "11": (3, True), "20": (4, True), "28": (3, False)}
args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
H_NT = 3.0          # beam heuristic: SUM per two amplitudes left
log = L3.log


def put(name, obj):
    os.makedirs(PARTS, exist_ok=True)
    with open(os.path.join(PARTS, name), "w") as f:
        json.dump(obj, f, indent=1, default=float)


def get(name):
    with open(os.path.join(PARTS, name)) as f:
        return json.load(f)


# ----------------------------------------------------------------------------- setup
def default_W(tw, g):
    """The NT W of the l3cd / L3 (A) step: C6c preset (11, 28, 4), c10f searched (20)."""
    if g == "20":
        return TO.build_W_opt(tw, "nt", c1=(2, 1, 1, 0), c2=(2, 1, 1, 1), col_order=[1, 0],
                              seed=None, noise=0.0)
    return TO.preset_W(tw, "nt")


M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]    # the 4-mode test grid of tests/test_twirl_opt.py


def setup(g):
    tw = TW.build_twirl(M4 if g == "4" else grid.modes(*GRIDS[g]))
    n = grid.n_trits_needed(tw.modes)
    return tw, n


def n_anc_nt(steps):
    return max([len(s.ctrls) - 2 for s in steps] + [0])


def reg_W_nt(Wd, L, r, nq):
    Wloc = TW.W_circuit(Wd, list(range(nq)), list(range(nq, nq + Wd.n_anc)), nq + Wd.n_anc, "nt")
    return SP.remap(Wloc, {**{q: L.mom(r)[q] for q in range(nq)},
                           **{nq + i: L.anc[r][i] for i in range(Wd.n_anc)}}, L.k)


def nt_sum(steps, n, n_anc=None):
    """NT SUM of a per-register step list (fused, merged) on an N = 1 layout."""
    n_anc = n_anc_nt(steps) if n_anc is None else n_anc
    L = TW.make_layout(1, n, max(n_anc, 2 * n - 1))
    Wd = TW.WData(steps, None, None, None, (0.0, 0.0), n_anc, {})
    return int(TW.census(TW.merge_1q(TO.fuse_sums(reg_W_nt(Wd, L, 0, 2 * n))))["sum"])


def conf_W_nt(tw, n, c1, c2, seed=None, col_order=(0, 1)):
    """W confined to the physical codes (as analysis/l3i conf_W), NT elimination."""
    nq = 2 * n
    code = {tuple(z): SP.z1_code(z, n) for z in tw.modes}
    piv = [q for q in range(nq) if c1[q] != c2[q]]
    assert len(piv) == 1
    dim = 3 ** nq
    ch = np.zeros(dim, complex)
    sh = np.zeros(dim, complex)
    for z, a, b in zip(tw.modes, tw.chat, tw.shat):
        ch[TW._code_index(code[tuple(z)])] = a
        sh[TW._code_index(code[tuple(z)])] = b
    pc = L3.phys_codes(tw, n)
    steps, alpha = TO.synth_isometry_fused([(tuple(c1), ch), (tuple(c2), sh)], nq, "nt", keep=pc, confine=pc,
                                           col_order=list(col_order),
                                           rng=None if seed is None else np.random.default_rng(seed),
                                           noise=0.0 if seed is None else 0.3)
    Wd = TW.WData(steps, tuple(c1), tuple(c2), piv[0], tuple(alpha), n_anc_nt(steps), {"builder": "nta conf nt"})
    Wm = TO.W_matrix(Wd, nq)
    err = max(np.abs(Wm[:, TW._code_index(c1)] * np.exp(-1j * alpha[0]) - ch).max(),
              np.abs(Wm[:, TW._code_index(c2)] * np.exp(-1j * alpha[1]) - sh).max())
    assert err < 1e-10, err
    Wd.info["flag_ctrls"] = TO.flag_controls(tw, Wd)
    return Wd


# ----------------------------------------------------------------------------- NT beam
def _cands_nt(vecs, j, cj, starts, finished, keep_set, conf_set, prev, nq, allc, rng, noise):
    """The candidate moves of analysis/l3i/l3i2.py _cands, NT cost: control cost of the
    controlled phase (qnu.stateprep._ctrl_cost 'nt') + ladder SUMs after fusion."""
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
                    inv = [(q, (-cq) % 3) for q, cq in lad]
                    line = [SP._apply_ladder(tuple(ta[:p]) + (lv,) + tuple(ta[p + 1:]), inv, p) for lv in S]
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


def beam_synth_nt(cols, nq, conf, col_order, width=8, expand=4, rng=None, noise=0.0, keep=None):
    """analysis/l3i/l3i2.py beam_synth with the NT cost (_cands_nt) and the heuristic
    H_NT x (amplitudes left) / 2.  ``conf``: allowed codes (None = all); ``keep``:
    protected codes (default = conf, as the confined junctions)."""
    starts = [tuple(int(x) for x in c) for c, _ in cols]
    allc = list(itertools.product(range(3), repeat=nq))
    conf_set = set(allc) if conf is None else {tuple(int(x) for x in c) for c in conf}
    keep_set = conf_set if keep is None else {tuple(int(x) for x in c) for c in keep}
    order = list(col_order)

    def left(vecs, oi):
        return sum(int(np.sum(np.abs(vecs[j]) > TW._TOL)) - 1 for j in order[oi:])

    vecs0 = [np.asarray(v, dtype=complex).copy() for _, v in cols]
    beam = [(0.0, vecs0, [], None, 0)]
    done = []
    for _guard in range(4 * 3 ** nq):
        if not beam:
            break
        children = []
        for g, vecs, steps, prev, oi in beam:
            j = order[oi]
            cj = starts[j]
            occ = [i for i in np.nonzero(np.abs(vecs[j]) > TW._TOL)[0]]
            if len(occ) == 1 and allc[occ[0]] == cj:
                if oi + 1 == len(order):
                    done.append((g, steps, vecs))
                else:
                    children.append((g + H_NT * left(vecs, oi + 1) / 2, g, vecs, steps, prev, oi + 1))
                continue
            cs = _cands_nt(vecs, j, cj, starts, order[:oi], keep_set, conf_set, prev, nq, allc, rng, noise)
            seen = 0
            for cand in cs:
                if seen >= expand:
                    break
                r = L2._apply(vecs, j, cand, nq)
                if r is None:
                    continue
                nv, st = r
                seen += 1
                g2 = g + cand[1]
                children.append((g2 + H_NT * left(nv, oi) / 2, g2, nv, steps + [st], (cand[3], cand[4]), oi))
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
    out = []
    for g, steps, vecs in sorted(done, key=lambda x: x[0]):
        if all(abs(abs(vecs[j][TW._code_index(starts[j])]) - 1) < 1e-9 for j in order):
            out.append(steps)
    return out


def _one_nt(task):
    """One NT elimination run of a junction (worker): (SUM, census, G, plan) or None."""
    v, keep, conf, (co, noise, sd, beam) = task
    n = L2.CTX["n"]
    nq = 2 * n
    s = L2.CTX["s"]
    rng = None if sd is None else np.random.default_rng(sd)
    if beam:
        sols = beam_synth_nt([(s[0], v[:, 0]), (s[1], v[:, 1])], nq, conf, co, beam[0], beam[1], rng, noise)
        best = None
        for steps_out in sols[:16]:
            G = list(steps_out)          # elimination steps in time order (as l3i2 _one)
            c = nt_sum(G, n)
            if best is None or c < best[0]:
                best = (c, {"sum": c}, G, (co, noise, sd, beam))
        return best
    try:
        wst, _ = TO.synth_isometry_fused([(s[0], v[:, 0]), (s[1], v[:, 1])], nq, "nt", keep=keep,
                                         confine=conf, col_order=list(co), rng=rng, noise=noise)
    except RuntimeError:
        return None
    G = [st.inverse() for st in reversed(wst)]
    c = nt_sum(G, n)
    return c, {"sum": c}, G, (co, noise, sd, 0)


def _oneW_nt(task):
    a, b, co, sd = task
    try:
        Wd = conf_W_nt(L2.CTX["tw"], L2.CTX["n"], a, b, seed=sd, col_order=co)
    except (RuntimeError, AssertionError):
        return None
    return nt_sum(Wd.steps, L2.CTX["n"], Wd.n_anc), Wd, (co, sd)


class NTSearch(L2.Search):
    """analysis/l3i/l3i2.py Search with NT runs and NT prices (SUM)."""

    def best_W(self, a, b, wseeds):
        tasks = [(a, b, co, None) for co in ((0, 1), (1, 0))]
        tasks += [(a, b, (0, 1) if i % 2 == 0 else (1, 0), 77 + i) for i in range(wseeds)]
        res = [r for r in self.pool.map(_oneW_nt, tasks) if r is not None]
        res.sort(key=lambda r: r[0])
        return res[0]

    def candidates(self, Phi, k, runs, base):
        v = self.v_of(Phi, k)
        plan = L2.run_plan(runs, base, int(opts.get("beams", 4)), int(opts.get("width", 32)),
                           int(opts.get("expand", 6)))
        plan = [pl for pl in plan if pl[3]] + [pl for pl in plan if not pl[3]]
        tasks = [(v, self.conf, self.conf, pl) for pl in plan]
        res = [r for r in self.pool.map(_one_nt, tasks) if r is not None]
        if not res:
            raise RuntimeError(f"junction {k}: no synthesis")
        res.sort(key=lambda r: r[0])
        return res


def resolve_pair(g):
    if opts.get("pair", "auto") != "auto":
        return int(opts["pair"])
    rows = [r for r in get(f"pairs_{g}.json")["rows"] if "failed" not in r]
    return min(rows, key=lambda r: r["score"])["i"]


# ----------------------------------------------------------------------------- shared body (NT)
def flag_circ(Wd, fc, L, r, mode="nt"):
    WdF = copy.copy(Wd)
    WdF.info = dict(Wd.info, flag_ctrls=fc)
    return TW._flag_circuit(WdF, L, r, mode)


def shared_body_nt(tw, params, dt, N, Wd, J, L):
    """Interaction part of one order-2 step with shared W, NT (analysis/l3i shared_body
    with NT gates): W'^dag, [F X_0 F^dag] G_0 ... G_{L-2} [F X_mid F^dag] G_{L-2}^-1 ...
    G_0^-1 [F X_0 F^dag], W'."""
    k = L.k
    nq = 2 * L.n
    tau = dt / 2
    F = Circuit(k)
    for r in range(N):
        F.extend(flag_circ(Wd, J["flag_ctrls"], L, r))
    Fd = Circuit(k)
    for r in reversed(range(N)):
        Fd.extend(flag_circ(Wd, J["flag_ctrls"], L, r).inverse())
    fw = [L.flag_wires(r)[1] for r in range(N)]

    def allreg(Wx):
        C = Circuit(k)
        for r in range(N):
            C.extend(reg_W_nt(Wx, L, r, nq))
        return C
    Gs = [allreg(TW.WData(G, None, None, None, (0.0, 0.0), n_anc_nt(G), {})) for G in J["Js"]]
    Wall = allreg(Wd)
    B = Circuit(k).extend(Wall.inverse())
    Lt = tw.L
    for kk in range(Lt):
        beta = J["betas"][kk]
        xf = L3.x_pieces(tw, params, tau, fw, beta, k)
        if kk < Lt - 1:
            B.extend(F)
            for _, Pc in xf:
                B.extend(Pc)
            B.extend(Fd).extend(Gs[kk])
        else:
            xm = L3.x_pieces(tw, params, -tau, fw, beta, k)
            xb = [(nm + "^-1", Pc.inverse()) for nm, Pc in reversed(xm)]
            x2 = L3.x_pieces(tw, params, 2 * tau, fw, beta, k)
            mid = xf[:4] + [x2[4]] + xb[2:]
            B.extend(F)
            for _, Pc in mid:
                B.extend(Pc)
            B.extend(Fd)
    for kk in reversed(range(Lt - 1)):
        beta = J["betas"][kk]
        xm = L3.x_pieces(tw, params, -tau, fw, beta, k)
        B.extend(Gs[kk].inverse()).extend(F)
        for _, Pc in reversed(xm):
            B.extend(Pc.inverse())
        B.extend(Fd)
    B.extend(Wall)
    return TO.fuse_sums(B)


def layout_nt(N, n, Wd, J=None):
    na = max([Wd.n_anc] + ([n_anc_nt(G) for G in J["Js"]] if J else []))
    return TW.make_layout(N, n, max(na, 2 * n - 1))


def default_step(tw, g, N, Wd=None, order=2):
    """NT census of the default step: K(dt) + body (C6c / c10f W, fused, merged)."""
    Wd = default_W(tw, g) if Wd is None else Wd
    n = grid.n_trits_needed(tw.modes)
    L = TW.make_layout(N, n, max(Wd.n_anc, 2 * n - 1))
    bodies = AY.point_bodies(tw, P, DT, N, "nt", order, Wd, L, "kg")
    bodies = {k: TO.fuse_sums(v) for k, v in bodies.items()}
    C = AY._kin(tw, P, DT, L, "walk", KN.find_walk(tw.modes, n))
    if order == 1:
        for _ in range(tw.L):
            C.extend(bodies["point"])
    else:
        for _ in range(tw.L - 1):
            C.extend(bodies["fwd"])
        C.extend(bodies["mid"])
        for _ in range(tw.L - 1):
            C.extend(bodies["bwd"])
    c = TW.census(TW.merge_1q(C))
    return {q: int(c[q]) for q in KEYS}


# ----------------------------------------------------------------------------- NT beam for W
def W_cols(tw, n, reflect=True):
    """(start columns for P, Y steps): (Y^dag chat, Y^dag shat) and the zy split Y
    (as qnu.twirl_opt.build_W_opt reflect='general'), or (chat, shat) and no Y."""
    nq = 2 * n
    code = {tuple(z): SP.z1_code(z, n) for z in tw.modes}
    dim = 3 ** nq

    def vec(amps):
        v = np.zeros(dim, dtype=complex)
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
        assert np.abs(o - t).max() < 1e-10
    return [cp, sm], Ysteps, (ch, sh)


def W_from_elim(tw, n, c1, c2, elim, cols, Ysteps, target):
    """WData from the elimination steps of P (time order of the elimination) + Y,
    checked against chat / shat; pruned flag controls."""
    nq = 2 * n
    vecs = [cols[0].copy(), cols[1].copy()]
    for st in elim:
        vecs = TW._track(vecs, st, nq)
    alpha = [-float(np.angle(vecs[j][TW._code_index(c)])) for j, c in enumerate((c1, c2))]
    Psteps = [st.inverse() for st in reversed(elim)]
    steps = Psteps + list(Ysteps)
    piv = [q for q in range(nq) if c1[q] != c2[q]][0]
    Wd = TW.WData(steps, tuple(c1), tuple(c2), piv, tuple(alpha), n_anc_nt(steps),
                  {"builder": "nta wbeam", "n_P": len(Psteps), "n_Y": len(Ysteps)})
    Wm = TO.W_matrix(Wd, nq)
    err = max(np.abs(Wm[:, TW._code_index(c1)] * np.exp(-1j * alpha[0]) - target[0]).max(),
              np.abs(Wm[:, TW._code_index(c2)] * np.exp(-1j * alpha[1]) - target[1]).max())
    if not err < 1e-10:
        raise RuntimeError(f"W columns wrong ({err:.1e})")
    Wd.info["col_err"] = float(err)
    Wd.info["flag_ctrls"] = TO.flag_controls(tw, Wd)
    return Wd


def _wbeam_task(task):
    c1, c2, co, noise, sd, width, expand = task
    tw, n = L2.CTX["tw"], L2.CTX["n"]
    cols, Ysteps, target = L2.CTX["wcols"]
    rng = None if sd is None else np.random.default_rng(sd)
    try:
        sols = beam_synth_nt([(c1, cols[0]), (c2, cols[1])], 2 * n, None, co, width, expand, rng, noise,
                             keep=())
    except RuntimeError:
        return None
    best = None
    for elim in sols[:12]:
        try:
            Wd = W_from_elim(tw, n, c1, c2, elim, cols, Ysteps, target)
            rc = TO.register_cost(tw, Wd, "nt", fuse=True)
        except (RuntimeError, ValueError):
            continue
        val = int(rc["point"]["sum"])
        if best is None or val < best[0]:
            best = (val, int(rc["W"]["sum"]), int(rc["flags"]["sum"]), Wd)
    if best is None:
        return None
    return best + ((tuple(c1), tuple(c2), tuple(co), noise, sd),)


def wbeam_section():
    """NT beam search for W (same columns, split Y and pruned flags as the C6c W): every
    special pair of analysis/c6c (a physical code and the same code with one trit changed,
    plus the c10f / preset pair), both column orders, deterministic and noisy beams;
    scored by the per-register point SUM (2 W + 2 flags, fused) as C6c."""
    g = opts.get("grid", "11")
    tw, n = setup(g)
    nq = 2 * n
    width, expand = int(opts.get("width", 32)), int(opts.get("expand", 6))
    nbeam = int(opts.get("beams", 3))
    cols = W_cols(tw, n, reflect=opts.get("reflect", "1") == "1")
    L2.CTX_set(tw=tw, n=n, s=("wbeam",), wcols=cols)
    Wdef = default_W(tw, g)
    ref = TO.register_cost(tw, Wdef, "nt", fuse=True)
    pairs = [(tuple(Wdef.c1), tuple(Wdef.c2))]
    starts = list(itertools.product(range(3), repeat=nq)) if opts.get("allpairs") == "1" \
        else L3.phys_codes(tw, n)
    for a in starts:
        for p in range(nq):
            for lv in range(3):
                if lv != a[p]:
                    b = tuple(a[:p]) + (lv,) + tuple(a[p + 1:])
                    if (a, b) not in pairs and not (opts.get("allpairs") == "1" and (b, a) in pairs):
                        pairs.append((a, b))
    tasks = []
    for c1, c2 in pairs:
        for co in ((0, 1), (1, 0)):
            for i in range(nbeam):
                tasks.append((c1, c2, co, 0.0 if i == 0 else 0.2, None if i == 0 else 500 + i, width, expand))
    pool = L2._Pool(int(opts.get("procs", 2)))
    t0 = time.time()
    res = [r for r in pool.map(_wbeam_task, tasks) if r is not None]
    pool.close()
    res.sort(key=lambda r: (r[0], r[1]))
    best = res[0]
    Wd = best[3]
    os.makedirs(SCR, exist_ok=True)
    with open(os.path.join(SCR, f"wbeam_{g}{opts.get('tag', '')}.pkl"), "wb") as f:
        pickle.dump(Wd, f)
    out = dict(grid=g, n_tasks=len(tasks), n_ok=len(res), width=width, expand=expand,
               default=dict(point=int(ref["point"]["sum"]), W=int(ref["W"]["sum"]), flags=int(ref["flags"]["sum"]),
                            c1=Wdef.c1, c2=Wdef.c2, W_steps=len(Wdef.steps)),
               best=dict(point=best[0], W=best[1], flags=best[2], plan=best[4], W_steps=len(Wd.steps),
                         flag_ctrls=Wd.info["flag_ctrls"], col_err=Wd.info["col_err"]),
               top=[dict(point=r[0], W=r[1], flags=r[2], plan=r[4]) for r in res[:25]],
               s=round(time.time() - t0, 1))
    put(f"wbeam_{g}{opts.get('tag', '')}.json", out)
    log(f"[wbeam] {g}: best point {best[0]} (W {best[1]}, flags {best[2]}) vs default {out['default']}; "
        f"{len(res)}/{len(tasks)} ok, {out['s']} s")


# ----------------------------------------------------------------------------- sections
def breakdown_section():
    g = opts.get("grid", "11")
    tw, n = setup(g)
    Wd = default_W(tw, g)
    rc = TO.register_cost(tw, Wd, "nt", fuse=True)
    k = 2 * (1 + 2 * n) + 2 * max(Wd.n_anc, 2 * n - 1)
    L2l = TW.make_layout(2, n, max(Wd.n_anc, 2 * n - 1))
    fw = [L2l.flag_wires(r)[1] for r in range(2)]
    pair = {}
    for nm, Pc in L3.x_pieces(tw, P, DT / 2, fw, Wd.alpha, L2l.k):
        pair[nm] = int(TW.census(Pc)["sum"])
    L1 = TW.make_layout(1, n, max(Wd.n_anc, 2 * n - 1))
    kin = int(TW.census(AY._kin(tw, P, DT, L1, "walk", KN.find_walk(tw.modes, n)))["sum"])
    out = dict(grid=g, L=tw.L, M=tw.M, points_per_step=2 * tw.L - 1, W_c1=Wd.c1, W_c2=Wd.c2,
               flag_ctrls=Wd.info.get("flag_ctrls"),
               per_register_point=int(rc["point"]["sum"]), W=int(rc["W"]["sum"]), flags=int(rc["flags"]["sum"]),
               W_steps=rc["W_steps"], pair_layers_per_pair=pair, kinetic_per_register=kin)
    steps = {}
    for N in map(int, opts.get("N", "2,3").split(",")):
        t0 = time.time()
        steps[N] = default_step(tw, g, N, Wd)
        log(f"[breakdown] {g} N={N}: step {steps[N]['sum']} ({time.time() - t0:.0f} s)")
    if 2 in steps and 3 in steps:
        b = (steps[3]["sum"] - 1.5 * steps[2]["sum"]) / 1.5
        a = (steps[2]["sum"] - b) / 2
        out["law"] = dict(a=a, b=b)
    out["steps"] = steps
    put(f"breakdown_{g}.json", out)
    log(f"[breakdown] {out}")


def pairs_section():
    g = opts.get("grid", "11")
    nj = int(opts.get("nj", 3))
    runs = int(opts.get("runs", 8))
    tw, n = setup(g)
    L2.CTX_set(tw=tw, n=n, s=None)
    pool = L2._Pool(int(opts.get("procs", 2)))
    S = NTSearch(tw, n, pool)
    out = []
    for i, (a, b) in enumerate(L3.special_pairs(tw, n)):
        t0 = time.time()
        try:
            Wsum, Wd, _ = S.best_W(a, b, int(opts.get("wseeds", 4)))
            Phi = S.start(Wd)
            _, _, sup, rows = S.sweep(Phi, runs, 1, 0, n_junctions=nj, log_every=10 ** 6)
            fc = L3.flag_ctrls_for(tw, Wd, n, sup)
            Ff = int(TW.census(flag_circ(Wd, fc, TW.make_layout(1, n, max(Wd.n_anc, 2 * n - 1)), 0))["sum"])
        except (RuntimeError, AssertionError, ValueError) as e:
            out.append(dict(i=i, c1=a, c2=b, failed=str(e)))
            log(f"[pairs] {i} failed: {e}")
            continue
        js = [x["teq"] for x in rows]
        r = dict(i=i, c1=a, c2=b, W=Wsum, flags=Ff, flag_ctrls=fc, junctions=js,
                 score=float(np.mean(js)) + 2 * Ff, s=round(time.time() - t0, 1))
        out.append(r)
        log(f"[pairs] {r}")
        put(f"pairs_{g}.json", dict(nj=nj, runs=runs, rows=out))
    pool.close()


def sweep_section():
    g = opts.get("grid", "11")
    pi = resolve_pair(g)
    runs = int(opts.get("runs", 16))
    tw, n = setup(g)
    L2.CTX_set(tw=tw, n=n, s=None)
    pool = L2._Pool(int(opts.get("procs", 2)))
    S = NTSearch(tw, n, pool)
    a, b = L3.special_pairs(tw, n)[pi]
    t0 = time.time()
    Wsum, Wd, Wplan = S.best_W(a, b, int(opts.get("wseeds", 16)))
    log(f"[sweep] grid {g} pair {pi} {a} {b}: W' {Wsum} SUM ({len(Wd.steps)} steps)")
    Phi = S.start(Wd)
    Js, betas, sup, rows = S.sweep(Phi, runs, 1, 0)
    fc = L3.flag_ctrls_for(tw, Wd, n, sup)
    Wd.info["flag_ctrls"] = fc
    pool.close()
    Lr = TW.make_layout(1, n, max(Wd.n_anc, 2 * n - 1))
    Ff = int(TW.census(flag_circ(Wd, fc, Lr, 0))["sum"])
    Wdef = default_W(tw, g)
    rc = TO.register_cost(tw, Wdef, "nt", fuse=True)
    blk = Circuit(Lr.k)
    Wr = reg_W_nt(Wdef, TW.make_layout(1, n, max(Wdef.n_anc, 2 * n - 1)), 0, 2 * n)
    blk = Circuit(Wr.k).extend(Wr).extend(TW._T_layer(tw, TW.make_layout(1, n, max(Wdef.n_anc, 2 * n - 1)), -1)) \
        .extend(Wr.inverse())
    block = int(TW.census(TW.merge_1q(TO.fuse_sums(blk)))["sum"])
    out = dict(grid=g, pair=pi, c1=a, c2=b, L=tw.L, M=tw.M, runs=runs, W_sum=Wsum, W_steps=len(Wd.steps),
               flag_ctrls=fc, flags=Ff, mean_junction=float(np.mean([r["teq"] for r in rows])),
               junction_steps=[r["steps"] for r in rows], junction_sum=[r["teq"] for r in rows],
               default=dict(W=int(rc["W"]["sum"]), flags=int(rc["flags"]["sum"]),
                            point=int(rc["point"]["sum"]), block_W_Tdag_Wdag=block),
               s=round(time.time() - t0, 1))
    put(f"sweep_{g}_p{pi}.json", out)
    os.makedirs(SCR, exist_ok=True)
    with open(os.path.join(SCR, f"junctions_{g}_p{pi}.pkl"), "wb") as f:
        pickle.dump(dict(Js=Js, betas=betas, supports=sup, flag_ctrls=fc, Wd=Wd), f)
    log(f"[sweep] {g} p{pi}: junction mean {out['mean_junction']:.1f} SUM, flags {Ff}; default block "
        f"{block}, flags {out['default']['flags']}; {out['s']} s")


def load_J(g, pi):
    with open(os.path.join(SCR, f"junctions_{g}_p{pi}.pkl"), "rb") as f:
        J = pickle.load(f)
    return J, J["Wd"]


def step_section():
    g = opts.get("grid", "11")
    pi = resolve_pair(g)
    tw, n = setup(g)
    J, Wd = load_J(g, pi)
    for N in map(int, opts.get("N", "2,3").split(",")):
        t0 = time.time()
        L = layout_nt(N, n, Wd, J)
        body = shared_body_nt(tw, P, DT, N, Wd, J, L)
        C = AY._kin(tw, P, DT, L, "walk", KN.find_walk(tw.modes, n)).extend(body)
        new = TW.census(TW.merge_1q(C))
        ref = default_step(tw, g, N)
        r = dict(grid=g, pair=pi, N=N, shared={q: int(new[q]) for q in KEYS}, default=ref,
                 qutrits_shared=int(L.k), s=round(time.time() - t0, 1))
        put(f"step_{g}_p{pi}_N{N}.json", r)
        log(f"[step] {g} N={N}: NT SUM shared {r['shared']['sum']} default {ref['sum']} "
            f"ratio {r['shared']['sum'] / ref['sum']:.3f}; depth2 {r['shared']['depth2']} / {ref['depth2']}")


class _JAsm(AY.Assembly):
    def _body(self):
        return self.info["shared_body"]


def verify_section():
    g = opts.get("grid", "11")
    pi = resolve_pair(g)
    tw, n = setup(g)
    J, Wd = load_J(g, pi)
    M = tw.modes
    dt = 0.2
    n_sp = 3 * tw.M
    for N in map(int, opts.get("N", "2").split(",")):
        t0 = time.time()
        asm = AY.build_assembly(M, P, N, dt, order=2, mode="nt", tw=tw, Wd=Wd, fuse=True)
        L = layout_nt(N, n, Wd, J)
        if L.k != asm.k:
            asm.layout = L
            fin, fout = AY.frame_circuits(tw, P, L)
            walk = KN.find_walk(tw.modes, n)
            asm.frame_in, asm.frame_out = fin, fout
            asm.kin_full = AY._kin(tw, P, dt, L, "walk", walk)
            asm.kin_half = AY._kin(tw, P, dt / 2, L, "walk", walk)
        asm.info["shared_body"] = shared_body_nt(tw, P, dt, N, Wd, J, asm.layout)
        asm.__class__ = _JAsm
        kind = opts.get("cols")
        if kind is None:                    # default for new runs: randomized probe check
            pr = probe_check(asm, tw, N, dt)
            r = dict(grid=g, pair=pi, N=N, dt=dt, **pr, qutrits=int(asm.k), s=round(time.time() - t0, 1))
            put(f"verify_{g}_p{pi}_N{N}_{pr['columns']}.json", r)
            log(f"[verify] {r}")
            continue
        dim = n_sp ** N
        if kind == "all":
            cols = np.arange(dim)
        else:   # every sorted antisymmetric basis state (Slater determinant of basis orbitals)
            cols = None
        errs, leaks, asym = {1: 0.0, 2: 0.0}, {1: 0.0, 2: 0.0}, {1: 0.0, 2: 0.0}
        chunk = int(opts.get("chunk", 400))
        if cols is not None:
            batches = [cols[i:i + chunk] for i in range(0, len(cols), chunk)]
        else:
            orbs = list(itertools.combinations(range(n_sp), N))
            batches = [orbs[i:i + chunk] for i in range(0, len(orbs), chunk)]
        ncol = 0
        for bt in batches:
            if cols is not None:
                psi0 = np.zeros((dim, len(bt)), complex)
                psi0[bt, np.arange(len(bt))] = 1.0
            else:
                psi0 = np.stack([AY.slater_state(o, n_sp) for o in bt], 1)
            res = AY.run_evolution(asm, 2, psi0=psi0)
            refs = ref_steps(M, N, psi0, dt, tw)
            for j in (1, 2):
                errs[j] = max(errs[j], float(np.abs(res["states"][j] - refs[j]).max()))
                leaks[j] = max(leaks[j], float(np.max(res["leak"][j])))
            ncol += len(bt)
        r = dict(grid=g, pair=pi, N=N, dt=dt, columns=kind, n_columns=ncol, max_err=errs, register_leak=leaks,
                 qutrits=int(asm.k), s=round(time.time() - t0, 1))
        put(f"verify_{g}_p{pi}_N{N}_{kind}.json", r)
        log(f"[verify] {r}")


def ref_steps(M, N, psi0, dt, tw, n_steps=2):
    """Classical collective product (order 2, kg) after j = 1 .. n_steps steps of dt:
    {j: state}.  One _Collective, each step continued from the previous one: the
    same factor sequence as EV.trotter_evolve_collective(M, P, N, psi0, dt * j, j, 2)
    (an order-2 step ends on the kinetic factor, frame = identity), so bit-identical
    to it, without rebuilding the factor list and re-running the first steps."""
    C = EV._Collective(M, P, N, tw, None, True, "kg")
    out, v = {}, psi0
    for j in range(1, n_steps + 1):
        v = C.run(v, dt, 1, 2)
        out[j] = v
    return out


def probe_check(asm, tw, N, dt):
    """Randomized assembled-circuit check (default for new verify / wverify runs):
    --probes=k (default 8) complex Gaussian probe vectors on the product space
    (--space=all, default) or the antisymmetric space (--space=anti), --seed (0);
    circuit vs classical product after 1 and 2 steps, statistics of
    qnu.assembly.probe_stats (frob_est estimates the Frobenius norm of the
    difference, an upper bound on every column error of the full check; see there)."""
    k = int(opts.get("probes", 8))
    space = opts.get("space", "all")
    n_sp = 3 * tw.M
    dim = n_sp ** N
    dim_sub = dim if space == "all" else math.comb(n_sp, N)
    psi0 = AY.probe_vectors(dim, k, seed=int(opts.get("seed", 0)),
                            antisym=None if space == "all" else (n_sp, N))
    res = AY.run_evolution(asm, 2, psi0=psi0)
    refs = ref_steps(tw.modes, N, psi0, dt, tw)
    st = {j: AY.probe_stats(res["states"][j], refs[j], psi0, dim_sub) for j in (1, 2)}
    tag = f"probes{k}" + ("" if space == "all" else "_anti")
    return dict(columns=tag, n_probes=k, space=space, dim_space=dim_sub,
                frob_est={j: s["frob_est"] for j, s in st.items()},
                max_rel={j: s["max_rel"] for j, s in st.items()},
                max_abs={j: s["max_abs"] for j, s in st.items()},
                register_leak={j: float(np.max(res["leak"][j])) for j in (1, 2)})


# ----------------------------------------------------------------------------- the NT beam W in the step
def beam_W_of(g, tw):
    """The best W of parts/wbeam_<grid><tag>.json, rebuilt with qnu.ntbeam.build_W_beam
    (asserted to reproduce the recorded point SUM)."""
    from qnu import ntbeam as NB
    tag = opts.get("wtag", "")
    d = get(f"wbeam_{g}{tag}.json")
    c1, c2, co, noise, sd = d["best"]["plan"]
    kw = dict(c1=tuple(c1), c2=tuple(c2), col_order=tuple(co), width=d["width"], expand=d["expand"],
              noise=noise, seed=sd, reflect=opts.get("reflect", "1") == "1")
    Wd = NB.build_W_beam(tw, **kw)
    assert Wd.info["point_sum"] == d["best"]["point"], (Wd.info["point_sum"], d["best"])
    return Wd, kw


def compare_asm(asm, tw, N, kind, chunk, dt):
    M = tw.modes
    n_sp = 3 * tw.M
    dim = n_sp ** N
    stride = int(opts.get("stride", 1))     # every stride-th column / state only (large grids)
    if kind == "all":
        cols = np.arange(dim)[::stride]
        batches = [cols[i:i + chunk] for i in range(0, len(cols), chunk)]
    else:
        orbs = list(itertools.combinations(range(n_sp), N))[::stride]
        batches = [orbs[i:i + chunk] for i in range(0, len(orbs), chunk)]
    errs, leaks, ncol = {1: 0.0, 2: 0.0}, {1: 0.0, 2: 0.0}, 0
    for bt in batches:
        if kind == "all":
            psi0 = np.zeros((dim, len(bt)), complex)
            psi0[bt, np.arange(len(bt))] = 1.0
        else:
            psi0 = np.stack([AY.slater_state(o, n_sp) for o in bt], 1)
        res = AY.run_evolution(asm, 2, psi0=psi0)
        refs = ref_steps(M, N, psi0, dt, tw)
        for j in (1, 2):
            errs[j] = max(errs[j], float(np.abs(res["states"][j] - refs[j]).max()))
            leaks[j] = max(leaks[j], float(np.max(res["leak"][j])))
        ncol += len(bt)
    return errs, leaks, ncol


def wstep_section():
    g = opts.get("grid", "11")
    tw, n = setup(g)
    Wd, kw = beam_W_of(g, tw)
    rows = {}
    for N in map(int, opts.get("N", "2,3").split(",")):
        t0 = time.time()
        rows[N] = dict(beam=default_step(tw, g, N, Wd), default=default_step(tw, g, N), s=round(time.time() - t0, 1))
        log(f"[wstep] {g} N={N}: NT SUM beam W {rows[N]['beam']['sum']} default {rows[N]['default']['sum']}")
    out = dict(grid=g, W=dict(kw, c1=list(kw["c1"]), c2=list(kw["c2"]), col_order=list(kw["col_order"])),
               W_steps=len(Wd.steps), flag_ctrls=Wd.info["flag_ctrls"], point=Wd.info["point_sum"], rows=rows)
    if 2 in rows and 3 in rows:
        for key in ("beam", "default"):
            s2, s3 = rows[2][key]["sum"], rows[3][key]["sum"]
            b = (s3 - 1.5 * s2) / 1.5
            out[f"law_{key}"] = dict(a=(s2 - b) / 2, b=b)
            if 4 in rows:
                assert abs(4 * out[f"law_{key}"]["a"] + 6 * b - rows[4][key]["sum"]) < 1e-6, key
    put(f"wstep_{g}{opts.get('wtag', '')}.json", out)
    log(f"[wstep] {out.get('law_beam')} vs {out.get('law_default')}")


def wverify_section():
    """The assembled NT circuit with the beam W (fused) vs the classical collective product
    (two order-2 steps, dt 0.2), every physical product column (--cols=all) or every
    antisymmetric basis state (--cols=anti); plus one point vs the exact group exponentials.
    Without --cols: the randomized probe check (probe_check: --probes=k, --space=all|anti)."""
    g = opts.get("grid", "11")
    tw, n = setup(g)
    Wd, kw = beam_W_of(g, tw)
    out = {}
    kind = opts.get("cols")
    for N in map(int, opts.get("N", "2").split(",")):
        t0 = time.time()
        if opts.get("point", "1") == "1":
            vp = TO.verify_point_opt(tw, P, 0.9, N, "nt", Wd=Wd, all_inputs=(N == 2), seed=N)
            out[f"point_N{N}"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                  for k, v in vp.items() if not isinstance(v, np.ndarray)}
            log(f"[wverify] point N={N}: {out[f'point_N{N}']}")
        dt = 0.2
        asm = AY.build_assembly(tw.modes, P, N, dt, order=2, mode="nt", tw=tw, Wd=Wd, fuse=True)
        if kind is None:
            pr = probe_check(asm, tw, N, dt)
            out[f"asm_N{N}"] = dict(**pr, qutrits=int(asm.k), s=round(time.time() - t0, 1))
            tag = pr["columns"]
        else:
            errs, leaks, ncol = compare_asm(asm, tw, N, kind, int(opts.get("chunk", 400)), dt)
            out[f"asm_N{N}"] = dict(columns=kind, stride=int(opts.get("stride", 1)), n_columns=ncol, max_err=errs,
                                    register_leak=leaks, qutrits=int(asm.k), s=round(time.time() - t0, 1))
            tag = kind
        log(f"[wverify] asm N={N}: {out[f'asm_N{N}']}")
        put(f"wverify_{g}{opts.get('wtag', '')}_{tag}_N{opts.get('N', '2')}.json", out)


# ----------------------------------------------------------------------------- totals
DER = None


def derived():
    global DER
    if DER is None:
        DER = json.load(open(os.path.join(AN, "l3cd", "derived.json")))
    return DER


A_DEFAULT = {"11": (6503, 501), "20": (33563, 1185), "28": (84892, 1887)}   # l3cd per_step_NT / l3e7c laws


def b_step_nt(g, N):
    """(B) NT SUM per order-2 step as analysis/l3cd/derived.py (C10h): (a + C10h change) P(N) + b N,
    P(N) = 2 C(N,2) - floor(N/2)."""
    D = derived()["per_step_NT"]
    a, b = D["B_law_C10g_aP_bN"][g]
    return (a + D["c10h_change_per_pair_term"][g]) * (2 * math.comb(N, 2) - N // 2) + b * N


def a_step(lw, N):
    return lw["a"] * N + lw["b"] * math.comb(N, 2)


def totals_section():
    """NT totals to t = 6 at l3cd's conventions: (A) = n_steps_Kmax (l3cd) x per-step law + prep
    (l3cd); (B) = analysis/l3cd/derived.json NT_totals_C10h (11, 20) / A28 compare (28; C10h
    did not change the 28-mode pair term)."""
    L3CD = json.load(open(os.path.join(AN, "l3cd", "l3cd.json")))
    D = derived()
    rows_in = {(r["case"], r["N"], r["eps"]): r for r in L3CD["rows"]}
    for r in L3CD["A28"]["rows"]:
        rows_in[(r["case"], r["N"], r["eps"])] = r
    Btot = {(r["case"], r["N"], r["eps"]): r["nt_sum_C10h"] for r in D["NT_totals_C10h"]["rows"] if r["K"] == "Kmax"}
    for c in L3CD["A28"]["compare"]:
        Btot[("(B) 28", c["N"], c["eps"])] = c["nt_B28"]
    for g in ("11", "20", "28"):      # the default laws and the (B) step reproduce derived.json
        for r in D["per_step_NT"][g]["rows"]:
            assert abs(a_step(dict(a=A_DEFAULT[g][0], b=A_DEFAULT[g][1]), r["N"]) - r.get("A_C6cW", r["A"])) < 1e-6, (g, r["N"])   # derived "A" is the beam W since adoption
            assert abs(b_step_nt(g, r["N"]) - r["B"]) < 1e-6, (g, r["N"])
    laws = {}
    for g in ("11", "20", "28"):
        f = os.path.join(PARTS, f"wstep_{g}.json")
        if not os.path.exists(f):
            continue
        w = get(f"wstep_{g}.json")
        dflt = dict(a=float(A_DEFAULT[g][0]), b=float(A_DEFAULT[g][1]))
        if "law_beam" in w:
            assert w["law_default"] == dflt, (g, w["law_default"])
            beam = w["law_beam"]
        else:       # N = 2 only: the beam W changes per-register pieces only (b unchanged, checked on 11, 20)
            r2 = w["rows"]["2"]
            assert r2["default"]["sum"] == a_step(dflt, 2), g
            beam = dict(a=dflt["a"] - (r2["default"]["sum"] - r2["beam"]["sum"]) / 2, b=dflt["b"])
        laws[g] = dict(default=dflt, beam=beam, point=w["point"], W=w["W"],
                       law_source="N = 2, 3 (4 checked)" if "law_beam" in w else "N = 2, b unchanged")
    out = dict(laws=laws, rows=[], note="NT SUM to t = 6: n_steps_Kmax (l3cd) x per-step law + prep SUM (l3cd); "
               "(B): analysis/l3cd/derived.json NT_totals_C10h (C10h pair terms), A28 compare for 28 modes")
    for g, lw in laws.items():
        case = f"(A) {g}"
        bcase = f"(B) {g}" + (" walk" if g == "11" else "")
        for (cs, N, eps), r in sorted(rows_in.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
            if cs != case:
                continue
            n2 = r["n_steps_Kmax"]
            step_old, step_new = a_step(lw["default"], N), a_step(lw["beam"], N)
            r = dict(r, **r.get("A_NT_C6cW", {}))   # C6c-W NT (l3cd headline NT (A) is this beam W since adoption)
            prep = r["nt_sum_Kmax"] - n2 * step_old
            assert 0 <= prep < 0.01 * r["nt_sum_Kmax"], (g, N, prep)
            Bnt = Btot.get((bcase, N, eps))
            row = dict(grid=g, N=N, eps=eps, n_steps=n2, step_old=step_old, step_new=step_new,
                       step_ratio=step_new / step_old, total_old=r["nt_sum_Kmax"], total_new=n2 * step_new + prep,
                       prep=prep, B_total=Bnt, B_step=b_step_nt(g, N))
            row["ratio"] = row["total_new"] / row["total_old"]
            if Bnt:
                row["A_over_B_old"] = row["total_old"] / Bnt
                row["A_over_B_new"] = row["total_new"] / Bnt
            out["rows"].append(row)
        for key in ("default", "beam"):     # per-step NT crossing with (B), integer N
            first = next((N for N in range(2, 5000) if a_step(lw[key], N) < b_step_nt(g, N)), None)
            out.setdefault("per_step_crossing", {})[f"{g} {key}"] = first
        assert out["per_step_crossing"][f"{g} default"] == D["per_step_NT"][g].get("first_N_A_below_B_C6cW", D["per_step_NT"][g]["first_N_A_below_B"]), g
    tc = {}
    for g in laws:
        for eps in (1e-2, 1e-3):
            rr = sorted((r for r in out["rows"] if r["grid"] == g and r["eps"] == eps and r.get("A_over_B_old")),
                        key=lambda r: r["N"])
            for key in ("old", "new"):
                tc[f"{g} eps{eps:.0e} {key}"] = next((r["N"] for r in rr if r[f"A_over_B_{key}"] < 1), None)
                k = next((i for i, r in enumerate(rr) if r[f"A_over_B_{key}"] < 1), None)
                if k:       # log-log interpolation of A/B between the bracketing l3 grid points
                    (n0, y0), (n1, y1) = [(rr[i]["N"], rr[i][f"A_over_B_{key}"]) for i in (k - 1, k)]
                    x = math.log(n0) + (math.log(n1) - math.log(n0)) * math.log(y0) / (math.log(y0) - math.log(y1))
                    tc[f"{g} eps{eps:.0e} {key} interp"] = round(math.exp(x), 1)
    out["total_crossing_first_N_on_l3_grid"] = tc
    with open(os.path.join(HERE, "nta.json"), "w") as f:
        json.dump(out, f, indent=1)
    for r in out["rows"]:
        if r["N"] in (4, 8, 32):
            log(f"{r['grid']:>2} N={r['N']:2d} eps={r['eps']:.0e}: step {r['step_old']:.0f} -> {r['step_new']:.0f}; "
                f"total {r['total_old']:.3e} -> {r['total_new']:.3e} (x{r['ratio']:.3f}); (B) {r['B_total'] or 0:.3e}; "
                f"A/B {r.get('A_over_B_old', 0):.2f} -> {r.get('A_over_B_new', 0):.2f}")
    log("per-step crossing", out["per_step_crossing"])
    log("total crossing (first N of the l3 grid with (A) < (B))", tc)


if __name__ == "__main__":
    sec = args[0] if args else "breakdown"
    globals()[f"{sec}_section"]()
