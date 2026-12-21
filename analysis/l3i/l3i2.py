"""L3i2: a better search for the shared-W junctions of analysis/l3i (FT, (A) step).

l3i built every junction G_k (the Givens elimination of v_i = Phi_k T^{k+1} E_i to
|c_i>, confined to the physical codes) as the best of the deterministic greedy and
8 seeded runs (3 on 28 modes), one junction at a time.  Its greedy key is
(control cost) / (amplitudes removed), with no per-step term, while the FT price
of a junction is almost all per step (two non-diagonal gates).  Here, per junction:
  * a beam search over the elimination (`beam_synth`, same moves as
    qnu.twirl_opt.synth_isometry_fused with confine = keep = the physical codes):
    key = (STEP_K + control cost) / (amplitudes removed); states ranked by
    accumulated cost + STEP_K x (amplitudes left) / 2; `beams` runs of width
    `width`, `expand` moves per state, both column orders, deterministic and
    noisy (`bnoise`); every finished state is priced and the cheapest kept;
  * more greedy runs: both column orders, the deterministic greedy and `runs`
    seeded runs at noise 0.1 / 0.3 / 0.6;
  * optional one-junction lookahead (`look` > 1): the `look` cheapest distinct
    candidates each fix a different frame Phi_{k+1} (the frame columns X does not
    see differ); `lruns` probe runs of the next junction each; the least
    teq_k + min probe teq_{k+1} is taken.  It did not help on 11 modes and is off;
  * the confined W' is the best of `wseeds` seeded greedy runs (both column orders);
  * the special pair is re-screened over every physical pair (`pairs`, first
    `nj` junctions with the same search); --pair=auto takes the cheapest.
The price is l3i's teq (Clifford+D measured, delta 1e-10, model census).

Sections (run from the qnu-circuits root; parallel over `--procs` processes, default 2):
  pairs  --grid=28 --nj=2 --runs=2 --beams=2 --width=16 --expand=4   -> parts/pairs2_<grid>.json
  sweep  --grid=28 --pair=auto --runs=8 --beams=4 --width=40 --expand=6 --wseeds=16
                                     -> parts/sweep2_<grid>_conf<i>.json (+ scratch pickle)
  step   --grid=28 --pair=auto --N=2,3   -> parts/step2_<grid>_conf<i>_N<N>.json
  verify --grid=28 --pair=auto --N=2     -> parts/verify2_<grid>_conf<i>_N<N>.json
  totals --use='{"11": "conf<i>", ...}'  -> l3i2.json and l3i2_totals.out (l3i_totals
                                            logic; l3cd is read, not changed)
"""
import copy
import glob
import importlib.util
import itertools
import json
import math
import multiprocessing as mp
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
spec = importlib.util.spec_from_file_location("l3i", os.path.join(HERE, "l3i.py"))
L3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L3)
sys.argv = _argv
TO, TW, SP, AY, EV, KN = L3.TO, L3.TW, L3.SP, L3.AY, L3.EV, L3.KN
teq, KEYS, P, DT = L3.teq, L3.KEYS, L3.P, L3.DT

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
NOISES = (0.1, 0.3, 0.6)
OLD_W = {"11": "conf7", "20": "conf8", "28": "conf1"}     # the l3i choice per grid
log = L3.log
CTX = {}


def put(name, obj):
    os.makedirs(PARTS, exist_ok=True)
    with open(os.path.join(PARTS, name), "w") as f:
        json.dump(obj, f, indent=1, default=float)


def run_plan(runs, base, beams=0, width=8, expand=4):
    """(col_order, noise, seed, beam width) for the deterministic greedy (both orders),
    `runs` seeded greedy runs and `beams` beam runs (half deterministic-key, half noisy)."""
    plan = [((0, 1), 0.0, None, 0), ((1, 0), 0.0, None, 0)]
    for i in range(runs):
        plan.append(((0, 1) if i % 2 == 0 else (1, 0), NOISES[(i // 2) % 3], base + i, 0))
    for i in range(beams):
        plan.append(((0, 1) if i % 2 == 0 else (1, 0), 0.0 if i < 2 else float(opts.get("bnoise", 0.2)),
                     base + 9000 + i, (width, expand)))
    return plan


# ----------------------------------------------------------------------------- beam elimination
STEP_K = 880.0   # per-step term of the beam key, in the ctrl-cost (T) units: ~ 2 non-diagonal gates x 3 reflections x T_REF


def _cands(vecs, j, cj, starts, finished, keep_set, conf_set, prev, nq, allc, rng, noise):
    """Candidate elimination steps of column j: the enumeration of
    qnu.twirl_opt.synth_isometry_fused (mode 'ft', reflection steps), with a
    per-step constant STEP_K added to the cost (the FT price is ~ per step)."""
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
                tb = SP._apply_ladder(b, lad, p)
                pattern = list(ta)
                img = {c: SP._apply_ladder(c, lad, p) for c in occ_all | {cj}}
                for S in ((ta[p], tb[p]), (0, 1, 2)):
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
                    cost = STEP_K + SP._ctrl_cost(len(ch), "ft", "phase") + \
                        0.25 * (TO._lad_trans(prev, (p, lad)) + len(lad))
                    key0 = cost / red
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


def beam_synth(cols, nq, conf, col_order, width=8, expand=4, rng=None, noise=0.0):
    """Beam search over the Givens elimination of synth_isometry_fused (FT,
    keep = confine = conf).  States are ranked by the accumulated cost plus
    STEP_K x (amplitudes left) / 2.  Returns a list of elimination step lists
    (time order of the elimination, as steps_out there), best first."""
    starts = [tuple(int(x) for x in c) for c, _ in cols]
    allc = list(itertools.product(range(3), repeat=nq))
    conf_set = {tuple(int(x) for x in c) for c in conf}
    order = list(col_order)

    def left(vecs, oi):
        return sum(int(np.sum(np.abs(vecs[j]) > TW._TOL)) - 1 for j in order[oi:])

    vecs0 = [np.asarray(v, dtype=complex).copy() for _, v in cols]
    beam = [(0.0, vecs0, [], None, 0)]   # (g, vecs, steps, prev, index into order)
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
                    children.append((g + STEP_K * left(vecs, oi + 1) / 2, g, vecs, steps, prev, oi + 1))
                continue
            cs = _cands(vecs, j, cj, starts, order[:oi], conf_set, conf_set, prev, nq, allc, rng, noise)
            seen = 0
            for cand in cs:
                if seen >= expand:
                    break
                r = _apply(vecs, j, cand, nq)
                if r is None:
                    continue
                nv, st = r
                seen += 1
                g2 = g + cand[1]
                children.append((g2 + STEP_K * left(nv, oi) / 2, g2, nv, steps + [st], (cand[3], cand[4]), oi))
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
        ok = all(abs(abs(vecs[j][TW._code_index(starts[j])]) - 1) < 1e-9 for j in order)
        if ok:
            out.append(steps)
    return out


def _one(task):
    """One elimination run of a junction (worker).  Returns (teq, census, G, plan) or None."""
    v, keep, conf, (co, noise, sd, beam) = task
    n = CTX["n"]
    nq = 2 * n
    s = CTX["s"]
    rng = None if sd is None else np.random.default_rng(sd)
    if beam:
        sols = beam_synth([(s[0], v[:, 0]), (s[1], v[:, 1])], nq, conf, co, beam[0], beam[1], rng, noise)
        best = None
        for steps_out in sols:
            wst = [st.inverse() for st in reversed(steps_out)]
            G = [st.inverse() for st in reversed(wst)]
            c = L3.reg_census(G, n, L3.n_anc_of(G))
            if best is None or teq(c) < best[0]:
                best = (teq(c), {q: int(c[q]) for q in KEYS}, G, (co, noise, sd, beam))
        return best
    try:
        wst, _ = TO.synth_isometry_fused([(s[0], v[:, 0]), (s[1], v[:, 1])], nq, "ft", keep=keep,
                                         confine=conf, col_order=list(co), rng=rng, noise=noise)
    except RuntimeError:
        return None
    G = [st.inverse() for st in reversed(wst)]
    c = L3.reg_census(G, n, L3.n_anc_of(G))
    return teq(c), {q: int(c[q]) for q in KEYS}, G, (co, noise, sd, 0)


def _oneW(task):
    a, b, co, sd = task
    try:
        Wd = L3.conf_W(CTX["tw"], CTX["n"], a, b, seed=sd, col_order=co)
    except (RuntimeError, AssertionError):
        return None
    c = L3.reg_census(Wd.steps, CTX["n"], Wd.n_anc)
    return teq(c), Wd, (co, sd)


class Search:
    def __init__(self, tw, n, pool):
        self.tw, self.n, self.pool = tw, n, pool
        self.nq = 2 * n
        self.allc = list(itertools.product(range(3), repeat=self.nq))
        self.ci = [TW._code_index(SP.z1_code(z, n)) for z in tw.modes]
        self.E = np.stack([tw.chat, tw.shat], 1).astype(complex)

    def best_W(self, a, b, wseeds):
        tasks = [(a, b, co, None) for co in ((0, 1), (1, 0))]
        tasks += [(a, b, (0, 1) if i % 2 == 0 else (1, 0), 77 + i) for i in range(wseeds)]
        res = [r for r in self.pool.map(_oneW, tasks) if r is not None]
        res.sort(key=lambda r: r[0])
        return res[0]

    def start(self, Wd):
        CTX_set(s=[tuple(Wd.c1), tuple(Wd.c2)])
        self.s = [tuple(Wd.c1), tuple(Wd.c2)]
        self.sidx = [TW._code_index(x) for x in self.s]
        Phi = TO.W_matrix(Wd, self.nq).conj().T[:, self.ci]
        sup0 = sorted(int(i) for i in np.nonzero(np.abs(Phi).sum(1) > 1e-11)[0])
        self.conf = [self.allc[i] for i in sup0]
        return Phi

    def v_of(self, Phi, k):
        return Phi @ (self.tw.T(k + 1)[:, None] * self.E)

    def beta_of(self, Phi, k):
        v = Phi @ (self.tw.T(k)[:, None] * self.E)
        off = np.abs(v).copy()
        off[self.sidx[0], 0] = off[self.sidx[1], 1] = 0
        if off.max() > 1e-9:
            raise RuntimeError(f"frame {k}: X columns not on the special codes ({off.max():.1e})")
        return [-float(np.angle(v[self.sidx[i], i])) for i in range(2)]

    def advance(self, Phi, G):
        cols = [Phi[:, j].copy() for j in range(Phi.shape[1])]
        for st in G:
            cols = TW._track(cols, st, self.nq)
        Phi = np.stack(cols, 1)
        unit = float(np.abs(Phi.conj().T @ Phi - np.eye(Phi.shape[1])).max())
        if unit > 1e-10:
            raise RuntimeError("frame lost unitarity")
        sup = sorted(int(i) for i in np.nonzero(np.abs(Phi).sum(1) > 1e-11)[0])
        if [self.allc[i] for i in sup] != self.conf:
            raise RuntimeError("frame support left the physical codes")
        return Phi

    def candidates(self, Phi, k, runs, base):
        v = self.v_of(Phi, k)
        plan = run_plan(runs, base, int(opts.get("beams", 0)), int(opts.get("width", 8)), int(opts.get("expand", 4)))
        plan = [pl for pl in plan if pl[3]] + [pl for pl in plan if not pl[3]]     # heavy beam runs first
        tasks = [(v, self.conf, self.conf, pl) for pl in plan]
        res = [r for r in self.pool.map(_one, tasks) if r is not None]
        if not res:
            raise RuntimeError(f"junction {k}: no synthesis")
        res.sort(key=lambda r: r[0])
        return res

    def sweep(self, Phi, runs, look, lruns, n_junctions=None, log_every=5):
        nj = self.tw.L - 1 if n_junctions is None else n_junctions
        betas = [self.beta_of(Phi, 0)]
        Js, rows = [], []
        for k in range(nj):
            res = self.candidates(Phi, k, runs, 100000 * k)
            # distinct candidates by price
            dist, seen = [], set()
            for r in res:
                key = round(r[0], 3)
                if key not in seen:
                    seen.add(key)
                    dist.append(r)
            pick, probe = dist[0], None
            if look > 1 and k + 1 < self.tw.L - 1:
                scored = []
                for r in dist[:look]:
                    Phn = self.advance(Phi, r[2])
                    nxt = self.candidates(Phn, k + 1, lruns, 100000 * (k + 1) + 50000)[0][0]
                    scored.append((r[0] + nxt, r, nxt))
                scored.sort(key=lambda x: x[0])
                pick, probe = scored[0][1], [round(x[2]) for x in scored]
            key, c, G, plan = pick
            Phi = self.advance(Phi, G)
            betas.append(self.beta_of(Phi, k + 1))
            Js.append(G)
            rows.append(dict(k=k, steps=len(G), plan=[list(plan[0]), plan[1], plan[2], plan[3]], n_anc=L3.n_anc_of(G),
                             teq=key, best_any=res[0][0], n_runs=len(res), probe=probe,
                             rank=dist.index(pick), **c))
            if k % log_every == 0:
                log(f"   junction {k}: {len(G)} steps, teq {key:.0f} (min any {res[0][0]:.0f}, "
                    f"median {res[len(res) // 2][0]:.0f}), probe {probe}")
        sup = [sorted(TW._code_index(c) for c in self.conf)]
        return Js, betas, sup, rows


def CTX_set(**kw):
    CTX.update(kw)


def pmap_pool(procs):
    return mp.get_context("fork").Pool(procs)


class _Pool:
    """Pool whose workers see the current CTX (re-forked when CTX['s'] changes)."""

    def __init__(self, procs):
        self.procs, self.p, self.tag = procs, None, None

    def map(self, f, tasks):
        tag = (CTX.get("s") and tuple(CTX["s"]))
        if self.p is None or tag != self.tag:
            if self.p is not None:
                self.p.close()
                self.p.join()
            self.p = pmap_pool(self.procs)
            self.tag = tag
        return self.p.map(f, tasks, chunksize=1)

    def close(self):
        if self.p is not None:
            self.p.close()
            self.p.join()


def resolve_pair(g):
    """--pair=<i>, or --pair=auto: the cheapest pair of parts/pairs2_<grid>.json."""
    if opts.get("pair", "auto") != "auto":
        return int(opts["pair"])
    rows = [r for r in json.load(open(os.path.join(PARTS, f"pairs2_{g}.json")))["rows"] if "failed" not in r]
    return min(rows, key=lambda r: r["mean_teq"])["i"]


def grid_setup(g):
    tw = TW.build_twirl(L3.grid.modes(*L3.GRIDS[g]))
    n = L3.grid.n_trits_needed(tw.modes)
    return tw, n


# ----------------------------------------------------------------------------- pairs
def pairs_section():
    g = opts.get("grid", "28")
    nj = int(opts.get("nj", 4))
    runs = int(opts.get("runs", 12))
    tw, n = grid_setup(g)
    CTX_set(tw=tw, n=n, s=None)
    pool = _Pool(int(opts.get("procs", 2)))
    S = Search(tw, n, pool)
    out = []
    only = None if "only" not in opts else [int(x) for x in opts["only"].split(",")]
    for i, (a, b) in enumerate(L3.special_pairs(tw, n)):
        if only is not None and i not in only:
            continue
        t0 = time.time()
        try:
            Wd = L3.conf_W(tw, n, a, b)
            Phi = S.start(Wd)
            _, _, _, rows = S.sweep(Phi, runs, 1, 0, n_junctions=nj, log_every=10 ** 6)
        except (RuntimeError, AssertionError, ValueError) as e:
            out.append(dict(i=i, c1=a, c2=b, failed=str(e)))
            log(f"[pairs2] {i} failed: {e}")
            continue
        r = dict(i=i, c1=a, c2=b, mean_teq=float(np.mean([x["teq"] for x in rows])),
                 teqs=[round(x["teq"]) for x in rows], s=round(time.time() - t0, 1))
        out.append(r)
        log(f"[pairs2] {r}")
        put(f"pairs2_{g}.json", dict(nj=nj, runs=runs, rows=out))
    pool.close()


# ----------------------------------------------------------------------------- sweep
def sweep_section():
    g = opts.get("grid", "28")
    pi = resolve_pair(g)
    runs, look, lruns = int(opts.get("runs", 32)), int(opts.get("look", 3)), int(opts.get("lruns", 8))
    wseeds = int(opts.get("wseeds", 16))
    tag = opts.get("tag", "")
    tw, n = grid_setup(g)
    CTX_set(tw=tw, n=n, s=None)
    pool = _Pool(int(opts.get("procs", 2)))
    S = Search(tw, n, pool)
    a, b = L3.special_pairs(tw, n)[pi]
    t0 = time.time()
    Wteq, Wd, Wplan = S.best_W(a, b, wseeds)
    Wd0 = L3.conf_W(tw, n, a, b)
    log(f"[sweep2] grid {g} pair {pi} {a} {b}: W' teq {Wteq:.0f} ({len(Wd.steps)} steps, plan {Wplan}) vs "
        f"default conf W {teq(L3.reg_census(Wd0.steps, n, Wd0.n_anc)):.0f}")
    Phi = S.start(Wd)
    Js, betas, sup, rows = S.sweep(Phi, runs, look, lruns)
    fc = L3.flag_ctrls_for(tw, Wd, n, sup)
    Wd.info["flag_ctrls"] = fc
    pool.close()
    mean = float(np.mean([r["teq"] for r in rows]))
    old = json.load(open(os.path.join(PARTS, f"sweep_{g}_{OLD_W[g]}.json")))
    oldv = old["variants"][old["best"]]
    out = dict(grid=g, pair=pi, c1=a, c2=b, L=tw.L, M=tw.M, runs=runs, look=look, lruns=lruns, wseeds=wseeds,
               W_teq=Wteq, W_plan=[list(Wplan[0]), Wplan[1]], W_steps=len(Wd.steps), flag_ctrls=fc,
               mean_teq=mean, old_mean_teq=oldv["mean_teq"], old_W=old["W"], rows=rows,
               s=round(time.time() - t0, 1), price=dict(T_RZ=L3.T_RZ, T_REF=L3.T_REF, T_D4=L3.T_D4, delta=1e-10))
    name = f"{g}_conf{pi}{tag}"
    put(f"sweep2_{name}.json", out)
    os.makedirs(SCR, exist_ok=True)
    with open(os.path.join(SCR, f"junctions2_{name}.pkl"), "wb") as f:
        pickle.dump(dict(Js=Js, betas=betas, supports=sup, flag_ctrls=fc, Wd=Wd), f)
    log(f"[sweep2] grid {g} pair {pi}{tag}: mean teq {mean:.0f} per junction (l3i: {oldv['mean_teq']:.0f}); "
        f"flag ctrls {fc}; {out['s']} s")


# ----------------------------------------------------------------------------- step / verify
def load2(g, name):
    with open(os.path.join(SCR, f"junctions2_{name}.pkl"), "rb") as f:
        J = pickle.load(f)
    return J, J["Wd"]


def step_section():
    g = opts.get("grid", "28")
    name = f"{g}_conf{resolve_pair(g)}{opts.get('tag', '')}"
    tw, n = grid_setup(g)
    J, Wd = load2(g, name)
    cc = L3.costs_mod()
    for N in map(int, opts.get("N", "2,3").split(",")):
        t0 = time.time()
        L = L3.layout_for(N, n, Wd, J)
        body = L3.shared_body(tw, P, DT, N, Wd, J, L)
        C = AY._kin(tw, P, DT, L, "walk", KN.find_walk(tw.modes, n)).extend(body)
        new = TW.census(TW.merge_1q(C))
        ref, kref = cc.step_census(tw, N, "ft", 2, L3.W_for(tw, g, "C6c"), True)
        r = dict(grid=g, W=name, N=N, shared={q: int(new[q]) for q in KEYS},
                 default={q: int(ref[q]) for q in KEYS}, qutrits_shared=int(L.k), qutrits_default=int(kref),
                 teq_shared=teq(new), teq_default=teq(ref), s=round(time.time() - t0, 1),
                 rss_gb=round(L3.rss_gb(), 2))
        r["delta"] = {q: r["shared"][q] - r["default"][q] for q in KEYS}
        put(f"step2_{name}_N{N}.json", r)
        log(f"[step2] {name} N={N}: teq shared {r['teq_shared']:.4g} default {r['teq_default']:.4g} "
            f"ratio {r['teq_shared'] / r['teq_default']:.3f}; delta {r['delta']}")


def verify_section():
    g = opts.get("grid", "28")
    name = f"{g}_conf{resolve_pair(g)}{opts.get('tag', '')}"
    tw, n = grid_setup(g)
    J, Wd = load2(g, name)
    M = tw.modes
    dt = 0.2
    for N in map(int, opts.get("N", "2").split(",")):
        t0 = time.time()
        asm = AY.build_assembly(M, P, N, dt, order=2, mode="ft", tw=tw, Wd=Wd, fuse=True)
        L = L3.layout_for(N, n, Wd, J)
        if L.k != asm.k:
            raise RuntimeError("layout differs from the default assembly")
        asm.info["shared_body"] = L3.shared_body(tw, P, dt, N, Wd, J, asm.layout)
        asm.__class__ = L3._JAsm
        m = len(M)
        orbs = [tuple(range(N)), tuple(sorted([0, m + 5] + list(range(1, N - 1)))),
                tuple(sorted([3, 2 * m + 7] + list(range(4, 4 + N - 2))))]
        res = AY.run_evolution(asm, 2, rows0=AY.sorted_rows(asm, orbs))
        psi0 = np.stack([AY.slater_state(o, 3 * m) for o in orbs], 1)
        errs, leaks = {}, {}
        for j in (1, 2):
            ref_j = EV.trotter_evolve_collective(M, P, N, psi0, dt * j, j, 2, twirl=tw)
            errs[j] = float(np.abs(res["states"][j] - ref_j).max())
            leaks[j] = float(np.max(res["leak"][j]))
        r = dict(grid=g, W=name, N=N, dt=dt, orbitals=[list(o) for o in orbs], max_err=errs,
                 register_leak=leaks, prep_leak=float(np.max(res["prep_leak"])), qutrits=int(asm.k),
                 s=round(time.time() - t0, 1), rss_gb=round(L3.rss_gb(), 2))
        put(f"verify2_{name}_N{N}.json", r)
        log(f"[verify2] {r}")


# ----------------------------------------------------------------------------- totals
def totals_section():
    """l3i_totals logic on the step2 parts (l3cd read only).  l3i: the l3cd values kept
    under A_FT_L3i (its headline before the L3i2 adoption); the default is its A_FT_C6cW values.
    (A)/(B) uses the C5k (B) values l3cd keeps under B_FT_C5k (its headline when L3i2 ran)."""
    spec2 = importlib.util.spec_from_file_location("l3cd", os.path.join(AN, "l3cd", "l3cd.py"))
    CD = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(CD)
    spec3 = importlib.util.spec_from_file_location("l3i_totals", os.path.join(HERE, "l3i_totals.py"))
    TT = importlib.util.module_from_spec(spec3)
    spec3.loader.exec_module(TT)
    FTK = TT.FTK

    def per_reg(pattern):
        d = {}
        for f in sorted(glob.glob(os.path.join(PARTS, pattern))):
            r = json.load(open(f))
            d.setdefault(r["grid"], {})[r["N"]] = {k: r["delta"][k] / r["N"] for k in FTK + ("sum", "units_ii")}
        out = {}
        for g, x in d.items():
            Ns = sorted(x)
            lin = all(abs(x[N][k] - x[Ns[0]][k]) < 1e-9 for N in Ns for k in FTK)
            out[g] = dict(x[Ns[0]], from_N=Ns, linear_in_N=lin)
        return out
    old = per_reg("step_*.json")
    choice = json.loads(opts["use"]) if "use" in opts else None
    new = {}
    for g in old:
        pat = f"step2_{g}_{choice[g]}_N*.json" if choice and g in choice else None
        if pat is None:
            continue
        new.update(per_reg(pat))
    R = json.load(open(os.path.join(AN, "l3cd", "l3cd.json")))
    T3 = json.load(open(os.path.join(AN, "l3", "l3.json")))["tables"]
    prepT = {r["N"]: r["antisym"]["T"] for r in T3["L3b"]["rows"]}
    corr = R["census_corr"]["(A) 11"]
    Bpick = {(r["case"], r["N"], r["eps"]): r for r in R["rows"] if r["case"].startswith("(B)")}
    src = [(r, "11" if r["case"] == "(A) 11" else "20") for r in R["rows"] if r["case"] in ("(A) 11", "(A) 20")]
    src += [(r, "28") for r in R["A28"]["rows"]]
    rows = []
    for r, g in src:
        if g not in new:
            continue
        N, eps = r["N"], r["eps"]
        d0 = r["A_FT_C6cW"]
        ft = {"T": d0["T_exact"], "zeta9": d0["zeta9"], "single": d0["single"], "general": d0["general"],
              "nondiag": d0["nondiag"]}
        ft1 = {k: ft[k] + N * old[g][k] for k in FTK}
        ft2 = {k: ft[k] + N * new[g][k] for k in FTK}
        n = r["n_steps_Kmax"]
        pT = prepT[N] if g != "28" else 75 * 5 * TT.C2(N)
        row = dict(case=f"(A) {g}", N=N, eps=eps, census_l3i=ft1, census_l3i2=ft2)
        for tag, cr in (("", corr), ("_modelcensus", None)):
            p0 = CD.price(ft, n, pT, eps, "CD", "meas", cr)["total"]
            p1 = CD.price(ft1, n, pT, eps, "CD", "meas", cr)["total"]
            p2 = CD.price(ft2, n, pT, eps, "CD", "meas", cr)["total"]
            assert abs(p1 / r.get("A_FT_L3i", r)[f"Teq_CD_meas_Kmax{tag}"] - 1) < 1e-9, (g, N, eps, tag)
            row[f"Teq{tag}_C6cW"], row[f"Teq{tag}_l3i"], row[f"Teq{tag}_l3i2"] = p0, p1, p2
            row[f"ratio{tag}_l3i"], row[f"ratio{tag}_l3i2"], row[f"l3i2_over_l3i{tag}"] = p1 / p0, p2 / p0, p2 / p1
            row[f"step_ratio{tag}_l3i"] = TT.step_teq(ft1, cr) / TT.step_teq(ft, cr)
            row[f"step_ratio{tag}_l3i2"] = TT.step_teq(ft2, cr) / TT.step_teq(ft, cr)
        b = Bpick.get(({"11": "(B) 11 walk", "20": "(B) 20", "28": "(B) 28"}[g], N, eps))
        if b is not None:
            b = b.get("B_FT_C5k", b)  # C5k (B), the l3cd headline when L3i2 ran (C5k2 since its adoption)
            row["A_over_B_l3i"] = row["Teq_l3i"] / b["Teq_CD_meas_Kmax"]
            row["A_over_B_l3i2"] = row["Teq_l3i2"] / b["Teq_CD_meas_Kmax"]
        rows.append(row)
    sweeps = {os.path.basename(f)[:-5]: {k: v for k, v in json.load(open(f)).items() if k != "rows"}
              for f in sorted(glob.glob(os.path.join(PARTS, "sweep2_*.json")))}
    ver = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(PARTS, "verify2_*.json")))}
    json.dump(dict(per_register_step_change_l3i=old, per_register_step_change_l3i2=new, use=choice, rows=rows,
                   sweep2=sweeps, verify2=ver,
                   note="per-register change per order-2 step vs the C6c-W default; totals by l3cd price() "
                        "(Clifford+D measured), same n_steps / prep / eps as l3cd; l3cd not modified"),
              open(os.path.join(HERE, "l3i2.json"), "w"), indent=1, default=float)
    print("per-register change per order-2 step vs C6c-W default (l3i -> l3i2):")
    for g in new:
        print(f"  {g} l3i : " + ", ".join(f"{k} {old[g][k]:+.0f}" for k in FTK + ("sum",)))
        print(f"  {g} l3i2: " + ", ".join(f"{k} {new[g][k]:+.0f}" for k in FTK + ("sum",))
              + f"  linear {new[g]['linear_in_N']} from N {new[g]['from_N']}")
    print("totals, eps = 1e-3, Clifford+D measured (compiled census): ratio to C6c W, l3i -> l3i2")
    for row in rows:
        if row["eps"] != 1e-3:
            continue
        print(f"  {row['case']:7s} N={row['N']:2d}  {row['Teq_l3i']:.3e} -> {row['Teq_l3i2']:.3e}  "
              f"ratio {row['ratio_l3i']:.3f} -> {row['ratio_l3i2']:.3f} (x{row['l3i2_over_l3i']:.3f}; model "
              f"{row['ratio_modelcensus_l3i']:.3f} -> {row['ratio_modelcensus_l3i2']:.3f})  per step "
              f"{row['step_ratio_l3i']:.3f} -> {row['step_ratio_l3i2']:.3f}  (A)/(B) "
              f"{row.get('A_over_B_l3i', float('nan')):.2f} -> {row.get('A_over_B_l3i2', float('nan')):.2f}")


if __name__ == "__main__":
    for a in args:
        {"pairs": pairs_section, "sweep": sweep_section, "step": step_section, "verify": verify_section,
         "totals": totals_section}[a]()
