"""L3i: share W between adjacent twirl points of the (A) step in the FT circuit.

The kg step meets, per register, at  ... X_k, flags^dag, W, T_1^dag, W^dag, flags, X_{k+1} ...
so consecutive frames R_k = T^k W (R_k|c_i> = e^{i alpha_i} T^k E_i, E = (chat, shat))
are joined by the fixed junction W T^dag W^dag.  Sharing W means one circuit G_k
per junction instead of W, T^dag, W^dag.  The fixed G = W^dag T^dag W is dense
(analysis/c6c), so here every point gets its own frame R'_k with only the two
columns that X sees prescribed:
    R'_k |c_i> = e^{i beta_{k,i}} T^k E_i,
and G_k = R'_{k+1}^{-1} R'_k needs two prescribed rows: the Givens elimination of
v_i = Phi_k T^{k+1} E_i to |c_i> (Phi_k = R'_k^{-1} on the physical codes).  The
leftover column phases beta are absorbed in the fixed U_g frames of X (exact, no
extra gate).  R'_0 = W, so a step keeps one W^dag at its start and one W at its end:
    order 2: W^dag, [F X_0 F^dag] G_0 ... G_{L-2} [F X_mid F^dag] G_{L-2}^-1 ... G_0^-1
             [F X_0 F^dag], W.
The flag test (F) keeps its own circuit; its controls are recomputed on the union
of all frame supports (qnu.twirl_opt.flag_controls).  Same as C6c's "two-row
junction, 4-trit frame", but chosen by the FT price, not the SUM count.

Sections (run from the qnu-circuits root; one json per job in parts/):
  sweep  --grid=11 [--W=C6c|C6] [--seeds=8]: junctions G_0..G_{L-2} for every
         variant (keep = occupied codes protected or not; column order), the best of
         the seeds per junction by the FT price (Clifford+D measured, delta 1e-10,
         model census); census of every G_k and of the block it replaces
         (W, T^dag, W^dag; fused, merged).  Pickles the steps to scratch/.
  step   --grid=11 --N=2,3: census of one order-2 step (K(dt) + body, fused, merged)
         with shared W and with the C6c default (analysis/c6c costs.step_census).
  verify --grid=11 --N=2: the whole assembled circuit (prep, frames, kinetic, two
         order-2 steps at dt = 0.2) with the shared-W body against the classical
         collective product (qnu.evolution.trotter_evolve_collective).
  totals: re-prices the l3cd totals ((A) 11, (A) 20, (A) 28; N of L3; eps 1e-2,
         1e-3) with the per-register step change, same step counts; writes l3i.json.
"""
import copy
import importlib.util
import itertools
import json
import math
import os
import pickle
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
AN = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
PARTS = os.path.join(HERE, "parts")
SCR = os.path.join(HERE, "scratch")
OUT = os.path.join(HERE, "l3i.json")

from qnu import grid, twirl as TW, twirl_opt as TO, stateprep as SP  # noqa: E402
from qnu import hamiltonians as HM, assembly as AY, evolution as EV, kinetic as KN  # noqa: E402
from qnu.qutrit_sim import Circuit  # noqa: E402

GRIDS = {"11": (3, True), "20": (4, True), "28": (3, False)}
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)          # as analysis/c6c (census dt 0.1)
DT = 0.1
KEYS = ["sum", "depth2", "T", "t_depth", "zeta9", "single", "general", "nondiag", "units_ii",
        "rot", "fix"]
# Clifford+D measured at delta = 1e-10 (analysis/l3cd): T per R_Z, per reflection, per D4
L3_10 = math.log(1e10, 3)
T_RZ, T_REF, T_D4 = 4.5 + 6.36 * L3_10, 13.6 + 6.37 * L3_10, 4

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)


def log(*a):
    print(*a, flush=True)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def put(name, obj):
    os.makedirs(PARTS, exist_ok=True)
    with open(os.path.join(PARTS, name), "w") as f:
        json.dump(obj, f, indent=1, default=float)


def teq(c):
    """FT price of a census at delta = 1e-10 (model census: 2 R_Z per diagonal,
    3 reflections per non-diagonal gate), T-equivalents."""
    return c["T"] + T_D4 * c["zeta9"] + 2 * T_RZ * (c["single"] + c["general"]) + 3 * T_REF * c["nondiag"]


def phys_codes(tw, n):
    return [tuple(SP.z1_code(z, n)) for z in tw.modes]


def special_pairs(tw, n):
    """Pairs of physical codes that differ in exactly one trit (candidate c1, c2)."""
    pc = phys_codes(tw, n)
    return [(a, b) for a, b in itertools.combinations(pc, 2)
            if sum(x != y for x, y in zip(a, b)) == 1]


def conf_W(tw, n, c1=None, c2=None, seed=None, col_order=(0, 1)):
    """W confined to the physical codes: W^dag maps the physical span onto itself
    (frame support = the M physical codes), c1, c2 physical codes."""
    nq = 2 * n
    code = {tuple(z): SP.z1_code(z, n) for z in tw.modes}
    c1 = code[(1, 1)] if c1 is None else tuple(c1)
    c2 = code[(1, -1)] if c2 is None else tuple(c2)
    piv = [q for q in range(nq) if c1[q] != c2[q]]
    assert len(piv) == 1
    dim = 3 ** nq
    ch = np.zeros(dim, complex)
    sh = np.zeros(dim, complex)
    for z, a, b in zip(tw.modes, tw.chat, tw.shat):
        ch[TW._code_index(code[tuple(z)])] = a
        sh[TW._code_index(code[tuple(z)])] = b
    pc = phys_codes(tw, n)
    steps, alpha = TO.synth_isometry_fused([(c1, ch), (c2, sh)], nq, "ft", keep=pc, confine=pc,
                                           col_order=list(col_order),
                                           rng=None if seed is None else np.random.default_rng(seed),
                                           noise=0.0 if seed is None else 0.3)
    Wd = TW.WData(steps, c1, c2, piv[0], tuple(alpha), n_anc_of(steps), {"builder": "l3i conf"})
    w1, w2 = TO.W_apply(Wd, [TO._basis_vec(c1, nq), TO._basis_vec(c2, nq)], nq)
    err = max(np.abs(w1 * np.exp(-1j * alpha[0]) - ch).max(),
              np.abs(w2 * np.exp(-1j * alpha[1]) - sh).max())
    assert err < 1e-10, err
    Wd.info["flag_ctrls"] = TO.flag_controls(tw, Wd)
    Wd.info["support"] = len(TO.W_support(tw, Wd))
    return Wd


def W_for(tw, g, name="C6c"):
    if name == "C6":
        return TW.build_W(tw, "ft")
    if name.startswith("conf"):          # conf or conf<i>: i-th physical special pair
        n = grid.n_trits_needed(tw.modes)
        i = int(name[4:]) if len(name) > 4 else None
        if i is None:
            return conf_W(tw, n)
        a, b = special_pairs(tw, n)[i]
        return conf_W(tw, n, a, b)
    if g == "20":   # the searched W of analysis/c10f (wsearch z4-flux/ft), used by L3's (A) 20
        return TO.build_W_opt(tw, "ft", c1=(1, 0, 1, 2), c2=(1, 0, 2, 2), col_order=[1, 0],
                              seed=2, noise=0.1)
    return TO.preset_W(tw, "ft")


def setup(g, Wname="C6c"):
    tw = TW.build_twirl(grid.modes(*GRIDS[g]))
    Wd = W_for(tw, g, Wname)
    n = grid.n_trits_needed(tw.modes)
    return tw, Wd, n


# ----------------------------------------------------------------------------- one register
def reg_census(steps_or_circ, n, n_anc, kind="steps"):
    """Census of a per-register circuit (fused, merged) on an N = 1 layout."""
    L = TW.make_layout(1, n, max(n_anc, 2 * n - 1))
    nq = 2 * n
    if kind == "steps":
        Wd = TW.WData(steps_or_circ, None, None, None, (0.0, 0.0), n_anc, {})
        C = reg_W(Wd, L, 0, nq)
    else:
        C = steps_or_circ(L)
    return TW.census(TW.merge_1q(TO.fuse_sums(C)))


def reg_W(Wd, L, r, nq):
    Wloc = TW.W_circuit(Wd, list(range(nq)), list(range(nq, nq + Wd.n_anc)), nq + Wd.n_anc, "ft")
    return SP.remap(Wloc, {**{q: L.mom(r)[q] for q in range(nq)},
                           **{nq + i: L.anc[r][i] for i in range(Wd.n_anc)}}, L.k)


def ref_block(tw, Wd, n):
    """W, T^dag, W^dag on one register (the block a junction replaces)."""
    def mk(L):
        Wr = reg_W(Wd, L, 0, 2 * n)
        return Circuit(L.k).extend(Wr).extend(TW._T_layer(tw, L, -1)).extend(Wr.inverse())
    return reg_census(mk, n, Wd.n_anc, "circ")


def n_anc_of(steps):
    return max([len(s.ctrls) for s in steps] + [0])


# ----------------------------------------------------------------------------- sweep
def frames_sweep(tw, Wd, n, kind="keep", col_order=(0, 1), seeds=8, log_every=5, n_junctions=None):
    """Junctions G_0..G_{L-2}; returns (list of junction step lists in time order,
    betas (L x 2), supports (codes) per frame, rows)."""
    nq = 2 * n
    dim = 3 ** nq
    allc = list(itertools.product(range(3), repeat=nq))
    ci = [TW._code_index(SP.z1_code(z, n)) for z in tw.modes]
    E = np.stack([tw.chat, tw.shat], 1).astype(complex)
    Wm = TO.W_matrix(Wd, nq)
    Phi = Wm.conj().T[:, ci]                              # frame 0 = W
    s = [tuple(Wd.c1), tuple(Wd.c2)]
    sidx = [TW._code_index(x) for x in s]

    def beta_of(Phi, k):
        v = Phi @ (tw.T(k)[:, None] * E)
        off = np.abs(v).copy()
        off[sidx[0], 0] = off[sidx[1], 1] = 0
        if off.max() > 1e-9:
            raise RuntimeError(f"frame {k}: X columns not on the special codes ({off.max():.1e})")
        return [-float(np.angle(v[sidx[i], i])) for i in range(2)]

    betas = [beta_of(Phi, 0)]
    assert np.allclose(betas[0], Wd.alpha, atol=1e-9), (betas[0], Wd.alpha)
    supports = [sorted(int(i) for i in np.nonzero(np.abs(Phi).sum(1) > 1e-11)[0])]
    Js, rows = [], []
    for k in range(tw.L - 1 if n_junctions is None else n_junctions):
        v = Phi @ (tw.T(k + 1)[:, None] * E)
        keep = [allc[i] for i in supports[-1]] if kind in ("keep", "conf") else None
        conf = [allc[i] for i in supports[0]] if kind == "conf" else None
        best = None
        for sd in [None] + list(range(seeds)):
            try:
                wst, _ = TO.synth_isometry_fused(
                    [(s[0], v[:, 0]), (s[1], v[:, 1])], nq, "ft", keep=keep, confine=conf, col_order=list(col_order),
                    rng=None if sd is None else np.random.default_rng(1000 * k + sd),
                    noise=0.0 if sd is None else 0.3)
            except RuntimeError:
                continue
            G = [st.inverse() for st in reversed(wst)]       # elimination, time order
            c = reg_census(G, n, n_anc_of(G))
            key = teq(c)
            if best is None or key < best[0]:
                best = (key, c, G, sd)
        if best is None:
            raise RuntimeError(f"junction {k}: no synthesis")
        key, c, G, sd = best
        cols = [Phi[:, j].copy() for j in range(Phi.shape[1])]
        for st in G:
            cols = TW._track(cols, st, nq)
        Phi = np.stack(cols, 1)
        unit = float(np.abs(Phi.conj().T @ Phi - np.eye(Phi.shape[1])).max())
        if unit > 1e-10:
            raise RuntimeError("frame lost unitarity")
        betas.append(beta_of(Phi, k + 1))
        supports.append(sorted(int(i) for i in np.nonzero(np.abs(Phi).sum(1) > 1e-11)[0]))
        Js.append(G)
        rows.append(dict(k=k, steps=len(G), seed=sd, n_anc=n_anc_of(G), support=len(supports[-1]),
                         teq=key, **{q: int(c[q]) for q in KEYS}))
        if k % log_every == 0:
            log(f"   junction {k}: {len(G)} steps, support {len(supports[-1])}, T {c['T']}, "
                f"nondiag {c['nondiag']}, single+general {c['single'] + c['general']}, teq {key:.0f}")
    return Js, betas, supports, rows


def flag_ctrls_for(tw, Wd, n, supports):
    nq = 2 * n
    allc = list(itertools.product(range(3), repeat=nq))
    D = sorted({allc[i] for sup in supports for i in sup})
    try:
        return TO.flag_controls(tw, Wd, D=D)
    except RuntimeError:
        return None


def sweep_section():
    g = opts.get("grid", "11")
    Wname = opts.get("W", "C6c")
    seeds = int(opts.get("seeds", 8))
    tw, Wd, n = setup(g, Wname)
    ref = ref_block(tw, Wd, n)
    regc = TO.register_cost(tw, Wd, "ft", fuse=True)
    log(f"[sweep] grid {g} W {Wname}: L = {tw.L}, M = {tw.M}, W steps {len(Wd.steps)}, "
        f"flag ctrls {Wd.info.get('flag_ctrls')}")
    log(f"  replaced block W T^dag W^dag: {ref}  teq {teq(ref):.0f}")
    variants = {}
    for kind in opts.get("kinds", "conf,keep").split(","):
        for co in ((0, 1), (1, 0)):
            name = f"{kind}_co{co[0]}{co[1]}"
            t0 = time.time()
            log(f"  variant {name}")
            try:
                Js, betas, sup, rows = frames_sweep(tw, Wd, n, kind, co, seeds)
            except RuntimeError as e:
                log(f"  variant {name} failed: {e}")
                variants[name] = dict(failed=str(e))
                continue
            fc = flag_ctrls_for(tw, Wd, n, sup)
            tot = {q: sum(r[q] for r in rows) for q in KEYS if q not in ("depth2", "t_depth")}
            v = dict(rows=rows, flag_ctrls=fc, mean_teq=float(np.mean([r["teq"] for r in rows])),
                     mean=dict({q: tot[q] / len(rows) for q in tot}),
                     max_support=max(len(x) for x in sup), s=round(time.time() - t0, 1))
            variants[name] = v
            log(f"  variant {name}: mean teq {v['mean_teq']:.0f} vs block {teq(ref):.0f}; "
                f"flag ctrls {fc}; max support {v['max_support']}; {v['s']} s")
            os.makedirs(SCR, exist_ok=True)
            with open(os.path.join(SCR, f"junctions_{g}_{Wname}_{name}.pkl"), "wb") as f:
                pickle.dump(dict(Js=Js, betas=betas, supports=sup, flag_ctrls=fc), f)
    ok = {k: v for k, v in variants.items() if "failed" not in v and v["flag_ctrls"] is not None}
    best = min(ok, key=lambda k: ok[k]["mean_teq"]) if ok else None
    out = dict(grid=g, W=Wname, L=tw.L, M=tw.M, W_steps=len(Wd.steps), W_flag_ctrls=Wd.info.get("flag_ctrls"),
               replaced_block={q: int(ref[q]) for q in KEYS}, replaced_block_teq=teq(ref),
               register_point={q: int(regc["point"][q]) for q in KEYS},
               register_point_teq=teq(regc["point"]), W_alone={q: int(regc["W"][q]) for q in KEYS},
               variants=variants, best=best, seeds=seeds,
               price=dict(T_RZ=T_RZ, T_REF=T_REF, T_D4=T_D4, delta=1e-10))
    put(f"sweep_{g}_{Wname}.json", out)
    log(f"[sweep] best {best}: {ok[best]['mean_teq'] if best else None:.0f} per junction vs "
        f"{teq(ref):.0f} for W T^dag W^dag")


def pairs_section():
    """Screen the physical special pairs (confined W): the first few junctions."""
    g = opts.get("grid", "11")
    nj = int(opts.get("nj", 4))
    tw = TW.build_twirl(grid.modes(*GRIDS[g]))
    n = grid.n_trits_needed(tw.modes)
    out = []
    for i, (a, b) in enumerate(special_pairs(tw, n)):
        t0 = time.time()
        try:
            Wd = conf_W(tw, n, a, b)
            ref = ref_block(tw, Wd, n)
            _, _, sup, rows = frames_sweep(tw, Wd, n, "conf", (0, 1), int(opts.get("seeds", 2)),
                                           log_every=10 ** 6, n_junctions=nj)
        except (RuntimeError, AssertionError, ValueError) as e:
            out.append(dict(i=i, c1=a, c2=b, failed=str(e)))
            log(f"[pairs] {i} {a} {b} failed: {e}")
            continue
        r = dict(i=i, c1=a, c2=b, W_block_teq=teq(ref), mean_teq=float(np.mean([x["teq"] for x in rows])),
                 nondiag=float(np.mean([x["nondiag"] for x in rows])), T=float(np.mean([x["T"] for x in rows])),
                 support=len(sup[0]), s=round(time.time() - t0, 1))
        out.append(r)
        log(f"[pairs] {r}")
    put(f"pairs_{g}.json", out)


def blocks_section():
    """The block W, T^dag, W^dag and the register point with the default W, per grid."""
    out = {}
    for g in GRIDS:
        tw, Wd, n = setup(g, "C6c")
        ref = ref_block(tw, Wd, n)
        out[g] = dict(block={q: int(ref[q]) for q in KEYS}, block_teq=teq(ref), L=tw.L, M=tw.M)
        log(f"[blocks] {g}: {out[g]}")
    put("blocks.json", out)


# ----------------------------------------------------------------------------- step body
def load_junctions(g, Wname, variant=None):
    sw = json.load(open(os.path.join(PARTS, f"sweep_{g}_{Wname}.json")))
    variant = sw["best"] if variant is None else variant
    with open(os.path.join(SCR, f"junctions_{g}_{Wname}_{variant}.pkl"), "rb") as f:
        return pickle.load(f), variant


def x_pieces(tw, params, tau, fw, beta, k):
    """[D1, U2^dag, D2, U3^dag U2, D3, U3] of X(tau) on the flag wires fw, U frames
    with the column phases beta (as qnu.twirl.point_pieces with alpha = beta)."""
    ang = tau * 2.0 * params.mu * tw.weight
    U2, U3 = TW._ug(beta, 1), TW._ug(beta, 2)
    out = [("D1", TW._pair_layer(fw, 0, ang, k))]
    for name, U in (("U2^dag", U2.conj().T), ("D2", None), ("U3^dag U2", U3.conj().T @ U2),
                    ("D3", None), ("U3", U3)):
        if U is None:
            out.append((name, TW._pair_layer(fw, 1 if name == "D2" else 2, ang, k)))
            continue
        C = Circuit(k)
        for w in fw:
            C.gate(U, [w], label="fix:U")
        out.append((name, C))
    return out


def shared_body(tw, params, dt, N, Wd, J, L):
    """Interaction part of one order-2 step with shared W (see module docstring)."""
    k = L.k
    n = L.n
    nq = 2 * n
    tau = dt / 2
    WdF = copy.copy(Wd)
    WdF.info = dict(Wd.info, flag_ctrls=J["flag_ctrls"])
    F = Circuit(k)
    for r in range(N):
        F.extend(TW._flag_circuit(WdF, L, r, "ft"))
    Fd = Circuit(k)
    for r in reversed(range(N)):
        Fd.extend(TW._flag_circuit(WdF, L, r, "ft").inverse())
    fw = [L.flag_wires(r)[1] for r in range(N)]

    def allreg(Wx):
        C = Circuit(k)
        for r in range(N):
            C.extend(reg_W(Wx, L, r, nq))
        return C
    Gs = [allreg(TW.WData(G, None, None, None, (0.0, 0.0), n_anc_of(G), {})) for G in J["Js"]]
    Wall = allreg(Wd)
    B = Circuit(k).extend(Wall.inverse())
    Lt = tw.L
    for kk in range(Lt):
        beta = J["betas"][kk]
        xf = x_pieces(tw, params, tau, fw, beta, k)
        if kk < Lt - 1:
            B.extend(F)
            for _, Pc in xf:
                B.extend(Pc)
            B.extend(Fd).extend(Gs[kk])
        else:
            xm = x_pieces(tw, params, -tau, fw, beta, k)
            xb = [(nm + "^-1", Pc.inverse()) for nm, Pc in reversed(xm)]
            x2 = x_pieces(tw, params, 2 * tau, fw, beta, k)
            mid = xf[:4] + [x2[4]] + xb[2:]
            B.extend(F)
            for _, Pc in mid:
                B.extend(Pc)
            B.extend(Fd)
    for kk in reversed(range(Lt - 1)):
        beta = J["betas"][kk]
        xm = x_pieces(tw, params, -tau, fw, beta, k)
        B.extend(Gs[kk].inverse()).extend(F)
        for _, Pc in reversed(xm):
            B.extend(Pc.inverse())
        B.extend(Fd)
    B.extend(Wall)
    return TO.fuse_sums(B)


def layout_for(N, n, Wd, J):
    na = max([Wd.n_anc] + [n_anc_of(G) for G in J["Js"]])
    return TW.make_layout(N, n, max(na, 2 * n - 1))


def costs_mod():
    spec = importlib.util.spec_from_file_location("c6c_costs", os.path.join(AN, "c6c", "costs.py"))
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)
    return cc


def step_section():
    g = opts.get("grid", "11")
    Wname = opts.get("W", "C6c")
    tw, Wd, n = setup(g, Wname)
    J, variant = load_junctions(g, Wname, opts.get("variant"))
    cc = costs_mod()
    for N in map(int, opts.get("N", "2,3").split(",")):
        t0 = time.time()
        L = layout_for(N, n, Wd, J)
        body = shared_body(tw, P, DT, N, Wd, J, L)
        C = AY._kin(tw, P, DT, L, "walk", KN.find_walk(tw.modes, n)).extend(body)
        new = TW.census(TW.merge_1q(C))
        ref, kref = cc.step_census(tw, N, "ft", 2, W_for(tw, g, "C6c"), True)
        r = dict(grid=g, W=Wname, variant=variant, N=N, shared={q: int(new[q]) for q in KEYS},
                 default={q: int(ref[q]) for q in KEYS}, qutrits_shared=int(L.k), qutrits_default=int(kref),
                 teq_shared=teq(new), teq_default=teq(ref), s=round(time.time() - t0, 1), rss_gb=round(rss_gb(), 2))
        r["delta"] = {q: r["shared"][q] - r["default"][q] for q in KEYS}
        put(f"step_{g}_{Wname}_N{N}.json", r)
        log(f"[step] grid {g} N={N}: teq shared {r['teq_shared']:.4g} default {r['teq_default']:.4g} "
            f"ratio {r['teq_shared'] / r['teq_default']:.3f}; delta {r['delta']}")


# ----------------------------------------------------------------------------- verify
class _JAsm(AY.Assembly):
    def _body(self):
        return self.info["shared_body"]


def verify_section():
    g = opts.get("grid", "11")
    Wname = opts.get("W", "C6c")
    tw, Wd, n = setup(g, Wname)
    J, variant = load_junctions(g, Wname, opts.get("variant"))
    M = tw.modes
    dt = 0.2
    for N in map(int, opts.get("N", "2").split(",")):
        t0 = time.time()
        asm = AY.build_assembly(M, P, N, dt, order=2, mode="ft", tw=tw, Wd=Wd, fuse=True)
        L = layout_for(N, n, Wd, J)
        if L.k != asm.k:
            raise RuntimeError("layout differs from the default assembly")
        asm.info["shared_body"] = shared_body(tw, P, dt, N, Wd, J, asm.layout)
        asm.__class__ = _JAsm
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
        r = dict(grid=g, W=Wname, variant=variant, N=N, dt=dt, orbitals=[list(o) for o in orbs],
                 max_err=errs, register_leak=leaks, prep_leak=float(np.max(res["prep_leak"])),
                 qutrits=int(asm.k), s=round(time.time() - t0, 1), rss_gb=round(rss_gb(), 2))
        put(f"verify_{g}_{Wname}_N{N}.json", r)
        log(f"[verify] {r}")


# ----------------------------------------------------------------------------- totals
def totals_section():
    raise SystemExit("totals: see l3i_totals.py")


if __name__ == "__main__":
    for a in args:
        {"sweep": sweep_section, "pairs": pairs_section, "blocks": blocks_section, "step": step_section, "verify": verify_section,
         "totals": totals_section}[a]()
