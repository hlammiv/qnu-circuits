"""L3g: (B) pair terms in parallel layers -- depth vs. width.

The (B) order-2 step (qnu.assembly_b, layers-cyclic, C10g wrapped label,
dE_tol = 0.3, walk kinetic, dt = 0.1) runs its 2 C(N,2) - floor(N/2) pair
terms on ONE shared ancilla block (serial).  Pair terms in one relabeling
layer act on disjoint registers and commute; with B ancilla blocks up to B of
them run at once.  This script schedules the step for B = 1 (as built) up to
B = floor(N/2) (every layer fully parallel) and reports per step:

  NT  two-qutrit depth (ASAP, SWAP = 3, as qnu.resources.nearterm_counts),
      qutrit width;
  FT  exact T-depth and the T-depth with synthesized rotations priced as in
      analysis/l3cd (Clifford+D, measured gadgets): R_Z = 4.5 + 6.36 log3(1/delta)
      T, diagonal (single / general) = 2 R_Z, non-diagonal = 3 reflections at
      13.6 + 6.37 log3(1/delta), zeta9 (D4) = 4 T; each synthesized gate's
      T-depth = its T count (serial sequence on one qutrit).  delta per (N, eps)
      is l3cd's (same rotation count, so the same delta serial or parallel);
      width with per-block workspace and synthesis gadget ancillas (the pair
      term's peak number of concurrent synthesized gates in its ASAP schedule,
      per block; the kinetic diagonals reuse them, with a bound on the extra
      depth this costs added to the T-depth);
  totals  T-depth to t = 6 with L3's n_steps (analysis/l3/l3.json totals).

Method.  The pair-term and kinetic circuits are the ones the C10g step uses
(qnu.assembly_b.build_assembly_b, the C10g best variant per mode), realized on
the executed MBU branch and merged (twirl.merge_1q) per piece, as in the
census.  Each piece is reduced to a max-plus transfer matrix L[p, q] = longest
weighted path from local wire p to local wire q (ASAP, any multi-wire gate
synchronizes its wires).  The step is then scheduled item by item on global
wires: pair (i, j) of the C10g order goes to the ancilla block that is free
earliest (ties: lowest index); B = 1 reproduces the built (shared-block)
circuit exactly.  Per step = (D(2R) - D(R)) / R over the relabeling cycle R,
as qnu.assembly_b.census_per_step.

Sections (run from the qnu-circuits root):
  build   pieces for 11 (z3-flux) and 20 (z4-flux) modes, NT and FT -> parts/
          (about 10 min, mostly the 20-mode pair terms)
  check   (i) serial schedule vs the C10g census per step (N = 3, 4);
          (ii) max-plus schedule vs qnu.resources.nearterm_counts / an
          op-level weighted ASAP on the remapped global circuit (N = 4, 5, 6;
          B = 1 and floor(N/2))
  model   (default) the tables -> l3g.json, l3g.out

  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 3000 \\
      python3 -W ignore analysis/l3g/l3g.py build check model > analysis/l3g/l3g.out'

No change to qnu/ or other analysis folders.
"""
import gzip
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
ROOT = os.path.join(AN, "..")
sys.path.insert(0, ROOT)
PARTS = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "l3g.json")

GRIDS = {"11": "z3-flux", "20": "z4-flux"}
CASE = {"11": "(B) 11 walk", "20": "(B) 20"}
DE = 0.3
DT = 0.1
N_ALL = [2, 3, 4, 5, 6, 8, 12, 16, 24, 32]
EPS = [1e-2, 1e-3]
# Clifford+D measured (analysis/l3cd)
RZ = (4.5, 6.36)
REFL = (13.6, 6.37)
D4 = 4
# op classes
C_NONE, C_T, C_Z9, C_SINGLE, C_GENERAL, C_ND = range(6)
SYNTH = (C_Z9, C_SINGLE, C_GENERAL, C_ND)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def C2(N):
    return N * (N - 1) // 2


def n_layers(N):
    return N - 1 if N % 2 == 0 else N


# --------------------------------------------------------------------------
# build: pieces as compact op lists
# --------------------------------------------------------------------------
def load_c10g():
    """analysis/c10g/c10g.py as a module (its argv parsing is neutralized)."""
    import importlib.util
    argv = sys.argv
    sys.argv = [argv[0]]
    try:
        spec = importlib.util.spec_from_file_location("c10g_mod", os.path.join(AN, "c10g", "c10g.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        sys.argv = argv
    return m


def classify(op):
    """(wires, two-qutrit layers, FT class) of one op, mirroring twirl.census /
    resources.nearterm_counts."""
    from qnu import resources as rs
    w = tuple(op.controls) + tuple(op.targets)
    d2 = 0
    if len(w) >= 2:
        d2 = 3 if (len(w) == 2 and rs.is_swap(op)) else 1
    cls = C_NONE
    if op.U is not None and op.U.shape == (3, 3) and not op.controls:
        k = rs.classify_1q(op.U)["kind"]
        if k == "T":
            cls = C_T
        elif k == "zeta9":
            cls = C_Z9
        elif k == "approx":
            d = np.diag(op.U)
            eq = any(abs(d[i] - d[j]) < 1e-9 for i, j in ((0, 1), (0, 2), (1, 2)))
            cls = C_SINGLE if eq else C_GENERAL
        elif k == "other":
            cls = C_ND
    return [list(w), d2, cls]


def piece_ops(C, mode):
    from qnu import ftmbu as FM, twirl as TW
    if mode == "ft":
        C = FM.realize(C, 1)
    C = TW.merge_1q(C)
    return {"k": C.k, "ops": [classify(op) for op in C.ops]}


def sec_build():
    from qnu import assembly_b as AB
    cg = load_c10g()
    os.makedirs(PARTS, exist_ok=True)
    for gl, g in GRIDS.items():
        M = cg.modes_of(g)
        for mode in ("nt", "ft"):
            fn = os.path.join(PARTS, f"pieces_{gl}_{mode}.json.gz")
            if os.path.exists(fn):
                continue
            var = cg.best_variant(g, DE, mode, "wrapped")
            po = dict(cg.candidates(g, DE)[var], z_label="wrapped")
            if mode == "ft":
                po["ft_opt"] = "mbu"
            t0 = time.time()
            asm = AB.build_assembly_b(M, cg.P, 3, DT, DE, mode=mode, W_cache=cg.CACHE,
                                      pair_design="mux2", pair_opts=po)
            w = len(asm.regs[0])
            rec = {"grid": g, "mode": mode, "variant": var, "w": w, "n_shared": len(asm.shared),
                   "pair": {}, "kin": {}}
            for fr, PT in asm.pair_terms.items():
                L = PT.layout
                # local wire -> role: ('a', reg 0/1, q) for register wires, ('s', idx) for ancillas
                wm = asm.pair_wire_map(0, 1, fr)
                roles = {}
                for lw, gw in wm.items():
                    if gw < 2 * w:
                        roles[lw] = [gw // w, gw % w]
                    else:
                        roles[lw] = [-1, asm.shared.index(gw)]
                rec["pair"][repr(fr)] = dict(piece_ops(PT.circuit, mode), roles={str(a): b for a, b in roles.items()},
                                             k_local=L.k)
            for f, K in asm.kin_local.items():
                rec["kin"][repr(f)] = piece_ops(K, mode)
            with gzip.open(fn, "wt") as fh:
                json.dump(rec, fh)
            log("build", gl, mode, var, "w", w, "shared", len(asm.shared),
                {fr: len(p["ops"]) for fr, p in rec["pair"].items()}, f"{time.time() - t0:.0f}s")


def load_pieces(gl, mode):
    with gzip.open(os.path.join(PARTS, f"pieces_{gl}_{mode}.json.gz"), "rt") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------
# max-plus transfer matrices
# --------------------------------------------------------------------------
def op_weights(op, metrics):
    w, d2, cls = op
    return np.array([d2 if m == "d2" else m.get(cls, 0.0) for m in metrics])


def transfer(piece, metrics):
    """L[p, q, m]: longest path from local wire p to q under metric m (-inf: none)."""
    k = piece["k"]
    M = len(metrics)
    t = np.full((k, k, M), -np.inf)
    for p in range(k):
        t[p, p, :] = 0.0
    W = np.array([op_weights(op, metrics) for op in piece["ops"]]) if piece["ops"] else np.zeros((0, M))
    for op, wv in zip(piece["ops"], W):
        ws = op[0]
        if len(ws) == 1:
            t[ws[0]] += wv
        else:
            new = t[ws].max(axis=0) + wv
            t[ws] = new
    # t[q] is a (sources p, M) array: L[p, q] = t[q, p]
    return np.transpose(t, (1, 0, 2)).copy()


def peak_concurrency(piece, wsyn):
    """Peak number of synthesized gates active at once in the piece's ASAP
    schedule under weights wsyn (class -> T-depth)."""
    tw = {}
    iv = []
    for ws, d2, cls in piece["ops"]:
        s = max(tw.get(q, 0.0) for q in ws)
        e = s + wsyn.get(cls, 0.0)
        for q in ws:
            tw[q] = e
        if cls in SYNTH:
            iv.append((s, e))
    ev = sorted([(s, 1) for s, e in iv] + [(e, -1) for s, e in iv])
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


# --------------------------------------------------------------------------
# step schedule
# --------------------------------------------------------------------------
class Sched:
    def __init__(self, pieces, N, B, metrics, primary):
        from qnu import pairwise as PW, assembly_b as AB
        self.P = pieces
        self.N, self.B = N, B
        self.w = pieces["w"]
        self.ns = pieces["n_shared"]
        self.orders = PW.pair_order_cycle(N, "layers-cyclic")
        self.items = [AB.step_pair_items(o, 2) for o in self.orders]
        self.metrics = metrics
        self.primary = primary
        self.Lp = {float(fr): transfer(p, metrics) for fr, p in pieces["pair"].items()}
        self.Lk = {float(f): transfer(p, metrics) for f, p in pieces["kin"].items()}
        self.roles = {float(fr): {int(a): b for a, b in p["roles"].items()} for fr, p in pieces["pair"].items()}
        self.nw = N * self.w + B * self.ns
        self.T = np.zeros((self.nw, len(metrics)))

    def reg(self, r):
        return list(range(r * self.w, (r + 1) * self.w))

    def block(self, b):
        base = self.N * self.w + b * self.ns
        return list(range(base, base + self.ns))

    def apply(self, L, g):
        tin = self.T[g]                                # (k, M)
        self.T[g] = (tin[:, None, :] + L).max(axis=0)

    def pair(self, i, j, fr):
        # earliest-free block (primary metric)
        fb = [self.T[self.block(b), self.primary].max() for b in range(self.B)]
        b = int(np.argmin(fb))
        ro = self.roles[fr]
        blk = self.block(b)
        ri, rj = self.reg(i), self.reg(j)
        g = []
        for lw in range(len(ro)):
            r, q = ro[lw]
            g.append(ri[q] if r == 0 else rj[q] if r == 1 else blk[q])
        self.apply(self.Lp[fr], g)

    def kin(self, f):
        for r in range(self.N):
            self.apply(self.Lk[f], self.reg(r))

    def run(self, n_steps):
        for j in range(1, n_steps + 1):
            self.kin(0.5 if j == 1 else 1.0)
            for (a, b), fr in self.items[(j - 1) % len(self.items)]:
                self.pair(a, b, fr)
        return self.T.max(axis=0)


def per_step(pieces, N, B, metrics, primary):
    R = len(__import__("qnu.pairwise", fromlist=["x"]).pair_order_cycle(N, "layers-cyclic"))
    d1 = Sched(pieces, N, B, metrics, primary).run(R)
    d2 = Sched(pieces, N, B, metrics, primary).run(2 * R)
    return (d2 - d1) / R


def synth_weights(t_rz, t_ref):
    return {C_T: 1.0, C_Z9: float(D4), C_SINGLE: 2 * t_rz, C_GENERAL: 2 * t_rz, C_ND: 3 * t_ref}


def L3(x):
    return math.log(1 / x) / math.log(3)


# --------------------------------------------------------------------------
# check
# --------------------------------------------------------------------------
def sec_check(R):
    c10g = json.load(open(os.path.join(AN, "c10g", "c10g.json")))["parts"]
    out = {"vs_c10g": [], "vs_oplevel": []}
    for gl, g in GRIDS.items():
        for mode in ("nt", "ft"):
            pcs = load_pieces(gl, mode)
            met = ["d2", {C_T: 1.0}]
            for N in (3, 4):
                d = per_step(pcs, N, 1, met, 0)
                ref = c10g[f"step_{g}_N{N}_{DE}.json"][f"{mode}/wrapped"]["per_step"]
                rec = {"grid": gl, "mode": mode, "N": N, "depth2_sched": float(d[0]),
                       "depth2_c10g": ref["depth2"], "tdepth_sched": float(d[1]),
                       "tdepth_c10g": ref["t_depth"]}
                out["vs_c10g"].append(rec)
                log("check c10g", rec)
    # op-level check on explicit global circuits (11 modes)
    for mode in ("nt", "ft"):
        pcs = load_pieces("11", mode)
        wsyn = synth_weights(100.0, 110.0)
        met = ["d2", wsyn]
        for N in (4, 5, 6):
            for B in sorted({1, N // 2}):
                for n in (1, 2):
                    ms = Sched(pcs, N, B, met, 1)
                    dm = ms.run(n)
                    do = oplevel(pcs, N, B, n, wsyn)
                    rec = {"mode": mode, "N": N, "B": B, "steps": n,
                           "depth2_maxplus": float(dm[0]), "depth2_oplevel": do["depth2"],
                           "depth2_qnu": do["depth2_qnu"],
                           "ftw_maxplus": float(dm[1]), "ftw_oplevel": do["ftw"]}
                    out["vs_oplevel"].append(rec)
                    log("check oplevel", rec)
    R["check"] = out


def oplevel(pcs, N, B, n_steps, wsyn):
    """Explicit global circuit: op-level ASAP (own) and qnu nearterm depth2.
    Blocks chosen with the same earliest-free rule, evaluated on op-level times."""
    from qnu import pairwise as PW, assembly_b as AB, resources as rs
    from qnu.qutrit_sim import Circuit, Op
    w, ns = pcs["w"], pcs["n_shared"]
    orders = PW.pair_order_cycle(N, "layers-cyclic")
    items = [AB.step_pair_items(o, 2) for o in orders]
    nw = N * w + B * ns
    t2 = np.zeros(nw)
    tf = np.zeros(nw)
    gl_ops = []
    SUMU = rs.SUM

    def emit(piece, g):
        for ws, d2, cls in piece["ops"]:
            gw = [g[q] for q in ws]
            s2 = max(t2[q] for q in gw) + d2
            sf = max(tf[q] for q in gw) + wsyn.get(cls, 0.0)
            for q in gw:
                t2[q] = s2
                tf[q] = sf
            if d2:
                # stand-in two-qutrit gate for qnu's depth count (SWAP -> 3 layers)
                if d2 == 3:
                    gl_ops.append(Op("gate", U=rs.SWAP, targets=tuple(gw)))
                elif len(gw) == 2:
                    gl_ops.append(Op("gate", U=SUMU, targets=tuple(gw)))
                else:
                    gl_ops.append(Op("gate", U=np.eye(3 ** len(gw)), targets=tuple(gw)))

    roles = {float(fr): {int(a): b for a, b in p["roles"].items()} for fr, p in pcs["pair"].items()}
    pp = {float(fr): p for fr, p in pcs["pair"].items()}
    kk = {float(f): p for f, p in pcs["kin"].items()}
    for j in range(1, n_steps + 1):
        f = 0.5 if j == 1 else 1.0
        for r in range(N):
            emit(kk[f], list(range(r * w, (r + 1) * w)))
        for (a, b), fr in items[(j - 1) % len(items)]:
            blocks = [list(range(N * w + x * ns, N * w + (x + 1) * ns)) for x in range(B)]
            fb = [max(tf[q] for q in bl) for bl in blocks]
            bl = blocks[int(np.argmin(fb))]
            g = []
            for lw in range(len(roles[fr])):
                rr, q = roles[fr][lw]
                g.append((a * w + q) if rr == 0 else (b * w + q) if rr == 1 else bl[q])
            emit(pp[fr], g)
    d2q = rs.nearterm_counts(Circuit(nw, gl_ops))["depth2"]
    return {"depth2": float(t2.max()), "ftw": float(tf.max()), "depth2_qnu": int(d2q)}


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def b_list(N):
    h = N // 2
    bs = {1, h}
    x = 2
    while x < h:
        bs.add(x)
        x *= 2
    return sorted(bs)


def sec_model(R):
    l3 = json.load(open(os.path.join(AN, "l3", "l3.json")))["tables"]
    cd = {(r["case"], r["N"], r["eps"]): r
          for r in json.load(open(os.path.join(AN, "l3cd", "l3cd.json")))["rows"]}
    ext = {r["N"]: r for r in l3["L3b"]["rows"]}
    from qnu import stateprep  # noqa: F401  (import check only)
    import importlib.util
    spec = importlib.util.spec_from_file_location("l3mod", os.path.join(AN, "l3", "l3.py"))
    l3m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(l3m)

    out = {"rows": [], "pieces": {}}
    for gl in GRIDS:
        pn, pf = load_pieces(gl, "nt"), load_pieces(gl, "ft")
        w, ns = pn["w"], pn["n_shared"]
        assert pf["w"] == w and pf["n_shared"] == ns
        # per-piece reference numbers (single pair term, full dt; kinetic dt)
        info = {"w": w, "n_shared": ns, "variant_nt": pn["variant"], "variant_ft": pf["variant"]}
        for fr in pn["pair"]:
            Ln = transfer(pn["pair"][fr], ["d2"])
            info[f"pair{fr}_depth2_nt"] = float(Ln[..., 0].max())
        for fr in pf["pair"]:
            Lf = transfer(pf["pair"][fr], ["d2", {C_T: 1.0}])
            info[f"pair{fr}_depth2_ft"] = float(Lf[..., 0].max())
            info[f"pair{fr}_tdepth_ft"] = float(Lf[..., 1].max())
            cnt = {c: sum(1 for o in pf["pair"][fr]["ops"] if o[2] == c) for c in range(6)}
            info[f"pair{fr}_counts_ft"] = {"T": cnt[C_T], "zeta9": cnt[C_Z9], "single": cnt[C_SINGLE],
                                           "general": cnt[C_GENERAL], "nondiag": cnt[C_ND]}
        out["pieces"][gl] = info
        for N in N_ALL:
            Bs = b_list(N)
            nlay = n_layers(N)
            P = l3m.pairs_per_step(N)
            anc_prep = l3m.antisym(N)["ancillas"]
            # NT: depth2 for every B
            nt = {B: float(per_step(pn, N, B, ["d2"], 0)[0]) for B in Bs}
            # FT: per eps weights from l3cd's delta
            ftres = {}
            for eps in EPS:
                c = cd[(CASE[gl], N, eps)]
                # the pieces are the C10g (pre-C5k) pair terms: use l3cd's B_FT_preC5k values
                # (its headline (B) FT has the C5k2 pair term since its adoption)
                c = dict(c, **c.get("B_FT_preC5k", {}))
                t_rz, t_ref = c["Trz_CD_meas"], c["Tref_CD_meas"]
                ws = synth_weights(t_rz, t_ref)
                met = [ws, {C_T: 1.0}, "d2"]
                cp = max(peak_concurrency(p, ws) for p in pf["pair"].values())
                ck = max(peak_concurrency(p, ws) for p in pf["kin"].values())
                kw = sum(ws.get(o[2], 0.0) for o in pf["kin"]["1.0"]["ops"] if o[2] in SYNTH)
                pw = sum(ws.get(o[2], 0.0) for o in pf["pair"]["1.0"]["ops"])
                pd = float(transfer(pf["pair"]["1.0"], [ws])[..., 0].max())
                for B in Bs:
                    d = per_step(pf, N, B, met, 0)
                    ftres[(B, eps)] = dict(tdepth_synth=float(d[0]), tdepth_exact=float(d[1]),
                                           depth2_ft=float(d[2]), t_rz=t_rz, t_ref=t_ref,
                                           delta=c["delta_CD_meas"], n_steps=c["n_steps"],
                                           Tcount_step=c["step_CD_meas"], c_pair=cp, c_kin=ck,
                                           kin_work=kw, pair_work=pw, pair_tdepth=pd)
            for B in Bs:
                row = {"grid": gl, "N": N, "B": B, "full_parallel": B == N // 2, "pairs_per_step": P,
                       "layers": 2 * nlay - 1, "pairs_per_layer": N // 2,
                       "depth2_nt": nt[B],
                       "width_nt": w * N + max(B * ns, anc_prep),
                       "width_nt_note": "w N + max(B n_shared, antisymmetrizer ancillas)"}
                for eps in EPS:
                    f = ftres[(B, eps)]
                    tag = f"eps{eps:.0e}"
                    # gadget ancillas: c_pair per block (the pair term's ASAP peak);
                    # the N kinetic diagonals reuse them: bound on the extra depth if
                    # their synthesized work is serialized over the B c_pair slots
                    synth_anc = B * f["c_pair"]
                    kin_extra = N * f["kin_work"] / synth_anc
                    td = f["tdepth_synth"] + kin_extra
                    row[tag] = dict(f, tdepth_synth_asap=f["tdepth_synth"], kin_extra_bound=kin_extra,
                                    tdepth_synth=td, tdepth_total=td * f["n_steps"],
                                    T_per_layer=f["Tcount_step"] / td,
                                    synth_ancillas=synth_anc,
                                    width_ft=w * N + max(B * ns, anc_prep) + synth_anc)
                out["rows"].append(row)
            r1 = [r for r in out["rows"] if r["grid"] == gl and r["N"] == N and r["B"] == 1][0]
            rp = [r for r in out["rows"] if r["grid"] == gl and r["N"] == N and r["full_parallel"]][0]
            log(f"{gl:>2s} N={N:2d} NT d2 {r1['depth2_nt']:9.0f} -> {rp['depth2_nt']:8.0f} "
                f"(x{r1['depth2_nt'] / rp['depth2_nt']:.2f}) width {r1['width_nt']} -> {rp['width_nt']} | "
                f"FT Td(1e-3) {r1['eps1e-03']['tdepth_synth']:.3e} -> {rp['eps1e-03']['tdepth_synth']:.3e} "
                f"(x{r1['eps1e-03']['tdepth_synth'] / rp['eps1e-03']['tdepth_synth']:.2f}) "
                f"width {r1['eps1e-03']['width_ft']} -> {rp['eps1e-03']['width_ft']}")
    # L3's existing parallel-layer depth2 model, for comparison
    out["l3_model"] = {r["N"]: {"B11_depth2_parallel_model": r["B11_depth2_parallel_model"],
                                "B11_nt_depth2": r["B11_nt"]["depth2"],
                                "qutrits_B_serial": r["qutrits_B_serial"],
                                "qutrits_B_parallel": r["qutrits_B_parallel"]} for r in l3["L3b"]["rows"]}
    R["model"] = out


# --------------------------------------------------------------------------
def main():
    secs = [a for a in sys.argv[1:]] or ["model"]
    R = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if "build" in secs:
        sec_build()
    if "check" in secs:
        sec_check(R)
        json.dump(R, open(OUT, "w"), indent=1)
    if "model" in secs:
        sec_model(R)
        json.dump(R, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
