"""L1c2: fault-tolerant (and near-term) cost of the assembled (B) Trotter step.

  python3 analysis/l1c2/l1c2.py [pieces] [kin] [node] [step] [--dE 0.0,0.3,1.0] [--N 3,4]

Run from the qnu-circuits root.  Writes l1c2.json (sections merged; with
--dE / --N only those keys are (re)computed); plot.py draws l1c2.png/.pdf.

pieces  one (B) pair term, 11 modes, Clifford+T adder: census by piece for
        the C5w pair term (NEW) and the L1c2 FT options (ft_opt 'exact',
        'mbu', + ft_negate), general and single-level line gates; every
        circuit checked on all 1089 physical columns (t = 0.37).
kin     kinetic diagonal on one register: walk, flags (C2), flagsq exact /
        mbu (L1c2); verify_sparse on all 33 inputs at t = 0.3 and 1.7.
node    near-term check for the flavor flag tree: fewest SUM of one native
        zero-flag node (fresh target, phases on the controls free) over all
        2^8 nonzero value patterns (line fits, muxw.fit_lines).
step    assembled (B) step (order 2, layers-cyclic, dt = 0.1), N = 3, 4 at
        dE_tol = 0, 0.3, 1 for the variants VARIANTS: per-step census (after
        merge_1q; MBU counted on the executed branch, checked equal for both
        outcomes), and the circuit vs PairwiseProduct (3 steps compiled; N = 3
        also 1 step on the plain simulator of the whole circuit).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, muxw as MW, pairterm as PTm  # noqa: E402
from qnu import twirl as TW, assembly as AY, assembly_b as AB, kinetic as KN  # noqa: E402
from qnu import ftmbu as FM, evolution as EV  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "") for a in sys.argv[1:]
            if a.startswith("--"))
SECTIONS = args or ["pieces", "kin", "node", "step"]
WINDOWS = [float(x) for x in opts.get("dE", "0.0,0.3,1.0").split(",")]
NS = [int(x) for x in opts.get("N", "3,4").split(",")]
OUT = os.path.join(HERE, opts.get("out", "l1c2.json"))
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
M11 = grid.modes(3, True)
ZI = {tuple(z): i for i, z in enumerate(M11)}
NEW = dict(sym="y", fit="best", order="search")
KEYS = ("sum", "depth2", "T", "t_depth", "single", "general", "nondiag", "zeta9", "rot", "fix",
        "units_ii")
CACHE: dict = {}
res = json.load(open(OUT)) if os.path.exists(OUT) else {}


def save():
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=float)


def log(*a):
    print(*a, flush=True)


def cen(C, merge=False):
    c = TW.census(TW.merge_1q(C) if merge else C)
    return {k: c[k] for k in KEYS}


def cen_branches(C, merge=False):
    c1, c2 = cen(FM.realize(C, 1), merge), cen(FM.realize(C, 2), merge)
    assert c1["T"] == c2["T"], (c1, c2)
    return c1


# ----------------------------------------------------------------------------
PAIR_VARIANTS = {
    "c5w": {},
    "exact": dict(ft_opt="exact"),
    "mbu": dict(ft_opt="mbu"),
    "mbu+neg": dict(ft_opt="mbu", ft_negate=True),
}
if "pieces" in SECTIONS:
    out = res.setdefault("pieces", {})
    for dE in WINDOWS:
        for lg in ("general", "single"):
            for name, kw in PAIR_VARIANTS.items():
                t0 = time.time()
                PT = MW.pair_term_mux2(M11, P, 0.37, dE_tol=dE, adder="ours_ft", W_cache=CACHE,
                                       line_gate=lg, **NEW, **kw)
                r = PTm.verify_pair_term(PT, M11, P, 0.37, dE_tol=dE)
                assert r["max_err"] < 1e-12 and r["max_leak"] < 1e-24, (dE, lg, name, r)
                rec = {"total": cen_branches(PT.circuit), "err": r["max_err"],
                       "leak": r["max_leak"], "pieces": {}}
                for nm, c in PT.pieces.items():
                    g = nm.split("[")[0]
                    cc = cen(FM.realize(c))
                    p = rec["pieces"].setdefault(g, {k: 0 for k in ("sum", "T", "units_ii")})
                    for k in p:
                        p[k] += cc[k]
                out[f"{dE}/{lg}/{name}"] = rec
                log("pieces", dE, lg, name, f"err {r['max_err']:.1e}", rec["total"],
                    {g: v["T"] for g, v in rec["pieces"].items()}, f"{time.time() - t0:.0f}s")
                save()

# ----------------------------------------------------------------------------
if "kin" in SECTIONS:
    out = res.setdefault("kin", {})
    n = grid.n_trits_needed(M11)
    w = 1 + 2 * n
    for name, kw in (("walk", dict(design="walk")), ("flags", dict(design="flags")),
                     ("flagsq exact", dict(design="flagsq")),
                     ("flagsq mbu", dict(design="flagsq", mbu=True))):
        errs = []
        for t in (0.3, 1.7):
            C = KN.kinetic_step(M11, P, t, n, k=w + 5, mass_basis=False, **kw)
            r = KN.verify_sparse(C, M11, EV.U_kin_1(M11, P, t), n, w + 5)
            assert r["max_err"] < 1e-12 and r["leak"] < 1e-24, (name, r)
            errs.append(r["max_err"])
        D = KN.kinetic_diag(M11, P, 0.1, n, k=w + 5, **kw)
        rec = cen_branches(D)
        rec["ancillas"] = 0 if name == "walk" else 5
        rec["err"] = max(errs)
        if name.startswith("flagsq"):
            rec["indicators"] = [i[0] for i in KN.class_indicators(M11, n)]
        out[name] = rec
        log("kin", name, rec)
    save()

# ----------------------------------------------------------------------------
if "node" in SECTIONS:
    import itertools
    pts = [(a, b) for a in range(3) for b in range(3)]
    best = None
    for gv in itertools.product((1, 2), repeat=8):
        g = dict(zip(pts[1:], gv))
        g[(0, 0)] = 0
        cons = []
        for i, c in enumerate(pts):
            cons.append((i, 1, 0, 2 * np.pi * g[c] / 3))
            cons.append((i, 2, 0, -2 * np.pi * g[c] / 3))
        for meth in ("rank", "best"):
            Ls = MW.fit_lines(pts, cons, 2, method=meth)
            wc = MW.walk_cost(Ls, 2)
            if best is None or wc < best[0]:
                best = (wc, list(gv), meth)
    res["node"] = {"min_sum": best[0], "pattern": best[1], "method": best[2],
                   "c3_node_sum": 6}
    log("node", res["node"])
    save()

# ----------------------------------------------------------------------------
# step variants: (label, mode, kinetic_design, kinetic_opts, pair_opts extra)
VARIANTS = {
    "c5w nt": ("nt", "walk", {}, {}),
    "c5w": ("ft", "walk", {}, {}),
    "flags": ("ft", "flags", {}, {}),
    "single": ("ft", "walk", {}, dict(line_gate="single")),
    "exact": ("ft", "flagsq", {}, dict(ft_opt="exact")),
    "mbu walk": ("ft", "walk", {}, dict(ft_opt="mbu")),
    "mbu": ("ft", "flagsq", {"mbu": True}, dict(ft_opt="mbu")),
    "mbu single": ("ft", "flagsq", {"mbu": True}, dict(ft_opt="mbu", line_gate="single")),
    "mbu+neg": ("ft", "flagsq", {"mbu": True}, dict(ft_opt="mbu", ft_negate=True)),
}
LO3 = sorted([ZI[(1, -1)], ZI[(1, 1)], ZI[(2, 0)]])
ORB4 = tuple(sorted(ZI[z] for z in [(1, -1), (1, 0), (1, 1), (3, 0)]))
if "step" in SECTIONS:
    out = res.setdefault("step", {})
    sel = opts.get("variants")
    names = sel.split(",") if sel else list(VARIANTS)
    for N in NS:
        orbs = [tuple(LO3), (LO3[0], LO3[1], 11 + LO3[2])] if N == 3 else [ORB4]
        for dE in WINDOWS:
            for name in names:
                mode, kd, ko, po = VARIANTS[name]
                key = f"N{N}/{dE}/{name}"
                t0 = time.time()
                asm = AB.build_assembly_b(M11, P, N, 0.1, dE, mode=mode, W_cache=CACHE,
                                          pair_design="mux2", pair_opts=dict(NEW, **po),
                                          kinetic_design=kd, kinetic_opts=ko)
                c = AB.census_per_step(asm)
                if mode == "ft" and (po.get("ft_opt") == "mbu" or ko.get("mbu")):
                    c2 = AB.census_per_step(asm, branch=2)
                    assert c2["per_step"]["T"] == c["per_step"]["T"]
                rec = {"per_step": {k: c["per_step"][k] for k in KEYS},
                       "offset": {k: c["offset"][k] for k in ("sum", "T")},
                       "qutrits": asm.k, "ancillas": c["ancillas"]}
                rows0 = AB.sorted_rows_b(asm, orbs)
                psi0 = np.stack([AY.slater_state(o, 33) for o in orbs], 1)
                ns = 3
                r = AB.run_compiled(asm, ns, rows0=rows0)
                cl = AB.classical_states(asm, psi0, ns)
                rec["compiled_vs_classical"] = max(float(np.abs(r["states"][j] - cl[j]).max())
                                                   for j in range(ns + 1))
                rec["piece_leak"] = r["piece_leak"]
                assert rec["compiled_vs_classical"] < 1e-11 and r["piece_leak"] < 1e-24, rec
                if N == 3 and name in ("flags", "mbu", "mbu single", "exact", "mbu+neg"):
                    v, lk = AB.run_direct(asm, 1, rows0)
                    rec["direct_vs_classical_1step"] = float(np.abs(v - cl[1]).max())
                    rec["direct_leak"] = float(lk.max())
                    assert rec["direct_vs_classical_1step"] < 1e-11 and lk.max() < 1e-24
                rec["s"] = time.time() - t0
                out[key] = rec
                log("step", key, {k: rec["per_step"][k] for k in ("sum", "T", "t_depth",
                                                                  "units_ii", "rot")},
                    {k: v for k, v in rec.items() if k not in ("per_step", "offset")})
                save()
