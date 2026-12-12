"""K20: the flagsq kinetic layer on the production grids (20-mode flux,
28-mode full), with shared square features (qnu.kinetic.feature_indicators).

  python3 analysis/k20/k20.py [search] [kin] [step] [--N=3] [--dE=0.3]

Run from the qnu-circuits root; writes analysis/k20/k20.json.

Sections
  search  the feature-set search (qnu.kinetic.search_features: local search,
          41 starts) on 11 / 20 / 28 modes, checked against the stored
          production plans, plus an exhaustive scan over all sets of
          r <= 4 squares (none cheaper).
  kin     one kinetic diagonal D(dt = 0.1) per register, mass basis: census
          (SUM, T, rotations by kind, units) of walk, flags (C2), flagsq exact,
          flagsq MBU (both MBU branches, equal T asserted) on 11, 20, 28 modes
          (11 modes also with the opt-in feature indicators).  Every design is
          checked: full kinetic step (PMNS included) on every physical input
          vs evolution.U_kin_1 at t = 0.37 and 1.7 (global phase not fitted,
          ancillas clean, no leak), and for flagsq D vs exp(i kinetic_phases).
  step    one 20-mode FT (B) step (order 2, layers-cyclic, dt = 0.1, MBU pair
          term with the L2d 'flag' tree spec) with the flagsq MBU kinetic:
          census per step (both branches), vs the L2d walk step (l2d.json).
          Not checked against PairwiseProduct here (too slow locally); the
          kinetic layer check of 'kin' covers the change.
"""
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from qnu import grid, hamiltonians as HM, kinetic as KN, evolution as EV  # noqa: E402
from qnu import twirl as TW, ftmbu as FM, assembly_b as AB  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "") for a in sys.argv[1:]
            if a.startswith("--"))
SECTIONS = args or ["search", "kin"]
OUT = os.path.join(HERE, "k20.json")
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
GRIDS = {"z3-flux": (3, True), "z4-flux": (4, True), "z3-full": (3, False)}
KEYS = ("sum", "depth2", "T", "t_depth", "single", "general", "nondiag", "zeta9", "units_ii")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}


def save():
    """Merge this run's records into k20.json (sections may run concurrently)."""
    cur = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for sec, recs in res.items():
        cur.setdefault(sec, {}).update(recs)
    with open(OUT, "w") as fh:
        json.dump(cur, fh, indent=1, default=float)


def log(*a):
    print(*a, flush=True)


def cen(C):
    c = TW.census(C)
    out = {k: int(c[k]) for k in KEYS}
    out["nrot"] = out["single"] + out["general"] + out["nondiag"]
    return out


def cen_branches(C):
    c1, c2 = cen(FM.realize(C, 1)), cen(FM.realize(C, 2))
    assert c1["T"] == c2["T"] and c1["sum"] == c2["sum"], (c1, c2)
    return c1


# ----------------------------------------------------------------------------
if "search" in SECTIONS:
    out = res.setdefault("search", {})
    for g, gz in GRIDS.items():
        ms = grid.modes(*gz)
        n = grid.n_trits_needed(ms)
        t0 = time.time()
        cost, feats = KN.search_features(ms, n)
        rec = dict(M=len(ms), cost=cost, features=[list(f) for f in feats],
                   s_local=round(time.time() - t0, 1))
        if gz in KN._K20_FEATURES:
            assert tuple(feats) == KN._K20_FEATURES[gz], (g, feats)
        Z, masks = KN._setup_features(ms, n)
        forms = list(KN._forms(Z.shape[1]))
        t0 = time.time()
        ex = {}
        for r in range(5):                     # exhaustive: best cost with exactly r squares
            b = None
            for S in itertools.combinations(forms, r):
                c, _ = KN._feature_plan(Z, masks, S, bound=b)
                if b is None or c < b:
                    b = c
            ex[r] = b
            log("search", g, "r =", r, "best", b, f"{time.time() - t0:.0f}s")
        rec["exhaustive_by_r"] = ex
        rec["s_exhaustive"] = round(time.time() - t0, 1)
        out[g] = rec
        log("search", g, rec)
        save()

# ----------------------------------------------------------------------------
if "kin" in SECTIONS:
    out = res.setdefault("kin", {})
    for g, gz in GRIDS.items():
        ms = grid.modes(*gz)
        n = grid.n_trits_needed(ms)
        w = 1 + 2 * n
        designs = [("walk", dict(design="walk"), 0),
                   ("flags", dict(design="flags"), KN.flags_ancillas(n)),
                   ("flagsq exact", dict(design="flagsq"), KN.flagsq_ancillas(n, ms)),
                   ("flagsq mbu", dict(design="flagsq", mbu=True), KN.flagsq_ancillas(n, ms))]
        if g == "z3-flux":
            na = KN.flagsq_ancillas(n, ms, "features")
            designs += [("flagsq+feat exact", dict(design="flagsq", indicators="features"), na),
                        ("flagsq+feat mbu", dict(design="flagsq", mbu=True, indicators="features"), na)]
        for name, kw, na in designs:
            key = f"{g}/{name}"
            if key in out:
                continue
            t0 = time.time()
            k = w + na
            errs, leaks = [], []
            for t in (0.37, 1.7):
                C = KN.kinetic_step(ms, P, t, n, k=k, **kw)
                r = KN.verify_sparse(C, ms, EV.U_kin_1(ms, P, t), n, k)
                assert r["max_err"] < 1e-11 and r["leak"] < 1e-24 and r["n_inputs"] == 3 * len(ms), (key, r)
                errs.append(r["max_err"])
                leaks.append(r["leak"])
            D = KN.kinetic_diag(ms, P, 0.1, n, k=k, **kw)
            if name.startswith("flagsq"):
                tgt = np.diag(np.exp(1j * KN.kinetic_phases(ms, P, 0.1).reshape(-1)))
                r = KN.verify_sparse(D, ms, tgt, n, k)
                assert r["max_err"] < 1e-11 and r["leak"] < 1e-24, (key, r)
                errs.append(r["max_err"])
            rec = cen_branches(D)
            rec.update(M=len(ms), ancillas=na, err=max(errs), leak=max(leaks),
                       s=round(time.time() - t0, 1))
            if name.startswith("flagsq"):
                feats, inds = KN.flagsq_plan(ms, n, kw.get("indicators", "auto"))
                rec["features"] = [list(f) for f in feats]
                rec["indicators"] = [i[0] for i in inds]
            out[key] = rec
            log("kin", key, {kk: rec[kk] for kk in ("sum", "T", "single", "general", "units_ii",
                                                    "ancillas", "err")}, f"{rec['s']:.0f}s")
            save()

# ----------------------------------------------------------------------------
if "step" in SECTIONS:
    out = res.setdefault("step", {})
    N, dE = int(opts.get("N", "3")), float(opts.get("dE", "0.3"))
    g = "z4-flux"
    key = f"{g}_N{N}_{dE}/ft-flagsq"
    l2d = json.load(open(os.path.join(ROOT, "analysis", "l2d", "l2d.json")))
    walk = l2d["step"][f"{g}_N{N}_{dE}"][f"{dE}/ft"]
    spec = [(tuple(o), f) for o, f in l2d["search"][f"{g}_{dE}_{walk['variant']}"]["spec"]]
    po = dict(fit="best", flag="support", junction=True, inactive="auto", sym="y",
              tree_spec=spec, ft_opt="mbu")
    ms = [tuple(z) for z in grid.modes(*GRIDS[g])]
    t0 = time.time()
    asm = AB.build_assembly_b(ms, P, N, 0.1, dE, mode="ft", pair_design="mux2", pair_opts=po,
                              kinetic_design="flagsq", kinetic_opts={"mbu": True})
    log("step built", f"{time.time() - t0:.0f}s")
    c = AB.census_per_step(asm)
    c2 = AB.census_per_step(asm, branch=2)
    assert c2["per_step"]["T"] == c["per_step"]["T"], (c, c2)
    per = {k: c["per_step"][k] for k in KEYS}
    per["nrot"] = per["single"] + per["general"] + per["nondiag"]
    pt = cen_branches(asm.pair_terms[1.0].circuit)
    assert pt["T"] == walk["pair_term"]["T"] and pt["sum"] == walk["pair_term"]["sum"], (pt, walk["pair_term"])
    out[key] = dict(per_step=per, offset={k: c["offset"][k] for k in ("sum", "T")}, qutrits=asm.k,
                    ancillas=c["ancillas"], walk_l2d=dict(per_step=walk["per_step"], qutrits=walk["qutrits"]),
                    pair_term=pt, s=round(time.time() - t0, 1))
    log("step", key, per, "walk (L2d)", {k: walk["per_step"][k] for k in ("sum", "T", "nrot")})
    save()
