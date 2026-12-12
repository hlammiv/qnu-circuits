"""C5j: flag-aware trees, free inactive labels and global z1 frames for the
(B) pair term (qnu.muxw), verified and costed against C5h.

  python3 analysis/c5j/c5j.py [pair] [step] [--dE 0.0,0.3,1.0] [--N 3,4] [--variants a,b]

Run from the qnu-circuits root, after search.py (its search_order_*.json
files give the searched tree choices).  Writes c5j.json (sections merged);
plot.py draws c5j.png/.pdf.

pair    one (B) pair term, 11 modes, at dE_tol = 0, 0.3, 1, near-term (our
        adder) and fault-tolerant (Clifford+T adder, ft_opt='mbu'):
          c5h        flag='support', junction=True (the C5h circuit);
          auto       + inactive='auto' (same trees);
          order      the flag-aware tree choice (search_order_<dE>_fixed);
          auto+order the flag-aware tree choice made with inactive='auto' and
                     the label diagonal in the objective
                     (search_order_<dE>_auto) + inactive='auto';
          c5j        auto+order or, if cheaper, the best global z1 frame of
                     the frame scan (search_frames_<dE>_auto_best);
          free       inactive='free' (trees pinned on inactive Z; NT only, a
                     negative result).
        Every circuit checked on all 1089 physical columns (NT at t = 0.37
        and 2.1, FT at t = 0.37; global phase, leak), FT T equal on both
        measurement branches.
step    assembled (B) step (order 2, layers-cyclic, dt = 0.1), N = 3, 4, C5h
        vs C5j, NT and FT (MBU, walk kinetic): per-step census after
        merge_1q; circuit vs PairwiseProduct over 3 compiled steps, N = 3
        also 1 step on the plain simulator of the whole circuit.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, muxw as MW, pairterm as PTm  # noqa: E402
from qnu import twirl as TW, assembly as AY, assembly_b as AB  # noqa: E402
from qnu import ftmbu as FM  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "") for a in sys.argv[1:]
            if a.startswith("--"))
SECTIONS = args or ["pair", "step"]
WINDOWS = [float(x) for x in opts.get("dE", "0.0,0.3,1.0").split(",")]
NS = [int(x) for x in opts.get("N", "3,4").split(",")]
OUT = os.path.join(HERE, opts.get("out", "c5j.json"))   # --out: a part file (merge.py)
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
M11 = grid.modes(3, True)
ZI = {tuple(z): i for i, z in enumerate(M11)}
NEW = dict(sym="y", fit="best", order="search")          # C5w trees
C5H = dict(flag="support", junction=True)
KEYS = ("sum", "depth2", "T", "t_depth", "single", "general", "nondiag", "zeta9", "rot", "fix",
        "units_ii")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}


def spec(dE, inact):
    """[(order, fit)] per layer chosen by search.py order --dE dE --inactive inact."""
    fn = os.path.join(HERE, f"search_order_{dE}_{inact}.json")
    return json.load(open(fn))["spec"]


def best_frame(dE):
    """The cheapest searched choice in inactive='auto' mode: the order search
    without a frame (search_order_<dE>_auto) or any frame of the frame scan
    (search_frames_<dE>_auto_best).  Returns (z1_frame, tree_spec, SUM)."""
    o = json.load(open(os.path.join(HERE, f"search_order_{dE}_auto.json")))
    best = ([], o["spec"], o["sum"])
    fn = os.path.join(HERE, f"search_frames_{dE}_auto_best.json")
    if os.path.exists(fn):
        for rec in json.load(open(fn)).values():
            if rec["sum"] < best[2]:
                best = (rec["frame"], rec["spec"], rec["sum"])
    return best


def variants(dE):
    ts = lambda sp: [(tuple(o_), f_) for o_, f_ in sp]
    fr, sp, _ = best_frame(dE)
    v = {"c5h": dict(C5H),
         "order": dict(C5H, tree_spec=ts(spec(dE, "fixed"))),
         "auto": dict(C5H, inactive="auto"),
         "auto+order": dict(C5H, inactive="auto", tree_spec=ts(spec(dE, "auto"))),
         "c5j": dict(C5H, inactive="auto", tree_spec=ts(sp),
                     z1_frame=[tuple(x) for x in fr] or None),
         "free": dict(C5H, inactive="free")}
    return v


class _Cache(dict):
    """W_cache shared by the native and the Clifford+T adder (key[3])."""
    @staticmethod
    def _k(key):
        key = list(key)
        if key[3] == "ours_ft":
            key[3] = "ours"
        return tuple(key)

    def __contains__(self, key):
        return dict.__contains__(self, self._k(key))

    def __getitem__(self, key):
        return dict.__getitem__(self, self._k(key))

    def __setitem__(self, key, v):
        dict.__setitem__(self, self._k(key), v)


CACHE = _Cache()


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
    assert c1["T"] == c2["T"] and c1["sum"] == c2["sum"], (c1, c2)
    return c1


def by_piece(PT, ft):
    out: dict = {}
    for nm, c in PT.pieces.items():
        g = nm.split("[")[0]
        cc = cen(FM.realize(c)) if ft else cen(c)
        p = out.setdefault(g, {k: 0 for k in ("sum", "T", "rot")})
        for k in p:
            p[k] += cc[k]
    return out


# ----------------------------------------------------------------------------
if "pair" in SECTIONS:
    out = res.setdefault("pair", {})
    sel = opts.get("variants")
    for dE in WINDOWS:
        V = variants(dE)
        for mode in ("nt", "ft"):
            for name, kw in V.items():
                if sel and name not in sel.split(","):
                    continue
                if name == "free" and mode == "ft":
                    continue
                t0 = time.time()
                ft = mode == "ft"
                extra = dict(adder="ours_ft", ft_opt="mbu") if ft else {}
                errs, leaks = [], []
                for tt in ((0.37,) if ft else (0.37, 2.1)):
                    PTt = MW.pair_term_mux2(M11, P, tt, dE_tol=dE, W_cache=CACHE, **NEW, **extra,
                                            **kw)
                    if tt == 0.37:
                        PT = PTt
                    r = PTm.verify_pair_term(PTt, M11, P, tt, dE_tol=dE)
                    assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24, (dE, mode, name, r)
                    errs.append(r["max_err"])
                    leaks.append(r["max_leak"])
                fl_ = PT.info["flavor"]
                rec = {"total": cen_branches(PT.circuit) if ft else cen(PT.circuit, merge=True),
                       "err": max(errs), "leak": max(leaks), "pieces": by_piece(PT, ft),
                       "flags": [f.get("flag") for f in fl_],
                       "label_lines": [f["lines"] for f in fl_],
                       "label_sum": sum(f["d_sum"] for f in fl_),
                       "labels": [f.get("labels") for f in fl_],
                       "free_labels": [f.get("free_labels") for f in fl_],
                       "spec": [ti.extra.get("spec") or ti.order for ti in PT.info["tree"]],
                       "frame": kw.get("z1_frame"),
                       "junctions_merged": PT.info.get("junctions_merged", 0),
                       "n_layers": PT.info["n_groups"]}
                out[f"{dE}/{mode}/{name}"] = rec
                log("pair", dE, mode, name, f"err {max(errs):.1e}",
                    {k: rec["total"][k] for k in ("sum", "depth2", "T", "rot")},
                    [f and f["cost"] for f in rec["flags"]], rec["label_lines"],
                    f"{time.time() - t0:.0f}s")
                save()

# ----------------------------------------------------------------------------
LO3 = sorted([ZI[(1, -1)], ZI[(1, 1)], ZI[(2, 0)]])
ORB4 = tuple(sorted(ZI[z] for z in [(1, -1), (1, 0), (1, 1), (3, 0)]))
if "step" in SECTIONS:
    out = res.setdefault("step", {})
    sel = opts.get("variants")
    for N in NS:
        orbs = [tuple(LO3), (LO3[0], LO3[1], 11 + LO3[2])] if N == 3 else [ORB4]
        for dE in WINDOWS:
            V = variants(dE)
            SV = {"c5h nt": ("nt", V["c5h"]), "c5j nt": ("nt", V["c5j"]),
                  "c5h mbu": ("ft", dict(V["c5h"], ft_opt="mbu")),
                  "c5j mbu": ("ft", dict(V["c5j"], ft_opt="mbu"))}
            for name, (mode, po) in SV.items():
                if sel and name not in sel.split(","):
                    continue
                key = f"N{N}/{dE}/{name}"
                t0 = time.time()
                asm = AB.build_assembly_b(M11, P, N, 0.1, dE, mode=mode, W_cache=CACHE,
                                          pair_design="mux2", pair_opts=dict(NEW, **po),
                                          kinetic_design="walk")
                c = AB.census_per_step(asm)
                if po.get("ft_opt") == "mbu":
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
                if N == 3:
                    v, lk = AB.run_direct(asm, 1, rows0)
                    rec["direct_vs_classical_1step"] = float(np.abs(v - cl[1]).max())
                    rec["direct_leak"] = float(lk.max())
                    assert rec["direct_vs_classical_1step"] < 1e-11 and lk.max() < 1e-24
                rec["s"] = time.time() - t0
                out[key] = rec
                log("step", key, {k: rec["per_step"][k] for k in ("sum", "depth2", "T", "rot")},
                    {k: v for k, v in rec.items() if k not in ("per_step", "offset")})
                save()
