"""C5h: a cheaper flavor stage for the (B) pair term (qnu.muxw), verified and costed.

  python3 analysis/c5h/c5h.py [pair] [ideas] [step] [--dE 0.0,0.3,1.0] [--N 3,4]

Run from the qnu-circuits root.  Writes c5h.json (sections merged; with
--dE / --N only those keys are (re)computed); plot.py draws c5h.png/.pdf.

pair    one (B) pair term, 11 modes, at dE_tol = 0, 0.3, 1: the C5w pair
        term (NEW) against the C5h options (flag='support', junction=True,
        both), near-term (our adder) and fault-tolerant (Clifford+T adder,
        ft_opt='mbu' as L1c2).  Census by piece; the flag forms per layer;
        every circuit checked on all 1089 physical columns (NT at t = 0.37
        and 2.1, FT at t = 0.37; global phase included, leak, clean
        ancillas), FT T counts checked equal on both measurement branches.
ideas   the options that do not pay, with their numbers: one lookup
        h += [a1, a2 not both 0] instead of the top node + square; a
        class-index register (one flag for all layers) and the cost of its
        lookup.
step    assembled (B) step (order 2, layers-cyclic, dt = 0.1), N = 3, 4:
        per-step census (after merge_1q; MBU on the executed branch, both
        branches equal) for NT and FT (ft_opt='mbu', walk kinetic), C5w/L1c2
        vs C5h; circuit vs PairwiseProduct over 3 compiled steps, N = 3
        also 1 step on the plain simulator of the whole circuit.
"""
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, muxw as MW, pairterm as PTm  # noqa: E402
from qnu import twirl as TW, assembly as AY, assembly_b as AB, stateprep as SP  # noqa: E402
from qnu import ftmbu as FM  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "") for a in sys.argv[1:]
            if a.startswith("--"))
SECTIONS = args or ["pair", "ideas", "step"]
WINDOWS = [float(x) for x in opts.get("dE", "0.0,0.3,1.0").split(",")]
NS = [int(x) for x in opts.get("N", "3,4").split(",")]
OUT = os.path.join(HERE, "c5h.json")
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
M11 = grid.modes(3, True)
ZI = {tuple(z): i for i, z in enumerate(M11)}
NEW = dict(sym="y", fit="best", order="search")          # C5w
KEYS = ("sum", "depth2", "T", "t_depth", "single", "general", "nondiag", "zeta9", "rot", "fix",
        "units_ii")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}


class _Cache(dict):
    """W_cache shared by the native and the Clifford+T adder (the trees do
    not depend on the adder; key[3] is the adder name)."""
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
PAIR_VARIANTS = {
    "c5w": {},
    "support": dict(flag="support"),
    "junction": dict(junction=True),
    "support+junction": dict(flag="support", junction=True),
}
if "pair" in SECTIONS:
    out = res.setdefault("pair", {})
    for dE in WINDOWS:
        for mode in ("nt", "ft"):
            for name, kw in PAIR_VARIANTS.items():
                t0 = time.time()
                ft = mode == "ft"
                extra = dict(adder="ours_ft", ft_opt="mbu") if ft else {}
                PT = MW.pair_term_mux2(M11, P, 0.37, dE_tol=dE, W_cache=CACHE, **NEW, **extra, **kw)
                errs, leaks = [], []
                for tt in ((0.37,) if ft else (0.37, 2.1)):
                    PTt = PT if tt == 0.37 else MW.pair_term_mux2(M11, P, tt, dE_tol=dE, W_cache=CACHE,
                                                                  **NEW, **extra, **kw)
                    r = PTm.verify_pair_term(PTt, M11, P, tt, dE_tol=dE)
                    assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24, (dE, mode, name, r)
                    errs.append(r["max_err"])
                    leaks.append(r["max_leak"])
                rec = {"total": cen_branches(PT.circuit) if ft else cen(PT.circuit, merge=True),
                       "err": max(errs), "leak": max(leaks), "pieces": by_piece(PT, ft),
                       "flags": [f.get("flag") for f in PT.info["flavor"]],
                       "junctions_merged": PT.info.get("junctions_merged", 0),
                       "n_layers": PT.info["n_groups"]}
                out[f"{dE}/{mode}/{name}"] = rec
                log("pair", dE, mode, name, f"err {max(errs):.1e}",
                    {k: rec["total"][k] for k in ("sum", "depth2", "T", "rot")},
                    rec["flags"], f"{time.time() - t0:.0f}s")
                save()

# ----------------------------------------------------------------------------
if "ideas" in SECTIONS:
    out = res.setdefault("ideas", {})
    # (a) one lookup h += g(a1, a2), g = [not both zero], instead of the top
    # node (6 SUM) + h += y^2 (3 SUM)
    pts = [(a_, b_) for a_ in range(3) for b_ in range(3)]
    g = {c: int(c != (0, 0)) for c in pts}
    cons = []
    for i, c in enumerate(pts):
        cons.append((i, 1, 0, 2 * np.pi * g[c] / 3))
        cons.append((i, 2, 0, -2 * np.pi * g[c] / 3))
    best = min(MW.walk_cost(MW.fit_lines(pts, cons, 2, method=m_), 2) for m_ in ("rank", "best"))
    out["merged_top_node"] = {"lookup_sum": best, "node_plus_square_sum": 9}
    log("ideas merged top node", out["merged_top_node"])
    # (b) class-index register: l = kappa(Z, z1), one tree T_l multiplexed on
    # l, one flag for all layers.  kappa must be exact on every canonical leaf
    # (value = class index, clipped to 2) with a phase that is constant on each
    # leaf set; cheapest OMP lookup walk over lines of weight <= w.
    n = grid.n_trits_needed(M11)
    zc = PTm.zcode_fn("ours", n)

    def kappa_cost(sets, m, maxw):
        rows = []
        for pts_, gv in sets:
            for x in pts_:
                rows.append(([(x, 1, 1), (x, 0, -1)], 2 * np.pi * gv / 3))
                rows.append(([(x, 2, 1), (x, 0, -1)], -2 * np.pi * gv / 3))
            for x in pts_[1:]:
                rows.append(([(x, 0, 1), (pts_[0], 0, -1)], 0.0))
        cands = list(MW._all_chars(m, maxw))
        Q = np.array(cands)
        B = np.zeros((len(cands), len(rows), 2))
        y = np.zeros(len(rows))
        for i, (terms_, rhs) in enumerate(rows):
            y[i] = rhs
            for x, t_, c_ in terms_:
                s_ = (Q @ np.array(x) + t_) % 3
                for r_ in (1, 2):
                    B[:, i, r_ - 1] += c_ * (s_ == r_)
        wts = np.array([sum(1 for v in q if v) for q in cands], float)
        sel = MW.omp_blocks(B, y, weights=wts)
        return MW.walk_cost({cands[i]: None for i in sel}, m), len(sel)

    for dE in WINDOWS:
        terms = SP.prep_terms(M11, dE, n=n, zcode=zc)
        cnt: dict = {}
        sets = []
        for tm in terms:
            j = cnt.get(tm.Z, 0)
            cnt[tm.Z] = j + 1
            if tm.Z[1] >= 0:
                sets.append(([tuple(tm.zcode) + tuple(c) for c in tm.codes], min(j, 2)))
        m = len(sets[0][0][0])
        rec = {"n_layers": max(cnt.values()), "n_leaves": sum(len(s_[0]) for s_ in sets)}
        for w in (3, 4):
            try:
                rec[f"w{w}"] = dict(zip(("walk_sum", "lines"), kappa_cost(sets, m, w)))
            except RuntimeError as e:
                rec[f"w{w}"] = str(e)
        out[f"kappa/{dE}"] = rec
        log("ideas kappa", dE, rec)
    save()

# ----------------------------------------------------------------------------
# step variants: (mode, pair_opts extra)
VARIANTS = {
    "c5w nt": ("nt", {}),
    "c5h nt": ("nt", dict(flag="support", junction=True)),
    "l1c2 mbu": ("ft", dict(ft_opt="mbu")),
    "c5h mbu": ("ft", dict(ft_opt="mbu", flag="support", junction=True)),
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
                mode, po = VARIANTS[name]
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
