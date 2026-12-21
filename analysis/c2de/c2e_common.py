"""Shared helpers for analysis/c2de (production pair-term options, diagonal
evaluation).  Pair-term choices are the existing ones (C10g / L2d tree specs,
wrapped Z label), replayed with ``tree_spec``; nothing is re-searched."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from qnu import grid, hamiltonians as HM, muxw as MW, twirl as TW  # noqa: E402
from qnu.qutrit_sim import SUM, SUM_DAG  # noqa: E402

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
GRIDS = {"z3-flux": (3, True), "z4-flux": (4, True), "z3-full": (3, False)}
MLABEL = {"z3-flux": 11, "z4-flux": 20, "z3-full": 28}


def modes_of(g):
    return [tuple(z) for z in grid.modes(*GRIDS[g])]


def candidates(g, dE):
    """{variant: pair_opts}: as analysis/c10g/c10g.py candidates()."""
    ts = lambda sp: [(tuple(o_), f_) for o_, f_ in sp]
    if g == "z3-flux":
        c5j = os.path.join(ROOT, "analysis", "c5j")
        o = json.load(open(os.path.join(c5j, f"search_order_{dE}_auto.json")))
        best = ([], o["spec"], o["sum"])
        for rec in json.load(open(os.path.join(c5j, f"search_frames_{dE}_auto_best.json"))).values():
            if rec["sum"] < best[2]:
                best = (rec["frame"], rec["spec"], rec["sum"])
        base = dict(sym="y", fit="best", order="search", flag="support", junction=True,
                    inactive="auto")
        return {"both": dict(base, tree_spec=ts(o["spec"])),
                "c5j": dict(base, tree_spec=ts(best[1]),
                            z1_frame=[tuple(x) for x in best[0]] or None)}
    srch = json.load(open(os.path.join(ROOT, "analysis", "l2d", "l2d.json")))["search"]
    base = dict(fit="best", flag="support", junction=True, inactive="auto",
                sym="y" if GRIDS[g][1] else "xy")
    return {var: dict(base, tree_spec=ts(srch[f"{g}_{dE}_{var}"]["spec"]))
            for var in ("search", "flag")}


def best_variant(g, dE, mode):
    """The C10g choice (wrapped label): fewest SUM (NT) / fewest T (FT)."""
    fn = os.path.join(ROOT, "analysis", "c10g", "parts", f"pair_{g}_{dE}.json")
    if not os.path.exists(fn):
        return None
    pr = json.load(open(fn))
    cands = [(k.split("/")[0], r) for k, r in pr.items() if k.endswith(f"/{mode}/wrapped")]
    if not cands:
        return None
    kf = (lambda r: (r["sum"], r["depth2"])) if mode == "nt" else \
        (lambda r: (r["T"], r["units_ii"], r["sum"]))
    return min(cands, key=lambda vr: kf(vr[1]))[0]


def pair_opts(g, dE, mode):
    var = best_variant(g, dE, mode)
    cands = candidates(g, dE)
    if var is None:
        var = "flag" if "flag" in cands else sorted(cands)[0]
    po = dict(cands[var], z_label="wrapped")
    if mode == "ft":
        po["ft_opt"] = "mbu"
    return var, po


def best_pair_term(g, dE, t, mode="nt", W_cache=None, **extra):
    var, po = pair_opts(g, dE, mode)
    adder = "ours" if mode == "nt" else "ours_ft"
    PT = MW.pair_term_mux2(modes_of(g), P, t, dE_tol=dE, adder=adder, W_cache=W_cache,
                           **po, **extra)
    return PT, var


def diag_fn(C, wires):
    """Phase grid function of a circuit of SUM / SUM^dag and uncontrolled
    single-qutrit diagonals restricted to ``wires`` (it must act as a
    diagonal there: every wire returns to its input value)."""
    wires = list(wires)
    pos = {w: i for i, w in enumerate(wires)}
    m = len(wires)
    X = np.array(np.unravel_index(np.arange(3 ** m), (3,) * m)).T.astype(np.int64)
    V = X.copy()
    ph = np.zeros(len(X))
    for op in C.ops:
        w = tuple(op.controls) + tuple(op.targets)
        if op.controls:
            raise ValueError("controlled op in a diagonal")
        if len(op.targets) == 2:
            if np.array_equal(op.U, SUM):
                s = 1
            elif np.array_equal(op.U, SUM_DAG):
                s = -1
            else:
                raise ValueError("two-qutrit gate is not SUM")
            c, t = (pos[x] for x in op.targets)
            V[:, t] = (V[:, t] + s * V[:, c]) % 3
        else:
            d = np.diag(op.U)
            if np.abs(op.U - np.diag(d)).max() > 1e-12:
                raise ValueError("non-diagonal 1q gate")
            ph += np.angle(d)[V[:, pos[op.targets[0]]]]
    if not np.array_equal(V, X):
        raise ValueError("circuit is not diagonal on these wires")
    return ph.reshape((3,) * m)


def cen(C, merge=True):
    keys = ("sum", "depth2", "T", "t_depth", "single", "general", "nondiag", "zeta9", "rot", "fix",
            "units_ii")
    c = TW.census(TW.merge_1q(C) if merge else C)
    out = {k: int(c[k]) for k in keys}
    out["nrot"] = out["single"] + out["general"] + out["nondiag"]
    return out
