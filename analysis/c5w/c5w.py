"""C5w: a cheaper state preparation W (qnu.muxw), verified and costed.

  python3 analysis/c5w/c5w.py [w] [pair] [ablate] [ft] [step] [depth] [g28]

Run from the qnu-circuits root.  Writes c5w.json (sections merged);
plot.py draws c5w.png/.pdf.

w       W alone on 11 modes, treatment (A): old mux W (stateprep.build_W_mux)
        vs muxw.build_W_mux2 variants; check_W on every block; census by
        gate type (twirl.census).
pair    one pair term on 11 modes, (A) and (B) at dE_tol = 0, 0.3, 1: old
        (pairterm.pair_term_circuit design='mux', flavor='fit') vs the new
        default variant NEW; every new circuit checked on all 1089 physical
        columns at t = 0.37 and 2.1 (exact, global phase included, leak).
ablate  one option at a time, (B), 11 modes (sampled columns).
step    assembled (B) Trotter step (assembly_b, order 2, layers-cyclic),
        N = 3, 4 at dE_tol = 0, 0.3, 1: per-step census old vs new (NT and
        FT); circuit vs PairwiseProduct (N = 3: 3 steps compiled + 1 step
        plain simulator; N = 4: 3 steps compiled).
ft      FT census by gate type of one (A) pair term (Clifford+T adder,
        no 1q merging, as analysis/c5/recount_by_type.py): old M/fit vs new
        (general and single-level line gates); Givens rows from c5.
depth   two-qutrit depth vs SUM for n_pivots = 1..5 (pair term, (B) 0.3).
g28     28 modes, treatment (A): W alone (check_W) and pair term (400 sampled
        columns), old vs new (rank fits; sym 'y', 'xy').
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, stateprep as SP, pairterm as PTm  # noqa: E402
from qnu import muxw as MW, twirl as TW, assembly as AY, assembly_b as AB  # noqa: E402

SECTIONS = sys.argv[1:] or ["w", "pair", "ablate", "ft", "step", "depth", "g28"]
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
M11 = grid.modes(3, True)
ZI = {tuple(z): i for i, z in enumerate(M11)}
WINDOWS = [0.0, 0.3, 1.0]
NEW = dict(sym="y", fit="best", order="search")
OUT = os.path.join(HERE, "c5w.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
CACHE: dict = {}
KEYS = ("sum", "depth2", "T", "t_depth", "single", "general", "nondiag", "zeta9", "rot", "fix")


def save():
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=float)


def log(*a):
    print(*a, flush=True)


def cen(C, merge=True):
    c = TW.census(TW.merge_1q(C) if merge else C)
    out = {k: c[k] for k in KEYS}
    out["units_ii"] = c["single"] + 2 * c["general"] + 2 * c["nondiag"]
    return out


def dkey(dE):
    return "A" if dE is None else f"B{dE}"


# ----------------------------------------------------------------------------
if "w" in SECTIONS:
    out = res.setdefault("w", {})
    lay = SP.Layout.standalone(2)
    terms = SP.prep_terms(M11, None, n=2)
    variants = {
        "old mux": None,
        "half": dict(),
        "half+search": dict(order="search"),
        "half+best": dict(fit="best"),
        "half+best+search": dict(fit="best", order="search"),
        "single-level": dict(line_gate="single"),
        "single-level+best": dict(line_gate="single", fit="best"),
        "half+best, 3 pivots": dict(fit="best", n_pivots=3, anc=lay.anc[:2]),
    }
    for name, kw in variants.items():
        t0 = time.time()
        if kw is None:
            W, _ = SP.build_W_mux(terms, lay)
        else:
            W, _ = MW.build_W_mux2(terms, lay, **kw)
        r = SP.check_W(W, terms, lay)
        assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24, (name, r)
        out[name] = dict(cen(W, merge=False), max_err=r["max_err"], max_leak=r["max_leak"])
        log("w", name, out[name], f"{time.time() - t0:.0f}s")
    save()

# ----------------------------------------------------------------------------
if "pair" in SECTIONS:
    out = res.setdefault("pair", {})
    for dE in [None] + WINDOWS:
        t = 0.37
        old = PTm.pair_term_circuit(M11, P, t, dE_tol=dE, design="mux", mode="nt",
                                    adder="ours", flavor="fit", n_pool=4, W_cache=CACHE)
        t0 = time.time()
        new = MW.pair_term_mux2(M11, P, t, dE_tol=dE, W_cache=CACHE, **NEW)
        tb = time.time() - t0
        errs, leaks = [], []
        for tt in (0.37, 2.1):
            PT = new if tt == t else MW.pair_term_mux2(M11, P, tt, dE_tol=dE, W_cache=CACHE, **NEW)
            r = PTm.verify_pair_term(PT, M11, P, tt, dE_tol=dE)
            errs.append(r["max_err"])
            leaks.append(r["max_leak"])
        assert max(errs) < 1e-11 and max(leaks) < 1e-24
        pieces = {}
        for nm, c in new.pieces.items():
            base = nm.split("[")[0]
            grp = {"adder": "adder", "adder^dag": "adder", "Phi^dag": "Phi", "Phi": "Phi",
                   "S": "S", "S^dag": "S", "flavor_head": "flavor", "flavor_tail": "flavor",
                   "flavor": "flavor", "T^dag": "W", "T": "W", "W^dag": "W", "W": "W"}[base]
            pieces[grp] = pieces.get(grp, 0) + TW.census(c)["sum"]
        opieces = {}
        for nm, c in old.pieces.items():
            base = nm.split("[")[0]
            grp = {"adder": "adder", "adder^dag": "adder", "W^dag": "W", "W": "W",
                   "flavor": "flavor"}[base]
            opieces[grp] = opieces.get(grp, 0) + TW.census(c)["sum"]
        out[dkey(dE)] = dict(old=cen(old.circuit), new=cen(new.circuit), new_pieces=pieces,
                             old_pieces=opieces, max_err=max(errs), max_leak=max(leaks),
                             n_layers=new.info["n_groups"], build_s=tb)
        log("pair", dkey(dE), out[dkey(dE)])
        save()

# ----------------------------------------------------------------------------
if "ablate" in SECTIONS:
    out = res.setdefault("ablate", {})
    steps = [
        ("old (C5 mux-layered)", dict(lines="full", phase="layer", flavor_share=False,
                                      label_offsets=False)),
        ("+ half lines", dict(phase="layer", flavor_share=False, label_offsets=False)),
        ("+ shared Phi", dict(flavor_share=False, label_offsets=False)),
        ("+ shared flavor frame", dict(label_offsets=False)),
        ("+ label offsets", dict()),
        ("+ reflection S", dict(sym="y")),
        ("+ value-aware fits", dict(sym="y", fit="best")),
        ("+ order search", dict(sym="y", fit="best", order="search")),
    ]
    cols = np.arange(0, 1089, 5)
    for dE in WINDOWS:
        rows = []
        for name, kw in steps:
            PT = MW.pair_term_mux2(M11, P, 0.37, dE_tol=dE, W_cache=CACHE, **kw)
            r = PTm.verify_pair_term(PT, M11, P, 0.37, dE_tol=dE, cols=cols)
            assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24, (name, r)
            rows.append(dict(name=name, **cen(PT.circuit), max_err=r["max_err"]))
            log("ablate", dE, name, rows[-1]["sum"])
        out[str(dE)] = rows
        save()

# ----------------------------------------------------------------------------
if "ft" in SECTIONS:
    out = res.setdefault("ft", {})
    ref = json.load(open(os.path.join(HERE, "..", "c5", "recount_by_type.json")))["rows"]
    for g in ("G/C3", "G/interleaved", "M/fit"):
        out[f"c5 {g}"] = ref[f"11 {g}"]
    cols = np.arange(0, 1089, 5)
    for dE in (None, 0.0):
        variants = {"old M/fit": None, "new": dict(NEW), "new single-level": dict(NEW, line_gate="single")}
        for name, kw in variants.items():
            if kw is None:
                PT = PTm.pair_term_circuit(M11, P, 0.9, dE_tol=dE, design="mux", mode="ft",
                                           adder="ours_ft", flavor="fit", W_cache=CACHE)
            else:
                PT = MW.pair_term_mux2(M11, P, 0.9, dE_tol=dE, adder="ours_ft", W_cache=CACHE, **kw)
                r = PTm.verify_pair_term(PT, M11, P, 0.9, dE_tol=dE, cols=cols)
                assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24, (name, r)
            c = cen(PT.circuit, merge=False)
            c["units_i"] = c["single"] + c["general"] + c["nondiag"] + c["zeta9"]  # as c5
            out[f"{dkey(dE)} {name}"] = c
            log("ft", dkey(dE), name, c)
        save()

# ----------------------------------------------------------------------------
LO3 = sorted([ZI[(1, -1)], ZI[(1, 1)], ZI[(2, 0)]])
ORB4 = tuple(sorted(ZI[z] for z in [(1, -1), (1, 0), (1, 1), (3, 0)]))
if "step" in SECTIONS:
    out = res.setdefault("step", {})
    for N in (3, 4):
        orbs = [tuple(LO3), (LO3[0], LO3[1], 11 + LO3[2])] if N == 3 else [ORB4]
        for dE in WINDOWS:
            for mode in ("nt", "ft"):
                key = f"N{N}/{dE}/{mode}"
                t0 = time.time()
                asm_o = AB.build_assembly_b(M11, P, N, 0.1, dE, mode=mode, W_cache=CACHE)
                asm_n = AB.build_assembly_b(M11, P, N, 0.1, dE, mode=mode, W_cache=CACHE,
                                            pair_design="mux2", pair_opts=NEW)
                co = AB.census_per_step(asm_o)
                cn = AB.census_per_step(asm_n)
                rec = dict(old={k: co["per_step"][k] for k in KEYS},
                           new={k: cn["per_step"][k] for k in KEYS},
                           old_offset=co["offset"]["sum"], new_offset=cn["offset"]["sum"],
                           qutrits_old=asm_o.k, qutrits_new=asm_n.k)
                if mode == "nt" or N == 3:
                    n_sp = 33
                    rows0 = AB.sorted_rows_b(asm_n, orbs)
                    psi0 = np.stack([AY.slater_state(o, n_sp) for o in orbs], 1)
                    ns = 3
                    r = AB.run_compiled(asm_n, ns, rows0=rows0)
                    cl = AB.classical_states(asm_n, psi0, ns)
                    rec["compiled_vs_classical"] = max(float(np.abs(r["states"][j] - cl[j]).max())
                                                       for j in range(ns + 1))
                    rec["piece_leak"] = r["piece_leak"]
                    assert rec["compiled_vs_classical"] < 1e-11 and r["piece_leak"] < 1e-24
                    if N == 3 and mode == "nt":
                        v, lk = AB.run_direct(asm_n, 1, rows0)
                        rec["direct_vs_classical_1step"] = float(np.abs(v - cl[1]).max())
                        rec["direct_leak"] = float(lk.max())
                        assert rec["direct_vs_classical_1step"] < 1e-11 and lk.max() < 1e-24
                rec["s"] = time.time() - t0
                out[key] = rec
                log("step", key, {k: (rec["old"][k], rec["new"][k]) for k in ("sum", "T", "rot")},
                    {k: v for k, v in rec.items() if k not in ("old", "new")})
                save()

# ----------------------------------------------------------------------------
if "depth" in SECTIONS:
    out = res.setdefault("depth", {})
    for dE in (0.3,):
        rows = []
        for r_ in (1, 2, 3, 4, 5):
            PT = MW.pair_term_mux2(M11, P, 0.37, dE_tol=dE, W_cache=CACHE, n_pivots=r_, **NEW)
            r = PTm.verify_pair_term(PT, M11, P, 0.37, dE_tol=dE, cols=np.arange(0, 1089, 5))
            assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24
            c = cen(PT.circuit)
            trees = sum(TW.census(cc)["sum"] for nm, cc in PT.pieces.items() if nm.startswith("T"))
            tdep = [TW.census(cc)["depth2"] for nm, cc in PT.pieces.items() if nm.startswith("T[")]
            rows.append(dict(n_pivots=r_, sum=c["sum"], depth2=c["depth2"], tree_sum=trees,
                             tree_depth=tdep, max_err=r["max_err"]))
            log("depth", dE, rows[-1])
        out[str(dE)] = rows
        save()

# ----------------------------------------------------------------------------
if "g28" in SECTIONS:
    out = res.setdefault("g28", {})
    M28 = grid.modes(3, False)
    n = grid.n_trits_needed(M28)
    lay = SP.Layout.standalone(n)
    terms = SP.prep_terms(M28, None, n=n)
    t0 = time.time()
    Wo, _ = SP.build_W_mux(terms, lay)
    out["W old"] = cen(Wo, merge=False)
    log("g28", "W old", out["W old"])
    # fit="best" is not run here: its OMP over all lines is too slow at this size
    for name, kw in (("W half", dict()), ("W half+search", dict(order="search"))):
        W, _ = MW.build_W_mux2(terms, lay, **kw)
        r = SP.check_W(W, terms, lay)
        assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24
        out[name] = dict(cen(W, merge=False), max_err=r["max_err"])
        log("g28", name, out[name], f"{time.time() - t0:.0f}s")
    save()
    rng = np.random.default_rng(0)
    cols = np.sort(rng.choice(9 * len(M28) ** 2, size=400, replace=False))
    old = PTm.pair_term_circuit(M28, P, 0.9, design="mux", mode="nt", adder="ours",
                                flavor="fit", W_cache=CACHE)
    out["pair old"] = cen(old.circuit)
    for name, kw in (("pair half", dict()), ("pair sym y", dict(sym="y")),
                     ("pair sym xy", dict(sym="xy"))):
        PT = MW.pair_term_mux2(M28, P, 0.9, W_cache=CACHE, **kw)
        r = PTm.verify_pair_term(PT, M28, P, 0.9, cols=cols)
        assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24, (name, r)
        out[name] = dict(cen(PT.circuit), max_err=r["max_err"], n_cols=len(cols))
        log("g28", name, out[name], f"{time.time() - t0:.0f}s")
        save()
