"""C10h: the flag-aware tree search rerun with the wrapped Z label (C10g).

  python3 analysis/c10h/c10h.py <section> [--grid=z4-flux] [--dE=0.3] [--frame=none|c5j|i,j,s;...]
                                [--K=4] [--N=3,4] [--verify=N,dE] [--cols=all|<k>]

Run from the qnu-circuits root.  Grids as C10g: z3-flux (11 modes), z4-flux
(20 modes); z2-flux (4 modes) for smoke tests.  Params(mu=0.3, dm21=0.3,
dm31=1.0).  Pair-term options as C5j / L2d (sym 'y', fit 'best',
flag='support', junction=True, inactive='auto') with z_label='wrapped'.
Bulky outputs go to parts/; the searched specs to search_<grid>_<dE>_<tag>.json
next to this file.

Sections
  search  pair_term_mux2(..., order='flag', z_label='wrapped'): per layer, all
          24 z1-trit orders x fits ('best', 'rank'), objective
          2 SUM(T) + 2 flag SUM + SUM(D_j) (as C5j 'both' / L2d 'flag').  With
          the wrapped label every label-keyed piece of that objective (tree
          multiplexing on PrepTerm.zcode, flag support rows, D_j and its
          pruning, the inactive-label test) runs on the wrapped codes.
          --frame=c5j: inside C5j's best z1 frame of that window (11 modes);
          --frame=i,j,s;...: an explicit frame.  Records spec, NT census of the
          whole pair term (after merge_1q) and the per-layer search tables.
  refine  coordinate descent on the FULL pair-term NT SUM (adder, Phi, S,
          frame, flavor, junction merges, compensation included): from the
          searched spec, per layer, the top --K candidates of that layer's
          search table (by the searched objective; --K=all: every one) are
          built as whole pair terms with the other layers fixed; the cheapest
          (SUM, depth2) is kept; sweeps until no change.
  pair    every candidate of a window (C10g's wrapped choices replayed, every
          search_* / refine_* spec): NT (t = 0.37) and FT (adder 'ours_ft',
          ft_opt 'mbu', both branches) census.  Candidates that beat C10g
          (NT SUM or FT T) are checked against U_pair_rank1 on all physical
          columns (NT at t = 0.37 and 2.1, FT at 0.37), as C10g.
  step    assembled order-2 step (assembly_b, layers-cyclic, dt = 0.1, walk
          kinetic) per window with the best NT / FT pair term of `pair`, for
          --N.  --verify=N,dE: that step is also checked (compiled vs
          PairwiseProduct over 3 steps, two Slater states, as C10g).
  merge   parts/*.json -> c10h.json, with the before -> after tables.
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from qnu import grid, hamiltonians as HM, muxw as MW, pairterm as PTm  # noqa: E402
from qnu import twirl as TW, assembly as AY, assembly_b as AB, ftmbu as FM  # noqa: E402

# the FFT OMP engine gives the same circuits op for op on these 2D grids (C5i;
# rechecked on 11 / 20 / 28 modes) and is 1-10x faster
MW.set_omp_engine("fft")

PARTS = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "c10h.json")
C10G = os.path.join(ROOT, "analysis", "c10g", "c10g.json")
C5J = os.path.join(ROOT, "analysis", "c5j")
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
GRIDS = {"z2-flux": (2, True), "z3-flux": (3, True), "z4-flux": (4, True)}
T_PAIR = (0.37, 2.1)
DT_STEP = 0.1
KEYS = ("sum", "depth2", "T", "t_depth", "single", "general", "nondiag", "zeta9", "rot", "fix",
        "units_ii")
BASE = dict(sym="y", fit="best", flag="support", junction=True, inactive="auto",
            z_label="wrapped")

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "") for a in sys.argv[1:]
            if a.startswith("--"))
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def dump(obj, fn):
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    with open(fn + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(fn + ".tmp", fn)


def load(fn):
    return json.load(open(fn)) if os.path.exists(fn) else None


def modes_of(g):
    return [tuple(z) for z in grid.modes(*GRIDS[g])]


def cen(C, merge=True):
    c = TW.census(TW.merge_1q(C) if merge else C)
    out = {k: int(c[k]) for k in KEYS}
    out["nrot"] = out["single"] + out["general"] + out["nondiag"]
    return out


def cen_branches(C):
    c1, c2 = cen(FM.realize(C, 1)), cen(FM.realize(C, 2))
    assert c1["T"] == c2["T"] and c1["sum"] == c2["sum"], (c1, c2)
    return c1


class _Cache(dict):
    """W_cache shared by the native and the Clifford+T adder (as C5j / L2d / C10g)."""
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


def ts(sp):
    return [(tuple(o), f) for o, f in sp]


def c5j_frame(dE):
    best = None
    for rec in json.load(open(os.path.join(C5J, f"search_frames_{dE}_auto_best.json"))).values():
        if best is None or rec["sum"] < best[1]:
            best = (rec["frame"], rec["sum"])
    return [tuple(x) for x in best[0]]


def frame_opt(dE):
    f = opts.get("frame", "none")
    if f == "none":
        return None, "noframe"
    fr = c5j_frame(dE) if f == "c5j" else [tuple(int(x) for x in op.split(","))
                                            for op in f.split(";")]
    return fr, "f" + "_".join("".join(str(int(x)) for x in op) for op in fr)


def spec_file(g, dE, tag):
    return os.path.join(HERE, f"search_{g}_{dE}_{tag}.json")


def build(M, dE, spec, frame, t=T_PAIR[0], ft=False):
    ftkw = dict(adder="ours_ft", ft_opt="mbu") if ft else {}
    return MW.pair_term_mux2(M, P, t, dE_tol=dE, W_cache=CACHE, tree_spec=ts(spec),
                             z1_frame=frame or None, **BASE, **ftkw)


def _check_wrapped(PT, M):
    nZ = tuple(PTm.wrapped_z_trits(M))
    assert PT.info["z_label"] == ("wrapped", nZ), PT.info.get("z_label")
    assert len(PT.layout.Zx) == nZ[0] and len(PT.layout.Zy) == nZ[1]


# ============================================================================ search
def sec_search():
    g, dE = opts["grid"], float(opts["dE"])
    M = modes_of(g)
    fr, tag = frame_opt(dE)
    t0 = time.time()
    PT = MW.pair_term_mux2(M, P, T_PAIR[0], dE_tol=dE, order="flag", z1_frame=fr, **BASE)
    _check_wrapped(PT, M)
    spec = [list(ti.extra["spec"]) for ti in PT.info["tree"]]
    tabs = [ti.extra["search"] for ti in PT.info["tree"]]
    c = cen(PT.circuit)
    best = [min(tb, key=lambda r: r["obj"]) for tb in tabs]
    rec = dict(grid=g, M=len(M), dE=dE, frame=fr, tag=tag, z_label=PT.info["z_label"],
               spec=spec, nt=c, objective=sum(b["obj"] for b in best),
               layer_obj=[dict(tree_sum=b["tree_sum"], flag_cost=b["flag_cost"], d_sum=b["extra"],
                               obj=b["obj"]) for b in best],
               flags=[f.get("flag") for f in PT.info["flavor"]],
               label_lines=[f["lines"] for f in PT.info["flavor"]],
               d_sum=[f["d_sum"] for f in PT.info["flavor"]],
               n_layers=PT.info["n_groups"], s=round(time.time() - t0, 1))
    dump(rec, spec_file(g, dE, tag))
    dump(dict(rec, tables=tabs), os.path.join(PARTS, f"search_{g}_{dE}_{tag}.json"))
    log("search", g, dE, tag, "SUM", c["sum"], "obj", rec["objective"], "spec", spec,
        f"{rec['s']:.0f}s")


# ============================================================================ refine
def sec_refine():
    """Coordinate descent on the whole pair-term NT SUM (the searched objective
    leaves out the adder (tree independent), Phi and its compensation (they
    depend on the leaf phases of every tree), S, the junction merges)."""
    g, dE = opts["grid"], float(opts["dE"])
    M = modes_of(g)
    fr, tag = frame_opt(dE)
    s = load(os.path.join(PARTS, f"search_{g}_{dE}_{tag}.json"))
    K = opts.get("K", "4")
    fn = os.path.join(PARTS, f"refine_{g}_{dE}_{tag}.json")
    rec = load(fn) or dict(grid=g, dE=dE, frame=fr, tag=tag, K=K, evals={}, sweeps=[])
    evals = rec["evals"]

    def full(spec):
        key = json.dumps(spec)
        if key not in evals:
            t0 = time.time()
            PT = build(M, dE, spec, fr)
            c = cen(PT.circuit)
            evals[key] = dict(sum=c["sum"], depth2=c["depth2"], s=round(time.time() - t0, 1))
            dump(rec, fn)
        e = evals[key]
        return (e["sum"], e["depth2"])

    cur = [list(x) for x in s["spec"]]
    start = full(cur)
    log("refine", g, dE, tag, "start", start)
    for sweep in range(4):
        changed = False
        for j, tab in enumerate(s["tables"]):
            cands = sorted(tab, key=lambda r: (r["obj"], r["nodes"]))
            if K != "all":
                cands = cands[:int(K)]
            opts_j = [[list(r["order"]), r["fit"]] for r in cands]
            if cur[j] not in opts_j:
                opts_j.insert(0, cur[j])
            best = (full(cur), cur[j])
            for oj in opts_j:
                sp = [list(x) for x in cur]
                sp[j] = oj
                v = full(sp)
                if v < best[0]:
                    best = (v, oj)
            if best[1] != cur[j]:
                cur[j] = best[1]
                changed = True
            log("refine", g, dE, tag, "sweep", sweep, "layer", j, best[0], "evals", len(evals))
        rec["sweeps"].append(dict(spec=[list(x) for x in cur], nt=full(cur)))
        dump(rec, fn)
        if not changed:
            break
    rec.update(start_spec=s["spec"], start=start, spec=cur, nt=full(cur), done=True)
    dump(rec, fn)
    out = dict(grid=g, M=len(M), dE=dE, frame=fr, tag=tag + "_refined", K=K, spec=cur,
               nt_sum=rec["nt"][0], nt_depth2=rec["nt"][1], searched_spec=s["spec"],
               searched_nt_sum=start[0], n_evals=len(evals))
    dump(out, spec_file(g, dE, tag + "_refined"))
    log("refine", g, dE, tag, start, "->", rec["nt"], cur)


# ============================================================================ pair
def c10g_baseline(g, dE):
    """C10g's wrapped best choice per mode (variant, spec, frame, census)."""
    j = json.load(open(C10G))
    pr = j["parts"][f"pair_{g}_{dE}.json"]
    out = {}
    for mode in ("nt", "ft"):
        v = j["summary"]["pair"][f"{g}/{dE}/{mode}"]["wrapped"]["variant"]
        r = pr[f"{v}/{mode}/wrapped"]
        out[mode] = dict(variant=v, spec=r["spec"], frame=r["frame"], census=r)
    return out


def candidates(g, dE):
    out = {}
    if g in ("z3-flux", "z4-flux"):
        for mode, b in c10g_baseline(g, dE).items():
            out.setdefault(f"c10g:{b['variant']}", (b["spec"], b["frame"]))
    for fn in sorted(glob.glob(os.path.join(HERE, f"search_{g}_{dE}_*.json"))):
        r = json.load(open(fn))
        out[r["tag"]] = (r["spec"], r["frame"])
    return out


def _cols(M):
    ncol = 9 * M ** 2
    k = opts.get("cols", "all")
    if k == "all":
        return None, ncol
    k = int(k)
    return np.sort(np.random.default_rng(0).choice(ncol, size=min(k, ncol), replace=False)), ncol


def sec_pair():
    g, dE = opts["grid"], float(opts["dE"])
    M = modes_of(g)
    fn = os.path.join(PARTS, f"pair_{g}_{dE}.json")
    out = load(fn) or {}
    base = c10g_baseline(g, dE) if g in ("z3-flux", "z4-flux") else None
    cols, ncol = _cols(len(M))
    for var, (spec, fr) in candidates(g, dE).items():
        for mode in ("nt", "ft"):
            key = f"{var}/{mode}"
            if key in out:
                continue
            t0 = time.time()
            PT = build(M, dE, spec, fr, ft=mode == "ft")
            _check_wrapped(PT, M)
            c = cen_branches(PT.circuit) if mode == "ft" else cen(PT.circuit)
            rec = dict(c, qutrits=PT.layout.k, spec=spec, frame=fr,
                       label_sum=sum(f["d_sum"] for f in PT.info["flavor"]),
                       flag_cost=[f["flag"]["cost"] for f in PT.info["flavor"]])
            if base is not None:
                b = base[mode]["census"]
                rec["beats_c10g"] = (c["sum"] < b["sum"]) if mode == "nt" else (c["T"] < b["T"])
                if var.startswith("c10g:") and var[5:] == base[mode]["variant"]:
                    assert all(c[k_] == b[k_] for k_ in ("sum", "depth2", "T", "rot")), (c, b)
            if base is None or rec["beats_c10g"]:
                errs, leaks = [], []
                for tt in (T_PAIR if mode == "nt" else T_PAIR[:1]):
                    if tt != T_PAIR[0]:
                        PT = build(M, dE, spec, fr, t=tt, ft=mode == "ft")
                    r = PTm.verify_pair_term(PT, M, P, tt, dE_tol=dE, cols=cols)
                    assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24, (g, dE, key, r)
                    errs.append(float(r["max_err"]))
                    leaks.append(float(r["max_leak"]))
                rec.update(max_err=max(errs), max_leak=max(leaks),
                           times=list(T_PAIR if mode == "nt" else T_PAIR[:1]),
                           n_cols=ncol if cols is None else len(cols), n_cols_total=ncol)
            rec["s"] = round(time.time() - t0, 1)
            out[key] = rec
            dump(out, fn)
            log("pair", g, dE, key, {k: rec[k] for k in ("sum", "depth2", "T", "nrot", "qutrits")},
                "beats" if rec.get("beats_c10g") else "", f"err {rec.get('max_err', '-')}",
                f"{rec['s']:.0f}s")


def best_variant(g, dE, mode):
    pr = load(os.path.join(PARTS, f"pair_{g}_{dE}.json")) or {}
    # eligible: C10g's own choices (verified by C10g) and the checked candidates
    # (only those that beat C10g on NT SUM / FT T are checked)
    cands = [(k.split("/")[0], r) for k, r in pr.items() if k.endswith(f"/{mode}")
             and (k.startswith("c10g:") or "max_err" in r)]
    kf = (lambda r: (r["sum"], r["depth2"])) if mode == "nt" else \
        (lambda r: (r["T"], r["units_ii"], r["sum"]))
    return min(cands, key=lambda vr: kf(vr[1]))


# ============================================================================ step
LO = {3: [(1, -1), (1, 1), (2, 0)], 4: [(1, -1), (1, 0), (1, 1), (3, 0)]}


def sec_step():
    g = opts["grid"]
    M = modes_of(g)
    Ns = [int(x) for x in opts.get("N", "3,4").split(",")]
    ver = opts.get("verify")
    ver = (int(ver.split(",")[0]), float(ver.split(",")[1])) if ver else None
    for N in Ns:
        for dE in [float(x) for x in opts.get("dE", "0.0,0.3,1.0").split(",")]:
            fn = os.path.join(PARTS, f"step_{g}_N{N}_{dE}.json")
            out = load(fn) or {}
            for mode in ("nt", "ft"):
                var, pr = best_variant(g, dE, mode)
                verify = ver == (N, dE)
                if var.startswith("c10g:") and "force" not in opts:
                    log("step", g, N, dE, mode, "C10g's choice is still the best: skip")
                    continue
                if mode in out and out[mode]["variant"] == var and \
                        (not verify or "compiled_vs_classical" in out[mode]):
                    continue
                t0 = time.time()
                po = dict(BASE, tree_spec=ts(pr["spec"]), z1_frame=pr["frame"] or None)
                if mode == "ft":
                    po["ft_opt"] = "mbu"
                asm = AB.build_assembly_b(M, P, N, DT_STEP, dE, mode=mode, W_cache=CACHE,
                                          pair_design="mux2", pair_opts=po)
                c = AB.census_per_step(asm)
                if mode == "ft":
                    c2 = AB.census_per_step(asm, branch=2)
                    assert c2["per_step"]["T"] == c["per_step"]["T"], (c, c2)
                rec = dict(variant=var, spec=pr["spec"], frame=pr["frame"],
                           per_step={k: c["per_step"][k] for k in KEYS},
                           qutrits=asm.k, ancillas=c["ancillas"],
                           pairs_per_step=asm.info["pairs_per_step"])
                rec["per_step"]["nrot"] = sum(rec["per_step"][k] for k in
                                              ("single", "general", "nondiag"))
                if verify:
                    zi = {z: i for i, z in enumerate(M)}
                    orb = tuple(sorted(zi[z] for z in LO[N]))
                    orb2 = tuple(sorted(orb[:-1] + (len(M) + orb[-1],)))
                    orbs = [orb, orb2]
                    psi0 = np.stack([AY.slater_state(o, 3 * len(M)) for o in orbs], 1)
                    ns = 3
                    r = AB.run_compiled(asm, ns, rows0=AB.sorted_rows_b(asm, orbs))
                    cl = AB.classical_states(asm, psi0, ns)
                    rec["compiled_vs_classical"] = max(float(np.abs(r["states"][j] - cl[j]).max())
                                                       for j in range(ns + 1))
                    rec["piece_leak"] = float(r["piece_leak"])
                    rec["verify_steps"], rec["n_verify_states"] = ns, len(orbs)
                    assert rec["compiled_vs_classical"] < 1e-11 and r["piece_leak"] < 1e-24, rec
                    del r, cl
                rec["s"] = round(time.time() - t0, 1)
                out[mode] = rec
                dump(out, fn)
                log("step", g, N, dE, mode, var, {k: rec["per_step"][k] for k in
                                                   ("sum", "depth2", "T", "nrot")},
                    "qutrits", asm.k, f"err {rec.get('compiled_vs_classical', '-')}",
                    f"{rec['s']:.0f}s")


# ============================================================================ merge
PK = ("sum", "depth2", "T", "rot", "units_ii", "qutrits")


def sec_merge():
    parts = {os.path.basename(f): json.load(open(f))
             for f in sorted(glob.glob(os.path.join(PARTS, "*.json")))}
    j10 = json.load(open(C10G))["summary"]
    summ = {"search": {}, "refine": {}, "pair": {}, "step": {}}
    for name, r in parts.items():
        if name.startswith("search_"):
            summ["search"][name[7:-5]] = {k: r[k] for k in ("spec", "objective", "layer_obj", "s")}
            summ["search"][name[7:-5]]["nt_sum"] = r["nt"]["sum"]
        if name.startswith("search_z3-flux_") and r["tag"] == "noframe":
            # the balanced C5j 'both' search (same options, balanced label): same tables?
            o = json.load(open(os.path.join(C5J, f"search_order_{r['dE']}_auto.json")))
            fk = ("order", "fit", "tree_sum", "flag_cost", "extra", "obj")
            same = [sorted(tuple(json.dumps(e[k]) for k in fk) for e in a) ==
                    sorted(tuple(json.dumps(e[k]) for k in fk) for e in b)
                    for a, b in zip(r["tables"], o["search"])]
            summ["search"][name[7:-5]].update(
                c5j_balanced_spec=o["spec"], same_spec_as_c5j=o["spec"] == r["spec"],
                tables_identical_to_c5j=len(r["tables"]) == len(o["search"]) and all(same))
        if name.startswith("search_z4-flux_"):
            l2 = json.load(open(os.path.join(ROOT, "analysis", "l2d", "l2d.json")))["search"]
            sp = l2[f"z4-flux_{r['dE']}_flag"]["spec"]
            summ["search"][name[7:-5]].update(l2d_flag_spec=sp, same_spec_as_l2d_flag=sp == r["spec"])
        if name.startswith("refine_") and r.get("done"):
            summ["refine"][name[7:-5]] = dict(start=r["start"], nt=r["nt"], spec=r["spec"],
                                              start_spec=r["start_spec"], n_evals=len(r["evals"]))
    for g in ("z3-flux", "z4-flux"):
        for dE in (0.0, 0.3, 1.0):
            pr = parts.get(f"pair_{g}_{dE}.json")
            if not pr:
                continue
            for mode in ("nt", "ft"):
                v, r = best_variant(g, dE, mode)
                summ["pair"][f"{g}/{dE}/{mode}"] = dict(
                    before=j10["pair"][f"{g}/{dE}/{mode}"]["wrapped"],
                    after=dict(variant=v, max_err=r.get("max_err"), n_cols=r.get("n_cols"),
                               **{k: r[k] for k in PK}),
                    all={k.split("/")[0]: {kk: x[kk] for kk in ("sum", "depth2", "T", "rot")}
                         for k, x in pr.items() if k.endswith(f"/{mode}")})
            for N in (3, 4):
                st = parts.get(f"step_{g}_N{N}_{dE}.json") or {}
                for mode in ("nt", "ft"):
                    before = j10["step"][f"{g}/N{N}/{dE}/{mode}"]["wrapped"]
                    if mode in st:
                        r = st[mode]
                        after = dict(variant=r["variant"], qutrits=r["qutrits"],
                                     err=r.get("compiled_vs_classical"),
                                     **{k: r["per_step"][k] for k in PK[:-1]})
                    else:
                        after = dict(before, variant="c10g")
                    summ["step"][f"{g}/N{N}/{dE}/{mode}"] = dict(before=before, after=after)
    # the search tables and refine evaluations stay in parts/ (bulky)
    slim = {k: ({kk: vv for kk, vv in v.items() if kk not in ("tables", "evals")}
                if isinstance(v, dict) else v) for k, v in parts.items()}
    with open(OUT, "w") as fh:
        json.dump({"summary": summ, "parts": slim}, fh, indent=1, default=float)
    tables(summ)


def tables(summ):
    print("| grid | dE_tol | NT SUM | NT depth2 | FT T (MBU) | FT rotations | variant (NT / FT) |")
    print("|---|---|---|---|---|---|---|")
    for g in ("z3-flux", "z4-flux"):
        for dE in (0.0, 0.3, 1.0):
            n, f = summ["pair"].get(f"{g}/{dE}/nt"), summ["pair"].get(f"{g}/{dE}/ft")
            if not n:
                continue
            print(f"| {g} | {dE:g} | {n['before']['sum']} -> **{n['after']['sum']}** | "
                  f"{n['before']['depth2']} -> {n['after']['depth2']} | "
                  f"{f['before']['T']} -> **{f['after']['T']}** | "
                  f"{f['before']['rot']} -> {f['after']['rot']} | "
                  f"{n['after']['variant']} / {f['after']['variant']} |")
    print()
    print("| grid | N | dE_tol | NT SUM | NT depth2 | FT T (MBU) | FT rotations | err | variant |")
    print("|---|---|---|---|---|---|---|---|---|")
    for g in ("z3-flux", "z4-flux"):
        for N in (3, 4):
            for dE in (0.0, 0.3, 1.0):
                n, f = summ["step"].get(f"{g}/N{N}/{dE}/nt"), summ["step"].get(f"{g}/N{N}/{dE}/ft")
                if not n:
                    continue
                errs = [x["after"].get("err") for x in (n, f) if x["after"].get("err") is not None]
                es = f"{max(errs):.1e}" if errs else "census only"
                print(f"| {g} | {N} | {dE:g} | {n['before']['sum']:g} -> **{n['after']['sum']:g}** | "
                      f"{round(n['before']['depth2'])} -> {round(n['after']['depth2'])} | "
                      f"{f['before']['T']:g} -> **{f['after']['T']:g}** | "
                      f"{f['before']['rot']:g} -> {f['after']['rot']:g} | {es} | "
                      f"{n['after']['variant']} / {f['after']['variant']} |")


SECTIONS = {"search": sec_search, "refine": sec_refine, "pair": sec_pair, "step": sec_step,
            "merge": sec_merge}
for a in args:
    SECTIONS[a]()
log("done", args)
