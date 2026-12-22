"""C10g: the wrapped total-momentum label in treatment (B).

  python3 analysis/c10g/c10g.py <section> [--grid=z4-flux] [--dE=0.0,0.3,1.0] [--N=3,4]
                                [--cols=all|<k>] [--verify=0|1]

Run from the qnu-circuits root.  Each call writes one part file
analysis/c10g/parts/<section>_<key>.json; ``merge`` collects them into
analysis/c10g/c10g.json.  Grids as L2d: z3-flux (11 modes, reference),
z4-flux (20 modes, standard for (B)), z3-full (28 modes, control).
Params(mu=0.3, dm21=0.3, dm31=1.0).

Sections
  labels  per grid: the alias-free wrapped Z trits (all blocks, null
          included), the adder (both components) NT SUM / FT T (MBU, executed
          branch) for the balanced and the wrapped label, pair-term qutrits.
  pair    per grid and window: every candidate tree choice (11 modes: the C5j
          frame + spec and the C5j 'both' spec, analysis/c5j; 20 / 28 modes:
          the L2d 'search' and 'flag' specs, analysis/l2d/l2d.json, replayed with
          tree_spec, NOT re-searched) with z_label 'balanced' and 'wrapped',
          NT (t = 0.37, census) and FT (adder 'ours_ft', ft_opt 'mbu', census
          on both branches).  Wrapped circuits are checked against
          U_pair_rank1 on all physical columns (NT at t = 0.37 and 2.1, FT at
          0.37; --cols=k for a random subset).  On 28 modes the wrapped label
          is (3, 3) trits = the balanced register: the wrapped circuit is
          compared op for op with the balanced one (already checked by L2d)
          instead of re-simulated.
  step    assembled order-2 step (qnu.assembly_b, layers-cyclic, dt = 0.1,
          walk kinetic) for --N, NT with the cheapest NT pair term, FT (MBU)
          with the fewest-T pair term, both labels: census per step.
          --verify=1: compiled circuit vs PairwiseProduct over 3 steps
          (L2d's plain Slater states).
  --variants=a,b / --modes=nt,ft restrict the pair section (28 modes: one
          identity check was run, the L2d census is used for the rest).
  merge   parts/*.json -> c10g.json with the summary tables.
"""
import glob
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from qnu import grid, hamiltonians as HM, muxw as MW, pairterm as PTm  # noqa: E402
from qnu import twirl as TW, assembly as AY, assembly_b as AB, ftmbu as FM  # noqa: E402
from qnu import truncation as TR  # noqa: E402

# the FFT OMP engine gives the same circuits op for op on these 2D grids (C5i;
# rechecked on 11 / 20 / 28 modes) and is 1-10x faster
MW.set_omp_engine("fft")

PARTS = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "c10g.json")
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
GRIDS = {"z3-flux": (3, True), "z4-flux": (4, True), "z3-full": (3, False)}
T_PAIR = (0.37, 2.1)
DT_STEP = 0.1
KEYS = ("sum", "depth2", "T", "t_depth", "single", "general", "nondiag", "zeta9", "rot", "fix",
        "units_ii")
LABELS = ("balanced", "wrapped")

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "") for a in sys.argv[1:]
            if a.startswith("--"))
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def dump(obj, name):
    os.makedirs(PARTS, exist_ok=True)
    fn = os.path.join(PARTS, name)
    with open(fn + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(fn + ".tmp", fn)


def part(name):
    fn = os.path.join(PARTS, name)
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


def sig(C):
    h = hashlib.sha1()
    for o in C.ops:
        h.update(repr((o.kind, o.targets, o.controls, o.control_values, o.label)).encode())
        if o.U is not None:
            h.update(np.ascontiguousarray(o.U).tobytes())
    return h.hexdigest()


class _Cache(dict):
    """W_cache shared by the native and the Clifford+T adder (as analysis/c5j, l2d)."""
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


# ============================================================================ candidates
def candidates(g, dE):
    """{variant: pair_opts} -- the existing best tree choices (no new search)."""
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
    out = {}
    for var in ("search", "flag"):
        r = srch[f"{g}_{dE}_{var}"]
        out[var] = dict(base, tree_spec=ts(r["spec"]))
    return out


# ============================================================================ sections
def sec_labels():
    out = {}
    for g in GRIDS:
        M = modes_of(g)
        n = grid.n_trits_needed(M)
        nZ = PTm.wrapped_z_trits(M)
        rec = dict(M=len(M), n=n, nZ_wrapped=list(nZ),
                   aliased_nonnull=len(TR.aliased_blocks(M, nZ)),
                   Z_range=[[min(b.Z[a] for b in MW.SP.Wt.z_blocks(M)),
                             max(b.Z[a] for b in MW.SP.Wt.z_blocks(M))] for a in range(2)])
        for lab, nz in (("balanced", None), ("wrapped", nZ)):
            L = PTm.make_layout(n, 4, nZ=nz)
            A = PTm.adder_circuit(L, "ours")
            Af, Afd = FM.adder_pair(L, mbu=True)
            rec[lab] = dict(nZ=[len(L.Zx), len(L.Zy)], pair_qutrits=L.k,
                            adder_sum=cen(A, merge=False)["sum"],
                            adder_ft_T=cen(FM.realize(Af, 1), merge=False)["T"],
                            adder_dag_ft_T=cen(FM.realize(Afd, 1), merge=False)["T"])
        out[g] = rec
        log("labels", g, rec)
    dump(out, "labels.json")


def _cols(M):
    ncol = 9 * M ** 2
    k = opts.get("cols", "all")
    if k == "all":
        return None, ncol
    k = int(k)
    return np.sort(np.random.default_rng(0).choice(ncol, size=min(k, ncol), replace=False)), ncol


def sec_pair():
    g = opts["grid"]
    M = modes_of(g)
    cols, ncol = _cols(len(M))
    same = tuple(PTm.wrapped_z_trits(M)) == (PTm.N_Z, PTm.N_Z)
    for dE in [float(x) for x in opts.get("dE", "0.0,0.3,1.0").split(",")]:
        out = part(f"pair_{g}_{dE}.json") or {}
        vsel = opts.get("variants")
        for var, po in candidates(g, dE).items():
            if vsel and var not in vsel.split(","):
                continue
            for mode in opts.get("modes", "nt,ft").split(","):
                ftkw = dict(adder="ours_ft", ft_opt="mbu") if mode == "ft" else {}
                sigs = {}
                for lab in LABELS:
                    key = f"{var}/{mode}/{lab}"
                    if key in out and not (same and lab == "wrapped"):
                        continue
                    t0 = time.time()
                    PT = MW.pair_term_mux2(M, P, T_PAIR[0], dE_tol=dE, W_cache=CACHE, z_label=lab,
                                           **po, **ftkw)
                    sigs[lab] = sig(PT.circuit)
                    if key in out:
                        continue
                    c = cen_branches(PT.circuit) if mode == "ft" else cen(PT.circuit)
                    rec = dict(c, qutrits=PT.layout.k, adder=cen(PT.pieces["adder"], merge=False)["sum"],
                               label_sum=sum(f["d_sum"] for f in PT.info["flavor"]),
                               spec=[list(s) for s in po["tree_spec"]],
                               frame=po.get("z1_frame"))
                    if lab == "wrapped" and not same:
                        errs, leaks = [], []
                        for tt in (T_PAIR if mode == "nt" else T_PAIR[:1]):
                            if tt != T_PAIR[0]:
                                PT = MW.pair_term_mux2(M, P, tt, dE_tol=dE, W_cache=CACHE,
                                                       z_label=lab, **po, **ftkw)
                            r = PTm.verify_pair_term(PT, M, P, tt, dE_tol=dE, cols=cols)
                            assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24, (g, dE, key, r)
                            errs.append(float(r["max_err"]))
                            leaks.append(float(r["max_leak"]))
                        rec.update(max_err=max(errs), max_leak=max(leaks),
                                   times=list(T_PAIR if mode == "nt" else T_PAIR[:1]),
                                   n_cols=ncol if cols is None else len(cols), n_cols_total=ncol)
                    rec["s"] = round(time.time() - t0, 1)
                    out[key] = rec
                    dump(out, f"pair_{g}_{dE}.json")
                    log("pair", g, dE, key, {k: rec[k] for k in ("sum", "depth2", "T", "nrot", "qutrits")},
                        f"err {rec.get('max_err', '-')}", f"{rec['s']:.0f}s")
                if same and len(sigs) == 2:
                    assert sigs["balanced"] == sigs["wrapped"], (g, dE, var, mode)
                    out[f"{var}/{mode}/wrapped"]["identical_to_balanced"] = True
                    dump(out, f"pair_{g}_{dE}.json")
                    log("pair", g, dE, var, mode, "wrapped == balanced op for op")


def best_variant(g, dE, mode, lab):
    pr = part(f"pair_{g}_{dE}.json") or {}
    cands = [(v, r) for k, r in pr.items() for v in [k.split("/")[0]]
             if k.endswith(f"/{mode}/{lab}")]
    kf = (lambda r: (r["sum"], r["depth2"])) if mode == "nt" else \
        (lambda r: (r["T"], r["units_ii"], r["sum"]))
    return min(cands, key=lambda vr: kf(vr[1]))[0]


LO = {3: [(1, -1), (1, 1), (2, 0)], 4: [(1, -1), (1, 0), (1, 1), (3, 0)]}


def sec_step():
    g = opts["grid"]
    M = modes_of(g)
    Ns = [int(x) for x in opts.get("N", "3,4").split(",")]
    verify = opts.get("verify", "0") == "1"
    for N in Ns:
        for dE in [float(x) for x in opts.get("dE", "0.0,0.3,1.0").split(",")]:
            out = part(f"step_{g}_N{N}_{dE}.json") or {}
            for mode in ("nt", "ft"):
                for lab in LABELS:
                    key = f"{mode}/{lab}"
                    if key in out and (not verify or "compiled_vs_classical" in out[key]):
                        continue
                    t0 = time.time()
                    var = best_variant(g, dE, mode, lab)
                    po = dict(candidates(g, dE)[var], z_label=lab)
                    if mode == "ft":
                        po["ft_opt"] = "mbu"
                    asm = AB.build_assembly_b(M, P, N, DT_STEP, dE, mode=mode, W_cache=CACHE,
                                              pair_design="mux2", pair_opts=po)
                    c = AB.census_per_step(asm)
                    if mode == "ft":
                        c2 = AB.census_per_step(asm, branch=2)
                        assert c2["per_step"]["T"] == c["per_step"]["T"], (c, c2)
                    rec = dict(variant=var, per_step={k: c["per_step"][k] for k in KEYS},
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
                    out[key] = rec
                    dump(out, f"step_{g}_N{N}_{dE}.json")
                    log("step", g, N, dE, key, var, {k: rec["per_step"][k] for k in
                                                      ("sum", "depth2", "T", "nrot")},
                        "qutrits", asm.k, f"err {rec.get('compiled_vs_classical', '-')}",
                        f"{rec['s']:.0f}s")


# ============================================================================ merge
PK = ("sum", "depth2", "T", "rot", "units_ii", "qutrits")


def _l2d_28():
    """28 modes: the wrapped label is the balanced register (checked op for op
    in the pair section), so both labels take L2d's verified census."""
    j = json.load(open(os.path.join(ROOT, "analysis", "l2d", "l2d.json")))
    pair, step = {}, {}
    for dE in (0.0, 0.3, 1.0):
        pr = j["pair"][f"z3-full_{dE}"]
        for mode in ("nt", "ft"):
            kf = (lambda r: (r["sum"], r["depth2"])) if mode == "nt" else \
                (lambda r: (r["T"], r["units_ii"], r["sum"]))
            v = min(("search", "flag"), key=lambda v_: kf(pr[f"{v_}/{mode}"]))
            r = dict(pr[f"{v}/{mode}"], qutrits=18)
            pair[f"{dE}/{mode}"] = dict(variant=v, **{k: r[k] for k in PK})
        for N in (3, 4):
            st = j["step"][f"z3-full_N{N}_{dE}"]
            for mode in ("nt", "ft"):
                r = st[f"{dE}/{mode}"]
                step[f"N{N}/{dE}/{mode}"] = dict(variant=r["variant"], qutrits=r["qutrits"],
                                                 err=r.get("compiled_vs_classical"),
                                                 **{k: r["per_step"][k] for k in PK[:-1]})
    return pair, step


def sec_merge():
    parts = {os.path.basename(f): json.load(open(f))
             for f in sorted(glob.glob(os.path.join(PARTS, "*.json")))}
    summ = {"labels": parts.get("labels.json"), "pair": {}, "step": {}}
    for g in ("z3-flux", "z4-flux"):
        for dE in (0.0, 0.3, 1.0):
            if f"pair_{g}_{dE}.json" in parts:
                pr = parts[f"pair_{g}_{dE}.json"]
                for mode in ("nt", "ft"):
                    row = {}
                    for lab in LABELS:
                        v = best_variant(g, dE, mode, lab)
                        r = pr[f"{v}/{mode}/{lab}"]
                        row[lab] = dict(variant=v, max_err=r.get("max_err"), n_cols=r.get("n_cols"),
                                        **{k: r[k] for k in PK})
                    summ["pair"][f"{g}/{dE}/{mode}"] = row
            for N in (3, 4):
                st = parts.get(f"step_{g}_N{N}_{dE}.json") or {}
                for mode in ("nt", "ft"):
                    row = {lab: dict(variant=st[f"{mode}/{lab}"]["variant"],
                                     qutrits=st[f"{mode}/{lab}"]["qutrits"],
                                     err=st[f"{mode}/{lab}"].get("compiled_vs_classical"),
                                     **{k: st[f"{mode}/{lab}"]["per_step"][k] for k in PK[:-1]})
                           for lab in LABELS if f"{mode}/{lab}" in st}
                    if row:
                        summ["step"][f"{g}/N{N}/{dE}/{mode}"] = row
    p28, s28 = _l2d_28()
    for k, r in p28.items():
        summ["pair"][f"z3-full/{k}"] = {lab: dict(r, source="l2d") for lab in LABELS}
    for k, r in s28.items():
        summ["step"][f"z3-full/{k}"] = {lab: dict(r, source="l2d") for lab in LABELS}
    with open(OUT, "w") as fh:
        json.dump({"summary": summ, "parts": parts}, fh, indent=1, default=float)
    tables(summ)


def _f(x):
    return f"{x:g}" if isinstance(x, (int, float)) else str(x)


def tables(summ):
    print("| grid | dE_tol | NT SUM | NT depth2 | FT T (MBU) | FT SUM | FT rotations | qutrits |")
    print("|---|---|---|---|---|---|---|---|")
    for g in GRIDS:
        for dE in (0.0, 0.3, 1.0):
            n, f = summ["pair"].get(f"{g}/{dE}/nt"), summ["pair"].get(f"{g}/{dE}/ft")
            if not n:
                continue
            b, w = n["balanced"], n["wrapped"]
            fb, fw = f["balanced"], f["wrapped"]
            print(f"| {g} | {dE:g} | {b['sum']} -> **{w['sum']}** | {b['depth2']} -> {w['depth2']} | "
                  f"{fb['T']} -> **{fw['T']}** | {fb['sum']} -> {fw['sum']} | {fw['rot']} | "
                  f"{b['qutrits']} -> {w['qutrits']} |")
    print()
    print("| grid | N | dE_tol | NT SUM | NT depth2 | FT T (MBU) | FT rotations | qutrits | max err (3 steps) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for g in GRIDS:
        for N in (3, 4):
            for dE in (0.0, 0.3, 1.0):
                n, f = summ["step"].get(f"{g}/N{N}/{dE}/nt"), summ["step"].get(f"{g}/N{N}/{dE}/ft")
                if not n or not f or len(n) < 2 or len(f) < 2:
                    continue
                b, w, fb, fw = n["balanced"], n["wrapped"], f["balanced"], f["wrapped"]
                errs = [x.get("err") for x in (w, fw) if x.get("err") is not None]
                es = f"{max(errs):.1e}" if errs else "census only"
                print(f"| {g} | {N} | {dE:g} | {_f(b['sum'])} -> **{_f(w['sum'])}** | "
                      f"{_f(round(b['depth2']))} -> {_f(round(w['depth2']))} | {_f(fb['T'])} -> **{_f(fw['T'])}** | "
                      f"{_f(fw['rot'])} | {b['qutrits']} -> {w['qutrits']} | "
                      f"{es} |")


SECTIONS = {"labels": sec_labels, "pair": sec_pair, "step": sec_step, "merge": sec_merge}
for a in args:
    SECTIONS[a]()
log("done", args)
