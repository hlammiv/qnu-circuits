"""C7b: class table, lookup, and the class-register (B) pair term on 11 modes.

Stages (run all, or name them on the command line):
  table   class_table_{0,0.3,1}.csv (C7b.1)
  labels  labels.json: label choice optimised for the lookup cost (slow, cached)
  lookup  lookup.csv (C7b.2 on the 1-trit 8-mode grid, C7b.3 on 11 modes)
  pair    pair_costs.csv, pair_verify.csv (C7b.4/5 and the C5 baselines)

Run from the qnu-circuits root:
  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 7200 \
      python3 analysis/c7b/c7b.py'
"""
import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from qnu import classreg as CR  # noqa: E402
from qnu import evolution as EV  # noqa: E402
from qnu import grid  # noqa: E402
from qnu import hamiltonians as HM  # noqa: E402
from qnu import pairterm as PTm  # noqa: E402
from qnu import stateprep as SP  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
P = HM.Params(mu=0.3)
M11 = grid.modes(3, True)
M8 = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if (x, y) != (0, 0)]
DES = (0.0, 0.3, 1.0)
TIMES = (0.37, 0.9, 2.1)
T_COST = 0.9


def log(*a):
    print(*a, flush=True)


def write_csv(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(fh, keys, restval="")
        w.writeheader()
        w.writerows(rows)


def icode(modes, on):
    n = grid.n_trits_needed(modes)
    zc = PTm.zcode_fn("ours", n)
    if on == "z1z2":
        return lambda r: SP.z1_code(r.z1, n) + SP.z1_code(r.z2, n)
    return lambda r: SP.z1_code(r.z1, n) + tuple(zc(r.Z))


def load_labels():
    path = os.path.join(OUT, "labels.json")
    if not os.path.exists(path):
        return {}
    raw = json.load(open(path))
    return {k: {(tuple(e[0]), e[1]): e[2] for e in v} for k, v in raw.items()}


def save_labels(d):
    raw = {k: [[list(Z), ci, l] for (Z, ci), l in sorted(v.items())] for k, v in d.items()}
    json.dump(raw, open(os.path.join(OUT, "labels.json"), "w"), indent=0)


def stage_table():
    labs = load_labels()
    for dE in DES:
        lab = labs.get(f"11/{dE}") or CR.assign_labels(M11, dE)
        rows = CR.class_table(M11, dE, labels=lab)
        write_csv(f"class_table_{dE:g}.csv", [dict(
            z1x=r.z1[0], z1y=r.z1[1], z2x=r.z2[0], z2y=r.z2[1], Zx=r.Z[0], Zy=r.Z[1],
            E=f"{r.E:.6f}", cls=r.cls, n_cls=r.n_cls, lam=f"{r.lam:.6f}",
            amp_abs=f"{abs(r.amp):.6f}", care=int(r.care),
            label=r.label if r.care else "") for r in rows])
        nn = {(r.Z, r.cls) for r in rows if r.lam > 0}
        log(f"table dE={dE}: {len(rows)} pairs, {len(nn)} non-null classes, "
            f"{sum(r.care for r in rows)} care points, labels used {sorted(set(lab.values()))}")


def stage_labels():
    labs = load_labels()
    for gname, modes in (("8", M8), ("11", M11)):
        for dE in DES:
            key = f"{gname}/{dE}"
            if key in labs:
                continue
            t0 = time.time()
            lab, c0, c1 = CR.optimize_labels(modes, dE, icode(modes, "z1z2"), mode="nt")
            labs[key] = lab
            save_labels(labs)
            log(f"labels {key}: lookup SUM {c0} -> {c1} ({time.time() - t0:.0f} s)")


def stage_lookup():
    labs = load_labels()
    out = []
    for gname, modes in (("8", M8), ("11", M11)):
        n = grid.n_trits_needed(modes)
        for dE in DES:
            for lname in ("greedy", "optimised"):
                lab = CR.assign_labels(modes, dE) if lname == "greedy" else labs[f"{gname}/{dE}"]
                r = max(CR.n_label_trits(lab), 1)
                for on in ("z1z2", "z1Z"):
                    rows = CR.class_table(modes, dE, labels=lab)
                    f = CR.care_function(rows, icode(modes, on))
                    m = len(next(iter(f)))
                    k = m + r + 10
                    for mode in ("nt", "ft"):
                        t0 = time.time()
                        C, info = CR.lookup_circuit(f, list(range(m)), list(range(m, m + r)), k,
                                                    list(range(m + r, k)), mode=mode)
                        full = m <= 8 or (mode == "nt" and lname == "optimised")
                        chk = CR.check_lookup(C, f, info["covers"], list(range(m)),
                                              list(range(m, m + r)), k, all_inputs=full,
                                              all_labels=full)
                        assert chk["ok"], (gname, dE, on, mode, chk)
                        c = SP.cost_summary(C)
                        out.append(dict(grid=gname, n=n, dE_tol=dE, labels=lname, inputs=on,
                                        in_trits=m, label_trits=r, care=len(f), mode=mode,
                                        cubes=sum(info["cubes"]),
                                        mean_lits=f"{np.mean(info['lits']):.2f}" if info["lits"] else 0,
                                        sum=c["sum"], t_count=c["t_count"], depth2=c["depth2"],
                                        anc=info["max_anc"],
                                        checked=f"{chk['n_inputs']}x{chk['n_labels']}",
                                        seconds=f"{time.time() - t0:.1f}"))
                        log(out[-1])
    write_csv("lookup.csv", out)


# ---------------------------------------------------------------------------
CLASSREG = {
    "NT: classreg, mux W + fit": dict(design="mux", mode="nt", adder="ours", flavor="fit",
                                     lookup_on="z1z2"),
    "NT: classreg, mux W + fit (lookup on z1,Z)": dict(design="mux", mode="nt", adder="ours",
                                                       flavor="fit", lookup_on="z1Z"),
    "FT: classreg, mux W + fit": dict(design="mux", mode="ft", adder="ours_ft", flavor="fit",
                                     lookup_on="z1z2"),
    "FT: classreg, givens W + C3": dict(design="givens", mode="ft", adder="ours_ft",
                                       flavor="c3_ft", lookup_on="z1z2", n_pool=16),
}
C5 = {
    "NT: C5 mux-layered + fit": dict(design="mux", mode="nt", adder="ours", flavor="fit"),
    "FT: C5 mux-layered + fit": dict(design="mux", mode="ft", adder="ours_ft", flavor="fit"),
    "FT: C5 givens W + C3": dict(design="givens", mode="ft", adder="ours_ft", flavor="c3_ft"),
    "FT: C5 givens, interleaved": dict(design="givens", mode="ft", adder="ours_ft",
                                       flavor="c3_ft", assembly="interleaved"),
}
KEYS = ("sum", "depth2", "t_count", "t_depth", "n_rot", "n_fixed")


def cost_rows(tr, vname, pieces, whole, extra):
    out = []
    for name, c in pieces.items():
        out.append(dict(treatment=tr, variant=vname, piece=name, **{k: c[k] for k in KEYS}))
    out.append(dict(treatment=tr, variant=vname, piece="total", **{k: whole[k] for k in KEYS},
                    **extra))
    return out


def stage_pair():
    labs = load_labels()
    crow, vrow = [], []
    wc, wc5 = {}, {}
    for dE in (None,) + DES:
        tr = "A" if dE is None else f"B{dE:g}"
        Us = {t: EV.U_pair(M11, P, t, dE_tol=dE) for t in TIMES}
        variants = list(C5.items()) + ([] if dE is None else list(CLASSREG.items()))
        for vname, kw in variants:
            for t in TIMES:
                t0 = time.time()
                if vname.startswith(("NT: C5", "FT: C5")):
                    PT = PTm.pair_term_circuit(M11, P, t, dE_tol=dE, W_cache=wc5, **kw)
                    circ, L = PT.circuit, PT.layout
                    pieces = {}
                    for name, C in PT.pieces.items():
                        base = name.split("[")[0].replace("^dag", "")
                        c = SP.cost_summary(C)
                        acc = pieces.setdefault(base, {k: 0 for k in KEYS})
                        for k in KEYS:
                            acc[k] += c[k]
                    extra = dict(layers=PT.info["n_groups"], label_trits=0)
                else:
                    PT = CR.classreg_pair_term(M11, P, t, dE, labels=labs[f"11/{dE}"],
                                               W_cache=wc, **kw)
                    circ, L = PT.circuit, PT.layout
                    pieces = CR.piece_costs(PT.pieces)
                    extra = dict(layers=1, label_trits=PT.info["r"])
                r = CR.verify_columns(circ, L, M11, Us[t])
                assert r["max_err"] < 1e-9 and r["max_leak"] < 1e-12, (tr, vname, t, r)
                vrow.append(dict(treatment=tr, variant=vname, t=t, n_cols=r["n_cols"],
                                 max_err=f"{r['max_err']:.1e}", max_leak=f"{r['max_leak']:.1e}",
                                 seconds=f"{time.time() - t0:.1f}"))
                log(vrow[-1])
                if abs(t - T_COST) < 1e-12:
                    used = set()
                    for op in circ.ops:
                        used.update(op.targets)
                        used.update(op.controls)
                    extra["qutrits"] = len(used)
                    crow += cost_rows(tr, vname, pieces, SP.cost_summary(circ), extra)
                    log("   ", crow[-1])
            write_csv("pair_costs.csv", crow)
            write_csv("pair_verify.csv", vrow)


if __name__ == "__main__":
    stages = sys.argv[1:] or ["labels", "table", "lookup", "pair"]
    for s in stages:
        log("== stage", s)
        globals()["stage_" + s]()
