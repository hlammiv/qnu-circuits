"""C5c: one full pair term A^dag W M W^dag A, built, verified and costed.

11 modes, treatments A (bare) and B0 (dE_tol = 0): every variant below is
checked on ALL (3M)^2 = 1089 physical columns at several times against
evolution.U_pair_rank1 (exact, global phase included), plus leakage.
28 / 35 modes (treatment A): the best variant per metric is built and
costed; W is verified on every block (check_W) and the full pair term on a
random sample of physical columns.

Writes pair_costs.csv (one row per grid x treatment x variant x piece) and
pair_verify.csv.  Run from the qnu-circuits root (about 30 min, < 1.5 GB):
  bash -c 'ulimit -v 3500000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 3600 \
      python3 analysis/c5/pair_term.py'
Optional arguments: variant names to rerun alone (rows merged into the CSVs).
"""
import csv
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from qnu import grid  # noqa: E402
from qnu import hamiltonians as HM  # noqa: E402
from qnu import pairterm as PTm  # noqa: E402
from qnu import stateprep as SP  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
P = HM.Params(mu=0.3)
TIMES = (0.37, 0.9, 2.1)
T_COST = 0.9                      # time used for the cost rows (angles are generic)

# name -> kwargs; metric tag
VARIANTS = {
    "NT: mux W + fit flavor": dict(design="mux", mode="nt", adder="ours", flavor="fit"),
    "NT: mux W + C3 flavor": dict(design="mux", mode="nt", adder="ours", flavor="c3_native"),
    "NT: givens W + fit flavor": dict(design="givens", mode="nt", adder="ours", flavor="fit"),
    "NT: givens W + C3 flavor (BCRS adder)": dict(design="givens", mode="nt", adder="bcrs",
                                                  flavor="c3_native"),
    "FT: mux W + fit flavor": dict(design="mux", mode="ft", adder="ours_ft", flavor="fit"),
    "FT: givens W + C3 flavor": dict(design="givens", mode="ft", adder="ours_ft", flavor="c3_ft"),
    "FT: mux W + C3 flavor": dict(design="mux", mode="ft", adder="ours_ft", flavor="c3_ft"),
    "FT: givens W, interleaved": dict(design="givens", mode="ft", adder="ours_ft",
                                      flavor="c3_ft", assembly="interleaved"),
    "FT: givens W + C3 flavor (BCRS adder)": dict(design="givens", mode="ft", adder="bcrs_ft",
                                                  flavor="c3_ft"),
}
LARGE = ["NT: mux W + fit flavor", "FT: mux W + fit flavor", "FT: givens W + C3 flavor",
         "FT: mux W + C3 flavor",
         "FT: givens W, interleaved"]


def piece_rows(gname, tr, vname, PT):
    out = []
    tot = {}
    for name, C in PT.pieces.items():
        kind = "adder" if name.startswith("adder") else \
            "W" if name.startswith("W[") or name.startswith("W^dag") else \
            "flavor" if name.startswith("flavor") else "W M W^dag"
        c = SP.cost_summary(C)
        acc = tot.setdefault(kind, {k: 0 for k in ("sum", "t_count", "n_rot", "n_fixed", "depth2",
                                                   "t_depth")})
        for k in acc:
            acc[k] += c[k]
    whole = SP.cost_summary(PT.circuit)
    used = set()
    for op in PT.circuit.ops:
        used.update(op.targets)
        used.update(op.controls)
    anc_used = len([w for w in used if w in PT.layout.pool + PT.layout.add_anc + PT.layout.pads])
    for kind, acc in list(tot.items()) + [("total", {k: whole[k] for k in
                                                      ("sum", "t_count", "n_rot", "n_fixed",
                                                       "depth2", "t_depth")})]:
        out.append(dict(grid=gname, treatment=tr, variant=vname, piece=kind, **acc,
                        qutrits=len(used) if kind == "total" else "",
                        ancillas=anc_used if kind == "total" else ""))
    return out


def write(crow, vrow, only=None):
    for name, rows in (("pair_costs.csv", crow), ("pair_verify.csv", vrow)):
        if not rows:
            continue
        if only:            # merge: keep the other variants' rows from the last full run
            with open(os.path.join(OUT, name)) as fh:
                old = [r for r in csv.DictReader(fh) if r["variant"] not in only]
            rows = old + [{k: str(v) for k, v in r.items()} for r in rows]
        with open(os.path.join(OUT, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main(only=None):
    """only: list of variant names to (re)run; their rows are merged into the CSVs."""
    crow, vrow = [], []
    cache = {}
    for gname, (zm, flux) in {"11": (3, True), "28": (3, False), "35": (5, True)}.items():
        modes = grid.modes(zm, flux)
        M = len(modes)
        for tr, dE in (("A", None), ("B0", 0.0)):
            if gname != "11" and tr != "A":
                continue
            for vname, kw in VARIANTS.items():
                if only and vname not in only:
                    continue
                if gname != "11" and vname not in LARGE:
                    continue
                if "bcrs" in kw["adder"] and (gname == "35" or tr != "A"):
                    continue
                for t in (TIMES if gname == "11" else (T_COST,)):
                    t0 = time.time()
                    PT = PTm.pair_term_circuit(modes, P, t, dE_tol=dE, W_cache=cache, **kw)
                    if gname == "11":
                        cols = None
                    else:
                        cols = np.sort(np.random.default_rng(0).choice(9 * M * M, 400, replace=False))
                    r = PTm.verify_pair_term(PT, modes, P, t, dE_tol=dE, cols=cols)
                    assert r["ok"], (gname, tr, vname, t, r)
                    vrow.append(dict(grid=gname, treatment=tr, variant=vname, t=t,
                                     n_cols=r["n_cols"], max_err=f"{r['max_err']:.1e}",
                                     max_leak=f"{r['max_leak']:.1e}",
                                     seconds=f"{time.time() - t0:.1f}"))
                    print(vrow[-1], flush=True)
                    if abs(t - T_COST) < 1e-12:
                        crow += piece_rows(gname, tr, vname, PT)
                        for rr in crow[-4:]:
                            print("   ", rr, flush=True)
                    write(crow, vrow, only)    # rewrite after every run (crash-safe)
    write(crow, vrow, only)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
