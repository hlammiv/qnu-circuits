"""C5a/C5b: build, verify and cost the state preparation W on the 11/28/35-mode
grids, treatments (A) bare and (B) dE_tol = 0, for every design in
qnu.stateprep.  Writes w_costs.csv (one row per grid x treatment x design) and
w_block_costs.csv (Givens designs: cost of each block's W alone vs its
support s).  Every row comes from a built circuit that passed check_W
(W|Z, ref> = e^{i a}|Z, fhat>, ancillas clean, for every term).

Run from the qnu-circuits root (about 5 min, < 1 GB):
  bash -c 'ulimit -v 3500000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 1800 \
      python3 analysis/c5/w_designs.py'
"""
import csv
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from qnu import grid  # noqa: E402
from qnu import stateprep as SP  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
GRIDS = {"11": (3, True), "28": (3, False), "35": (5, True)}
FIELDS = ["grid", "treatment", "design", "n_terms", "sum_support", "sum", "depth2", "n1",
          "t_count", "t_depth", "n_rot", "n_fixed", "ancillas", "max_err", "max_leak",
          "n_data", "n_fixed_steps", "n_transfer", "n_swap_transfer", "ctrl_hist",
          "zflag_hist", "lines", "seconds"]


def layers_of(terms):
    """Treatment B with one W per class index (reference 0 for every layer)."""
    cnt, lay = {}, {}
    for t in terms:
        j = cnt.get(t.Z, 0)
        cnt[t.Z] = j + 1
        t.ref = (0,) * len(t.ref)
        lay.setdefault(j, []).append(t)
    return [lay[j] for j in sorted(lay)]


def row(gname, tr, design, terms, C, info, chk, L, sec, anc):
    c = SP.cost_summary(C)
    hist = lambda d: " ".join(f"{a}:{b}" for a, b in sorted(d.items()))  # noqa: E731
    zf = {}
    for s in (info.zflag_sizes if info else []):
        zf[s] = zf.get(s, 0) + 1
    return dict(grid=gname, treatment=tr, design=design, n_terms=len(terms),
                sum_support=sum(len(t.codes) for t in terms), sum=c["sum"], depth2=c["depth2"],
                n1=c["n1"], t_count=c["t_count"], t_depth=c["t_depth"], n_rot=c["n_rot"],
                n_fixed=c["n_fixed"], ancillas=anc, max_err=f"{chk['max_err']:.1e}",
                max_leak=f"{chk['max_leak']:.1e}",
                n_data=info.n_data if info else "", n_fixed_steps=info.n_fixed if info else "",
                n_transfer=info.n_transfer if info else "",
                n_swap_transfer=info.extra.get("n_swap_transfer", 0) if info else "",
                ctrl_hist=hist(info.ctrl_hist) if info else "", zflag_hist=hist(zf),
                lines=" ".join(f"{a}:{b}/{d}" for a, b, d in info.lines) if info else "",
                seconds=f"{sec:.1f}")


def main():
    rows, brows = [], []
    for gname, (zm, flux) in GRIDS.items():
        modes = grid.modes(zm, flux)
        n = grid.n_trits_needed(modes)
        for tr, dE in (("A", None), ("B0", 0.0)):
            terms = SP.prep_terms(modes, dE)
            L = SP.Layout.standalone(n, n_anc=12)
            designs = [("givens-nt", "nt", "shared"), ("givens-ft", "ft", "shared")]
            if gname == "11":
                designs += [("givens-nt-joint", "nt", "joint"), ("givens-ft-joint", "ft", "joint")]
            for name, mode, flags in designs:
                t0 = time.time()
                C, info = SP.build_W_givens(terms, L, mode=mode, flags=flags)
                chk = SP.check_W(C, terms, L)
                assert chk["ok"], (gname, tr, name, chk)
                rows.append(row(gname, tr, name, terms, C, info, chk, L, time.time() - t0,
                                info.max_anc))
                print(rows[-1], flush=True)
            # design (i): multiplexed tree (B: one W per class layer)
            L0 = SP.Layout.standalone(n, n_anc=0)
            groups = [terms] if dE is None else layers_of(SP.prep_terms(modes, dE))
            t0 = time.time()
            tot = None
            allc = SP.Circuit(L0.k)
            infos = []
            for grp in groups:
                C, info = SP.build_W_mux(grp, L0)
                chk = SP.check_W(C, grp, L0)
                assert chk["ok"], (gname, tr, "mux", chk)
                allc.extend(C)
                infos.append(info)
            info = infos[0]
            info.lines = [x for i_ in infos for x in i_.lines]
            rows.append(row(gname, tr, "mux" if dE is None else f"mux-layered({len(groups)})",
                            terms, allc, info, chk, L0, time.time() - t0, 0))
            rows[-1]["n_data"] = rows[-1]["n_fixed_steps"] = rows[-1]["n_transfer"] = ""
            print(rows[-1], flush=True)
            # per-block costs (Givens, treatment A only): W of one block alone
            if dE is None:
                allz = [t.zcode for t in terms]
                for mode in ("nt", "ft"):
                    for t in terms:
                        C, info = SP.build_W_givens([t], L, mode=mode, all_zcodes=allz)
                        c = SP.cost_summary(C)
                        brows.append(dict(grid=gname, mode=mode, Z=f"{t.Z[0]}:{t.Z[1]}",
                                          k_support=len(t.codes), sum=c["sum"],
                                          t_count=c["t_count"], n_rot=c["n_rot"],
                                          n_fixed=c["n_fixed"], zflag=info.zflag_sizes[0]))
    with open(os.path.join(OUT, "w_costs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "w_block_costs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(brows[0]))
        w.writeheader()
        w.writerows(brows)


if __name__ == "__main__":
    main()
