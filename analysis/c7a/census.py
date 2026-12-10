#!/usr/bin/env python3
"""C7a: model-space census of the first-order effective Hamiltonian (B).

For each grid (11, 28, 35 modes) and each dE_tol this script characterises the
gap-based (Z, energy class) partition used by ``qnu.hamiltonians.H_eff1``:

  * number of (Z, class) blocks, class sizes, singleton fraction;
  * class width (energy spread) vs dE_tol (chaining diagnostic);
  * momentum-changing (non-forward) partners per pair state, compared with the
    sliding window of ``qnu.weights.partner_stats``;
  * distinct class-resolved lambda values (gate-cost proxy) and distinct
    non-forward |g| (the notes' older angle count);
  * minimum energy gap to integrated-out states, and the fraction of the bare
    interaction's Frobenius norm that is kept.

The class structure is piecewise constant in dE_tol: it changes only when
dE_tol crosses one of the consecutive distinct-energy gaps inside some Z block.
Those gaps are enumerated exactly, which gives the plateau table without any
scan resolution issue (a new class starts when gap >= dE_tol, so the plateaus
are the half-open intervals (g_k, g_{k+1}]).

Run from the qnu-circuits root:
    python3 analysis/c7a/census.py --grid 11 35 28 [--check] [--plot]
Outputs land next to this file.  Deterministic (no randomness; seed fixed for
form's sake).  qnu is imported read-only.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

from qnu import grid as GR          # noqa: E402
from qnu import weights as W        # noqa: E402

np.random.seed(20261209)

GRIDS = {11: dict(zmax=3, flux=True), 28: dict(zmax=3, flux=False),
         35: dict(zmax=5, flux=True)}
EQ = W.EQ_TOL
FUSE = 1e-9        # fusion tolerance for distinct lambda values
BARE = math.inf    # dE_tol = inf  -> one class per Z (bare H_nunu)


def grid_modes(M):
    m = GR.modes(**GRIDS[M])
    assert len(m) == M
    return m


def fuse_count(vals, tol=FUSE):
    v = np.sort(np.asarray([x for x in vals], dtype=float))
    if v.size == 0:
        return 0
    return int(1 + np.sum(np.diff(v) > tol))


def block_gaps(b):
    """Consecutive gaps between distinct energies of one block (> EQ)."""
    E = np.sort(b.energies)
    d = np.diff(E)
    return d[d > EQ]


def classes_of(b, dE):
    if math.isinf(dE):
        return [list(range(b.size))]
    return W.energy_classes(b.energies, dE, EQ)


def census_point(blocks, dE, modes=None):
    """All C7a quantities at one dE_tol (dE = inf -> bare)."""
    sizes, usizes, widths, wid_rel = [], [], [], []
    lams_all, lams_nf = [], []
    min_gap_out = math.inf
    partners, partners_w = [], []
    gmags_nf = set()
    frob_kept = frob_bare = 0.0
    nf_kept = nf_bare = 0.0
    n_terms = 0
    for b in blocks:
        absf2 = np.abs(b.fvals) ** 2
        frob_bare += b.lam ** 2
        # bare non-forward |G|^2 weight in this block
        uk = [frozenset(p) for p in b.pairs]
        same = np.array([[uk[i] == uk[j] for j in range(b.size)] for i in range(b.size)])
        G2 = np.outer(absf2, absf2)
        nf_bare += float(G2[~same].sum())
        cls = classes_of(b, dE)
        for c in cls:
            c = list(c)
            sizes.append(len(c))
            usizes.append(len({uk[i] for i in c}))
            w = float(b.energies[c].max() - b.energies[c].min())
            widths.append(w)
            if dE > 0 and not math.isinf(dE):
                wid_rel.append(w / dE)
            lam_c = float(absf2[c].sum())
            if lam_c > 1e-12:
                n_terms += 1
                lams_all.append(lam_c)
                if len({uk[i] for i in c}) > 1:
                    lams_nf.append(lam_c)
            frob_kept += lam_c ** 2
            sub = np.ix_(c, c)
            nf_kept += float(G2[sub][~same[sub]].sum())
            out = np.setdiff1d(np.arange(b.size), c)
            if out.size:
                gmin = float(np.min(np.abs(b.energies[c][:, None] - b.energies[out][None, :])))
                min_gap_out = min(min_gap_out, gmin)
            for i in c:
                nf = [j for j in c if uk[j] != uk[i]]
                partners.append(len(nf))
                partners_w.append(sum(1 for j in nf if absf2[i] * absf2[j] > 1e-24))
                for j in nf:
                    gmags_nf.add(round(math.sqrt(absf2[i] * absf2[j]), 6))
    sizes = np.array(sizes)
    usizes = np.array(usizes)
    return dict(
        dE_tol=dE,
        n_classes=len(sizes),
        n_terms=n_terms,
        mean_size=float(sizes.mean()),
        max_size=int(sizes.max()),
        mean_usize=float(usizes.mean()),
        max_usize=int(usizes.max()),
        frac_singleton=float(np.mean(usizes == 1)),
        max_width=float(max(widths)),
        mean_width=float(np.mean(widths)),
        max_width_over_dE=float(max(wid_rel)) if wid_rel else float("nan"),
        mean_width_over_dE=float(np.mean(wid_rel)) if wid_rel else float("nan"),
        partners_avg=float(np.mean(partners)),
        partners_max=int(max(partners)),
        partners_nonzero_avg=float(np.mean(partners_w)),
        frac_active=float(np.mean(np.array(partners) > 0)),
        n_lambda=fuse_count(lams_all),
        n_lambda_nf=fuse_count(lams_nf),
        n_absg_nf=len(gmags_nf),
        min_gap_out=min_gap_out,
        frob_frac=math.sqrt(frob_kept / frob_bare),
        nf_frob_frac=math.sqrt(nf_kept / nf_bare) if nf_bare > 0 else float("nan"),
        size_hist=Counter(sizes.tolist()),
    )


def plateaus(blocks):
    """Distinct breakpoints g_k; plateau k is dE_tol in (g_{k-1}, g_k]."""
    gaps = np.concatenate([block_gaps(b) for b in blocks])
    bp = []
    for g in np.sort(gaps):
        if not bp or g - bp[-1] > 1e-9:
            bp.append(float(g))
    return bp


def window_partners(modes, dE):
    return W.partner_stats(modes, "window", dE)["avg"]


def scan_points(blocks):
    spread = max(float(b.energies.max() - b.energies.min()) for b in blocks)
    pts = [0.0] + list(np.logspace(-6, 0, 31)) + [0.05, 0.1, 0.2, 0.3, 0.5] + \
        list(np.linspace(1.0, math.ceil(spread * 2) / 2 + 0.5, 13)[1:]) + [BARE]
    return sorted(set(round(p, 12) if not math.isinf(p) else p for p in pts)), spread


CSV_KEYS = ["dE_tol", "n_classes", "n_terms", "mean_size", "max_size", "mean_usize",
            "max_usize", "frac_singleton", "max_width", "mean_width", "max_width_over_dE",
            "mean_width_over_dE", "partners_avg", "partners_max", "partners_nonzero_avg",
            "frac_active", "window_partners_avg", "n_lambda", "n_lambda_nf", "n_absg_nf",
            "min_gap_out", "frob_frac", "nf_frob_frac"]


def run_grid(M, do_check):
    modes = grid_modes(M)
    blocks = W.z_blocks(modes)
    pts, spread = scan_points(blocks)
    rows = []
    for dE in pts:
        r = census_point(blocks, dE)
        r["window_partners_avg"] = window_partners(modes, 1e9 if math.isinf(dE) else dE)
        # gap guarantee: every integrated-out state is >= dE_tol away
        if not math.isinf(r["min_gap_out"]):
            assert r["min_gap_out"] >= dE - 1e-12, (M, dE, r["min_gap_out"])
        rows.append(r)
    with open(os.path.join(HERE, f"census_{M}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_KEYS)
        for r in rows:
            w.writerow([("inf" if isinstance(r[k], float) and math.isinf(r[k]) else
                         (f"{r[k]:.6g}" if isinstance(r[k], float) else r[k])) for k in CSV_KEYS])

    # exact plateau table
    bp = plateaus(blocks)
    edges = [0.0] + bp + [math.inf]
    prow = []
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        if math.isinf(hi):
            rep = BARE
        elif lo == 0.0:
            rep = 0.0           # (0, g_1] has the same structure as dE_tol = 0
        else:
            rep = math.sqrt(lo * hi)
        r = census_point(blocks, rep)
        r["window_partners_avg"] = float("nan")
        prow.append(dict(k=k, lo=lo, hi=hi, log10_width=(math.log10(hi / lo) if lo > 0 and
                                                         not math.isinf(hi) else math.inf),
                         rep=rep, **{key: r[key] for key in CSV_KEYS if key != "dE_tol"
                                     and key != "window_partners_avg"},
                         size_hist=r["size_hist"]))
    with open(os.path.join(HERE, f"plateaus_{M}.csv"), "w", newline="") as fh:
        keys = ["k", "lo", "hi", "log10_width", "n_classes", "n_terms", "mean_size",
                "max_size", "frac_singleton", "max_width", "partners_avg",
                "n_lambda", "n_lambda_nf", "frob_frac", "nf_frob_frac", "min_gap_out"]
        w = csv.writer(fh)
        w.writerow(keys)
        for p in prow:
            w.writerow([("inf" if isinstance(p[k], float) and math.isinf(p[k]) else
                         (f"{p[k]:.6g}" if isinstance(p[k], float) else p[k])) for k in keys])

    if do_check:
        checks(M, modes, blocks, bp)
    return modes, blocks, rows, prow, spread


def checks(M, modes, blocks, bp):
    """Sanity checks (sparse / small dense only)."""
    from qnu import hamiltonians as HM
    import scipy.sparse.linalg as spla
    par = HM.Params(mu=0.05)
    # (1) dE_tol = 0 reproduces exact shells (legacy 'shell' partner count)
    c0 = census_point(blocks, 0.0)
    sh = W.partner_stats(modes, "shell")["avg"]
    assert abs(c0["partners_avg"] - sh) < 1e-12, (c0["partners_avg"], sh)
    bare = W.partner_stats(modes, "bare")["avg"]
    cb = census_point(blocks, BARE)
    assert abs(cb["partners_avg"] - bare) < 1e-12
    # class count below the smallest gap equals dE_tol=0, above the largest = n_blocks
    assert census_point(blocks, bp[0] * 0.5)["n_classes"] == c0["n_classes"]
    assert census_point(blocks, bp[-1] * 1.01)["n_classes"] == len(blocks)
    # (2) huge dE_tol: H_eff1 == H_full
    Hb = HM.H_full(modes, par)
    He = HM.H_eff1(modes, par, dE_tol=1e6)
    assert spla.norm(Hb - He) < 1e-12
    # (3) Frobenius ratio from lambdas == ratio from the sparse operators
    Hn_bare = HM.H_nunu(modes, par)
    for dE in [0.0, 0.05, 0.3, 1.0]:
        Hn = HM.H_nunu(modes, par, dE_tol=dE)
        ratio = spla.norm(Hn) / spla.norm(Hn_bare)
        assert abs(ratio - census_point(blocks, dE)["frob_frac"]) < 1e-10, (dE, ratio)
    # (4) bare G restricted to each class is rank one with eigenvalue lambda_c
    nchk = 0
    for dE in [0.0, 0.1, 0.3, 1.0]:
        for b in blocks:
            if b.size < 2:
                continue
            G = W.block_g_matrix(b)
            for c in W.energy_classes(b.energies, dE):
                ev = np.linalg.eigvalsh(G[np.ix_(c, c)])
                lam_c = float(np.sum(np.abs(b.fvals[c]) ** 2))
                assert abs(ev[-1] - lam_c) < 1e-10 and np.all(np.abs(ev[:-1]) < 1e-10)
                nchk += 1
    print(f"  [check {M}] shell={sh:.4f} bare={bare:.4f}  H_eff1(inf)==H_full  "
          f"Frobenius ratio ok  rank-one ok on {nchk} class blocks")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--grid", type=int, nargs="+", default=[11, 35], choices=sorted(GRIDS))
    ap.add_argument("--check", action="store_true", help="run sanity checks")
    ap.add_argument("--plot", action="store_true", help="make c7a_census.pdf/.png")
    a = ap.parse_args()
    res = {}
    for M in a.grid:
        modes, blocks, rows, prow, spread = run_grid(M, a.check)
        res[M] = (rows, prow)
        print(f"grid {M}: {len(blocks)} Z blocks ({sum(b.null for b in blocks)} null), "
              f"{sum(b.size for b in blocks)} ordered pairs, max intra-block spread "
              f"{spread:.4f}, {len(prow)} plateaus, smallest gap {prow[0]['hi']:.3g}, "
              f"largest {prow[-1]['lo']:.3g}")
    if a.plot:
        from plot_census import plot
        plot()


if __name__ == "__main__":
    main()
