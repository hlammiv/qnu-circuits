#!/usr/bin/env python3
"""C4: rank-one block table of the pair interaction (input for C5, C3b.2, C7b).

For each grid (11, 28, 35 modes) and treatment
    A      bare H_nunu: one term per total momentum Z;
    B0     (B) with gap-based classes at dE_tol = 0 (exact shells, CSY H^(K));
    B0.3   (B) at dE_tol = 0.3;
    B1     (B) at dE_tol = 1,
every block B = Z or (Z, class) carries one rank-one term
    2 mu lambda_B |fhat_B><fhat_B| (x) Pi_sym      (notes eq:rank-one),
lambda_B summed over ordered pairs.  This script tabulates, per block:
size k (number of z1 values = ordered pairs), lambda, null flag, support of
fhat, whether fhat is real up to a global phase, the z1 values and their
register codes, the reference value for W, and the symmetry orbit.  It also
writes per-(grid, treatment) summaries and downstream cost counts.

Outputs (next to this file):
    blocks_{11,28,35}.csv      one row per block (all treatments)
    amplitudes_{11,28,35}.csv  one row per (block, z1): fhat amplitude, register code
    summary.csv                one row per grid x treatment
    c4_blocks.pdf/.png         figure (with --plot)

Run from the qnu-circuits root (about 10 s):
    python3 analysis/c4/block_table.py [--check] [--plot]
Deterministic; qnu is imported read-only.  The class census vs dE_tol is in
analysis/c7a (not repeated here).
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

GRIDS = {11: dict(zmax=3, flux=True), 28: dict(zmax=3, flux=False),
         35: dict(zmax=5, flux=True)}
TREATMENTS = [("A", None), ("B0", 0.0), ("B0.3", 0.3), ("B1", 1.0)]
EQ = W.EQ_TOL
NULL_TOL = 1e-12          # lambda <= this -> null (same as qnu.weights)
AMP_TOL = 1e-12           # |fhat| <= this -> outside the support
FUSE_ABS = 1e-9           # absolute fusion tolerance for distinct lambda
FUSE_REL = 1e-6           # relative grouping tolerance for distinct lambda
REAL_TOL = 1e-10          # max |Im| after removing the global phase
Z1_REF = (0, 0)           # proposed reference value of W (out of grid, all-|0>)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def grid_modes(M):
    m = GR.modes(**GRIDS[M])
    assert len(m) == M
    return m


def fuse_abs(vals, tol=FUSE_ABS):
    """Distinct values: sort, new group whenever the gap to the previous value > tol.
    Returns list of (representative, multiplicity)."""
    v = np.sort(np.asarray(vals, dtype=float))
    groups = []
    for x in v:
        if groups and x - groups[-1][-1] <= tol:
            groups[-1].append(x)
        else:
            groups.append([x])
    return [(float(np.mean(g)), len(g)) for g in groups]


def fuse_rel(vals, tol=FUSE_REL):
    """Same with a relative gap: new group when (x - prev)/x > tol."""
    v = np.sort(np.asarray(vals, dtype=float))
    groups = []
    for x in v:
        if groups and (x - groups[-1][-1]) <= tol * abs(x):
            groups[-1].append(x)
        else:
            groups.append([x])
    return [(float(np.mean(g)), len(g)) for g in groups]


def reg_code(z, n):
    """Qutrit levels of z1 on the 2n momentum trits ([zx LSB..MSB, zy LSB..MSB])."""
    return "".join(str(l) for l in GR.register_levels(0, z, n)[1:])


def is_real_up_to_phase(v):
    if not np.any(np.abs(v) > AMP_TOL):
        return True
    a = v[int(np.argmax(np.abs(v)))]
    return float(np.max(np.abs((v * np.conj(a) / abs(a)).imag))) < REAL_TOL


def n_rel_phases(v):
    """Distinct phases of the support amplitudes modulo sign and global phase
    (= number of distinct diagonal phases W needs after real rotations)."""
    s = v[np.abs(v) > AMP_TOL]
    if s.size == 0:
        return 0
    a = s[int(np.argmax(np.abs(s)))]
    ph = np.angle(s * np.conj(a) / abs(a)) % math.pi          # mod pi: sign is real
    ph[np.isclose(ph, math.pi, atol=1e-9)] = 0.0
    return len(fuse_abs(ph, 1e-9))


def symmetry_ops(modes):
    """Integer 2x2 matrices of D4 that map the grid onto itself."""
    S = {tuple(m) for m in modes}
    ops = []
    for a, b, c, d in [(1, 0, 0, 1), (0, -1, 1, 0), (-1, 0, 0, -1), (0, 1, -1, 0),
                       (1, 0, 0, -1), (-1, 0, 0, 1), (0, 1, 1, 0), (0, -1, -1, 0)]:
        R = np.array([[a, b], [c, d]])
        if {tuple(int(x) for x in R @ np.array(m)) for m in modes} == S:
            ops.append(R)
    return ops


def _ap(R, z):
    return tuple(int(x) for x in R @ np.array(z))


# ----------------------------------------------------------------------------
# the table
# ----------------------------------------------------------------------------
def block_terms(modes, dE_tol):
    """Yield (Z, cls, b, idx) for every block of a treatment, null ones included.
    cls = -1 for the bare treatment (dE_tol None)."""
    for b in W.z_blocks(modes):
        if dE_tol is None:
            yield b.Z, -1, b, list(range(b.size))
        else:
            for ci, c in enumerate(W.energy_classes(b.energies, dE_tol, EQ)):
                yield b.Z, ci, b, sorted(c)


def build_table(M):
    """Rows (one per block, all treatments) and amplitude rows for grid M."""
    modes = grid_modes(M)
    n = GR.n_trits_needed(modes)
    ops = symmetry_ops(modes)
    rows, amps = [], []
    for tname, dE in TREATMENTS:
        trows = []
        for Z, ci, b, idx in block_terms(modes, dE):
            fv = b.fvals[idx]
            lam = float(np.sum(np.abs(fv) ** 2))
            null = lam <= NULL_TOL
            fh = np.zeros_like(fv) if null else fv.conj() / math.sqrt(lam)
            pairs = [b.pairs[i] for i in idx]
            E = b.energies[idx]
            supp = int(np.sum(np.abs(fh) > AMP_TOL))
            z1s = [p[0] for p in pairs]
            r = dict(grid=M, treatment=tname, dE_tol=("inf" if dE is None else dE),
                     Zx=Z[0], Zy=Z[1], cls=ci, k=len(idx), lam=0.0 if null else lam,
                     null=int(null), support=supp, n_unordered=supp // 2,
                     real=int(is_real_up_to_phase(fh)), n_phases=n_rel_phases(fh),
                     E_min=float(E.min()), E_max=float(E.max()),
                     z1_ref=f"{Z1_REF[0]}:{Z1_REF[1]}",
                     z1_ref_inblock=f"{z1s[0][0]}:{z1s[0][1]}",
                     z1_values=";".join(f"{z[0]}:{z[1]}" for z in z1s),
                     z1_codes=";".join(reg_code(z, n) for z in z1s),
                     abs_profile=tuple(np.round(np.sort(np.abs(fh))[::-1], 9)),
                     _pairs=pairs, _fhat=fh)
            trows.append(r)
            for j, ((z1, z2), a, e) in enumerate(zip(pairs, fh, E)):
                amps.append(dict(grid=M, treatment=tname, Zx=Z[0], Zy=Z[1], cls=ci, j=j,
                                 z1x=z1[0], z1y=z1[1], z2x=z2[0], z2y=z2[1], E=float(e),
                                 re=float(a.real), im=float(a.imag), abs=float(abs(a)),
                                 z1_code=reg_code(z1, n)))
        # symmetry orbits of blocks (keyed by (Z, cls)); classes map with the same
        # index because |Rz| = |z| preserves the energy ordering
        key = {(r["Zx"], r["Zy"], r["cls"]): r for r in trows}
        orbit = {}
        for kk in key:
            if kk in orbit:
                continue
            for R in ops:
                Zr = _ap(R, kk[:2])
                orbit.setdefault((Zr[0], Zr[1], kk[2]), kk)
        for kk, r in key.items():
            o = orbit[kk]
            r["orbit"] = f"{o[0]}:{o[1]}:{o[2]}"
        rows += trows
    return modes, n, ops, rows, amps


def check_symmetry(rows, ops):
    """Symmetry-related blocks have the same lambda and the same |fhat| on mapped z1."""
    by = {(r["treatment"], r["Zx"], r["Zy"], r["cls"]): r for r in rows}
    nchk = 0
    for (t, zx, zy, c), r in by.items():
        amp = {p[0]: a for p, a in zip(r["_pairs"], r["_fhat"])}
        for R in ops:
            Zr = _ap(R, (zx, zy))
            s = by[(t, Zr[0], Zr[1], c)]
            assert abs(s["lam"] - r["lam"]) < 1e-12
            amp_s = {p[0]: a for p, a in zip(s["_pairs"], s["_fhat"])}
            for z1, a in amp.items():
                assert abs(abs(amp_s[_ap(R, z1)]) - abs(a)) < 1e-12
            nchk += 1
    return nchk


def check_rank_one(rows, modes):
    """The bare G restricted to each block is lambda |fhat><fhat| (rank one)."""
    G = {b.Z: (b, W.block_g_matrix(b)) for b in W.z_blocks(modes)}
    nchk = 0
    for r in rows:
        b, Gz = G[(r["Zx"], r["Zy"])]
        pos = {p: i for i, p in enumerate(b.pairs)}
        idx = [pos[p] for p in r["_pairs"]]
        Gc = Gz[np.ix_(idx, idx)]
        fh = r["_fhat"]
        assert np.max(np.abs(Gc - r["lam"] * np.outer(fh, fh.conj()))) < 1e-12
        sv = np.linalg.svd(Gc, compute_uv=False)
        assert sv.size < 2 or sv[1] < 1e-10
        nchk += 1
    return nchk


# ----------------------------------------------------------------------------
# summaries
# ----------------------------------------------------------------------------
def summarize(M, n, rows):
    out = []
    nZ_trits = None
    for tname, dE in TREATMENTS:
        tr = [r for r in rows if r["treatment"] == tname]
        nn = [r for r in tr if not r["null"]]
        lam = [r["lam"] for r in nn]
        fa, fr = fuse_abs(lam), fuse_rel(lam)
        Zs = {(r["Zx"], r["Zy"]) for r in tr}
        nZ_trits = max(GR.n_trits_needed([z for z in Zs]), 1)
        orbits_nn = {r["orbit"] for r in nn}
        profiles = {r["abs_profile"] for r in nn}
        supp = [r["support"] for r in nn]
        out.append(dict(
            grid=M, treatment=tname, dE_tol=("inf" if dE is None else dE),
            n_trits_z1=n, n_trits_Z=nZ_trits, n_Z=len(Zs),
            n_blocks=len(tr), n_nonnull=len(nn), n_null=len(tr) - len(nn),
            sum_k=sum(r["k"] for r in tr), max_k=max(r["k"] for r in tr),
            mean_k_nonnull=float(np.mean([r["k"] for r in nn])),
            k_hist=dict(sorted(Counter(r["k"] for r in tr).items())),
            k_hist_nonnull=dict(sorted(Counter(r["k"] for r in nn).items())),
            sum_support=sum(supp), max_support=max(supp),
            n_lambda_abs=len(fa), n_lambda_rel=len(fr),
            lambda_mult_hist=dict(sorted(Counter(m for _, m in fa).items())),
            max_lambda_mult=max(m for _, m in fa),
            n_real=sum(r["real"] for r in nn),
            max_phases=max(r["n_phases"] for r in nn),
            n_orbits=len(orbits_nn), n_abs_profiles=len(profiles),
            # --- cost estimates (see RESULTS.md; labelled estimates) ---
            # W: out-of-grid reference -> s two-level rotations per block of support s
            #    (s-1 data-dependent angles + 1 fixed transfer off the reference)
            W_rot_naive=sum(supp),
            W_angles_naive=sum(s - 1 for s in supp),
            # exploiting fhat(z2,z1) = -fhat(z1,z2): u = s/2 unordered amplitudes
            W_angles_antisym=sum(s // 2 - 1 for s in supp),
            W_layers=max(supp),
            # C3b.2: distinct phases 2 mu lambda t after fusing degenerate lambda
            C3b2_phases=len(fa),
        ))
    return out


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------
BLOCK_KEYS = ["grid", "treatment", "dE_tol", "Zx", "Zy", "cls", "k", "lam", "null",
              "support", "n_unordered", "real", "n_phases", "E_min", "E_max", "orbit",
              "z1_ref", "z1_ref_inblock", "z1_values", "z1_codes"]
AMP_KEYS = ["grid", "treatment", "Zx", "Zy", "cls", "j", "z1x", "z1y", "z2x", "z2y", "E",
            "re", "im", "abs", "z1_code"]
SUM_KEYS = ["grid", "treatment", "dE_tol", "n_trits_z1", "n_trits_Z", "n_Z", "n_blocks",
            "n_nonnull", "n_null", "sum_k", "max_k", "mean_k_nonnull", "sum_support",
            "max_support", "n_lambda_abs", "n_lambda_rel", "max_lambda_mult", "n_real",
            "max_phases", "n_orbits", "n_abs_profiles", "W_rot_naive", "W_angles_naive",
            "W_angles_antisym", "W_layers", "C3b2_phases", "k_hist", "k_hist_nonnull",
            "lambda_mult_hist"]


def _fmt(x):
    if isinstance(x, float):
        return f"{x:.12g}"
    if isinstance(x, dict):
        return " ".join(f"{k}:{v}" for k, v in x.items())
    return x


def write_csv(path, keys, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for r in rows:
            w.writerow([_fmt(r[k]) for k in keys])


def run(grids, do_check):
    summ = []
    tables = {}
    for M in grids:
        modes, n, ops, rows, amps = build_table(M)
        write_csv(os.path.join(HERE, f"blocks_{M}.csv"), BLOCK_KEYS, rows)
        write_csv(os.path.join(HERE, f"amplitudes_{M}.csv"), AMP_KEYS, amps)
        s = summarize(M, n, rows)
        # every treatment partitions the M^2 ordered pairs
        for r in s:
            assert r["sum_k"] == M * M, r
        summ += s
        tables[M] = rows
        if do_check:
            n1 = check_rank_one(rows, modes)
            n2 = check_symmetry(rows, ops)
            print(f"  [check {M}] rank one on {n1} blocks; symmetry ({len(ops)} ops) "
                  f"on {n2} block images; sum k = {M * M} for every treatment")
    write_csv(os.path.join(HERE, "summary.csv"), SUM_KEYS, summ)
    return summ, tables


def print_summary(summ):
    hdr = ("grid trt   blocks nonnull null maxk  #lam(1e-9) #lam(rel) maxmult real "
           "orbits profiles  W_rot  W_ang  layers")
    print(hdr)
    for r in summ:
        print(f"{r['grid']:4d} {r['treatment']:5s} {r['n_blocks']:6d} {r['n_nonnull']:7d} "
              f"{r['n_null']:4d} {r['max_k']:4d}  {r['n_lambda_abs']:10d} "
              f"{r['n_lambda_rel']:9d} {r['max_lambda_mult']:7d} {r['n_real']:4d} "
              f"{r['n_orbits']:6d} {r['n_abs_profiles']:8d} {r['W_rot_naive']:6d} "
              f"{r['W_angles_naive']:6d} {r['W_layers']:7d}")
        print(f"          k_hist(non-null) {r['k_hist_nonnull']}  "
              f"lambda multiplicities {r['lambda_mult_hist']}")


# ----------------------------------------------------------------------------
# figure
# ----------------------------------------------------------------------------
COLORS = {"A": "#257de0", "B0": "#f47230", "B0.3": "#00b894", "B1": "#f2a600"}
LABELS = {"A": "(A) bare", "B0": r"(B) $\Delta E_{\rm tol}=0$",
          "B0.3": r"(B) $\Delta E_{\rm tol}=0.3$", "B1": r"(B) $\Delta E_{\rm tol}=1$"}


def plot(tables, summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#666666",
                         "xtick.color": "#444444", "ytick.color": "#444444"})
    grids = sorted(tables)
    fig, axs = plt.subplots(2, len(grids), figsize=(3.3 * len(grids), 5.4),
                            gridspec_kw=dict(height_ratios=[1.0, 1.0]))
    axs = np.atleast_2d(axs)
    tn = [t for t, _ in TREATMENTS]
    for j, M in enumerate(grids):
        rows = [r for r in tables[M] if not r["null"]]
        # (top) block-size distribution of non-null blocks: cumulative step curves
        ax = axs[0, j]
        kmax = max(r["k"] for r in rows)
        for t in tn:
            ks = np.sort([r["k"] for r in rows if r["treatment"] == t])
            x = np.concatenate([[1], ks, [kmax + 1]])
            y = np.concatenate([[0], np.arange(1, ks.size + 1), [ks.size]])
            ax.step(x, y, where="post", color=COLORS[t], lw=1.8, label=LABELS[t])
        ax.set_xlim(1, kmax + 1)
        ax.set_ylim(0, None)
        ax.set_title(f"{M} modes: non-null blocks with size $\\leq k$", fontsize=9, loc="left",
                     color="#191919")
        ax.set_xlabel("block size $k$ (number of $z_1$ values)")
        if j == 0:
            ax.set_ylabel("cumulative number of blocks")
        ax.grid(True, color="#e6e6e6", lw=0.6)
        # (bottom) distinct lambda per treatment, marker area ~ multiplicity
        ax = axs[1, j]
        for i, t in enumerate(tn):
            lam = [r["lam"] for r in rows if r["treatment"] == t]
            fa = fuse_abs(lam)
            x = [v for v, _ in fa]
            m = np.array([mm for _, mm in fa])
            ax.scatter(x, [len(tn) - 1 - i] * len(x), s=10 + 4 * m, color=COLORS[t],
                       edgecolor="white", linewidth=0.5, zorder=3)
            ax.text(1.0, len(tn) - 1 - i, f" {len(fa)}", transform=ax.get_yaxis_transform(),
                    va="center", ha="left", fontsize=8, color="#444444")
        ax.set_yticks(range(len(tn)))
        ax.set_yticklabels([["A", "B 0", "B 0.3", "B 1"][len(tn) - 1 - i]
                            for i in range(len(tn))] if j == 0 else [])
        ax.set_ylim(-0.6, len(tn) - 0.4)
        ax.set_xscale("log")
        ax.set_xlabel(r"$\lambda$ (ordered-pair sum of $|f|^2$)")
        ax.set_title(r"distinct $\lambda$ (area $\propto$ multiplicity; count at right)",
                     fontsize=8.5, loc="left", color="#191919")
        ax.grid(True, axis="x", which="major", color="#e6e6e6", lw=0.6)
    axs[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(h_pad=1.4, w_pad=1.8)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"c4_blocks.{ext}"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--grid", type=int, nargs="+", default=[11, 28, 35], choices=sorted(GRIDS))
    ap.add_argument("--check", action="store_true", help="rank-one and symmetry checks")
    ap.add_argument("--plot", action="store_true", help="make c4_blocks.pdf/.png")
    a = ap.parse_args()
    summ, tables = run(a.grid, a.check)
    print_summary(summ)
    if a.plot:
        plot(tables, summ)


if __name__ == "__main__":
    main()
