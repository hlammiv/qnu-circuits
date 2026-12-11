"""C10: truncation, resolution and the 3+1d extension.

Usage (from the qnu-circuits root):
    python3 analysis/c10/c10.py [registers] [cutoff] [flux] [blocks3d] [wbuild] [dynamics]
                                [dynamics3d]
Timings (2 threads): registers..blocks3d < 10 s; wbuild about 3 min; dynamics
about 20 min (peak RSS about 1 GB); dynamics3d about 1 h (peak RSS about 5 GB,
needs a larger memory cap).  No argument runs everything.  Results are merged
into analysis/c10/c10.json; a summary is printed.
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from scipy.sparse.linalg import expm_multiply  # noqa: E402

from qnu import grid, nbody  # noqa: E402
from qnu import hamiltonians as HM  # noqa: E402
from qnu import stateprep as SP  # noqa: E402
from qnu import truncation as T  # noqa: E402
from qnu import weights as W  # noqa: E402

OUT = os.path.join(HERE, "c10.json")


def load():
    if os.path.exists(OUT):
        with open(OUT) as fh:
            return json.load(fh)
    return {}


def save(res):
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)


def gname(d, zmax, flux):
    return f"{d}D-z{zmax}-{'flux' if flux else 'full'}"


def listify(x):
    if isinstance(x, dict):
        return {str(k): listify(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [listify(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


# ----------------------------------------------------------------------------- C10a
def registers():
    out = {}
    for d, zs in ((2, range(1, 8)), (3, range(1, 6))):
        for zmax in zs:
            for flux in (True, False):
                ml = grid.modes(zmax, flux, d=d)
                if len(ml) < 2:
                    continue
                p = T.register_plan(ml)
                p.pop("d")
                p["n_plus_one"] = any(a > b for a, b in zip(p["nZ"]["balanced"], p["n"]["balanced"]))
                out[gname(d, zmax, flux)] = listify(dict(d=d, zmax=zmax, flux=flux, **p))
                print(gname(d, zmax, flux), p["M"], {k: (p["n"][k], p["nZ"][k], p["q_nu"][k],
                                                         p["adder"][k]) for k in p["n"]}, flush=True)
    return out


# ----------------------------------------------------------------------------- C10b
def cutoff():
    counts = {}
    for d, zs in ((2, range(1, 8)), (3, range(1, 6))):
        for zmax in zs:
            for flux in (True, False):
                counts[gname(d, zmax, flux)] = dict(
                    ball=len(grid.modes(zmax, flux, d=d)),
                    box=len(grid.modes(zmax, flux, d=d, cutoff="box")))
    census = {}
    for d, zmax, flux in [(2, 3, True), (2, 3, False), (2, 5, True), (2, 5, False),
                          (3, 2, True), (3, 2, False), (3, 3, True)]:
        ml = grid.modes(zmax, flux, d=d)
        c = T.cutoff_census(ml)
        c["M"] = len(ml)
        census[gname(d, zmax, flux)] = c
        print("cutoff", gname(d, zmax, flux), c, flush=True)
    return dict(counts=counts, census=census)


# ----------------------------------------------------------------------------- C10c
def orbits(ml, Zs):
    syms = T.grid_symmetries(ml)
    seen, n = set(), 0
    for Z in Zs:
        if Z in seen:
            continue
        n += 1
        for R in syms:
            seen.add(tuple(int(x) for x in R @ np.array(Z)))
    return n, len(syms)


def flux():
    out = {}
    P1 = HM.Params(mu=1.0)
    for d, zs in ((2, range(2, 7)), (3, range(2, 4))):
        for zmax in zs:
            for fl in (True, False):
                ml = grid.modes(zmax, fl, d=d)
                c = T.block_census(ml)
                c.pop("size_hist")
                Zs = T.nonnull_Z(ml)
                c["orbits"], c["n_sym"] = orbits(ml, Zs)
                h1 = np.real(HM.h_one_body_no(ml, P1).diagonal()[:len(ml)])
                c["h1_min"], c["h1_max"] = float(h1.min()), float(h1.max())
                out[gname(d, zmax, fl)] = c
                print("flux", gname(d, zmax, fl), c, flush=True)
    return out


# ----------------------------------------------------------------------------- C10d
def blocks3d():
    out = {}
    for d, zmax, fl in [(2, 3, True), (2, 3, False), (2, 5, True),
                        (3, 1, False), (3, 2, True), (3, 2, False), (3, 3, True),
                        (3, 3, False), (3, 4, True)]:
        ml = grid.modes(zmax, fl, d=d)
        t0 = time.time()
        c = T.block_census(ml)
        hist = c.pop("size_hist")
        c["size_hist"] = {int(k): int(v) for k, v in sorted(hist.items())}
        c["orbits"], c["n_sym"] = orbits(ml, T.nonnull_Z(ml))
        lam = sorted(b.lam for b in W.z_blocks(ml) if not b.null)
        c["lam_sorted"] = lam
        c["tree_points_default"] = T.tree_point_count(ml)
        for dE in (0.0, 0.3):
            cb = T.block_census(ml, dE_tol=dE)
            c[f"B{dE}"] = dict(n_terms=cb["n_terms"], max_size=cb["max_size"],
                               n_distinct_lam=cb["n_distinct_lam"])
        c["seconds"] = round(time.time() - t0, 1)
        out[gname(d, zmax, fl)] = c
        print("blocks", gname(d, zmax, fl), {k: v for k, v in c.items() if k not in
                                            ("lam_sorted", "size_hist")}, flush=True)
    return out


def wbuild():
    """Build the C5 mux W (treatment A) on small grids with d-component codes and
    check it on every block (sparse simulation)."""
    out = {}
    for d, zmax, fl in [(2, 3, True), (2, 3, False), (2, 5, True), (3, 1, False),
                        (3, 2, True), (3, 2, False)]:
        ml = grid.modes(zmax, fl, d=d)
        terms = T.prep_terms_d(ml)
        nz1, nZ = len(terms[0].codes[0]), len(terms[0].zcode)
        L = SP.Layout(list(range(nz1)), list(range(nz1, nz1 + nZ)),
                      list(range(nz1 + nZ, nz1 + nZ + 12)), nz1 + nZ + 12)
        t0 = time.time()
        order = SP.best_tree_order(terms, nz1)
        C, info = SP.build_W_mux(terms, L, order=order)
        chk = SP.check_W(C, terms, L)
        cs = SP.cost_summary(C)
        r = dict(M=len(ml), n_terms=len(terms), nz1=nz1, nZ=nZ,
                 points=SP.tree_points(terms, nz1, order),
                 sum_support=int(sum(len(t.codes) for t in terms)),
                 sum=cs["sum"], t_count=cs["t_count"], n_rot=cs["n_rot"],
                 max_err=chk["max_err"], max_leak=chk["max_leak"],
                 seconds=round(time.time() - t0, 1))
        out[gname(d, zmax, fl)] = r
        print("W", gname(d, zmax, fl), r, flush=True)
    return out


# ----------------------------------------------------------------------------- C10e
PARAMS = {"0.05": HM.Params(mu=0.05, dm21=0.3, dm31=1.0),
          "0.3": HM.Params(mu=0.3, dm21=0.3, dm31=1.0)}
TMAX = {"0.05": 40.0, "0.3": 10.0}
NT = 81
FAMILIES = {"2D-flux": (2, True, range(2, 8)), "2D-full": (2, False, range(2, 7)),
            "3D-flux": (3, True, range(2, 5)), "3D-full": (3, False, range(2, 4))}
# 3D z5 flux (217 modes) and z4 full (256) need > 3 GB for the dense-index pair table
# initial states: (flavor, in-plane momentum); all on every flux grid with zmax >= 2
INIT = {2: [(0, (1, 0)), (1, (1, 1))], 3: [(0, (1, 0)), (1, (1, 1)), (2, (1, -1))]}


def evolve(ml, P, init, ts):
    d = len(ml[0])
    M = len(ml)
    idx = {z: i for i, z in enumerate(ml)}
    init = [(a, tuple(z) + (0,) * (d - len(z))) for a, z in init]
    orbs = sorted(a * M + idx[z] for a, z in init)
    Z = tuple(sum(z[c] for _, z in init) for c in range(d))
    H, S = nbody.sector_H(ml, P, len(init), Z)
    psi = np.zeros(S.dim, complex)
    psi[S.index(orbs)] = 1.0
    occ = S.occ.astype(np.int64)
    n_e_a = (occ == idx[init[0][1]]).sum(1)            # electron at z_a (orbital 0*M + m_a)
    fwd = np.all(np.isin(occ % M, [idx[z] for _, z in init]), axis=1)
    psis = expm_multiply(-1j * H.tocsc(), psi, start=ts[0], stop=ts[-1], num=len(ts),
                         endpoint=True)
    p = np.abs(psis) ** 2
    return p @ n_e_a, p @ fwd, S.dim


def dynamics():
    out = {}
    for N in (2, 3):
        for mu, P in PARAMS.items():
            ts = np.linspace(0, TMAX[mu], NT)
            for fam, (d, fl, zs) in FAMILIES.items():
                for zmax in zs:
                    ml = grid.modes(zmax, fl, d=d)
                    t0 = time.time()
                    obs, fwd, dim = evolve(ml, P, INIT[N], ts)
                    key = f"N{N}-mu{mu}-{fam}-z{zmax}"
                    plan = T.register_plan(ml)
                    out[key] = dict(N=N, mu=float(mu), family=fam, zmax=zmax, M=len(ml),
                                    dim=dim, t=ts.tolist(), obs=obs.tolist(), fwd=fwd.tolist(),
                                    q_nu_bal=plan["q_nu"]["balanced"],
                                    q_nu_label=plan["q_nu"]["label"],
                                    seconds=round(time.time() - t0, 2))
                    print(key, len(ml), dim, f"O(T)={obs[-1]:.4f} fwd_min={fwd.min():.4f}",
                          out[key]["seconds"], flush=True)
    return out


def dynamics3d():
    """Largest 3D grids (217 / 256 modes); peak RSS about 5 GB, so run it with a
    larger memory cap (or on a bigger machine).  Same keys as ``dynamics``."""
    out = {}
    for N in (2, 3):
        for mu, P in PARAMS.items():
            ts = np.linspace(0, TMAX[mu], NT)
            for fam, d, fl, zmax in (("3D-flux", 3, True, 5), ("3D-full", 3, False, 4)):
                ml = grid.modes(zmax, fl, d=d)
                t0 = time.time()
                obs, fwd, dim = evolve(ml, P, INIT[N], ts)
                plan = T.register_plan(ml)
                key = f"N{N}-mu{mu}-{fam}-z{zmax}"
                out[key] = dict(N=N, mu=float(mu), family=fam, zmax=zmax, M=len(ml), dim=dim,
                                t=ts.tolist(), obs=obs.tolist(), fwd=fwd.tolist(),
                                q_nu_bal=plan["q_nu"]["balanced"],
                                q_nu_label=plan["q_nu"]["label"],
                                seconds=round(time.time() - t0, 2))
                print(key, len(ml), dim, f"O(T)={obs[-1]:.4f}", out[key]["seconds"], flush=True)
    return out


SECTIONS = dict(registers=registers, cutoff=cutoff, flux=flux, blocks3d=blocks3d,
                wbuild=wbuild, dynamics=dynamics, dynamics3d=dynamics3d)

if __name__ == "__main__":
    which = sys.argv[1:] or list(SECTIONS)
    res = load()
    for w in which:
        t0 = time.time()
        res[w] = listify(SECTIONS[w]())
        print(f"[{w}] {time.time() - t0:.1f} s", flush=True)
        save(res)
