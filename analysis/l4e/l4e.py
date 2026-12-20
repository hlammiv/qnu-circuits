"""L4e: N-scaling of the kinetic clock t50(S_K) under (A) on the 11-mode grid.

Extends the l4 chain runs to N = 9, 10 and fits t50(S_K) * mu vs N at
mu = 0.1 and 0.3 (l4 has mu = 0.05, 0.3, 1.0 only).  Only (A) is run: under
F and B0 (N >= 5) S_K stays at log N.  Reuses analysis/l4x/l4xlib.py (and
through it analysis/l4/l4lib.py); no change to qnu/.

Chain: l4lib.CHAIN (8 modes) extended by (1,-2) for N = 9 and (2,2) for
N = 10 (the 11th mode, (2,-2), stays empty).  States ee, emu, coh as in l4.
Time grid: 100 steps to t1 = 0.6/mu (as l4), then steps of 0.5 to tmax.
The S_K plateau for t50 is the mean over t in [tmax/2, tmax] (l4: [100, 200];
the tmax = 50 choice is checked against the l4 values at N <= 8, mu = 0.3).

Usage (from the qnu-circuits root):
  python3 analysis/l4e/l4e.py est                  sector dims, CSR estimates -> parts/est.json
  python3 analysis/l4e/l4e.py run N mu tmax [--mode]
                                                   (A), three chain states -> parts/A_N<N>_mu<mu>.json
                                                   (--mode: also the l4 'x1' mode entropy at a coarse set of times)
  python3 analysis/l4e/l4e.py merge                parts -> l4e.json (t50 table, power-law fits)
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "l4x"))
import l4xlib as X  # noqa: E402
from l4xlib import L4, NB  # noqa: E402

PARTS = os.path.join(HERE, "parts")
STATES = ("ee", "emu", "coh")
G = "g11"
MODES = X.modes_of(G)
CHAIN = list(L4.CHAIN) + [(1, -2), (2, 2)]
MAX_BYTES = 12 * 2**30


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _rd(x):
    if isinstance(x, (float, np.floating)):
        return float("%.6g" % x)
    if isinstance(x, (list, tuple)):
        return [_rd(v) for v in x]
    if isinstance(x, dict):
        return {k: _rd(v) for k, v in x.items()}
    return x


def dump(name, obj):
    os.makedirs(PARTS, exist_ok=True)
    with open(os.path.join(PARTS, name), "w") as f:
        json.dump(_rd(obj), f, separators=(",", ":"))


def chain(N):
    zs = CHAIN[:N]
    return zs, tuple(int(x) for x in np.sum(zs, axis=0))


def est():
    out = []
    prm = L4.params(0.3)
    for N in range(3, 11):
        zs, Z = chain(N)
        e = NB.estimate_sector_bytes(MODES, prm, N, Z)
        out.append(dict(N=N, Z=Z, dim=e["dim"], nnz_est=e["nnz"], GiB_est=e["bytes"] / 2**30))
        log(out[-1])
    dump("est.json", out)


def time_grid(mu, tmax, h=0.5):
    t1 = 0.6 / mu
    n1 = 100
    ts = list(t1 / n1 * np.arange(n1 + 1))
    while ts[-1] < tmax - 1e-9:
        ts.append(min(ts[-1] + h, tmax))
    ts = np.array(ts)
    return ts, np.round(np.diff(ts), 9), n1


def run(N, mu, tmax, mode=False):
    t0 = time.time()
    zs, Z = chain(N)
    S = NB.sector_basis(MODES, N, Z)
    H = NB.sector_H(MODES, L4.params(mu), N, Z, sector=S, max_bytes=MAX_BYTES)[0]
    log(f"A N={N} mu={mu} Z={Z} dim={S.dim} nnz={H.nnz} build {time.time()-t0:.0f}s")
    ob = X.Obs(S, {"x1": X.cuts_of(G)["x1"]} if mode else {})
    log(f"obs maps {time.time()-t0:.0f}s")
    ts, dts, n1 = time_grid(mu, tmax)
    chs, bounds = X.make_chebs(H, sorted(set(dts)))
    log(f"bounds {bounds} terms/step {[(h, c.nmv) for h, c in chs.items()]}; {len(ts)} times "
        f"{time.time()-t0:.0f}s")
    V = np.stack([X.slater(S, X.orbitals(MODES, zs, X.chain_flavors(k, N))) for k in STATES], axis=1)
    E0 = np.real(np.einsum("ds,ds->s", V.conj(), H @ V))
    rec_mode = set(range(0, n1 + 1, 5)) | set(range(n1, len(ts), 4))
    res = {k: dict(S=[], S_K=[], S_F=[], N_alpha=[], N_m=[], Ekin=[], t_mode=[], S_mode=[]) for k in STATES}
    M = len(MODES)
    for it, t in enumerate(ts):
        if it:
            V = chs[dts[it - 1]].step(V)
        for i, k in enumerate(STATES):
            g = ob.gamma(V[:, i])
            o = X.one_body(g, MODES)
            for key in ("S", "S_K", "S_F", "N_alpha", "Ekin"):
                res[k][key].append(o[key])
            res[k]["N_m"].append(np.real(np.diag(g)).reshape(NB.NF, M).sum(axis=0).tolist())
            if mode and it in rec_mode:
                res[k]["t_mode"].append(float(t))
                res[k]["S_mode"].append(ob.mode_entropy(V[:, i], "x1"))
        if it >= n1 and (it - n1) % max(1, (len(ts) - n1) // 10) == 0:
            log(f"t={t:.2f} S_K={[round(res[k]['S_K'][-1], 4) for k in STATES]} "
                f"norm-1={np.abs(np.linalg.norm(V, axis=0) - 1).max():.1e} {time.time()-t0:.0f}s")
    for i, k in enumerate(STATES):
        res[k]["E0"] = float(E0[i])
    out = dict(H="A", N=N, mu=mu, Z=list(Z), modes=zs, dim=S.dim, nnz=int(H.nnz), tmax=tmax,
               t=ts.tolist(), n_early=n1, states=res, bounds=list(bounds),
               norm_dev=float(np.abs(np.linalg.norm(V, axis=0) - 1).max()),
               terms={str(h): c.nmv for h, c in chs.items()}, wall=time.time() - t0,
               params=dict(mu=mu, dm21=0.3, dm31=1.0, angles="PDG-like default"))
    dump(f"A_N{N}_mu{mu}.json", out)
    log(f"done {time.time()-t0:.0f}s")


# ----------------------------------------------------------------------------
def rise(t, y, frac, t_lo=None):
    """first time y - y0 reaches frac of (plateau - y0), plateau = mean over
    t >= t_lo (default tmax/2), as l4._rise.  None if the change is < 0.02."""
    t, y = np.asarray(t), np.asarray(y)
    t_lo = t[-1] / 2 if t_lo is None else t_lo
    y0, yp = y[0], y[t >= t_lo].mean()
    if abs(yp - y0) < 0.02:
        return None
    k = np.flatnonzero((y - y0) / (yp - y0) >= frac)
    return float(t[k[0]]) if k.size else None


def rise_interp(t, y, frac):
    """as rise (same 0.02 cut), with linear interpolation between grid points"""
    t, y = np.asarray(t), np.asarray(y)
    y0, yp = y[0], y[t >= t[-1] / 2].mean()
    if abs(yp - y0) < 0.02:
        return None
    f = (y - y0) / (yp - y0)
    k = np.flatnonzero(f >= frac)
    if not k.size or k[0] == 0:
        return None
    k = k[0]
    return float(t[k - 1] + (frac - f[k - 1]) / (f[k] - f[k - 1]) * (t[k] - t[k - 1]))


def powfit(N, y):
    """log y = log a + b log N, least squares; returns a, b, sigma_b (from residuals)"""
    x, z = np.log(N), np.log(y)
    A = np.vstack([np.ones_like(x), x]).T
    c, res, *_ = np.linalg.lstsq(A, z, rcond=None)
    r = z - A @ c
    dof = max(len(x) - 2, 1)
    cov = np.linalg.inv(A.T @ A) * (r @ r) / dof
    return float(math.exp(c[0])), float(c[1]), float(math.sqrt(cov[1, 1]))


def merge():
    rows = []
    for fn in sorted(glob.glob(os.path.join(PARTS, "A_N*_mu*.json"))):
        d = json.load(open(fn))
        t = np.array(d["t"])
        N, mu = d["N"], d["mu"]
        for k, r in d["states"].items():
            SK = np.array(r["S_K"])
            Nm = np.array(r["N_m"])
            DK = 0.5 * np.abs(Nm - Nm[0]).sum(axis=1) / N        # fraction of particles moved
            late = t >= t[-1] / 2
            rows.append(dict(N=N, mu=mu, state=k, dim=d["dim"], tmax=float(t[-1]),
                             SK0=float(SK[0]), SK_plateau=float(SK[late].mean()),
                             SK_late_std=float(SK[late].std()),
                             dSK=float(SK[late].mean() - SK[0]),
                             SK_drift=float(SK[late].mean() - SK[(t >= t[-1] / 4) & ~late].mean()),
                             t50_SK=rise(t, SK, 0.5), t50_SK_interp=rise_interp(t, SK, 0.5),
                             t90_SK=rise(t, SK, 0.9),
                             t50_SK_p10=rise(t, SK, 0.5, t_lo=10.0),
                             DK_plateau=float(DK[late].mean()),
                             t50_DK=rise(t, DK, 0.5), t50_DK_interp=rise_interp(t, DK, 0.5),
                             wall=d["wall"], norm_dev=d["norm_dev"]))
    # l4 reference values (t to 200, plateau over [100, 200])
    l4 = os.path.join(HERE, "..", "l4", "l4.json")
    l4rows = [r for r in json.load(open(l4))["rows"] if r["H"] == "A"] if os.path.exists(l4) else []
    for r in rows:
        m = [q for q in l4rows if q["N"] == r["N"] and abs(q["mu"] - r["mu"]) < 1e-9 and q["state"] == r["state"]]
        r["t50_SK_l4"] = m[0]["t50_SK"] if m else None
    fits = {}
    for mu in sorted({r["mu"] for r in rows}):
        Ns = sorted({r["N"] for r in rows if r["mu"] == mu})
        med = {}
        for key in ("t50_SK_interp", "t50_DK_interp"):
            ys = []
            for N in Ns:
                v = [r[key] for r in rows if r["mu"] == mu and r["N"] == N and r[key] is not None]
                ys.append(float(np.median(v)) * mu if v else None)
            med[key] = ys
        f = dict(N=Ns, t50mu_SK=med["t50_SK_interp"], t50mu_DK=med["t50_DK_interp"])
        for key, lab in (("t50_SK_interp", "SK"), ("t50_DK_interp", "DK")):
            for lo, hi in ((3, 10), (4, 10), (6, 10), (4, 9)):
                sel = [(N, y) for N, y in zip(Ns, med[key]) if y is not None and lo <= N <= hi]
                if len(sel) >= 3:
                    a, b, sb = powfit(np.array([s[0] for s in sel], float), np.array([s[1] for s in sel]))
                    f[f"{lab}_fit_N{lo}-{hi}"] = dict(a=a, b=b, sigma_b=sb, n=len(sel))
            # per-state fits
            for k in STATES:
                sel = [(r["N"], r[key] * mu) for r in rows if r["mu"] == mu and r["state"] == k
                       and r[key] is not None and r["N"] >= 4]
                if len(sel) >= 3:
                    sel.sort()
                    a, b, sb = powfit(np.array([s[0] for s in sel], float), np.array([s[1] for s in sel]))
                    f[f"{lab}_fit_{k}_N4+"] = dict(a=a, b=b, sigma_b=sb, n=len(sel))
        fits[str(mu)] = f
    json.dump(dict(rows=rows, fits=fits), open(os.path.join(HERE, "l4e.json"), "w"), indent=1)
    keys = ["N", "mu", "state", "dim", "SK0", "SK_plateau", "dSK", "SK_drift", "t50_SK", "t50_SK_interp",
            "t50_SK_l4", "t50_SK_p10", "t90_SK", "DK_plateau", "t50_DK_interp", "wall"]
    print(" ".join(f"{k[:11]:>11}" for k in keys))
    for r in sorted(rows, key=lambda r: (r["mu"], r["N"], r["state"])):
        print(" ".join(f"{r[k]:>11.4g}" if isinstance(r[k], float) else f"{str(r[k]):>11}" for k in keys))
    for mu, f in fits.items():
        print("mu", mu, json.dumps(_rd(f)))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "est":
        est()
    elif a[0] == "run":
        run(int(a[1]), float(a[2]), float(a[3]), mode="--mode" in a)
    elif a[0] == "merge":
        merge()
