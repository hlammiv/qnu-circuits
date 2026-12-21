"""L4e2: N-scaling of the kinetic clock t50(S_K) under (A) on the 20-mode grid.

Same definitions as analysis/l4e (S_K, t50 with the 0.02 cut, linear
interpolation, plateau = mean over [tmax/2, tmax], D_K second clock, states
ee, emu, coh) so the numbers are comparable; only the flux grid changes from
g11 to g20 (analysis/l4x L4c).  On 20 modes the l4 8-mode chain is used
unchanged (CHAIN[:N], N <= 8), as in the l4x g20 runs, so no chain extension
is needed and 12 or more modes stay empty at every N.

Reuses analysis/l4e/l4e.py (time grid, rise, powfit), analysis/l4x/l4xlib.py
and through it analysis/l4/l4lib.py; no change to qnu/.

Usage (from the qnu-circuits root):
  python3 analysis/l4e2/l4e2.py est                 sector dims, CSR estimates -> parts/est.json
  python3 analysis/l4e2/l4e2.py run N mu tmax       (A), three chain states -> parts/A_N<N>_mu<mu>.json
  python3 analysis/l4e2/l4e2.py merge               parts -> l4e2.json (t50 table, fits, l4x check);
                                                    stdout kept as merge.out
  python3 analysis/l4e2/plot.py                     l4e2.png / l4e2.pdf
"""
import glob
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "l4e"))
sys.path.insert(0, os.path.join(HERE, "..", "l4x"))
import l4e as E  # noqa: E402
import l4xlib as X  # noqa: E402
from l4xlib import L4, NB  # noqa: E402

PARTS = os.path.join(HERE, "parts")
STATES = E.STATES
G = "g20"
MODES = X.modes_of(G)
CHAIN = list(L4.CHAIN)
MAX_BYTES = int(os.environ.get("L4E2_MAX_GIB", "16")) * 2**30
log, _rd = E.log, E._rd


# ----------------------------------------------------------------------------
# memory / thread helpers for the N = 7 sector (dim 4.0M, nnz ~0.5G).
# (i) qnu.nbody.sector_H assembles row chunks and then sp.vstack's them, which
#     holds the CSR twice.  _LowPeakSparse.vstack copies the chunks into one
#     preallocated CSR and drops each chunk from the caller's list as it goes
#     (peak = 1 CSR + 1 chunk).  Same arrays, same order: the result is identical.
# (ii) ParCSR: CSR times a (dim, k) block with a numba prange kernel
#     (NUMBA_NUM_THREADS threads); scipy's matvec is single-threaded.
# ----------------------------------------------------------------------------
class _LowPeakSparse:
    def __getattr__(self, name):
        return getattr(sp, name)

    @staticmethod
    def vstack(chunks, format="csr"):
        ncol = chunks[0].shape[1]
        nrow = sum(c.shape[0] for c in chunks)
        nnz = sum(c.nnz for c in chunks)
        it = np.int32 if max(nnz, ncol) < 2**31 else np.int64
        data = np.empty(nnz, complex)
        ind = np.empty(nnz, it)
        ptr = np.empty(nrow + 1, np.int64)
        ptr[0] = 0
        r = p = 0
        for i in range(len(chunks)):
            c = chunks[i].tocsr()
            n, m = c.shape[0], c.nnz
            data[p:p + m] = c.data
            ind[p:p + m] = c.indices
            ptr[r + 1:r + n + 1] = c.indptr[1:] + p
            r, p = r + n, p + m
            chunks[i] = c = None
        if nnz < 2**31:
            ptr = ptr.astype(np.int32)
        return sp.csr_matrix((data, ind, ptr), shape=(nrow, ncol), copy=False)


def build_H(N, mu, Z, S):
    NB.sp = _LowPeakSparse()
    try:
        return NB.sector_H(MODES, L4.params(mu), N, Z, sector=S, max_bytes=MAX_BYTES)[0]
    finally:
        NB.sp = sp


_KERNEL = None


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        import numba

        @numba.njit(parallel=True, cache=False)
        def k(ptr, ind, dat, X, Y):
            n, m = Y.shape
            for i in numba.prange(n):
                for c in range(m):
                    Y[i, c] = 0
                for p in range(ptr[i], ptr[i + 1]):
                    j = ind[p]
                    a = dat[p]
                    for c in range(m):
                        Y[i, c] += a * X[j, c]
        _KERNEL = k
    return _KERNEL


class ParCSR:
    def __init__(self, H):
        self.H, self.shape, self.dtype = H, H.shape, H.dtype
        self.k = _kernel()

    def __matmul__(self, X):
        X = np.asarray(X)
        one = X.ndim == 1
        X2 = np.ascontiguousarray(X.reshape(X.shape[0], -1), dtype=complex)
        Y = np.empty_like(X2)
        self.k(self.H.indptr, self.H.indices, self.H.data, X2, Y)
        return Y[:, 0] if one else Y


def dump(name, obj):
    os.makedirs(PARTS, exist_ok=True)
    with open(os.path.join(PARTS, name), "w") as f:
        json.dump(_rd(obj), f, separators=(",", ":"))


def chain(N):
    if N > len(CHAIN):
        raise ValueError("chain has 8 modes")
    zs = CHAIN[:N]
    return zs, tuple(int(x) for x in np.sum(zs, axis=0))


def est():
    out = []
    prm = L4.params(0.3)
    for N in range(3, 9):
        zs, Z = chain(N)
        e = NB.estimate_sector_bytes(MODES, prm, N, Z)
        out.append(dict(N=N, Z=Z, dim=e["dim"], nnz_est=e["nnz"], GiB_est=e["bytes"] / 2**30,
                        filling=N / len(MODES)))
        log(out[-1])
    dump("est.json", out)


def run(N, mu, tmax):
    t0 = time.time()
    zs, Z = chain(N)
    S = NB.sector_basis(MODES, N, Z)
    H = build_H(N, mu, Z, S)
    log(f"A N={N} mu={mu} Z={Z} dim={S.dim} nnz={H.nnz} build {time.time()-t0:.0f}s")
    nth = int(os.environ.get("NUMBA_NUM_THREADS", "1"))
    if nth > 1:
        HP = ParCSR(H)
        x = np.random.default_rng(1).standard_normal((S.dim, 3)) + 0j
        log(f"ParCSR({nth} threads) vs scipy: {np.abs(HP @ x - H @ x).max():.1e}")
        del x
    ob = X.Obs(S, {})
    log(f"obs maps {time.time()-t0:.0f}s")
    ts, dts, n1 = E.time_grid(mu, tmax)
    bounds = None
    if nth > 1:
        import scipy.sparse.linalg as spla
        op = spla.LinearOperator(H.shape, matvec=lambda v: HP @ v, dtype=complex)
        bounds = (spla.eigsh(op, k=1, which="SA", tol=1e-6, return_eigenvectors=False)[0],
                  spla.eigsh(op, k=1, which="LA", tol=1e-6, return_eigenvectors=False)[0])
    chs, bounds = X.make_chebs(H, sorted(set(dts)), bounds=bounds)
    if nth > 1:
        for c in chs.values():
            c.H = HP
    log(f"bounds {bounds} terms/step {[(h, c.nmv) for h, c in chs.items()]}; {len(ts)} times "
        f"{time.time()-t0:.0f}s")
    V = np.stack([X.slater(S, X.orbitals(MODES, zs, X.chain_flavors(k, N))) for k in STATES], axis=1)
    E0 = np.real(np.einsum("ds,ds->s", V.conj(), H @ V))
    res = {k: dict(S=[], S_K=[], S_F=[], N_alpha=[], N_m=[], Ekin=[]) for k in STATES}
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
        if it >= n1 and (it - n1) % max(1, (len(ts) - n1) // 10) == 0:
            log(f"t={t:.2f} S_K={[round(res[k]['S_K'][-1], 4) for k in STATES]} "
                f"norm-1={np.abs(np.linalg.norm(V, axis=0) - 1).max():.1e} {time.time()-t0:.0f}s")
    for i, k in enumerate(STATES):
        res[k]["E0"] = float(E0[i])
    out = dict(H="A", grid=G, N=N, mu=mu, Z=list(Z), modes=zs, dim=S.dim, nnz=int(H.nnz), tmax=tmax,
               t=ts.tolist(), n_early=n1, states=res, bounds=list(bounds),
               norm_dev=float(np.abs(np.linalg.norm(V, axis=0) - 1).max()),
               terms={str(h): c.nmv for h, c in chs.items()}, wall=time.time() - t0,
               params=dict(mu=mu, dm21=0.3, dm31=1.0, angles="PDG-like default"))
    dump(f"A_N{N}_mu{mu}.json", out)
    log(f"done {time.time()-t0:.0f}s")


# ----------------------------------------------------------------------------
def clocks(t, SK, Nm, N, t_lo=None):
    """l4e observables for one state's time series"""
    t, SK, Nm = np.asarray(t), np.asarray(SK), np.asarray(Nm)
    DK = 0.5 * np.abs(Nm - Nm[0]).sum(axis=1) / N
    late = t >= t[-1] / 2
    return dict(SK0=float(SK[0]), SK_plateau=float(SK[late].mean()), dSK=float(SK[late].mean() - SK[0]),
                SK_drift=float(SK[late].mean() - SK[(t >= t[-1] / 4) & ~late].mean()),
                t50_SK=E.rise(t, SK, 0.5), t50_SK_interp=E.rise_interp(t, SK, 0.5),
                t90_SK=E.rise(t, SK, 0.9), t50_SK_p10=E.rise(t, SK, 0.5, t_lo=10.0),
                DK_plateau=float(DK[late].mean()), t50_DK_interp=E.rise_interp(t, DK, 0.5),
                t_dSK025=t_fixed(t, SK, 0.25), t_dSK010=t_fixed(t, SK, 0.10), t_DK010=t_fixed(t, DK, 0.10))


def t_fixed(t, y, dy):
    """first time y - y0 reaches dy (absolute, no plateau normalization), interpolated"""
    t, y = np.asarray(t), np.asarray(y) - y[0]
    k = np.flatnonzero(y >= dy)
    if not k.size or k[0] == 0:
        return None
    k = k[0]
    return float(t[k - 1] + (dy - y[k - 1]) / (y[k] - y[k - 1]) * (t[k] - t[k - 1]))


def l4x_ref():
    """t50 etc. from the l4x g20 chain runs (mu = 0.3, tmax = 200, same early grid).
    l4x stores N_alpha but not N_m, so D_K is not available there."""
    out = []
    for fn in sorted(glob.glob(os.path.join(HERE, "..", "l4x", "parts", "g20_A_N*_mu0.3_t200_chain*.json"))):
        d = json.load(open(fn))
        for k in STATES:
            if k not in d["states"]:
                continue
            r = d["states"][k]
            t, SK = np.array(r["t"]), np.array(r["S_K"])
            late = t >= t[-1] / 2
            out.append(dict(N=d["N"], state=k, SK_plateau=float(SK[late].mean()),
                            t50_SK_interp=E.rise_interp(t, SK, 0.5), t50_SK=E.rise(t, SK, 0.5),
                            t_SK=t.tolist(), SK=SK.tolist()))
    return out


def l4e_ref():
    """11-mode medians (analysis/l4e parts) of t_dSK025 * mu, for comparison"""
    out = {}
    for fn in sorted(glob.glob(os.path.join(HERE, "..", "l4e", "parts", "A_N*_mu*.json"))):
        d = json.load(open(fn))
        for dy in (0.1, 0.25):
            v = [t_fixed(d["t"], r["S_K"], dy) for r in d["states"].values()]
            v = [x for x in v if x is not None]
            out.setdefault(f"dSK{dy:g}", {}).setdefault(str(d["mu"]), {})[d["N"]] = \
                float(np.median(v)) * d["mu"] if v else None
    return out


def val_l4x():
    """parts/val_A_N4_mu0.3_t200.json (this driver, t to 200) against the l4x g20 run:
    max |S_K difference| at the common times, per state"""
    fa = os.path.join(PARTS, "val_A_N4_mu0.3_t200.json")
    fb = os.path.join(HERE, "..", "l4x", "parts", "g20_A_N4_mu0.3_t200_chain.json")
    if not (os.path.exists(fa) and os.path.exists(fb)):
        return None
    a, b = json.load(open(fa)), json.load(open(fb))
    ta, out = np.array(a["t"]), {}
    for k in STATES:
        tb = np.array(b["states"][k]["t"])
        ya, yb = np.array(a["states"][k]["S_K"]), np.array(b["states"][k]["S_K"])
        ij = [(i, j) for j, t in enumerate(tb) for i in np.flatnonzero(np.abs(ta - t) < 1e-9)]
        out[k] = dict(n_common=len(ij), max_abs_dSK=float(max(abs(ya[i] - yb[j]) for i, j in ij)),
                      SK_late=float(ya[ta >= 100].mean()), SK_late_l4x=float(yb[tb >= 100].mean()))
    return out


def merge():
    rows = []
    for fn in sorted(glob.glob(os.path.join(PARTS, "A_N*_mu*.json"))):
        d = json.load(open(fn))
        t = np.array(d["t"])
        for k, r in d["states"].items():
            c = clocks(t, r["S_K"], r["N_m"], d["N"])
            for tc in (20.0, 25.0):              # same run cut at a shorter tmax (plateau over [tc/2, tc])
                if t[-1] >= tc - 1e-9:
                    m = t <= tc + 1e-9
                    c[f"t50_SK_tmax{tc:g}"] = E.rise_interp(t[m], np.array(r["S_K"])[m], 0.5)
            rows.append(dict(N=d["N"], mu=d["mu"], state=k, dim=d["dim"], nnz=d["nnz"], tmax=float(t[-1]),
                             filling=d["N"] / len(MODES), wall=d["wall"], norm_dev=d["norm_dev"], **c))
    ref = l4x_ref()
    for r in rows:
        m = [q for q in ref if q["N"] == r["N"] and abs(r["mu"] - 0.3) < 1e-9 and q["state"] == r["state"]]
        r["t50_SK_l4x"] = m[0]["t50_SK_interp"] if m else None
        r["SK_plateau_l4x"] = m[0]["SK_plateau"] if m else None
    fits = {}
    for mu in sorted({r["mu"] for r in rows}):
        Ns = sorted({r["N"] for r in rows if r["mu"] == mu})
        med = {}
        for key in ("t50_SK_interp", "t50_DK_interp", "t_dSK025", "t50_SK_tmax25", "t_dSK010", "t_DK010"):
            med[key] = []
            for N in Ns:
                v = [r[key] for r in rows if r["mu"] == mu and r["N"] == N and r[key] is not None]
                med[key].append(float(np.median(v)) * mu if v else None)
        f = dict(N=Ns, t50mu_SK=med["t50_SK_interp"], t50mu_DK=med["t50_DK_interp"],
                 tmu_dSK025=med["t_dSK025"], t50mu_SK_tmax25=med["t50_SK_tmax25"],
                 tmu_dSK010=med["t_dSK010"], tmu_DK010=med["t_DK010"])
        for key, lab in (("t50_SK_interp", "SK"), ("t50_DK_interp", "DK"), ("t_dSK025", "dSK025"),
                         ("t50_SK_tmax25", "SKt25"), ("t_dSK010", "dSK010"), ("t_DK010", "DK010")):
            for lo, hi in ((3, Ns[-1]), (4, Ns[-1]), (5, Ns[-1])):
                sel = [(N, y) for N, y in zip(Ns, med[key]) if y is not None and lo <= N <= hi]
                if len(sel) >= 3:
                    a, b, sb = E.powfit(np.array([s[0] for s in sel], float), np.array([s[1] for s in sel]))
                    f[f"{lab}_fit_N{lo}-{hi}"] = dict(a=a, b=b, sigma_b=sb, n=len(sel))
            for k in STATES:
                sel = sorted((r["N"], r[key] * mu) for r in rows if r["mu"] == mu and r["state"] == k
                             and r[key] is not None and r["N"] >= 4)
                if len(sel) >= 3:
                    a, b, sb = E.powfit(np.array([s[0] for s in sel], float), np.array([s[1] for s in sel]))
                    f[f"{lab}_fit_{k}_N4+"] = dict(a=a, b=b, sigma_b=sb, n=len(sel))
        fits[str(mu)] = f
    json.dump(_rd(dict(rows=rows, fits=fits, val_l4x=val_l4x(), l4e_ref_tmu_dSK=l4e_ref(), l4x_ref=[{k: v for k, v in q.items() if k not in ("t_SK", "SK")}
                                                       for q in ref])),
              open(os.path.join(HERE, "l4e2.json"), "w"), indent=1)
    keys = ["N", "mu", "state", "dim", "tmax", "SK0", "SK_plateau", "SK_plateau_l4x", "dSK", "SK_drift",
            "t50_SK", "t50_SK_interp", "t50_SK_l4x", "t50_SK_tmax25", "t50_SK_tmax20", "t50_SK_p10", "t90_SK", "t_dSK025", "DK_plateau", "t50_DK_interp",
            "wall"]
    print(" ".join(f"{k[:11]:>11}" for k in keys))
    for r in sorted(rows, key=lambda r: (r["mu"], r["N"], r["tmax"], r["state"])):
        print(" ".join(f"{r.get(k):>11.4g}" if isinstance(r.get(k), float) else f"{str(r.get(k)):>11}"
                       for k in keys))
    for mu, f in fits.items():
        print("mu", mu, json.dumps(_rd(f)))
    print("validation vs l4x (N = 4, mu = 0.3, t <= 200)", json.dumps(_rd(val_l4x())))
    print("l4e 11-mode t_dSK*mu medians", json.dumps(_rd(l4e_ref())))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "est":
        est()
    elif a[0] == "run":
        run(int(a[1]), float(a[2]), float(a[3]))
    elif a[0] == "merge":
        merge()
