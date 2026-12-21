"""Checks of the flavor | momentum entropy (l4flib) at small N, and cost at
larger N.  Usage (from the qnu-circuits root):
  python3 analysis/l4f/check_fk.py check     -> parts/check_fk.json
  python3 analysis/l4f/check_fk.py cost N     (prints timings)
  python3 analysis/l4f/check_fk.py frozen    -> parts/check_frozen.json
"""
import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "l4x"))
import l4flib as FK  # noqa: E402
import l4xlib as X  # noqa: E402
import l4x  # noqa: E402
from l4xlib import NB  # noqa: E402


def check():
    out = []
    rng = np.random.default_rng(1)
    for N in (2, 3, 4):
        sch = FK.Schur(N)
        for kind in ("chain", "rand:1:0"):
            modes, Z, sts = l4x.setup_states("g11", N, kind)
            S = NB.sector_basis(modes, N, Z)
            fk = FK.FKMap(S)
            H = l4x.build_H("A", modes, N, Z, 0.3, S)
            ob = X.Obs(S, {})
            vecs = []
            for name, zs, fl in sts[:3]:
                c0 = X.slater(S, X.orbitals(modes, zs, fl))
                vecs.append((name + "_t0", c0))
                vecs.append((name + "_t3", spla.expm_multiply(-1j * 3.0 * H, c0)))
            r = rng.normal(size=S.dim) + 1j * rng.normal(size=S.dim)
            vecs.append(("haar", r / np.linalg.norm(r)))
            for name, c in vecs:
                a = FK.fk_entropy(fk, sch, c)
                b = FK.fk_entropy_bruteforce(S, c)
                g1 = ob.gamma(c)
                g2 = FK.gamma_from_fq(S, c)
                row = dict(N=N, kind=kind, state=name, S_fast=a["S"], S_brute=b, diff=abs(a["S"] - b),
                           gamma_diff=float(np.abs(g1 - g2).max()), norm=a["norm"], orth=sch.orth_err,
                           H=a["H_lambda"], stat=a["S_stat"], S_in=a["S_in"])
                out.append(row)
                print(N, kind, name, round(a["S"], 6), round(b, 6), f"{row['diff']:.1e}",
                      f"gam {row['gamma_diff']:.1e}", f"orth {sch.orth_err:.1e}", flush=True)
    os.makedirs(os.path.join(HERE, "parts"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "parts", "check_fk.json"), "w"), indent=0)
    print("max diff", max(r["diff"] for r in out), "max gamma diff", max(r["gamma_diff"] for r in out))


def cost(N):
    t0 = time.time()
    sch = FK.Schur(N)
    print("schur", round(time.time() - t0, 1), "s orth", sch.orth_err,
          [(b["lam"], b["D"], b["d"]) for b in sch.blocks], flush=True)
    modes, Z, sts = l4x.setup_states("g11", N, "chain")
    S = NB.sector_basis(modes, N, Z)
    t0 = time.time()
    fk = FK.FKMap(S)
    print("dim", S.dim, "ncol", fk.ncol, "nnz", fk.nnz, "map", round(time.time() - t0, 1), "s", flush=True)
    for name, zs, fl in sts:
        c = X.slater(S, X.orbitals(modes, zs, fl))
        t0 = time.time()
        a = FK.fk_entropy(fk, sch, c)
        print(name, "t=0 S_FK", round(a["S"], 4), "stat", round(a["S_stat"], 4),
              "H", round(a["H_lambda"], 4), "in", round(a["S_in"], 4), round(time.time() - t0, 1), "s", flush=True)
    r = np.random.default_rng(0).normal(size=S.dim) + 1j * np.random.default_rng(1).normal(size=S.dim)
    t0 = time.time()
    a = FK.fk_entropy(fk, sch, r / np.linalg.norm(r))
    print("haar", round(a["S"], 4), "N log 3", round(N * math.log(3), 4), round(time.time() - t0, 1), "s")


def frozen():
    """Structural check: kinetic + pair terms commute with flavor U(3), so they
    act as 1 (x) K on each S_lambda(F) (x) S_lambda'(K) block and cannot change
    rho_F.  With dm = 0 S_FK must stay at its t = 0 value under every H; with the
    vacuum term it moves.  N = 4, 5, chain states, t = 3, 30."""
    from l4xlib import L4
    from qnu import hamiltonians as HM
    out = []
    for N in (4, 5):
        modes, Z, sts = l4x.setup_states("g11", N, "chain")
        S = NB.sector_basis(modes, N, Z)
        fk, sch = FK.FKMap(S), FK.Schur(N)
        for which in ("A", "B03", "F"):
            for dm in (0.0, 1.0):
                prm = HM.Params(mu=0.3, dm21=0.3 * dm, dm31=1.0 * dm)
                if which == "F":
                    with L4.forward_only():
                        H = NB.sector_H(modes, prm, N, Z, sector=S)[0]
                else:
                    H = NB.sector_H(modes, prm, N, Z, dE_tol=X.DE[which], sector=S)[0]
                for name, zs, fl in sts:
                    c = X.slater(S, X.orbitals(modes, zs, fl))
                    s0 = FK.fk_entropy(fk, sch, c)
                    for t in (3.0, 30.0):
                        ct = spla.expm_multiply(-1j * t * H, c)
                        st = FK.fk_entropy(fk, sch, ct)
                        dp = float(np.abs(np.array(st["p"]) - np.array(s0["p"])).max())
                        out.append(dict(N=N, H=which, dm=dm, state=name, t=t, dS=st["S"] - s0["S"], dp=dp))
                        print(N, which, "dm" if dm else "no-dm", name, t, "dS_FK %.2e" % (st["S"] - s0["S"]),
                              "max|dp_lam| %.1e" % dp, flush=True)
    json.dump(out, open(os.path.join(HERE, "parts", "check_frozen.json"), "w"), indent=0)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "frozen":
        frozen()
    else:
        cost(int(sys.argv[2]))
