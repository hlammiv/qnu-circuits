"""L1c (part): one pairwise Strang step for N = 3 in treatment (B), built from the
C7b class-register pair terms and the C2 kinetic diagonal, checked against
qnu.pairwise.PairwiseProduct.apply_seq (one step, same factor order).

Sector: modes (1,-1), (1,1), (2,0) -> total momentum (4,0), where the (B)
windows dE_tol = 0, 0.3, 1 give different dynamics (checked below).
Writes step_verify.csv and step_costs.csv.  Run from the qnu-circuits root:
  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 3600 \
      python3 analysis/c7b/step_n3.py'
"""
import csv
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qnu import assembly as ASM  # noqa: E402
from qnu import classreg as CR  # noqa: E402
from qnu import grid  # noqa: E402
from qnu import hamiltonians as HM  # noqa: E402
from qnu import pairwise as PW  # noqa: E402
from qnu import stateprep as SP  # noqa: E402
import c7b  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
P = HM.Params(mu=0.3)
M11 = grid.modes(3, True)
M = len(M11)
DT = 0.9
DES = (0.0, 0.3, 1.0)
VARIANTS = {"NT": dict(mode="nt", adder="ours", flavor="fit"),
            "FT": dict(mode="ft", adder="ours_ft", flavor="fit")}


def inputs():
    idx = {z: i for i, z in enumerate(M11)}
    om = [idx[(1, -1)], idx[(1, 1)], idx[(2, 0)]]
    rng = np.random.default_rng(7)
    G = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]
    out = {}
    for name, fl, g in (("Slater e,mu,tau", (0, 1, 2), None), ("Slater e,e,mu", (0, 0, 1), None),
                        ("Slater e,e,e rotated", (0, 0, 0), G)):
        out[name] = ASM.slater_state(sorted(a * M + m for a, m in zip(fl, om)), 3 * M,
                                     flavor_gate=g, M=M)
    return out


def main():
    labs = c7b.load_labels()
    psis = inputs()
    vrow, crow = [], []
    refs = {}
    for dE in DES:
        pw = PW.PairwiseProduct(M11, P, 3, dE_tol=dE)
        seq = PW.step_sequence(pw.pairs, 2, True)
        for vname, kw in VARIANTS.items():
            t0 = time.time()
            S = CR.pairwise_step(M11, P, DT, dE, N=3, lookup_on="z1z2", W_cache={},
                                 labels=labs.get(f"11/{dE}"), **kw)
            tb = time.time() - t0
            for name, psi in psis.items():
                ref = refs.get((dE, name))
                if ref is None:
                    ref = refs[(dE, name)] = pw.to_vector(pw.apply_seq(seq, DT, pw.to_tensor(psi)))
                rows, amps = CR.nreg_rows(psi, M11, S.regs, S.k)
                r2, a2, _ = SP.sim_sparse(S.circuit, rows, amps)
                out, leak = CR.nreg_vector(r2, a2, M11, S.regs, S.k)
                err = float(np.abs(out - ref).max())
                assert err < 1e-9 and leak < 1e-12, (dE, vname, name, err, leak)
                vrow.append(dict(dE_tol=dE, variant=vname, input=name, max_err=f"{err:.1e}",
                                 leak=f"{leak:.1e}", step_change=f"{np.linalg.norm(ref - psi):.3f}",
                                 antisym_leak=f"{float(pw.leak(pw.to_tensor(ref))[0]):.2e}",
                                 seconds=f"{time.time() - t0:.1f}"))
                print(vrow[-1], flush=True)
            tot = {}
            for pname, C in S.pieces:
                kind = "K" if pname.startswith("K") else ("pair(1)" if pname.endswith("(1)")
                                                         else "pair(0.5)")
                c = SP.cost_summary(C)
                acc = tot.setdefault(kind, dict(count=0, **{k: 0 for k in c7b.KEYS}))
                acc["count"] += 1
                for k in c7b.KEYS:
                    acc[k] += c[k]
            whole = SP.cost_summary(S.step)
            for kind, acc in tot.items():
                crow.append(dict(dE_tol=dE, variant=vname, piece=kind, **acc))
            crow.append(dict(dE_tol=dE, variant=vname, piece="step", count=len(S.pieces),
                             **{k: whole[k] for k in c7b.KEYS}))
            print(crow[-1], f"(build {tb:.0f} s, k={S.k})", flush=True)
            c7b.write_csv("step_verify.csv", vrow)
            c7b.write_csv("step_costs.csv", crow)
    # the windows differ on this sector
    for name in psis:
        d = [np.linalg.norm(refs[(a, name)] - refs[(b, name)]) for a, b in ((0.0, 0.3), (0.3, 1.0))]
        print(f"{name}: |U(0)-U(0.3)| psi = {d[0]:.3e}, |U(0.3)-U(1)| psi = {d[1]:.3e}", flush=True)


if __name__ == "__main__":
    main()
