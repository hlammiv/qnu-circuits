"""L2c: CSY one-body entanglement entropy (arXiv:2404.16690, Sec. 4) for the
N = 4 treatment-(A) runs of L2a (11 modes, three initial states eeee, eemumu,
(e+mu)/sqrt2 orbitals), exact vs the assembled circuit at dt = 0.2, 0.1 and the
classical collective product at dt = 0.05 (= the circuit to 2e-13 in L2a).

Definition (qnu.observables): rho1 = gamma / N, gamma_ij = <b+_j b_i> over the
33 single-particle states (flavor x mode); S = S(rho1), S_K = kinetic part
(flavor traced, CSY eq:ek1), S_AF = S - S_K, S_F = S(rho^(1),F) (momentum
traced), Sbar_m per mode.  Natural logs.

Inputs: the L2a state files (product-space vectors, shape (33^4, 3), columns =
l2a.NAMES, single-particle index alpha*M + m, register 0 most significant),
saved only at t = 0..6:
  circ_c6c_<dt>_t<t>.npy  (dt = 0.1, 0.2)    cl_<dt>_t<t>.npy  (dt = 0.05, 0.1, 0.2)
Their directory is analysis/l2a/scratch (default) or --scratch DIR.

Usage (from the qnu-circuits root):
  python3 analysis/l2c/l2c.py exact                exact series on a 0.05 grid (Fock route) and at
                                                   t = 0..6 also via the first-quantized route
  python3 analysis/l2c/l2c.py states [--scratch D] entropies of the saved circuit / classical states
  python3 analysis/l2c/l2c.py merge                parts/* -> l2c.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis", "l2a"))
import l2a  # noqa: E402  (setup, sector, exact machinery)
from qnu import observables as OB  # noqa: E402

PARTS = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "l2c.json")
M, N, n_sp, NAMES = l2a.M, l2a.N, l2a.n_sp, l2a.NAMES
T_CMP = l2a.T_CMP
CIRC = (0.1, 0.2)
CLAS = (0.05, 0.1, 0.2)
KEYS = ("S", "S_K", "S_AF", "S_F")
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def ent(g):
    e = OB.entropies(g, M)
    e["Sbar"] = [None if np.isnan(x) else x for x in e["Sbar"]]
    return e


def sec_exact():
    Z, H_S, S, Q = l2a.sector()
    psi0 = l2a.psi0_all()
    v0 = Q.conj().T @ psi0
    BE = l2a.EV.BlockEvolver(H_S)
    ts = np.round(np.arange(0, l2a.T + 1e-9, 0.05), 10)
    ser = {nm: [] for nm in NAMES}
    chk = 0.0
    for t in ts:
        V = np.stack([BE.evolve(v0[:, i], t) for i in range(len(NAMES))], axis=1)
        G = [OB.one_body_rdm_fock(V[:, i], S) for i in range(len(NAMES))]
        if any(abs(t - tc) < 1e-9 for tc in T_CMP):
            Gq = OB.one_body_rdm(Q @ V, n_sp, N)
            chk = max(chk, float(np.abs(Gq - np.stack(G)).max()))
        for i, nm in enumerate(NAMES):
            ser[nm].append(ent(G[i]))
    l2a.dump(dict(t=ts.tolist(), sector_Z=Z, sector_dim=S.dim, fock_vs_fq_max=chk, series=ser),
             os.path.join(PARTS, "exact.json"))
    log(f"[exact] {len(ts)} times, Fock vs first-quantized gamma at t = 0..6: {chk:.1e}")
    for nm in NAMES:
        s = [r["S"] for r in ser[nm]]
        log(f"[exact] {nm}: S(0) {s[0]:.6f}, max {max(s):.4f} at t {ts[int(np.argmax(s))]:.2f}, S(6) {s[-1]:.4f}")


def sec_states(scr):
    Z, H_S, S, Q = l2a.sector()
    psi0 = l2a.psi0_all()
    v0 = Q.conj().T @ psi0
    BE = l2a.EV.BlockEvolver(H_S)
    ex = {}
    for tc in T_CMP:
        V = np.stack([BE.evolve(v0[:, i], tc) for i in range(len(NAMES))], axis=1)
        ex[tc] = [ent(OB.one_body_rdm_fock(V[:, i], S)) for i in range(len(NAMES))]
    runs = [("circuit", dt, f"circ_c6c_{dt}") for dt in CIRC] + [("classical", dt, f"cl_{dt}") for dt in CLAS]
    out = {}
    for kind, dt, stem in runs:
        rows = []
        for tc in T_CMP:
            f = os.path.join(scr, f"{stem}_t{tc:g}.npy")
            if not os.path.exists(f):
                log(f"[states] missing {stem}_t{tc:g}.npy")
                continue
            v = np.load(f)
            G = OB.one_body_rdm(v, n_sp, N)
            es = [ent(G[i]) for i in range(len(NAMES))]
            d = dict(t=tc, norm=np.linalg.norm(v, axis=0).tolist(),
                     out_of_sector=(np.linalg.norm(v, axis=0) ** 2 - np.linalg.norm(Q.conj().T @ v, axis=0) ** 2).tolist())
            for k in KEYS:
                d[k] = [e[k] for e in es]
                d["d" + k] = [e[k] - x[k] for e, x in zip(es, ex[tc])]
            d["offblock"] = [e["offblock"] for e in es]
            d["eig_range"] = [[e["eig_min"], e["eig_max"]] for e in es]
            d["dSbar_max"] = [float(np.nanmax(np.abs(np.array(e["Sbar"], dtype=float)
                                                     - np.array(x["Sbar"], dtype=float)))) for e, x in zip(es, ex[tc])]
            rows.append(d)
            del v
        out[f"{kind} {dt}"] = dict(kind=kind, dt=dt, series=rows)
        if rows:
            log(f"[states] {kind} {dt}: max |dS| {max(max(abs(x) for x in r['dS']) for r in rows):.2e}, "
                f"max offblock {max(max(r['offblock']) for r in rows):.1e}, "
                f"max out-of-sector weight {max(max(r['out_of_sector']) for r in rows):.1e}")
    l2a.dump(dict(runs=out, exact_at=dict((str(tc), ex[tc]) for tc in T_CMP)), os.path.join(PARTS, "states.json"))


def sec_merge():
    E = json.load(open(os.path.join(PARTS, "exact.json")))
    St = json.load(open(os.path.join(PARTS, "states.json")))
    res = dict(definition="rho1 = <b+_j b_i>/N over 33 single-particle states (CSY eq:ee1); S_K = flavor-traced "
                          "(eq:ek1); S_AF = S - S_K; S_F = momentum-traced rho^(1),F; natural log",
               setup=dict(N=N, modes=M, states=NAMES, S_max=float(np.log(3 * M)), log_N=float(np.log(N))),
               exact=E, runs=St["runs"])
    summ = {}
    for nm_i, nm in enumerate(NAMES):
        s = [r["S"] for r in E["series"][nm]]
        summ[f"exact {nm}"] = dict(S0=s[0], S_max=max(s), t_at_max=E["t"][int(np.argmax(s))], S6=s[-1],
                                   S_AF6=E["series"][nm][-1]["S_AF"], S_K6=E["series"][nm][-1]["S_K"])
    for key, r in St["runs"].items():
        ser = r["series"]
        summ[key] = {f"max_abs_d{k}": [max(abs(x["d" + k][i]) for x in ser) for i in range(len(NAMES))] for k in KEYS}
        summ[key]["abs_dS_t6"] = [abs(ser[-1]["dS"][i]) for i in range(len(NAMES))]
        summ[key]["max_offblock"] = max(max(x["offblock"]) for x in ser)
        summ[key]["max_out_of_sector"] = max(max(x["out_of_sector"]) for x in ser)
        summ[key]["eig_min"] = min(min(e[0] for e in x["eig_range"]) for x in ser)
        summ[key]["eig_max"] = max(max(e[1] for e in x["eig_range"]) for x in ser)
    # dt scaling of max_t |dS|: circuit 0.2, 0.1 and classical 0.05
    seq = [("circuit", 0.2), ("circuit", 0.1), ("classical", 0.05)]
    dts = np.array([d for _, d in seq])
    for k in KEYS:
        y = np.array([summ[f"{a} {d}"][f"max_abs_d{k}"] for a, d in seq])
        summ[f"slope max|d{k}|"] = [float(np.polyfit(np.log(dts), np.log(y[:, i]), 1)[0]) for i in range(len(NAMES))]
    summ["circuit_minus_classical_S"] = {
        str(dt): max(max(abs(a - b) for a, b in zip(x["S"], z["S"]))
                     for x, z in zip(St["runs"][f"circuit {dt}"]["series"], St["runs"][f"classical {dt}"]["series"]))
        for dt in CIRC}
    res["summary"] = summ
    l2a.dump(res, OUT)
    for k, v in summ.items():
        print(k, v)


if __name__ == "__main__":
    a = sys.argv[1:]
    scr = a[a.index("--scratch") + 1] if "--scratch" in a else l2a.SCR
    {"exact": sec_exact, "states": lambda: sec_states(scr), "merge": sec_merge}[a[0]]()
