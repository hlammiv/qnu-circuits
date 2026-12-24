"""Q2c: toward qubit-native fault-tolerant estimates of the full (A) step.

Q2b translated the qutrit FT step to qubits gate by gate (an upper bound: ternary
adders, ternary flag trees and ternary MBU embedded in qubit pairs).  Q2c prices
the arithmetic parts with qubit-native constructions instead.  First step here:
an inventory of the qutrit FT step by component, so that each component class can
be given a qubit-native replacement.

Parts (run from the qnu-circuits root):
  python3 analysis/q2c/q2c.py inventory G N
      FT order-2 step (the Q2b builder, count-register pairs), executed MBU branch,
      census per point piece (W^dag, flags, D1, U frames, ..., W, T^dag) times the
      2L - 1 points of a step, plus the kinetic K(dt).
      Writes parts/inventory_<G>_N<N>.json.  Small: N = 2 takes seconds.
  python3 analysis/q2c/q2c.py qubitw
      the qubit-native W (qubit_w.py) on the 11-, 20- and 28-mode grids: exact check of
      the uniformly controlled Ry against its block form, W|c1> = chat and W|c2> = shat,
      and the FT count of one W against the qutrit FT W of qnu.twirl.build_W.
      Writes parts/qubitw.json.  Seconds.
  python3 analysis/q2c/q2c.py qubitstep
      the qubit-native point and kinetic step (qubit_step.py): exact statevector checks
      against qnu.twirl.point_target_apply and qnu.kinetic.kinetic_phases (11 modes,
      N = 2 and 3, pairwise and count pair layers; 20 modes N = 2), then the FT count
      per piece and per step (2L - 1 points + K(dt)) for N = 2..8, next to the qutrit
      FT step model of part inventory.  Writes parts/qubitstep.json.  Under 1 GB.
"""
import collections
import itertools
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from qnu import grid  # noqa: E402
from qnu import countpair as CP  # noqa: E402
from qnu import ftmbu as FM  # noqa: E402
from qnu import twirl as TW  # noqa: E402
from qnu import hamiltonians as HM  # noqa: E402

GRIDS = {"11": (3, True), "20": (4, True), "28": (3, False)}
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
DT = 0.1
T0 = time.time()
os.makedirs(os.path.join(HERE, "parts"), exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def census_ft(C) -> dict:
    c = TW.census(FM.realize(C, 1))
    return {x: c[x] for x in ("sum", "T", "t_depth", "rot", "fix", "zeta9", "nondiag")}


part = sys.argv[1] if len(sys.argv) > 1 else "inventory"

if part == "inventory":
    # Per piece of one twirl point (pieces at dt/2, as in the forward half of the order-2
    # step), times the 2L - 1 points of a step, plus the kinetic K(dt).  The middle point
    # has D3(dt) for two D3(dt/2), which has the same gates, so this equals the step body
    # up to the merges at the joins.
    g, N = sys.argv[2], int(sys.argv[3])
    modes = [tuple(z) for z in grid.modes(*GRIDS[g])]
    tw = TW.build_twirl(modes)
    asm = CP.build_assembly(modes, P, N, DT, order=2, mode="ft", tw=tw, pairs="count")
    L, cw = asm.layout, asm.info["cw"]
    pieces, _, _ = CP.point_pieces(tw, P, DT / 2, N, "ft", Wd=asm.Wd, layout=L, cw=cw,
                                   pairs="count")
    npts = 2 * tw.L - 1
    per = {}
    for name, Pc in pieces:
        c = census_ft(Pc)
        per[name] = {"per_point": c, "per_step": {x: v * npts for x, v in c.items()}}
    per["K(dt)"] = {"per_step": census_ft(asm.kin_full)}
    tot = collections.Counter()
    for name, v in per.items():
        tot.update(v["per_step"])
        log(f"{name:14s}", v["per_step"])
    log("total (model)", dict(tot))
    with open(os.path.join(HERE, "parts", f"inventory_{g}_N{N}.json"), "w") as fh:
        json.dump({"grid": g, "N": N, "points_per_step": npts, "qutrits": L.k, "pieces": per,
                   "total_model": dict(tot)}, fh, indent=1)

if part == "qubitw":
    import numpy as np
    import qubit_w as QW
    out = {}
    # 1. uniformly controlled Ry against the direct block-diagonal operator
    rng = np.random.default_rng(0)
    errs = []
    for k in range(0, 4):
        n = k + 1
        al = rng.normal(size=2 ** k)
        ctrls = list(range(1, n))
        U = QW.unitary(QW.mux_ry(ctrls, 0, al), n)
        D = np.zeros((2 ** n, 2 ** n))
        for j in range(2 ** k):
            i0, i1 = 2 * j, 2 * j + 1
            D[np.ix_([i0, i1], [i0, i1])] = QW._ry(al[j])
        errs.append(float(np.abs(U - D).max()))
    out["mux_check"] = errs
    log("mux check", errs)
    for g in ("11", "20", "28"):
        modes = [tuple(z) for z in grid.modes(*GRIDS[g])]
        tw = TW.build_twirl(modes)
        Wq = QW.build_qubit_W(tw)
        ver = QW.verify(tw, Wq)
        cq = QW.cost(Wq)
        Wd = TW.build_W(tw, "ft")
        n = grid.n_trits_needed(tw.modes)
        k = 2 * n + Wd.n_anc
        Cw = TW.W_circuit(Wd, list(range(2 * n)), list(range(2 * n, k)), k, "ft")
        ct = census_ft(Cw)
        ct["qutrits"] = k
        out[g] = {"encoding": Wq["enc"]["kind"], "verify": ver, "qubit_W": cq, "qutrit_W": ct,
                  "enc": {key: v for key, v in Wq["enc"].items() if key != "code"},
                  "codes": {str(z): c for z, c in Wq["enc"]["code"].items()}}
        log(g, Wq["enc"]["kind"], ver, "qubit", cq, "qutrit", ct)
    with open(os.path.join(HERE, "parts", "qubitw.json"), "w") as fh:
        json.dump(out, fh, indent=1)

if part == "qubitstep":
    import numpy as np
    import qubit_w as QW
    import qubit_step as QS
    from qnu import kinetic as KN
    out = {"checks": {}, "costs": {}}
    rng = np.random.default_rng(3)

    def check_point(g, N, pairs, nstates):
        modes = [tuple(z) for z in grid.modes(*GRIDS[g])]
        tw = TW.build_twirl(modes)
        Wq = QW.build_qubit_W(tw)
        enc, n, M = Wq["enc"], Wq["enc"]["n"], tw.M
        w = max(1, (N).bit_length())
        L = QS.Layout(n, N, w, count=(pairs == "count"))
        ang = (DT / 2) * 2.0 * P.mu * tw.weight
        gates = sum((G for _, G in QS.point_gates(tw, Wq, L, ang, pairs)), [])
        codes = [enc["code"][tuple(int(v) for v in z)] for z in tw.modes]
        idx = np.zeros([M] * N, dtype=np.int64)
        for tup in itertools.product(range(M), repeat=N):
            idx[tup] = sum(codes[tup[r]] << (r * n) for r in range(N))
        errs, leaks = [], []
        for _ in range(nstates):
            v = rng.normal(size=[M] * N) + 1j * rng.normal(size=[M] * N)
            v /= np.linalg.norm(v)
            big = np.zeros([3 * M] * N, complex)
            big[tuple([slice(0, M)] * N)] = v
            tgt = TW.point_target_apply(tw, P, DT / 2, N, big.reshape(-1))
            tgt = tgt.reshape([3 * M] * N)[tuple([slice(0, M)] * N)]
            psi = np.zeros(2 ** L.k, complex)
            psi[idx.reshape(-1)] = v.reshape(-1)
            S = QS.Sim(L.k, psi).run(gates)
            o = S.psi.reshape(-1)[idx.reshape(-1)].reshape([M] * N)
            leaks.append(float(1 - np.linalg.norm(o) ** 2))
            ph = np.vdot(tgt, o)
            ph /= abs(ph)
            errs.append(float(np.abs(o / ph - tgt).max()))
        return {"qubits": L.k, "gates": len(gates), "max_err": max(errs), "max_leak": max(leaks)}

    for g, N, pairs, ns in (("11", 2, "pairwise", 3), ("11", 2, "count", 3), ("11", 3, "pairwise", 2),
                            ("11", 3, "count", 1), ("20", 2, "pairwise", 2), ("20", 2, "count", 1)):
        r = check_point(g, N, pairs, ns)
        out["checks"][f"point_{g}_N{N}_{pairs}"] = r
        log("check point", g, N, pairs, r)
    # kinetic diagonal on one register
    for g in ("11", "20", "28"):
        modes = [tuple(z) for z in grid.modes(*GRIDS[g])]
        tw = TW.build_twirl(modes)
        enc = QW.encoding(tw)
        n = enc["n"]
        G = QS.kinetic_gates(tw, P, DT, enc, list(range(n)), [n, n + 1])
        phi = KN.kinetic_phases(tw.modes, P, DT)
        psi = np.zeros(2 ** (n + 2), complex)
        xs = []
        for i in range(3):
            for mi, z in enumerate(tw.modes):
                xs.append((enc["code"][tuple(int(v) for v in z)] + (i << n), phi[i, mi]))
        for x, _ in xs:
            psi[x] = 1.0
        o = QS.Sim(n + 2, psi).run(G).psi.reshape(-1)
        got = np.array([np.angle(o[x]) for x, _ in xs])
        ref = np.array([p_ for _, p_ in xs])
        d = np.angle(np.exp(1j * (got - ref - (got[0] - ref[0]))))
        out["checks"][f"kinetic_{g}"] = {"max_phase_err": float(np.abs(d).max()), **QS.cost(G)}
        log("check kinetic", g, out["checks"][f"kinetic_{g}"])
    # costs
    for g in ("11", "20", "28"):
        modes = [tuple(z) for z in grid.modes(*GRIDS[g])]
        tw = TW.build_twirl(modes)
        Wq = QW.build_qubit_W(tw)
        enc, n = Wq["enc"], Wq["enc"]["n"]
        npts = 2 * tw.L - 1
        kin = QS.cost(QS.kinetic_gates(tw, P, DT, enc, list(range(n)), [n, n + 1]))
        rows = {}
        for N in (2, 3, 4, 6, 8):
            w = max(1, (N).bit_length())
            r = {}
            for pairs in ("pairwise", "count"):
                L = QS.Layout(n, N, w, count=(pairs == "count"))
                ang = (DT / 2) * 2.0 * P.mu * tw.weight
                per = {name: QS.cost(G) for name, G in QS.point_gates(tw, Wq, L, ang, pairs)}
                step = {key: sum(v[key] for v in per.values()) * npts + N * kin[key]
                        for key in ("rotations", "T", "cnot")}
                step["qubits"] = L.k + 2 * N            # + 2 flavor qubits per register
                r[pairs] = {"per_point": per, "per_step": step}
            rows[str(N)] = r
            log("cost", g, N, {p_: r[p_]["per_step"] for p_ in r})
        out["costs"][g] = {"encoding": enc["kind"], "points_per_step": npts, "kinetic_per_register": kin,
                           "rows": rows}
    with open(os.path.join(HERE, "parts", "qubitstep.json"), "w") as fh:
        json.dump(out, fh, indent=1)
