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
  python3 analysis/q2c/q2c.py batch2
      cheaper ternary compressor cells for the batched qutrit diagonal (tcell.py,
      counter_search.py): cell and layer checks, layer census against N.
      Writes parts/batch2.json.  About 2 min.
  python3 analysis/q2c/q2c.py qubitnb
      the qubit-native nu-nubar point (qubit_nb.py, flavor groups 'mub' and 'c2') on 11
      modes: exact checks (QNB_CHECKS="1,1" by default; "1,1;2,1" adds 25 qubits and takes
      far longer), then counts per piece next to the qutrit FT nu-nubar point.
      Writes parts/qubitnb.json.  About 1 GB.
  python3 analysis/q2c/q2c.py qutritnb
      the qutrit nu-nubar point with structured pair diagonals (qutrit_nb.py): gadget
      check on all 81 inputs, gate-level point checks at 1 + 1, FT census against the
      default point.  Writes parts/qutritnb.json.  A few minutes, under 1.5 GB.
  python3 analysis/q2c/q2c.py fair
      qubit counts after the exact rotation merge (nu-nu step, nu-nubar point by piece
      class) next to the headline qutrit (A) census of analysis/l3cd.
      Writes parts/fair.json.  Seconds.
  python3 analysis/q2c/q2c.py qubitnt
      near-term native qubit step (qubit_nt.py): exact checks of the Gray diagonal, the
      pair gadget and the point (11 modes N = 2, 3 pairwise, N = 2 count; 20 and 28
      modes N = 2), then CNOT per order-2 step against the near-term qutrit SUM law of
      analysis/nta.  Writes parts/qubitnt.json.  A few minutes, under 1 GB.
  python3 analysis/q2c/q2c.py ntcount
      near-term large N: count pair layers on both sides (qubit_nt.pair_count and the
      C6h qutrit NT count layer) against pairwise, N = 2..1024, each side at its best.
      Needs parts/qubitnt.json.  Writes parts/ntcount.json.  About 20 s.
  NBC_N=1,2,4,8,16,32 python3 analysis/q2c/q2c.py nbcount
      count-register nu-nubar layers on qubits (qubit_nb.count_pair_gates): classical
      check of every group layer on all basis inputs up to 3 + 2 registers, then counts
      by piece class against the qutrit count point (NBC_QT: largest qutrit size, 8).
      Writes parts/nbcount.json.  About 90 s, under 1 GB.
  python3 analysis/q2c/q2c.py qubitns
      the near-shell pair term natively on qubits (qubit_ns.py), Delta E_tol = 0.3, with and
      without the y reflection S: CNOT by piece, the cheaper variant checked against
      qnu.evolution.U_pair_rank1 on every physical column (11 modes: both variants,
      t = 0.37 and 2.1), next to the qutrit pair term in SUM (C10h / C10g).
      Writes parts/qubitns.json.  About 15 min, under 1.5 GB.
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

if part == "qubitw2":
    # Parameter-lean qubit W and linear-phase T^dag on the field encoding (qubit_w2.py):
    # exact W columns and T phases on every grid, point checks against
    # point_target_apply, then per-step FT counts (count pair layers) next to the
    # qubit_w step.  Grids by env QW2_GRIDS (default 11,20,28,35,48,50).
    import numpy as np
    import qubit_w as QW
    import qubit_w2 as QW2
    import qubit_step as QS
    G2 = dict(GRIDS, **{"35": (5, True), "48": (4, False), "50": (6, True)})
    use = os.environ.get("QW2_GRIDS", "11,20,28,35,48,50").split(",")
    out = {"checks": {}, "W": {}, "costs": {}}
    rng = np.random.default_rng(11)

    def check_point(tw, Wq, N, pairs, nstates):
        enc, n, M = Wq["enc"], Wq["enc"]["n"], tw.M
        w = max(1, (N).bit_length())
        L = QS.Layout(n, N, w, count=(pairs == "count"))
        ang = (DT / 2) * 2.0 * P.mu * tw.weight
        gates = sum((G for _, G in QW2.point_gates(tw, Wq, L, ang, pairs)), [])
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

    for g in use:
        modes = [tuple(z) for z in grid.modes(*G2[g])]
        tw = TW.build_twirl(modes)
        Wq = QW2.build_W(tw)
        enc, n = Wq["enc"], Wq["enc"]["n"]
        vw = QW2.verify_W(tw, Wq)
        vt = QW2.verify_T(tw, enc)
        Tg = QW2.T_gates(tw, enc, list(range(n)))
        free_par = int((np.abs(Wq["a"]) > 1e-12).sum() + (np.abs(Wq["b"]) > 1e-12).sum() - 2)
        out["W"][g] = {"M": tw.M, "L": tw.L, "zmax_flux": G2[g], "qubits": n,
                       "W": QW2.W_cost(Wq), "W_free_angles": free_par, "T^dag": QS.cost(Tg),
                       "levels": Wq["levels"], "err": vw, "T_phase_err": vt,
                       "old_W": QW.cost(QW.build_qubit_W(tw)) if g in GRIDS else None}
        log("W", g, out["W"][g]["W"], "free", free_par, "T", out["W"][g]["T^dag"], vw, vt)
        if g in ("11", "20", "28"):
            for N, pairs, ns in ((2, "pairwise", 2), (2, "count", 1)) if g == "11" else ((2, "pairwise", 1),):
                r = check_point(tw, Wq, N, pairs, ns)
                out["checks"][f"point_{g}_N{N}_{pairs}"] = r
                log("check point", g, N, pairs, r)
        npts = 2 * tw.L - 1
        kin = QS.cost(QS.kinetic_gates(tw, P, DT, enc, list(range(n)), [n, n + 1]))
        rows = {}
        for N in (2, 4, 8):
            w = max(1, (N).bit_length())
            L = QS.Layout(n, N, w, count=True)
            ang = (DT / 2) * 2.0 * P.mu * tw.weight
            per = {name: QS.cost(G) for name, G in QW2.point_gates(tw, Wq, L, ang, "count")}
            step = {key: sum(v[key] for v in per.values()) * npts + N * kin[key]
                    for key in ("rotations", "T", "cnot")}
            step["qubits"] = L.k + 1 + 2 * N        # + 1 scratch for the W ladders, + flavor
            rows[str(N)] = {"per_point": per, "per_step": step}
            log("cost", g, N, step)
        out["costs"][g] = {"points_per_step": npts, "kinetic_per_register": kin, "rows": rows}
        with open(os.path.join(HERE, "parts", "qubitw2.json"), "w") as fh:
            json.dump(out, fh, indent=1, default=float)

if part == "batch":
    # Batched rotations across registers (batch.py): exact checks of the qubit
    # Hamming-weight phasing (N <= 7), the qutrit level-count diagonal (N <= 3) and the
    # batched qubit point against point_target_apply (11 modes, N = 2); then the cost
    # per register per point of the single-register pieces (W^dag, W, T^dag) batched, for
    # N up to 1024 on every grid, and one batched qutrit diagonal layer against N.
    import numpy as np
    import qubit_w2 as QW2
    import qubit_step as QS
    import batch as BT
    G2 = dict(GRIDS, **{"35": (5, True), "48": (4, False), "50": (6, True)})
    out = {"checks": {}, "qubit": {}, "qutrit_layer": {}}
    out["checks"]["qubit_hw"] = BT.check_qubit(7)
    log("qubit hw", [(r["N"], r["err"], r["leak"]) for r in out["checks"]["qubit_hw"]])
    out["checks"]["qutrit_layer"] = BT.check_qutrit(3)
    log("qutrit layer", out["checks"]["qutrit_layer"])
    rng = np.random.default_rng(13)
    modes = [tuple(z) for z in grid.modes(*G2["11"])]
    tw = TW.build_twirl(modes)
    Wq = QW2.build_W(tw)
    enc, n, M = Wq["enc"], Wq["enc"]["n"], tw.M
    for N in (2,):                               # N = 3 needs 30 qubits
        L = QS.Layout(n, N, 1, count=False)
        ang = (DT / 2) * 2.0 * P.mu * tw.weight
        anc = BT.Anc(L.k)
        gates = []
        for name, G in QW2.point_gates(tw, Wq, L, ang, "pairwise"):
            if name in ("W^dag", "W", "T^dag"):
                per = len(G) // N
                gates += BT.batch_piece([G[r * per:(r + 1) * per] for r in range(N)], anc=anc)
            else:
                gates += G
        kk = anc.top
        codes = [enc["code"][tuple(int(v) for v in z)] for z in tw.modes]
        idx = np.zeros([M] * N, dtype=np.int64)
        for tup in itertools.product(range(M), repeat=N):
            idx[tup] = sum(codes[tup[r]] << (r * n) for r in range(N))
        v = rng.normal(size=[M] * N) + 1j * rng.normal(size=[M] * N)
        v /= np.linalg.norm(v)
        big = np.zeros([3 * M] * N, complex)
        big[tuple([slice(0, M)] * N)] = v
        tgt = TW.point_target_apply(tw, P, DT / 2, N, big.reshape(-1))
        tgt = tgt.reshape([3 * M] * N)[tuple([slice(0, M)] * N)]
        psi = np.zeros(2 ** kk, complex)
        psi[idx.reshape(-1)] = v.reshape(-1)
        o = QS.Sim(kk, psi).run(gates).psi.reshape(-1)
        oo = o[idx.reshape(-1)].reshape([M] * N)
        ph = np.vdot(tgt, oo)
        ph /= abs(ph)
        r = {"qubits": kk, "max_err": float(np.abs(oo / ph - tgt).max()),
             "leak": float(1 - np.linalg.norm(oo) ** 2)}
        out["checks"][f"point_11_N{N}_batched"] = r
        log("batched point", N, r)
    NS = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    for g in os.environ.get("BATCH_GRIDS", "11,20,28,35,48,50").split(","):
        modes = [tuple(z) for z in grid.modes(*G2[g])]
        tw = TW.build_twirl(modes)
        Wq = QW2.build_W(tw)
        enc, n = Wq["enc"], Wq["enc"]["n"]
        G0 = {"W^dag": QS.inverse(Wq["gates"]), "W": Wq["gates"],
              "T^dag": QW2.T_gates(tw, enc, list(range(n)))}
        unb = {name: QS.cost(G) for name, G in G0.items()}
        rows = {}
        for N in NS:
            anc = BT.Anc(N * n)
            tot = dict(rotations=0, T=0, cnot=0)
            for name, G in G0.items():
                per = [QS.remap(G, {q: r * n + q for q in range(n)}) for r in range(N)]
                c = QS.cost(BT.batch_piece(per, anc=anc))
                for key in tot:
                    tot[key] += c[key]
            rows[str(N)] = {key: v / N for key, v in tot.items()} | {"extra_qubits": anc.top - N * n}
        out["qubit"][g] = {"M": tw.M, "unbatched_per_register": unb, "batched_per_register": rows}
        log("qubit batched", g, {N: (round(rows[str(N)]["rotations"], 2), round(rows[str(N)]["T"], 1))
                                 for N in (2, 8, 64, 1024)})
    for N in NS:
        c1 = BT.qutrit_layer_cost(N, (0.0, 0.7, 1.9))
        c2 = BT.qutrit_layer_cost(N, (0.0, 0.7, -0.7))
        out["qutrit_layer"][str(N)] = {"general": c1, "special": c2}
        log("qutrit layer", N, "general", c1, "special", c2)
        with open(os.path.join(HERE, "parts", "batch.json"), "w") as fh:
            json.dump(out, fh, indent=1, default=float)

if part == "batch2":
    # Cheaper ternary compressor cells (tcell.py, forms from counter_search.py): each
    # cell checked on every input with its uncompute, the batched diagonal layer
    # (batched_diag2, two shifted level sums) against the unbatched product for
    # N <= 5, then the layer census for N up to 1024 with 3:2 cells only and with
    # 4:2 cells.  Writes parts/batch2.json.  About 2 min, under 0.5 GB.
    import batch as BT
    r = {"cells": BT.check_cells()}
    log("cells", r["cells"])
    r["layer2"] = BT.check_qutrit2(5)
    log("layer2", r["layer2"])
    r["cost2"] = {}
    for use42 in (False, True):
        BT.USE42 = use42
        key = "cells_432" if use42 else "cells_32"
        r["cost2"][key] = {}
        for N in (2, 4, 8, 16, 64, 256, 1024):
            c1 = BT.qutrit_layer2_cost(N, (0.0, 0.7, 1.9))
            c2 = BT.qutrit_layer2_cost(N, (0.0, 0.7, -0.7))
            r["cost2"][key][N] = {"general": c1, "special": c2}
            log(key, N, c1, c2)
    with open(os.path.join(HERE, "parts", "batch2.json"), "w") as fh:
        json.dump(r, fh, indent=1)

if part == "qubitnb":
    # Qubit-native nu-nubar point (qubit_nb.py) on the 11-mode grid (build_twirl_nb):
    # exact checks ('mub' groups against qnu.antinu.nb_point_apply, 'c2' groups against
    # their own exact product and the flavor identity), then the FT count per piece next
    # to the qutrit FT nu-nubar point (qnu.antinu.nb_point_pieces).
    import numpy as np
    import qubit_w as QW
    import qubit_step as QS
    import qubit_nb as QN
    from qnu import antinu as AN
    out = {"checks": {}, "costs": {}}
    rng = np.random.default_rng(5)
    dt = DT / 2
    modes = [tuple(z) for z in grid.modes(*GRIDS["11"])]
    tw = AN.build_twirl_nb(modes, True)
    Wq = QW.build_qubit_W(tw)
    enc, n, M = Wq["enc"], Wq["enc"]["n"], tw.M
    ang = dt * (-4.0) * P.mu * tw.weight
    codes = [enc["code"][tuple(int(v) for v in z)] for z in tw.modes]
    # flavor identity of the 'c2' groups
    Phi = np.eye(3).reshape(-1) / np.sqrt(3)
    F = np.eye(9) + 3 * np.outer(Phi, Phi)
    Fm = sum(np.kron(np.outer(B[:, x], B[:, x].conj()), np.outer(B[:, x], B[:, x].conj()).conj())
             for B in AN.flavor_mubs() for x in range(3))
    out["checks"]["flavor_sum"] = {"c2": float(np.abs(QN.c2_flavor_sum() - F).max()),
                                   "mub": float(np.abs(Fm - F).max())}
    log("flavor sums", out["checks"]["flavor_sum"], "L", tw.L, "weight", tw.weight)

    def check(n_nu, n_nb, gs):
        N = n_nu + n_nb
        L = QN.NbLayout(n, n_nu, n_nb)
        gates = sum((G for _, G in QN.nb_point_gates(tw, Wq, L, ang, gs)), [])
        dims = [3 * M] * N
        idx = np.zeros(dims, dtype=np.int64)
        for tup in itertools.product(range(3 * M), repeat=N):
            idx[tup] = sum((codes[tup[r] % M] << (r * n)) + ((tup[r] // M) << L.fl[r][0])
                           for r in range(N))
        v = rng.normal(size=dims) + 1j * rng.normal(size=dims)
        v /= np.linalg.norm(v)
        if gs == "mub":
            tgt = AN.nb_point_apply(tw, P, dt, n_nu, n_nb, v.reshape(-1), frame="real", with_T=True)
        else:
            tgt = QN.c2_point_apply(tw, dt, P.mu, n_nu, n_nb, v.reshape(-1))
        tgt = tgt.reshape(dims)
        psi = np.zeros(2 ** L.k, complex)
        psi[idx.reshape(-1)] = v.reshape(-1)
        S = QS.Sim(L.k, psi).run(gates)
        o = S.psi.reshape(-1)[idx.reshape(-1)].reshape(dims)
        ph = np.vdot(tgt, o)
        ph /= abs(ph)
        return {"qubits": L.k, "gates": len(gates), "max_err": float(np.abs(o / ph - tgt).max()),
                "leak": float(1 - np.linalg.norm(o) ** 2)}

    sizes = [tuple(int(x) for x in t.split(",")) for t in os.environ.get("QNB_CHECKS", "1,1").split(";")]
    for n_nu, n_nb in sizes:
        for gs in ("mub", "c2"):
            r = check(n_nu, n_nb, gs)
            out["checks"][f"{gs}_{n_nu}_{n_nb}"] = r
            log("check", gs, n_nu, n_nb, r)
    npts = 2 * tw.L - 1
    for n_nu, n_nb in ((1, 1), (2, 1), (2, 2), (3, 3), (4, 4)):
        row = {}
        L = QN.NbLayout(n, n_nu, n_nb)
        for gs in ("mub", "c2"):
            per = {name: QS.cost(G) for name, G in QN.nb_point_gates(tw, Wq, L, ang, gs)}
            tot = {key: sum(v[key] for v in per.values()) for key in ("rotations", "T", "cnot")}
            row["qubit_" + gs] = {"per_point": tot, "per_step": {k_: v * npts for k_, v in tot.items()},
                                  "qubits": L.k, "pieces": per}
        if n_nu + n_nb <= 4:
            pcs, Lt, _ = AN.nb_point_pieces(tw, P, dt, n_nu, n_nb, "ft")
            per = {name: census_ft(Pc) for name, Pc in pcs}
            tot = collections.Counter()
            for v in per.values():
                tot.update(v)
            row["qutrit"] = {"per_point": dict(tot), "per_step": {k_: v * npts for k_, v in tot.items()},
                             "qutrits": Lt.k, "pieces": per}
        out["costs"][f"{n_nu}_{n_nb}"] = row
        log("cost", n_nu, n_nb, {k_: (v["per_point"], v.get("qubits", v.get("qutrits")))
                                 for k_, v in row.items()})
    out["points_per_step"] = npts
    with open(os.path.join(HERE, "parts", "qubitnb.json"), "w") as fh:
        json.dump(out, fh, indent=1)

if part == "qutritnb":
    # Qutrit nu-nubar point with the SUM-sandwich pair diagonal (qutrit_nb.py): gate-level
    # check against qnu.antinu.nb_point_apply on 11 modes, then the FT census next to the
    # default qnu.antinu.nb_point_pieces.  Writes parts/qutritnb.json.
    import numpy as np
    import qutrit_nb as TN
    from qnu import antinu as AN
    out = {"checks": {}, "costs": {}}
    rng = np.random.default_rng(7)
    dt = DT / 2
    modes = [tuple(z) for z in grid.modes(*GRIDS["11"])]
    tw = AN.build_twirl_nb(modes, True)
    Wd = TW.build_W(tw, "ft")
    n_sp = 3 * tw.M
    def census_all(C):
        c = TW.census(FM.realize(C, 1))
        return {x: c[x] for x in ("sum", "T", "t_depth", "rot", "fix", "zeta9", "single", "general",
                                  "nondiag")}

    from qnu import stateprep as SPr
    from qnu.qutrit_sim import Circuit
    # the indicator pair diagonal alone, deferred-measurement form, all 81 levels
    lv = np.array(list(itertools.product(range(3), repeat=4)))
    for cv in ((0.0, 0.3, -0.7), (0.0, -0.11, 0.0)):
        Cg = TN.pair_diag_ind(cv, 0, 1, 2, 3, 4, 5, 6, 7)
        rows0 = np.zeros((81, 7), dtype=np.int8)
        rows0[:, :4] = lv
        rows, amps, tags = SPr.sim_sparse(Cg, rows0, np.ones(81), np.arange(81))
        keep = np.abs(amps) > 1e-12
        rows, amps, tags = rows[keep], amps[keep], tags[keep]
        u = lv[:, 0] * lv[:, 2] % 3
        ref = np.exp(1j * np.array(cv)[u] * (lv[:, 1] == lv[:, 3]))
        got = np.zeros(81, complex)
        np.add.at(got, tags, amps)
        ok_rows = (not np.any(rows[:, 4:])) and np.array_equal(rows[:, :4], rows0[tags, :4])
        out["checks"][f"ind_gadget_{cv}"] = {"max_err": float(np.abs(got - ref).max()),
                                             "clean": bool(ok_rows), "n_rows": int(len(rows))}
        log("gadget", cv, out["checks"][f"ind_gadget_{cv}"])
    for vname, n_nu, n_nb, nin in (("sum", 1, 1, None), ("ind_d", 1, 1, 30)):
        N = n_nu + n_nb
        fn = TN.nb_point_pieces_sum if vname == "sum" else TN.nb_point_pieces_ind
        pcs, L, _ = fn(tw, P, dt, n_nu, n_nb, "ft", Wd=Wd)
        C = Circuit(L.k)
        for _, Pc in pcs:
            C.extend(Pc)
        # 'ind_d': deferred-measurement form (every branch), a random subset of inputs
        allin = np.array(list(itertools.product(range(n_sp), repeat=N)))
        inp = allin if nin is None else allin[rng.choice(len(allin), nin, replace=False)]
        r = TW.verify_circuit(C, tw, L, inp, lambda e: AN.nb_point_apply(
            tw, P, dt, n_nu, n_nb, e, frame="real", with_T=True), chunk=1 if vname == "ind_d" else 64 if N == 2 else 2)
        out["checks"][f"{vname}_{n_nu}_{n_nb}"] = {k_: float(v) for k_, v in r.items() if np.isscalar(v)}
        log("check", vname, n_nu, n_nb, out["checks"][f"{vname}_{n_nu}_{n_nb}"])
    npts = 2 * tw.L - 1
    for n_nu, n_nb in ((1, 1), (2, 1), (2, 2), (3, 3), (4, 4)):
        row = {}
        for name, fn in (("default", AN.nb_point_pieces), ("sum", TN.nb_point_pieces_sum),
                         ("ind", TN.nb_point_pieces_ind)):
            pcs, L, _ = fn(tw, P, dt, n_nu, n_nb, "ft", Wd=Wd)
            per = {nm: census_all(Pc) for nm, Pc in pcs}
            tot = collections.Counter()
            for v in per.values():
                tot.update(v)
            dsum = collections.Counter()
            for nm, v in per.items():
                if nm.startswith("D"):
                    dsum.update(v)
            row[name] = {"per_point": dict(tot), "pair_pieces": dict(dsum), "qutrits": L.k}
        out["costs"][f"{n_nu}_{n_nb}"] = row
        log("cost", n_nu, n_nb, {k_: (v["per_point"], v["pair_pieces"]) for k_, v in row.items()})
    out["points_per_step"] = npts
    with open(os.path.join(HERE, "parts", "qutritnb.json"), "w") as fh:
        json.dump(out, fh, indent=1)

if part == "fair":
    # Qubit counts after the exact Rz/Ry merge (qubit_step.merge_rot, checked here on the
    # 11-mode point at N = 2), next to the headline qutrit (A) census of analysis/l3cd
    # (shared W of l3i2, count-register pair layers, merged and compiled census).
    # Writes parts/fair.json.  Seconds.
    import numpy as np
    import qubit_w as QW
    import qubit_step as QS
    import qubit_nb as QN
    from qnu import antinu as AN
    out = {"checks": {}, "nunu": {}, "nunubar": {}}
    rng = np.random.default_rng(11)
    modes = [tuple(z) for z in grid.modes(*GRIDS["11"])]
    tw = TW.build_twirl(modes)
    Wq = QW.build_qubit_W(tw)
    enc, n = Wq["enc"], Wq["enc"]["n"]
    # merge check: merged and unmerged point agree on a random state (N = 2, count layers)
    L = QS.Layout(n, 2, 2, count=True)
    ang = (DT / 2) * 2.0 * P.mu * tw.weight
    G = sum((g for _, g in QS.point_gates(tw, Wq, L, ang, "count")), [])
    Gm = QS.merge_rot(G)
    v = rng.normal(size=2 ** L.k) + 1j * rng.normal(size=2 ** L.k)
    v /= np.linalg.norm(v)
    a = QS.Sim(L.k, v).run(G).psi.reshape(-1)
    b = QS.Sim(L.k, v).run(Gm).psi.reshape(-1)
    out["checks"]["merge_point_N2"] = {"max_err": float(np.abs(a - b).max()),
                                       "rot_before": QS.cost(G)["rotations"], "rot_after": QS.cost(Gm)["rotations"]}
    log("merge check", out["checks"]["merge_point_N2"])
    npts = 2 * tw.L - 1
    kin = QS.cost(QS.merge_rot(QS.kinetic_gates(tw, P, DT, enc, list(range(n)), [n, n + 1])))
    l3 = json.load(open(os.path.join(HERE, "..", "l3cd", "l3cd.json")))
    corr = l3["census_corr"]["(A) 11"]
    for N in (2, 3, 4, 8):
        w = max(1, N.bit_length())
        r = {}
        for pairs in ("pairwise", "count"):
            L = QS.Layout(n, N, w, count=(pairs == "count"))
            G = QS.merge_rot(sum((g for _, g in QS.point_gates(tw, Wq, L, ang, pairs)), []))
            c = QS.cost(G)
            r["qubit_" + pairs] = {key: c[key] * npts + N * kin[key] for key in ("rotations", "T", "cnot")}
            r["qubit_" + pairs]["qubits"] = L.k + 2 * N
        rows = [x for x in l3["rows"] if x["case"] == "(A) 11" and x["N"] == N]
        if rows:
            x = rows[0]
            n_rz = corr["rz"] * 2 * (x["single"] + x["general"])
            n_ref = corr["ref"] * 3 * x["nondiag"]
            r["qutrit_headline"] = {"single": x["single"], "general": x["general"], "nondiag": x["nondiag"],
                                    "zeta9": x["zeta9"], "T_exact": x["T_exact"],
                                    "gates_to_synthesize": x["single"] + x["general"] + x["nondiag"],
                                    "compiled_factors": n_rz + n_ref, "ft_W": x["ft_W"],
                                    "pairs": x["ft_pair_layers"]}
        out["nunu"][str(N)] = r
        log("nunu", N, r)
    # nu-nubar point, 11 modes (build_twirl_nb), merged qubit counts
    twb = AN.build_twirl_nb(modes, True)
    Wb = QW.build_qubit_W(twb)
    angb = (DT / 2) * (-4.0) * P.mu * twb.weight
    for nn in (1, 2, 3, 4, 8):
        L = QN.NbLayout(n, nn, nn)
        r = {}
        for gs in ("mub", "c2"):
            pcs = QN.nb_point_gates(twb, Wb, L, angb, gs)
            byc = collections.defaultdict(list)
            for nm, g in pcs:
                c_ = ("W+T" if nm in ("W^dag", "W", "T^dag") else "flags" if nm.startswith("flags")
                      else "pairs" if nm.startswith("D") else "frames")
                byc[c_] += g
            r[gs] = {c_: QS.cost(QS.merge_rot(g)) for c_, g in byc.items()}
            r[gs]["total"] = QS.cost(QS.merge_rot(sum((g for _, g in pcs), [])))
            r[gs]["qubits"] = L.k
        out["nunubar"][f"{nn}_{nn}"] = r
        log("nunubar", nn, {gs: r[gs]["total"] for gs in ("mub", "c2")})
    out["points_per_step"] = npts
    out["points_per_step_nb"] = 2 * twb.L - 1
    with open(os.path.join(HERE, "parts", "fair.json"), "w") as fh:
        json.dump(out, fh, indent=1)

if part == "nbcount":
    # Count-register nu-nubar pair layers on both sides, 11 modes, FT, per point:
    #  * qubit (qubit_nb.count_pair_gates, groups 'mub' and 'c2'): classical check of every
    #    group layer against the pair formula and the pairwise gates on all basis inputs
    #    (a, s, flavor label) of 1+1 .. 3+2 registers (diagonal, ancillas clean);
    #  * counts by piece class (W+T, flags, frames, pairs) after merge_rot, against the
    #    qutrit count point (qnu.countpair_nb.nb_point_pieces_count, executed branch 1).
    # Writes parts/nbcount.json.  NBC_N: comma list of nu = nubar sizes (default 1,2,4,8,16);
    # NBC_QT: largest size for the qutrit census (default 8).
    import numpy as np
    import qubit_w as QW
    import qubit_step as QS
    import qubit_nb as QN
    from qnu import antinu as AN
    from qnu import countpair_nb as CN
    out = {"checks": {}, "costs": {}}
    dt = DT / 2
    modes = [tuple(z) for z in grid.modes(*GRIDS["11"])]
    tw = AN.build_twirl_nb(modes, True)
    Wq = QW.build_qubit_W(tw)
    n = Wq["enc"]["n"]
    ang = dt * (-4.0) * P.mu * tw.weight
    for nn, nb in ((1, 1), (2, 1), (2, 2), (3, 2)):
        N = nn + nb
        Lc = QN.NbCountLayout(n, nn, nb)
        Lp = QN.NbLayout(n, nn, nb)
        inp = np.array(list(itertools.product(*([[(a, s, x) for a in (0, 1) for s in (0, 1)
                                                  for x in range(3)]] * N))))   # (B, N, 3)
        worst = {"count": 0.0, "pairwise": 0.0, "dirty": 0}
        for gs in ("mub", "c2"):
            groups = [(m, f) for m in range(3) for f in range(4 if gs == "mub" else len(QN.C2_GROUPS))]
            for m, f in groups:
                grp = None if gs == "mub" else QN.C2_GROUPS[f]
                tgt = QN.pair_target(Lc, inp, m, grp, gs, ang)
                for how, L_ in (("count", Lc), ("pairwise", Lp)):
                    if how == "count":
                        G = QN.count_pair_gates(L_, m, grp, gs, ang)
                    else:
                        G = sum((QN.pair_gates(L_, i, j, m, grp, ang, gs) for i in range(nn)
                                 for j in range(nn, N)), [])
                    bits = np.zeros((len(inp), L_.k), dtype=bool)
                    for r in range(N):
                        bits[:, L_.flag[r]] = inp[:, r, 0]
                        bits[:, L_.mom[r][0]] = inp[:, r, 1]
                        bits[:, L_.fl[r][0]] = inp[:, r, 2] & 1
                        bits[:, L_.fl[r][1]] = inp[:, r, 2] >> 1
                    b2, ph = QN.classical_run(G, L_.k, bits)
                    d = ph - tgt
                    d = np.angle(np.exp(1j * (d - d[0])))
                    worst[how] = max(worst[how], float(np.abs(d).max()))
                    worst["dirty"] += int(np.any(b2 != bits))
        out["checks"][f"{nn}_{nb}"] = worst
        log("check", nn, nb, worst)

    def cls(nm):
        return ("W+T" if nm in ("W^dag", "W", "T^dag") else "flags" if nm.startswith("flags")
                else "pairs" if nm.startswith("D") else "frames")

    sizes = [int(v) for v in os.environ.get("NBC_N", "1,2,4,8,16").split(",")]
    qt_max = int(os.environ.get("NBC_QT", "8"))
    Wd = TW.build_W(tw, "ft")
    for h in sizes:
        row = {}
        for gs in ("mub", "c2"):
            for how in ("pairwise", "count"):
                if how == "count":
                    L = QN.NbCountLayout(n, h, h)
                    pcs = QN.nb_point_gates_count(tw, Wq, L, ang, gs)
                else:
                    L = QN.NbLayout(n, h, h)
                    pcs = QN.nb_point_gates(tw, Wq, L, ang, gs)
                byc = collections.defaultdict(list)
                for nm, g in pcs:
                    byc[cls(nm)] += g
                r = {c_: QS.cost(QS.merge_rot(g)) for c_, g in byc.items()}
                r["qubits"] = L.k
                row[f"qubit_{gs}_{how}"] = r
        if h <= qt_max:
            pcs, Lq, _, _ = CN.nb_point_pieces_count(tw, P, dt, h, h, "ft", Wd=Wd)
            byc = collections.defaultdict(collections.Counter)
            for nm, Pc in pcs:
                c = TW.census(TW.merge_1q(FM.realize(Pc, 1)))
                byc[cls(nm)].update({x: c[x] for x in ("sum", "T", "zeta9", "single", "general", "nondiag")})
            r = {c_: dict(v) for c_, v in byc.items()}
            r["qutrits"] = Lq.k
            row["qutrit_count"] = r
        out["costs"][f"{h}_{h}"] = row
        log("cost", h, {k_: {c_: v[c_] for c_ in ("frames", "pairs")} for k_, v in row.items()})
        with open(os.path.join(HERE, "parts", "nbcount.json"), "w") as fh:
            json.dump(out, fh, indent=1)

if part == "qubitnt":
    # Near-term native qubit step (qubit_nt.py): exact checks of the pieces and of the
    # point against point_target_apply, then CNOT per order-2 step, a N + b C(N, 2) with
    # pairwise layers (and the count layers where they need fewer CNOT), next to the
    # near-term qutrit SUM law of analysis/nta (beam W, pairwise layers).
    import numpy as np
    import qubit_step as QS
    import qubit_w2 as QW2
    import qubit_nt as NT
    # qutrit NT SUM per order-2 step = a N + b C(N, 2) (analysis/nta/RESULTS.md, l3cd (A))
    QT = {"11": (5953, 501), "20": (29109, 1185), "28": (70680, 1887)}
    EMB = 13.6                    # CNOT per SUM of the gate-by-gate embedding (full step)
    use = os.environ.get("QNT_GRIDS", "11,20,28").split(",")
    out = {"checks": {}, "grids": {}}
    rng = np.random.default_rng(7)

    # piece checks: Gray diagonal and the pair gadget, on every basis state
    for k in (1, 2, 3, 5):
        ph = rng.normal(size=2 ** k)
        G = NT.diag_gray(list(range(k)), ph)
        err = 0.0
        ref = None
        for x in range(2 ** k):
            psi = np.zeros(2 ** k, complex)
            psi[x] = 1
            o = QS.Sim(k, psi).run(G).psi.reshape(-1)[x]
            r = o / np.exp(1j * ph[x])
            ref = r if ref is None else ref
            err = max(err, abs(r - ref))
        out["checks"][f"diag_gray_k{k}"] = {"err": float(err), "cnot": NT.cost(G), "bound": 2 ** k - 2}
    for g in range(3):
        ph = NT._pair_table(g, 0.37)
        G = NT.pair_gates(0, 1, 2, 3, ph)
        err, ref = 0.0, None
        for x in range(16):
            psi = np.zeros(16, complex)
            psi[x] = 1
            o = QS.Sim(4, psi).run(G).psi.reshape(-1)[x]
            r = o / np.exp(1j * ph[x])
            ref = r if ref is None else ref
            err = max(err, abs(r - ref))
        out["checks"][f"pair_g{g}"] = {"err": float(err), "cnot": NT.cost(G)}
    log("piece checks", out["checks"])

    def check_point(tw, Wq, N, pairs, nstates):
        enc, n, M = Wq["enc"], Wq["enc"]["n"], tw.M
        w = max(1, (N).bit_length())
        L = QS.Layout(n, N, w, count=(pairs == "count"))
        ang = (DT / 2) * 2.0 * P.mu * tw.weight
        gates = sum((G for _, G in NT.point_gates(tw, Wq, L, ang, pairs)), [])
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

    for g in use:
        modes = [tuple(z) for z in grid.modes(*GRIDS[g])]
        tw = TW.build_twirl(modes)
        Wq = NT.build_W(tw)
        enc, n = Wq["enc"], Wq["enc"]["n"]
        vw = QW2.verify_W(tw, Wq)
        Wft = QW2.build_W(tw)
        row = {"M": tw.M, "L": tw.L, "qubits_per_register": n, "W_err": vw,
               "W_cnot": NT.cost(Wq["gates"]), "W_cnot_FTform": NT.cost(Wft["gates"]),
               "W_rotations": QS.cost(Wq["gates"])["rotations"],
               "levels": [{k_: v for k_, v in lv.items()} for lv in Wq["levels"]]}
        log("W", g, row["W_cnot"], "(FT form", row["W_cnot_FTform"], ")", vw)
        if g == "11":
            todo = ((2, "pairwise", 3), (2, "count", 2), (3, "pairwise", 1))
        else:
            todo = ((2, "pairwise", 1),)
        for N, pairs, ns in todo:
            r = check_point(tw, Wq, N, pairs, ns)
            out["checks"][f"point_{g}_N{N}_{pairs}"] = r
            log("check point", g, N, pairs, r)
        npts = 2 * tw.L - 1
        ang = (DT / 2) * 2.0 * P.mu * tw.weight
        # kinetic diagonal on (momentum code, mass index), cheaper of ladder and Gray form
        from qnu import kinetic as KN
        phi = KN.kinetic_phases(tw.modes, P, DT)
        kph = np.zeros(2 ** (n + 2))
        used = set()
        for i in range(3):
            for mi, z in enumerate(tw.modes):
                x = enc["code"][tuple(int(v) for v in z)] + (i << n)
                kph[x] = phi[i, mi]
                used.add(x)
        kfree = [x for x in range(len(kph)) if x not in used]
        kin = NT.cost(NT.diag_best(list(range(n + 2)), kph, kfree))
        per_N = {}
        for N in (2, 3, 4):
            L = QS.Layout(n, N, 1, count=False)
            pc = NT.point_cost(tw, Wq, L, ang, "pairwise")
            per_N[N] = {"per_point": pc, "per_step": sum(pc.values()) * npts + N * kin}
        s2, s3, s4 = per_N[2]["per_step"], per_N[3]["per_step"], per_N[4]["per_step"]
        # s(N) = a N + b C(N, 2): s2 = 2a + b, s3 = 3a + 3b
        b = (s3 - 1.5 * s2) / 1.5
        a = (s2 - b) / 2
        assert abs(a * 4 + b * 6 - s4) < 1e-6, (a, b, s4)
        row["kinetic_per_register"] = kin
        row["per_point_N2"] = per_N[2]["per_point"]
        row["law_pairwise"] = {"a": a, "b": b, "per_register_point": (a - kin) / npts,
                               "per_pair_point": b / npts}
        count_rows = {}
        for N in (4, 8, 16, 32, 64):
            w = max(1, (N).bit_length())
            L = QS.Layout(n, N, w, count=True)
            pc = NT.point_cost(tw, Wq, L, ang, "count")
            count_rows[str(N)] = sum(pc.values()) * npts + N * kin
        aq, bq = QT[g]
        cmp_ = {}
        for N in (2, 4, 8, 16, 32, 64, 128):
            pw = a * N + b * N * (N - 1) / 2
            best = min(pw, count_rows.get(str(N), float("inf")))
            sq = aq * N + bq * N * (N - 1) / 2
            cmp_[str(N)] = {"qubit_pairwise": pw, "qubit_count": count_rows.get(str(N)),
                            "qubit_best": best, "qutrit_SUM": sq, "ratio_CNOT_per_SUM": best / sq,
                            "embedded_ratio": EMB,
                            "qubits": NT.width(n, N, max(1, N.bit_length()), best != pw),
                            "qutrits_NT": 8 * N}
        row["count_per_step"] = count_rows
        row["qutrit_law"] = {"a": aq, "b": bq}
        row["compare"] = cmp_
        out["grids"][g] = row
        log("law", g, "a", a, "b", b, "qutrit", aq, bq)
        for N in ("2", "4", "8", "32"):
            log("  N", N, {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in cmp_[N].items()})
        with open(os.path.join(HERE, "parts", "qubitnt.json"), "w") as fh:
            json.dump(out, fh, indent=1, default=float)

if part == "ntcount":
    # Near-term large N with count layers on both sides (each side at its best per N):
    # qubit count layers (qubit_nt.pair_count) and qutrit NT count layers
    # (qnu.countpair.count_layer, mode 'nt', the C6h layer), added to each side's
    # per-register law term a N from parts/qubitnt.json.  Checks the qubit count step
    # against the stored count_per_step rows (N <= 64).  Writes parts/ntcount.json.
    import numpy as np
    import qubit_nt as NT
    from qnu import countpair as CPQ
    QN = json.load(open(os.path.join(HERE, "parts", "qubitnt.json")))["grids"]
    NS = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    out = {"grids": {}}
    qt_cl = {}
    for N in NS:                               # qutrit NT count layers per point (angle-free count)
        k = N + CPQ.n_count_wires(N)
        cw = CPQ.count_wires(N, N)
        qt_cl[N] = sum(TW.census(CPQ.count_layer(list(range(N)), g, 0.37, k, cw, "nt"))["sum"] for g in range(3))
        log("qutrit count layers", N, qt_cl[N])
    for g in os.environ.get("QNT_GRIDS", "11,20,28").split(","):
        r = QN[g]
        modes = [tuple(z) for z in grid.modes(*GRIDS[g])]
        tw = TW.build_twirl(modes)
        n = r["qubits_per_register"]
        npts = 2 * tw.L - 1
        ang = (DT / 2) * 2.0 * P.mu * tw.weight
        a, b = r["law_pairwise"]["a"], r["law_pairwise"]["b"]
        aq, bq = r["qutrit_law"]["a"], r["qutrit_law"]["b"]
        rows = {}
        for N in NS:
            c2 = N * (N - 1) / 2
            qb_pw, qt_pw = a * N + b * c2, aq * N + bq * c2
            qb_ct = a * N + npts * NT.count_layers_cost(n, N, ang)
            qt_ct = aq * N + npts * qt_cl[N]
            if str(N) in r["count_per_step"]:
                assert abs(qb_ct - r["count_per_step"][str(N)]) < 1e-6, (g, N, qb_ct, r["count_per_step"][str(N)])
            qb, qt = min(qb_pw, qb_ct), min(qt_pw, qt_ct)
            rows[str(N)] = {"qubit_pairwise": qb_pw, "qubit_count": qb_ct, "qutrit_pairwise": qt_pw,
                            "qutrit_count": qt_ct, "ratio_pairwise": qb_pw / qt_pw, "ratio_best": qb / qt,
                            "qubit_uses": "count" if qb_ct < qb_pw else "pairwise",
                            "qutrit_uses": "count" if qt_ct < qt_pw else "pairwise"}
            log(g, N, {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in rows[str(N)].items()})
        out["grids"][g] = {"points_per_step": npts, "rows": rows}
    out["qutrit_count_layers_per_point"] = qt_cl
    with open(os.path.join(HERE, "parts", "ntcount.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)

if part == "qubitns":
    # Near-shell pair term natively on qubits (qubit_ns.py) against the qutrit pair term.
    # Qutrit SUM per pair term at Delta E_tol = 0.3: analysis/c10h (11, 20 modes, refined)
    # and analysis/c10g (28 modes, unchanged by C10h).
    import qubit_ns as QNS
    QT = {"11": 406, "20": 1416, "28": 2128}
    DE = 0.3
    out = {"dE_tol": DE, "qutrit_sum": QT, "grids": {}}
    for g in os.environ.get("QNS_GRIDS", "11,20,28").split(","):
        modes = [tuple(z) for z in grid.modes(*GRIDS[g])]
        rows = {}
        for sym in (None, "y"):
            gates, L, info = QNS.pair_term(modes, P, 0.37, DE, sym=sym)
            rot = sum(1 for x in gates if x[0] in ("ry", "rz"))
            info["rotations"] = rot
            rows[sym or "none"] = info
            log(g, "sym", sym, info["parts"], "rot", rot)
        best = min(rows, key=lambda k: rows[k]["parts"]["total"])
        checks = {}
        for sym in (rows if g == "11" else [best]):
            for t in ((0.37, 2.1) if g == "11" else (0.37,)):
                gates, L, info = QNS.pair_term(modes, P, t, DE, sym=None if sym == "none" else sym)
                v = QNS.verify(gates, L, P, t, DE, info["global_phase"])
                assert v["max_err"] < 1e-10 and v["max_leak"] < 1e-10, v
                checks[f"{sym}_t{t}"] = v
                log(g, "verify", sym, t, v)
        out["grids"][g] = {"modes": len(modes), "variants": rows, "best": best,
                           "cnot": rows[best]["parts"]["total"], "qutrit_sum": QT[g],
                           "ratio": rows[best]["parts"]["total"] / QT[g], "checks": checks}
        log(g, "best", best, rows[best]["parts"]["total"], "ratio", round(rows[best]["parts"]["total"] / QT[g], 3))
    with open(os.path.join(HERE, "parts", "qubitns.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
