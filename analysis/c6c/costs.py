"""C6c costs: the collective step with the cheaper W, against C6 / M1.

Variants (all exact; verified in verify.py and tests/test_twirl_opt.py):
  C6      W = qnu.twirl.build_W, as in C6 / M1 (the code default);
  fuse    + exact SUM fusion (qnu.twirl_opt.fuse_sums) of every point body;
  prune   + flag zero test only on the trits that separate c1, c2 from the
            codes physical states occupy in the W frame (C6 W);
  C6c     W from qnu.twirl_opt.preset_W (general reflection, ladder-aware
            elimination, searched special codes and seed), pruned flags, fusion.

Parts:
  A. per-register cost of one point (W^dag, flags, flags^dag, W, T^dag on one
     register), 11 / 28 / 35 modes, NT and FT;
  B. 11 modes, N = 2, 3, 4: interaction + kinetic of one Trotter step, orders 1
     and 2, kg ordering, census after merge_1q as in M1 (dt = 0.1, M1 params);
     N = 3 C6 must reproduce M1 (15075 / 29592 SUM, 26712 / 52470 T);
  C. 28 / 35 modes: one point (merged) at N = 2, 3, 4 and the fit a N + b C(N,2).
Writes costs.json, costs.csv; stdout -> costs.out.  About 20-40 min.  Pass part
names (A B C) to run a subset; the others are kept from costs.json.

  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 7200 \\
      python3 -W ignore analysis/c6c/costs.py > analysis/c6c/costs.out'
"""
import copy
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, twirl as TW, twirl_opt as TO, assembly as AY  # noqa
from qnu import kinetic as KN  # noqa: E402
from qnu.qutrit_sim import Circuit  # noqa: E402

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
DT = 0.1
KEYS = ["sum", "depth2", "T", "t_depth", "zeta9", "single", "general", "nondiag", "units_ii",
        "rot", "fix"]
GRIDS = {"11": (3, True), "28": (3, False), "35": (5, True)}
M1 = {("nt", 1): 15075, ("nt", 2): 29592, ("ft", 1): 26712, ("ft", 2): 52470}


def W_variant(tw, mode, name):
    if name in ("C6", "fuse"):
        return TW.build_W(tw, mode)
    if name == "prune":
        Wd = copy.deepcopy(TW.build_W(tw, mode))
        Wd.info["flag_ctrls"] = TO.flag_controls(tw, Wd)
        return Wd
    return TO.preset_W(tw, mode)


def step_census(tw, N, mode, order, Wd, fuse):
    n = grid.n_trits_needed(tw.modes)
    L = TW.make_layout(N, n, max(Wd.n_anc, 2 * n - 1))
    bodies = AY.point_bodies(tw, P, DT, N, mode, order, Wd, L, "kg")
    if fuse:
        bodies = {k: TO.fuse_sums(v) for k, v in bodies.items()}
    C = AY._kin(tw, P, DT, L, "walk", KN.find_walk(tw.modes, n))
    if order == 1:
        for _ in range(tw.L):
            C.extend(bodies["point"])
    else:
        for _ in range(tw.L - 1):
            C.extend(bodies["fwd"])
        C.extend(bodies["mid"])
        for _ in range(tw.L - 1):
            C.extend(bodies["bwd"])
    c = TW.census(TW.merge_1q(C))
    return {k: c[k] for k in KEYS}, L.k


def main(parts=("A", "B", "C")):
    path = os.path.join(HERE, "costs.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    out.update({"dt": DT, "params": dict(mu=P.mu, dm21=P.dm21, dm31=P.dm31)})
    for p in parts:
        out[p] = {}
    rows = []
    t0 = time.time()
    # ---------------- A ----------------
    for g, spec in (GRIDS.items() if "A" in parts else []):
        tw = TW.build_twirl(grid.modes(*spec))
        for mode in ("nt", "ft"):
            for name in ("C6", "fuse", "prune", "C6c"):
                Wd = W_variant(tw, mode, name)
                c = TO.register_cost(tw, Wd, mode, fuse=(name != "C6"))
                r = {"point": {k: c["point"][k] for k in ("sum", "T", "units_ii")},
                     "W": {k: c["W"][k] for k in ("sum", "T")},
                     "flags": {k: c["flags"][k] for k in ("sum", "T")},
                     "W_steps": c["W_steps"], "flag_ctrls": Wd.info.get("flag_ctrls"),
                     "reflect": Wd.info.get("reflect"), "n_anc": Wd.n_anc}
                out["A"][f"{g} {mode} {name}"] = r
                rows.append({"part": "A register-point", "grid": g, "mode": mode, "variant": name,
                             **r["point"]})
                print(f"[A] {g:>2} {mode} {name:5s} point {r['point']}  W {r['W']}  flags "
                      f"{r['flags']}  steps {r['W_steps']}  flag ctrls {r['flag_ctrls']}  "
                      f"({time.time() - t0:.0f}s)", flush=True)
    json.dump(out, open(os.path.join(HERE, "costs.json"), "w"), indent=1, default=str)
    # ---------------- B ----------------
    tw = TW.build_twirl(grid.modes(3, True))
    for mode in (("nt", "ft") if "B" in parts else ()):
        Ws = {name: W_variant(tw, mode, name) for name in ("C6", "prune", "C6c")}
        for order in (1, 2):
            for N in (2, 3, 4):
                names = ("C6", "fuse", "prune", "C6c") if N == 3 else ("C6", "C6c")
                for name in names:
                    Wd = Ws["C6" if name == "fuse" else name]
                    c, k = step_census(tw, N, mode, order, Wd, fuse=(name != "C6"))
                    if name == "C6" and N == 3:
                        key = "sum" if mode == "nt" else "T"
                        assert c[key] == M1[(mode, order)], (mode, order, c[key])
                    out["B"][f"{mode} order{order} N{N} {name}"] = dict(c, qutrits=k)
                    rows.append({"part": "B step", "grid": "11", "mode": mode, "variant": name,
                                 "order": order, "N": N, **c})
                    print(f"[B] {mode} order {order} N={N} {name:5s} {c} qutrits {k} "
                          f"({time.time() - t0:.0f}s)", flush=True)
                json.dump(out, open(os.path.join(HERE, "costs.json"), "w"), indent=1, default=str)
    # ---------------- C ----------------
    for g, spec in (GRIDS.items() if "C" in parts else []):
        tw = TW.build_twirl(grid.modes(*spec))
        for mode in ("nt", "ft"):
            for name in ("C6", "C6c"):
                Wd = W_variant(tw, mode, name)
                pts = {}
                for N in (2, 3, 4):
                    C, L, _ = TO.point_circuit_opt(tw, P, DT, N, mode, Wd=Wd, fuse=(name != "C6"))
                    c = TW.census(TW.merge_1q(C))
                    pts[N] = {k: c[k] for k in ("sum", "T", "units_ii")}
                fit = {}
                for key in ("sum", "T", "units_ii"):
                    # s2 = 2a + b, s3 = 3a + 3b  ->  b = (s3 - 1.5 s2) / 1.5, a = (s2 - b) / 2
                    b = (pts[3][key] - 1.5 * pts[2][key]) / 1.5
                    a = (pts[2][key] - b) / 2
                    ok = abs(4 * a + 6 * b - pts[4][key]) < 1e-9
                    fit[key] = {"a": a, "b": b, "N4_check": ok}
                out["C"][f"{g} {mode} {name}"] = {"points": pts, "fit": fit, "L": tw.L}
                print(f"[C] {g:>2} {mode} {name:5s} points {pts} fit "
                      f"{ {k: (v['a'], v['b'], v['N4_check']) for k, v in fit.items()} } "
                      f"({time.time() - t0:.0f}s)", flush=True)
    json.dump(out, open(os.path.join(HERE, "costs.json"), "w"), indent=1, default=str)
    keys = ["part", "grid", "mode", "variant", "order", "N"] + KEYS
    rows = []
    for key, r in out.get("A", {}).items():
        g, mode, v = key.split()
        rows.append({"part": "A register-point", "grid": g, "mode": mode, "variant": v, **r["point"]})
    for key, r in out.get("B", {}).items():
        mode, order, N, v = key.split()
        rows.append({"part": "B step", "grid": "11", "mode": mode, "variant": v,
                     "order": order[5:], "N": N[1:], **r})
    for key, r in out.get("C", {}).items():
        g, mode, v = key.split()
        for N, c in r["points"].items():
            rows.append({"part": "C point", "grid": g, "mode": mode, "variant": v, "N": N, **c})
    with open(os.path.join(HERE, "costs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("A", "B", "C"))
