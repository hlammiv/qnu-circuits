"""C6 costs: one twirl point and one first-order step of the collective
scheme (treatment A), near-term (SUM, two-qutrit depth) and fault-tolerant
(census by gate type), N = 2, 3, 4 on 11 modes (step measured on the
concatenated, 1q-merged circuit), per point on 28/35 modes; fit a N + b C(N,2);
comparison with the pairwise step (C(N,2) pair terms, analysis/c5) and
break-even N.  Writes costs.json and costs.csv.  A few minutes.

  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 3600 \\
      python3 analysis/c6/costs.py > analysis/c6/costs.out'
"""
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, twirl as TW  # noqa: E402

P = HM.Params(mu=0.3)
DT = 0.37
GRIDS = {"11": grid.modes(3, True), "28": grid.modes(3, False), "35": grid.modes(5, True)}
KEYS = ("sum", "depth2", "T", "t_depth", "zeta9", "single", "general", "nondiag", "rot", "fix",
        "units_i", "units_ii")

# pairwise reference: one pair term (analysis/c5)
c5 = os.path.join(HERE, "..", "c5")
PAIR_NT = {}
with open(os.path.join(c5, "pair_costs.csv")) as fh:
    for r in csv.DictReader(fh):
        if r["treatment"] == "A" and r["piece"] == "total" and r["variant"] == "NT: mux W + fit flavor":
            PAIR_NT[r["grid"]] = dict(sum=int(r["sum"]), depth2=int(r["depth2"]))
PAIR_FT = json.load(open(os.path.join(c5, "recount_by_type.json")))["rows"]


def C2(N):
    return N * (N - 1) // 2


def fit(vals):
    """vals {N: v} on a N + b C(N,2) (from N = 2, 3; N = 4 is a check)."""
    b = (vals[3] - 1.5 * vals[2]) / (C2(3) - 1.5 * C2(2))
    a = (vals[2] - b) / 2
    return a, b


def breakeven(a, b, pair):
    """Smallest integer N with L-step cost a N + b C(N,2) <= pair C(N,2)."""
    if pair <= b:
        return None
    return math.ceil(2 * a / (pair - b) + 1)


out = {"dt": DT, "mu": P.mu, "pair_nt": PAIR_NT, "pair_ft": PAIR_FT, "rows": {}}
rows_csv = []
for g, m in GRIDS.items():
    tw = TW.build_twirl(m)
    Ns = (2, 3, 4) if g == "11" else (2, 3)
    for mode in ("nt", "ft"):
        res = {}
        for N in Ns:
            r = TW.count_point(tw, P, DT, N, mode, with_step=(g == "11"))
            res[N] = r
            st = r["step"] if r["step"] is not None else {k: tw.L * r["point"][k] for k in KEYS}
            row = dict(grid=g, mode=mode, N=N, L=tw.L, qutrits=r["qutrits"], ancillas=r["ancillas"],
                       W_steps=r["W_steps"], step_measured=r["step"] is not None,
                       **{f"point_{k}": r["point"][k] for k in KEYS},
                       **{f"step_{k}": st[k] for k in KEYS})
            rows_csv.append(row)
            print(g, mode, N, "point", {k: r["point"][k] for k in KEYS}, flush=True)
            print("   step", {k: st[k] for k in KEYS}, "measured" if r["step"] else "L x point",
                  flush=True)
            if N == 3:
                for nm, c in r["pieces"].items():
                    print("     ", nm, {k: c[k] for k in ("sum", "T", "zeta9", "single", "general",
                                                          "nondiag", "rot", "fix")})
        out["rows"][f"{g} {mode}"] = {N: dict(point=res[N]["point"], step=res[N]["step"],
                                              pieces=res[N]["pieces"], qutrits=res[N]["qutrits"],
                                              ancillas=res[N]["ancillas"]) for N in Ns}
        # per-point formula a N + b C(N,2) for every key (unmerged point census)
        form = {k: fit({N: res[N]["point"][k] for N in Ns}) for k in KEYS}
        chk = {k: (abs(form[k][0] * 4 + form[k][1] * 6 - res[4]["point"][k]) < 1e-9 if 4 in res
                   else None) for k in KEYS}
        out["rows"][f"{g} {mode}"]["formula_point"] = form
        out["rows"][f"{g} {mode}"]["formula_check_N4"] = chk
        print(f"   formula per point (a, b) [a N + b C(N,2)]:", form, "N4 check", chk, flush=True)
        L = tw.L
        if mode == "nt":
            a, b = form["sum"]
            be = breakeven(L * a, L * b, PAIR_NT[g]["sum"])
            out["rows"][f"{g} {mode}"]["breakeven_sum"] = be
            print(f"   NT break-even N (SUM, vs {PAIR_NT[g]['sum']} per pair term): {be}")
        else:
            for var in ("M/fit", "G/interleaved"):
                pr = PAIR_FT[f"{g} {var}"]
                for k in ("T", "units_ii"):
                    a, b = form[k]
                    be = breakeven(L * a, L * b, pr[k])
                    out["rows"][f"{g} {mode}"][f"breakeven_{k}_{var}"] = be
                    print(f"   FT break-even N ({k}, vs {var} {pr[k]} per pair term): {be}")
json.dump(out, open(os.path.join(HERE, "costs.json"), "w"), indent=1, default=str)
with open(os.path.join(HERE, "costs.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_csv[0]))
    w.writeheader()
    w.writerows(rows_csv)
