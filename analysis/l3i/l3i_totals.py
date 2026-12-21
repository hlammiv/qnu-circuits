"""L3i totals: the l3cd totals of (A) 11 / 20 / 28 re-priced with shared W.

Reads parts/step_<grid>_<W>_N<N>.json (per-step census change of the assembled
order-2 step, shared W minus the C6c default; per register, checked linear in N)
and analysis/l3cd/l3cd.json (rows, step counts, compiled-census ratios).  The
step counts, K, prep and pricing rules are those of l3cd (its price()); only the
per-step FT census changes, by N x (per-register change).  l3cd keeps the L3i
shared-W (A) FT values under "A_FT_L3i" (its headline is L3i2's since the L3i2
adoption) and the C6c-W values under "A_FT_C6cW" (the default here); both are asserted.  The (A)/(B) ratios
here use the pre-C5k (B) values l3cd keeps under "B_FT_preC5k" (as when L3i ran);
l3cd's headline (B) FT values are C5k's since the C5k adoption.  Writes l3i.json (with
the sweep / step / verify parts).

  python3 analysis/l3i/l3i_totals.py > analysis/l3i/l3i_totals.out
"""
import glob
import importlib.util
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
PARTS = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "l3i.json")
FTK = ("T", "zeta9", "single", "general", "nondiag")

spec = importlib.util.spec_from_file_location("l3cd", os.path.join(AN, "l3cd", "l3cd.py"))
CD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CD)


def C2(N):
    return N * (N - 1) // 2


def load(pattern):
    out = {}
    for f in sorted(glob.glob(os.path.join(PARTS, pattern))):
        out[os.path.basename(f)[:-5]] = json.load(open(f))
    return out


def step_teq(ft, corr=None, delta=1e-10):
    """One step, Clifford+D measured, every synthesized factor at delta."""
    n_rz, n_ref, z9 = 2 * (ft["single"] + ft["general"]), 3 * ft["nondiag"], ft["zeta9"]
    if corr is not None:
        z9 = z9 + corr["z9_per_diag"] * (ft["single"] + ft["general"])
        n_rz, n_ref = corr["rz"] * n_rz, corr["ref"] * n_ref
    t_rz, t_ref = CD.per_factor("CD", "meas", delta)
    return ft["T"] + CD.D4["meas"] * z9 + n_rz * t_rz + n_ref * t_ref


def main():
    steps = load("step_*.json")
    per_reg = {}
    for key, r in steps.items():
        g, N = r["grid"], r["N"]
        per_reg.setdefault(g, {})[N] = {k: r["delta"][k] / N for k in FTK + ("sum", "units_ii")}
    lin = {}
    for g, d in per_reg.items():
        Ns = sorted(d)
        lin[g] = all(abs(d[N][k] - d[Ns[0]][k]) < 1e-9 for N in Ns for k in FTK)
        per_reg[g] = dict(d[Ns[0]], from_N=Ns, linear_in_N=lin[g])
    R = json.load(open(os.path.join(AN, "l3cd", "l3cd.json")))
    T3 = json.load(open(os.path.join(AN, "l3", "l3.json")))["tables"]
    prepT = {r["N"]: r["antisym"]["T"] for r in T3["L3b"]["rows"]}
    corr = R["census_corr"]["(A) 11"]
    rows = []
    Bpick = {(r["case"], r["N"], r["eps"]): r for r in R["rows"] if r["case"].startswith("(B)")}
    src = [(r, "11" if r["case"] == "(A) 11" else "20") for r in R["rows"] if r["case"] in ("(A) 11", "(A) 20")]
    src += [(r, "28") for r in R["A28"]["rows"]]
    for r, g in src:
        if g not in per_reg:
            continue
        N, eps = r["N"], r["eps"]
        head, r = r, r["A_FT_C6cW"]  # C6c-W values kept by l3cd; L3i shared-W ones under A_FT_L3i
        ft = {"T": r["T_exact"], "zeta9": r["zeta9"], "single": r["single"], "general": r["general"],
              "nondiag": r["nondiag"]}
        d = per_reg[g]
        ft2 = {k: ft[k] + N * d[k] for k in FTK}
        n = head["n_steps_Kmax"]
        pT = prepT[N] if g != "28" else 75 * 5 * C2(N)
        row = dict(case=f"(A) {g}", N=N, eps=eps, n_steps=n, census_default=ft, census_shared=ft2)
        for m, gd in CD.MODELS:
            for tag, cr in (("", corr), ("_modelcensus", None)):
                old = CD.price(ft, n, pT, eps, m, gd, cr)["total"]
                ref = r[f"Teq_{m}_{gd}_Kmax{tag}"]
                assert abs(old / ref - 1) < 1e-9, (g, N, eps, m, gd, tag, old, ref)
                new = CD.price(ft2, n, pT, eps, m, gd, cr)["total"]
                assert abs(new / head["A_FT_L3i"][f"Teq_{m}_{gd}_Kmax{tag}"] - 1) < 1e-9, (g, N, eps, m, gd, tag)
                row[f"Teq_{m}_{gd}{tag}_default"] = old
                row[f"Teq_{m}_{gd}{tag}_shared"] = new
                row[f"ratio_{m}_{gd}{tag}"] = new / old
        # per step at delta = 1e-10, Clifford+D measured
        for tag, cr in (("", corr), ("_modelcensus", None)):
            row[f"step_ratio_CD_meas{tag}_delta1e-10"] = step_teq(ft2, cr) / step_teq(ft, cr)
        bcase = {"11": "(B) 11 walk", "20": "(B) 20", "28": "(B) 28"}[g]
        b = Bpick.get((bcase, N, eps))
        if b is not None:
            b = b.get("B_FT_preC5k", b)
            row["B_case"] = bcase
            row["Teq_CD_meas_B"] = b["Teq_CD_meas_Kmax"]
            row["A_over_B_default"] = row["Teq_CD_meas_default"] / b["Teq_CD_meas_Kmax"]
            row["A_over_B_shared"] = row["Teq_CD_meas_shared"] / b["Teq_CD_meas_Kmax"]
        rows.append(row)
    sweeps = load("sweep_*.json")
    ver = load("verify_*.json")
    blocks = json.load(open(os.path.join(PARTS, "blocks.json")))
    out = dict(per_register_step_change=per_reg, default_block_teq={g: b["block_teq"] for g, b in blocks.items()},
               default_block=blocks, rows=rows, census_corr=corr,
               note="shared - default per order-2 step, per register; totals = l3cd price() with the same "
                    "n_steps (Kmax, phase-fixed), prep and eps; compiled-census ratios of (A) 11 applied to both",
               sweep={k: {q: v[q] for q in ("grid", "W", "L", "M", "W_steps", "replaced_block", "replaced_block_teq",
                                            "register_point", "register_point_teq", "W_alone", "best", "seeds",
                                            "price")}
                      | {"variants": {vn: ({q: vv[q] for q in ("mean_teq", "mean", "flag_ctrls", "max_support", "s")}
                                           if "failed" not in vv else vv) for vn, vv in v["variants"].items()},
                         "best_rows": v["variants"][v["best"]]["rows"] if v["best"] else None}
                      for k, v in sweeps.items()},
               step=steps, verify=ver)
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    print("per-register change per order-2 step (shared - default):")
    for g, d in per_reg.items():
        print(f"  {g}: " + ", ".join(f"{k} {d[k]:+.0f}" for k in FTK + ("sum",)) + f"  linear {d['linear_in_N']}")
    print("totals, eps = 1e-3, Clifford+D measured (compiled census / model census): default -> shared")
    for row in rows:
        if row["eps"] != 1e-3:
            continue
        print(f"  {row['case']:7s} N={row['N']:2d}  {row['Teq_CD_meas_default']:.3e} -> {row['Teq_CD_meas_shared']:.3e}"
              f" ({row['ratio_CD_meas']:.3f})   model {row['ratio_CD_meas_modelcensus']:.3f}"
              f"   per step {row['step_ratio_CD_meas_delta1e-10']:.3f}"
              f"   (A)/(B) {row.get('A_over_B_default', float('nan')):.2f} -> {row.get('A_over_B_shared', float('nan')):.2f}")


if __name__ == "__main__":
    main()
