"""L3cd: L3's fault-tolerant totals re-priced with published qutrit synthesis.

No new circuits.  The per-step gate census by kind (L3 / L3h) is priced with
  CD  Clifford+D (sde-peeling exact synthesis + Householder-form search of
      R_Z(theta) = diag(e^{-i theta/2}, e^{i theta/2}, 1), Frobenius error):
        R_Z, phase-copy fits   meas  4.5 + 6.36 log3(1/eps)
                               unit  6.4 + 9.70 log3(1/eps)
        reflection, as-found   meas 13.6 + 6.37 log3(1/eps)
                               unit 22.5 + 9.70 log3(1/eps)
        D4-type zeta_9 phase   meas 4, unit 7 T
  CR  Clifford+R Householder (Gustafson et al., arXiv:2503.20203):
        N_R = 3.20 + 10.77 log10(1/eps) R gates per R_Z or reflection,
        4 T (meas) / 7 T (unit) per R; zeta_9 phases as in CD.
Rotation kinds (qnu.resources.ft_counts):
  single  single-level phase diag(e^{i phi}, 1, 1) -> 2 R_Z  (not Clifford-
          equivalent to one R_Z: spectra {e^{i phi},1,1} vs {e^{-i t/2},e^{i t/2},1})
  general diag(1, e^{ia}, e^{ib})                  -> 2 R_Z
  nondiag arbitrary single-qutrit gate             -> 3 Householder reflections
Error budget: delta = eps / (total synthesized factors), each factor at delta in
Frobenius norm, which bounds the operator norm (for Householder-form errors
||.||_F = sqrt(2) ||.||_op, so this is conservative by ~2 T per factor).

  bash -c 'ulimit -v 3000000; timeout 600 python3 analysis/l3cd/l3cd.py > analysis/l3cd/l3cd.out'

Reads analysis/l3/l3.json, analysis/l3f/l3f.json, analysis/l3h/l3h.json.
Writes l3cd.json.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "l3cd.json")

L3 = lambda e: math.log(1 / e, 3)          # noqa: E731
L10 = lambda e: math.log10(1 / e)          # noqa: E731

RZ = {"meas": (4.5, 6.36), "unit": (6.4, 9.70)}
REFL = {"meas": (13.6, 6.37), "unit": (22.5, 9.70)}
D4 = {"meas": 4, "unit": 7}
CR_FIT = (3.20, 10.77)
T_PER_R = {"meas": 4, "unit": 7}


def per_factor(model, gad, delta):
    """T per R_Z and per reflection at Frobenius error delta."""
    if model == "CD":
        a, b = RZ[gad]
        c, d = REFL[gad]
        return a + b * L3(delta), c + d * L3(delta)
    if model == "CR":
        t = T_PER_R[gad] * (CR_FIT[0] + CR_FIT[1] * L10(delta))
        return t, t
    raise ValueError(model)


def price(ft, n, prepT, eps, model, gad, corr=None):
    n_rz = 2 * (ft["single"] + ft["general"])
    n_ref = 3 * ft["nondiag"]
    z9 = ft["zeta9"]
    if corr is not None:  # compiled census (l3j): fewer R_Z / reflections, leftover zeta9 phases
        z9 = z9 + corr["z9_per_diag"] * (ft["single"] + ft["general"])
        n_rz, n_ref = corr["rz"] * n_rz, corr["ref"] * n_ref
    delta = eps / (n * (n_rz + n_ref))
    t_rz, t_ref = per_factor(model, gad, delta)
    step = ft["T"] + D4[gad] * z9 + n_rz * t_rz + n_ref * t_ref
    return dict(total=n * step + prepT, step=step, delta=delta, t_rz=t_rz, t_ref=t_ref,
                rot_share=(n_rz * t_rz + n_ref * t_ref) / step,
                nondiag_share=n_ref * t_ref / step)


MODELS = [("CD", "meas"), ("CD", "unit"), ("CR", "meas"), ("CR", "unit")]
KEYMAP = {"(A) 11": "A11", "(A) 20": "A20", "(B) 11 walk": "B11", "(B) 11 flagsq": "B11q",
          "(B) 20": "B20", "(B) 28": "B28"}


def main():
    T = json.load(open(os.path.join(AN, "l3", "l3.json")))["tables"]
    F = {(r["case"], r["N"], r["eps"]): r
         for r in json.load(open(os.path.join(AN, "l3f", "l3f.json")))["totals"]["rows"]}
    H = json.load(open(os.path.join(AN, "l3h", "l3h.json")))["census"]
    ext = {r["N"]: r for r in T["L3b"]["rows"]}
    a20 = [r for r in T["L3a"] if r["case"].startswith("(A) 20") and r["N"] == 3][0]
    split = {k: a20[f"ft_{k}"] / a20["ft_units_ii"] for k in ("single", "general", "nondiag")}
    nst = {(r["case"], r["N"], r["eps"]): r["n_steps"] for r in T["totals"]}

    # K = max over states from l3e6 (phase-fixed = headline, raw = footnote).
    # 11 modes: measured N = 3..7, bN cover beyond; N = 2 uses N = 3.
    # 20 / 28 modes: measured at N = 4, scaled by K11(N) / K11(4) (as L3 did).
    # Compiled census (l3j, N = 4): ratio of actual R_Z / reflections to the 2-per-diagonal,
    # 3-per-non-diagonal model; one leftover zeta9 phase (D4) per diagonal that needs only one R_Z.
    # Applied at every N; (A) 20 uses the (A) 11 ratios and (B) 28 the (B) 20 ratios (assumption);
    # (B) 11 flagsq is left on the model census.
    AJ = json.load(open(os.path.join(AN, "l3j", "angles.json")))

    def _corr(key):
        c = AJ[key]
        ps = c["per_step"]
        rz = sum(c["rz_per_step"].values())
        refl = sum(int(k) * v for k, v in c["nondiag_refl_per_step"].items())
        return dict(rz=rz / (2 * (ps["single"] + ps["general"])),
                    ref=refl / (3 * ps["nondiag"]),
                    z9_per_diag=sum(c["one_rz_diagonals_per_step"].values()) / (ps["single"] + ps["general"]))
    CORR = {"(A) 11": _corr("A11 N4"), "(A) 20": _corr("A11 N4"), "(B) 11 walk": _corr("B11 N4"),
            "(B) 20": _corr("B20 N4"), "(B) 28": _corr("B20 N4")}
    L6 = json.load(open(os.path.join(AN, "l3e6", "l3e6.json")))
    emp = {}
    for r in L6["table"]:
        for kind in ("pf", "raw"):
            if r.get(kind) and r[kind].get("used") is not None:
                emp[(r["treatment"], r["grid"], r["N"], kind)] = r[kind]["used"]
    cover = {(tr, kind): L6["fits"][f"{tr}_{kind}"]["bN_cover"]["b"]
             for tr in ("A", "B") for kind in ("pf", "raw")}
    # (B) on 11 modes: the leading-order K (dt -> 0) of analysis/l3e3, every state, N = 3..9,
    # replaces the finite-dt l3e6 / l3e7 maxima (2-5% above it at dt = 0.1-0.2).
    L33 = json.load(open(os.path.join(AN, "l3e3", "l3e3.json")))["table"]
    for Ns, r in L33.items():
        emp[("B", "11", int(Ns), "pf")] = r["K_pf"]
        emp[("B", "11", int(Ns), "raw")] = r["K_raw"]
    SCALE_MARGIN = 1.1  # l3e7: the K11(N)/K11(4) scaling holds to +-25% on 20 modes, not a bound

    def k11(tr, N, kind):
        if (tr, "11", N, kind) in emp:
            return emp[(tr, "11", N, kind)]
        if N < 3:
            return emp[(tr, "11", 3, kind)]
        nmax = max(n for (t, g, n, k) in emp if (t, g, k) == (tr, "11", kind))
        return max(emp[(tr, "11", nmax, kind)], cover[(tr, kind)] * N,
                   max(v for (t, g, n, k), v in emp.items() if (t, g, k) == (tr, "11", kind)))

    def kmax(case, N, kind="pf"):
        tr, g = case[1], case.split()[1]
        if g == "11":
            return k11(tr, N, kind)
        if (tr, g, 4, kind) not in emp:
            return None
        m = 1.0 if N == 4 else SCALE_MARGIN
        return m * emp[(tr, g, 4, kind)] * k11(tr, N, kind) / k11(tr, 4, kind)

    rows = []
    for t in T["totals"]:
        ft = dict(ext[t["N"]][KEYMAP[t["case"]] + "_ft"])
        if "single" not in ft:
            ft.update({k: ft["units_ii"] * v for k, v in split.items()})
        prepT = ext[t["N"]]["antisym"]["T"]
        f = F[(t["case"], t["N"], t["eps"])]
        row = dict(case=t["case"], N=t["N"], eps=t["eps"], n_steps=t["n_steps"],
                   single=ft["single"], general=ft["general"], nondiag=ft["nondiag"],
                   zeta9=ft["zeta9"], T_exact=ft["T"],
                   Teq_LB=t["Teq_LB"], Teq_PG_L3=t["Teq_PG"], Teq_MP=t["Teq_MP"],
                   Teq_PGb=f["Teq_PGb_kind5"])
        for m, g in MODELS:
            p = price(ft, t["n_steps"], prepT, t["eps"], m, g)
            row.update({f"Teq_{m}_{g}": p["total"], f"step_{m}_{g}": p["step"],
                        f"delta_{m}_{g}": p["delta"], f"Trz_{m}_{g}": p["t_rz"],
                        f"Tref_{m}_{g}": p["t_ref"], f"nondiag_share_{m}_{g}": p["nondiag_share"]})
        # max-over-states K (same as L3 for (A))
        nt = ext[t["N"]][KEYMAP[t["case"]] + "_nt"]["sum"]
        prepS = ext[t["N"]]["antisym"]["sum"]
        row.update(K_L3=t["K"], nt_sum_L3=t["n_steps"] * nt + prepS)
        # "Kmax" = phase-fixed max over states (headline); "Kraw" = raw err_A max (footnote)
        for tag, kind in (("Kmax", "pf"), ("Kraw", "raw")):
            K = kmax(t["case"], t["N"], kind)
            if K is None:
                K, n2 = t["K"], t["n_steps"]
            else:
                n2 = math.ceil(6 * math.sqrt(K / t["eps"]))
            key = "K_max" if tag == "Kmax" else "K_raw"
            row.update({key: K, f"n_steps_{tag}": n2, f"nt_sum_{tag}": n2 * nt + prepS})
            for m, g in MODELS:
                row[f"Teq_{m}_{g}_{tag}"] = price(ft, n2, prepT, t["eps"], m, g, CORR.get(t["case"]))["total"]
                row[f"Teq_{m}_{g}_{tag}_modelcensus"] = price(ft, n2, prepT, t["eps"], m, g)["total"]
        row["census"] = "compiled (l3j)" if t["case"] in CORR else "model"
        rows.append(row)

    # (A) with axis-step frames (L3h): no non-diagonal rotations; measured N only
    axis = []
    for key, c in H.items():
        g, Ns, variant = key.split()
        if variant not in ("axis", "C6c"):
            continue
        N = int(Ns[1:])
        case = f"(A) {g}"
        for eps in (1e-2, 1e-3):
            n = nst[(case, N, eps)]
            prepT = ext[N]["antisym"]["T"]
            row = dict(case=case, variant=variant, N=N, eps=eps, n_steps=n,
                       single=c["single"], general=c["general"], nondiag=c["nondiag"],
                       zeta9=c["zeta9"], T_exact=c["T"])
            for m, gd in MODELS:
                row[f"Teq_{m}_{gd}"] = price(c, n, prepT, eps, m, gd)["total"]
            axis.append(row)

    pick = {(r["case"], r["N"], r["eps"]): r for r in rows}
    ax = {(r["case"], r["variant"], r["N"], r["eps"]): r for r in axis}
    cols = ["Teq_LB", "Teq_PG_L3", "Teq_PGb"] + [f"Teq_{m}_{g}" for m, g in MODELS] + ["Teq_MP"]
    ratio = {c: pick[("(A) 11", 4, 1e-3)][c] / pick[("(B) 11 walk", 4, 1e-3)][c] for c in cols}
    ratio_axis = {f"Teq_{m}_{g}": ax[("(A) 11", "axis", 4, 1e-3)][f"Teq_{m}_{g}"]
                  / pick[("(B) 11 walk", 4, 1e-3)][f"Teq_{m}_{g}"] for m, g in MODELS}
    # crossover: first N at which (B) 11 walk exceeds (A) 11 (eps 1e-3)
    cross = {}
    for c in cols:
        Ns = sorted({r["N"] for r in rows})
        over = [N for N in Ns if pick[("(B) 11 walk", N, 1e-3)][c] > pick[("(A) 11", N, 1e-3)][c]]
        cross[c] = over[0] if over else None
    # per-gate reference at 1e-10
    ref = {}
    for m, g in MODELS:
        rz, rf = per_factor(m, g, 1e-10)
        rz2, _ = per_factor(m, g, 0.5e-10)
        _, rf3 = per_factor(m, g, 1e-10 / 3)
        ref[f"{m}_{g}"] = dict(R_Z=rz, diagonal_2RZ=2 * rz2, arbitrary_3refl=3 * rf3)
    kcols = [f"Teq_{m}_{g}_Kmax" for m, g in MODELS]
    ratio_kmax = {c: pick[("(A) 11", 4, 1e-3)][c] / pick[("(B) 11 walk", 4, 1e-3)][c] for c in kcols}
    Ns_all = sorted({r["N"] for r in rows})
    ratio_kmax_vsN = {N: pick[("(A) 11", N, 1e-3)]["Teq_CD_meas_Kmax"] / pick[("(B) 11 walk", N, 1e-3)]["Teq_CD_meas_Kmax"]
                      for N in Ns_all}
    ratio_kraw = {c[:-4] + "Kraw": pick[("(A) 11", 4, 1e-3)][c[:-4] + "Kraw"] / pick[("(B) 11 walk", 4, 1e-3)][c[:-4] + "Kraw"] for c in kcols}
    ratio_kraw_vsN = {N: pick[("(A) 11", N, 1e-3)]["Teq_CD_meas_Kraw"] / pick[("(B) 11 walk", N, 1e-3)]["Teq_CD_meas_Kraw"]
                      for N in Ns_all}
    R = dict(rows=rows, census_corr=CORR, K_source="l3e6 ((A)); l3e3 leading-order ((B) 11 modes, N = 3-9); 20 / 28 modes K(4) x K11(N)/K11(4) x 1.1 (N != 4). Kmax = phase-fixed max over states (headline), Kraw = raw",
             A_over_B11walk_N4_eps1e3_Kraw=ratio_kraw, A_over_B11walk_vsN_CDmeas_Kraw=ratio_kraw_vsN,
             A_over_B11walk_N4_eps1e3_Kmax=ratio_kmax, A_over_B11walk_vsN_CDmeas_Kmax=ratio_kmax_vsN, axis=axis, A_over_B11walk_N4_eps1e3=ratio,
             Aaxis_over_B11walk_N4_eps1e3=ratio_axis, crossover_N_eps1e3=cross,
             per_gate_at_1e10=ref, A20_kind_split_from_N3=split)
    json.dump(R, open(OUT, "w"), indent=1)

    print("T per gate at eps = 1e-10 (diagonal: 2 R_Z at eps/2; arbitrary: 3 reflections at eps/3)")
    for k, v in ref.items():
        print(f"  {k:8s} R_Z {v['R_Z']:7.1f}  diagonal {v['diagonal_2RZ']:7.1f}  arbitrary {v['arbitrary_3refl']:7.1f}")
    for N in (4, 16):
        print(f"\nN = {N}, eps = 1e-3: T-equivalents to t = 6")
        print(f"{'case':15s} " + " ".join(f"{c[4:]:>10s}" for c in cols) + "  delta(CD_meas) nondiag share")
        for case in KEYMAP:
            r = pick[(case, N, 1e-3)]
            print(f"{case:15s} " + " ".join(f"{r[c]:10.2e}" for c in cols)
                  + f"  {r['delta_CD_meas']:.1e} {r['nondiag_share_CD_meas']:.2f}")
    print("\n(A) 11 axis frames (L3h), eps = 1e-3:")
    for N in (2, 3, 4):
        r = ax[("(A) 11", "axis", N, 1e-3)]
        print(f"  N={N} " + " ".join(f"{m}_{g} {r[f'Teq_{m}_{g}']:.2e}" for m, g in MODELS))
    print("\n(A) 11 / (B) 11 walk, N = 4, eps = 1e-3:", {k[4:]: round(v, 1) for k, v in ratio.items()})
    print("(A) 11 axis / (B) 11 walk:", {k[4:]: round(v, 1) for k, v in ratio_axis.items()})
    print("\nmax-over-states K (l3e6 (A), l3e3 LO (B) 11; pf headline, raw footnote):")
    for case in ("(A) 11", "(A) 20", "(B) 11 walk", "(B) 20", "(B) 28"):
        for N in (3, 4, 5, 8, 16):
            r = pick[(case, N, 1e-3)]
            print(f"  {case:12s} N={N:2d} K {r['K_L3']:.3f} -> pf {r['K_max']:.3f} raw {r['K_raw']:.3f}  steps {r['n_steps']} -> {r['n_steps_Kmax']} / {r['n_steps_Kraw']}"
                  f"  CD_meas {r['Teq_CD_meas']:.2e} -> {r['Teq_CD_meas_Kmax']:.2e} / {r['Teq_CD_meas_Kraw']:.2e}")
    for case in ("(A) 11", "(B) 11 walk", "(B) 20", "(B) 28"):
        r = pick[(case, 4, 1e-2)]
        print(f"  NT SUM, N=4, eps 1e-2, {case:12s}: {r['nt_sum_L3']:.2e} -> {r['nt_sum_Kmax']:.2e} / {r['nt_sum_Kraw']:.2e}")
    print("(A) 11 / (B) 11 walk, N = 4, eps 1e-3, Kmax:", {k[4:]: round(v, 1) for k, v in ratio_kmax.items()})
    print("vs N (CD meas, Kmax):", {N: round(v, 2) for N, v in ratio_kmax_vsN.items()})
    print("raw: N = 4", {k[4:]: round(v, 1) for k, v in ratio_kraw.items()}, "vs N", {N: round(v, 2) for N, v in ratio_kraw_vsN.items()})
    print("first N with (B) > (A) (eps 1e-3, N grid of L3):", {k[4:]: v for k, v in cross.items()})


if __name__ == "__main__":
    main()
