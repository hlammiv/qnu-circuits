"""C6h totals: cost tables of the count-register pair layer (A) and of (B) at dE_tol = 0
as a collective step.  Reads parts/*.json (c6h.py), analysis/l3cd (price(), rows,
compiled-census ratios; not changed) and analysis/l3/l3.json (NT steps, prep).
Writes c6h.json and c6h.out.  Run: python3 analysis/c6h/c6h.py totals"""
import importlib.util
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
PARTS = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "c6h.json")
FTK = ("T", "zeta9", "single", "general", "nondiag")
LINES = []


def say(*a):
    s = " ".join(str(x) for x in a)
    LINES.append(s)
    print(s)


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(AN, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def get(name):
    p = os.path.join(PARTS, name)
    return json.load(open(p)) if os.path.exists(p) else None


def C2(N):
    return N * (N - 1) // 2


LCD = _load("l3cd_mod", "l3cd/l3cd.py")
L3CDJ = json.load(open(os.path.join(AN, "l3cd", "l3cd.json")))
L3T = json.load(open(os.path.join(AN, "l3", "l3.json")))["tables"]
EXT = {r["N"]: r for r in L3T["L3b"]["rows"]}
CORR = L3CDJ["census_corr"]
LT = {"11": 28, "20": 66, "28": 105}          # (A) twirl lengths


def step_price(ft, delta, corr, model="CD", gad="meas"):
    """l3cd.price() for one step at a fixed synthesis error delta."""
    n_rz = 2 * (ft["single"] + ft["general"])
    n_ref = 3 * ft["nondiag"]
    z9 = ft["zeta9"]
    if corr is not None:
        z9 = z9 + corr["z9_per_diag"] * (ft["single"] + ft["general"])
        n_rz, n_ref = corr["rz"] * n_rz, corr["ref"] * n_ref
    t_rz, t_ref = LCD.per_factor(model, gad, delta)
    return ft["T"] + LCD.D4[gad] * z9 + n_rz * t_rz + n_ref * t_ref


# ----------------------------------------------------------------------------- layer laws
def layer_tables():
    rows = get("layer_census.json")
    lay = {r["N"]: r for r in rows}
    return lay


def interp_layer(lay, N, key):
    """Per-layer census at N (built at the listed N; between them the count layer is
    interpolated linearly in N at fixed width, the pairwise layer is exact C(N,2) x per-pair)."""
    if N in lay:
        return lay[N][key]
    if key.startswith("pair_"):        # exact: C(N, 2) identical two-qutrit pair gates
        a = lay[2][key]
        return {q: a[q] * C2(N) for q in a}
    Ns = sorted(lay)
    lo = max(x for x in Ns if x < N)
    hi = min(x for x in Ns if x > N)
    a, b = lay[lo][key], lay[hi][key]
    f = (N - lo) / (hi - lo)
    return {q: a[q] + f * (b[q] - a[q]) for q in a}


def pair_part(lay, N, mode, Lt, which):
    """Census of all pair layers of one order-2 step: 2L layers of type g = 0 and 4L - 1 of
    g = 1, 2 (D1 / D1' in every point and the mid point, D2 likewise, D3 once in the mid)."""
    g0 = interp_layer(lay, N, f"{which}_{mode}_g0")
    g1 = interp_layer(lay, N, f"{which}_{mode}_g1")
    return {q: 2 * Lt * g0[q] + (4 * Lt - 1) * g1[q] for q in g0}


def check_law(lay):
    """Full-step census (census.json, 11 modes) against pairwise-step - pairwise layers + count
    layers."""
    out = []
    for r in get("census.json") or []:
        N, mode = r["N"], r["mode"]
        pp = pair_part(lay, N, mode, r["L"], "pair")
        cp = pair_part(lay, N, mode, r["L"], "count")
        pred = {q: r["pairwise"][q] - pp[q] + cp[q] for q in ("sum",) + FTK}
        diff = {q: r["count"][q] - pred[q] for q in pred}
        out.append(dict(N=N, mode=mode, measured=r["count"], predicted=pred, diff=diff))
        say(f"  law check N={N} {mode}: measured - predicted = {diff}")
    return out


# ----------------------------------------------------------------------------- (A) count layer
def a_rows(case):
    return {(r["N"], r["eps"]): r for r in L3CDJ["rows"] if r["case"] == case}


SW2 = {"11": "conf10", "20": "conf12", "28": "conf1"}
CASE_G = {"(A) 11": "11", "(A) 20": "20", "(A) 28": "28"}


def ft_census_A(case, N):
    """Headline (shared-W, L3i2) FT step census of (A) at N: exact law a N + b C(N, 2) through
    the measured analysis/l3i/parts/step2_<grid>_<conf>_N2 / N3 censuses (every kind measured;
    l3cd's (A) 20 rows used to split units_ii by the N = 3 kind ratios at N != 3; fixed there since)."""
    g = CASE_G[case]
    v = {n: json.load(open(os.path.join(AN, "l3i", "parts", f"step2_{g}_{SW2[g]}_N{n}.json")))["shared"]
         for n in (2, 3)}
    out = {}
    for q in FTK:
        b = (v[3][q] - 1.5 * v[2][q]) / 1.5    # v2 = 2a + b, v3 = 3a + 3b
        a = (v[2][q] - b) / 2
        out[q] = a * N + b * C2(N)
    return out


def nt_step_A(g, N):
    """Headline NT SUM per order-2 step (C6c W): l3.json L3b rows (11, 20), law a N + b C(N,2)."""
    key = {"11": "A11_nt", "20": "A20_nt"}[g]
    v = {n: EXT[n][key]["sum"] for n in EXT if key in EXT[n]}
    if N in v:
        return v[N]
    b = (v[3] - 1.5 * v[2]) / 1.5
    a = (v[2] - b) / 2
    return a * N + b * C2(N)


NT_A28 = lambda N: 84892 * N + 1887 * C2(N)     # noqa: E731  (notes, L3e7c law, C6c W)


def section_A(lay):
    res = {"per_step": {}, "totals": {}, "crossover": {}}
    Ns = [2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80, 88, 96, 112, 128, 192, 256]
    # ---- NT SUM per step
    for g in ("11", "20", "28"):
        Lt = LT[g]
        rows = []
        for N in Ns:
            pw = NT_A28(N) if g == "28" else nt_step_A(g, N)
            cnt = pw - pair_part(lay, N, "nt", Lt, "pair")["sum"] + pair_part(lay, N, "nt", Lt, "count")["sum"]
            rows.append(dict(N=N, pairwise=pw, count=cnt, ratio=cnt / pw))
        res["per_step"][f"nt_{g}"] = rows
        x = next((r["N"] for r in rows if r["count"] < r["pairwise"]), None)
        res["crossover"][f"nt_{g}"] = x
        say(f"(A) {g} NT SUM/step: " + ", ".join(f"N={r['N']} {r['pairwise']:.3g}->{r['count']:.3g} ({r['ratio']:.2f})"
                                               for r in rows if r["N"] in (4, 8, 16, 32, 64, 128, 256)))
        say(f"   NT crossover (first N with count < pairwise): {x}")
    # ---- FT T-eq per step at delta = 1e-10 (CD measured, compiled-census ratios of (A) 11)
    for g, case in (("11", "(A) 11"), ("20", "(A) 20"), ("28", "(A) 28")):
        Lt = LT[g]
        corr = CORR["(A) 11"]
        rows = []
        for N in Ns:
            ftp = ft_census_A(case, N)
            pp, cp = pair_part(lay, N, "ft", Lt, "pair"), pair_part(lay, N, "ft", Lt, "count")
            ftc = {q: ftp[q] - pp[q] + cp[q] for q in FTK}
            a, b = step_price(ftp, 1e-10, corr), step_price(ftc, 1e-10, corr)
            pair_share = 1 - step_price({q: ftp[q] - pp[q] for q in FTK}, 1e-10, corr) / a
            rows.append(dict(N=N, pairwise=a, count=b, ratio=b / a, pair_share_pairwise=pair_share,
                             census_pairwise=ftp, census_count=ftc))
        res["per_step"][f"ft_{g}"] = rows
        x = next((r["N"] for r in rows if r["count"] < r["pairwise"]), None)
        res["crossover"][f"ft_{g}"] = x
        say(f"(A) {g} FT T-eq/step (delta 1e-10): " + ", ".join(
            f"N={r['N']} {r['pairwise']:.3g}->{r['count']:.3g} ({r['ratio']:.2f}; pair share {r['pair_share_pairwise']:.2f})"
            for r in rows if r["N"] in (2, 3, 4, 8, 16, 32, 64, 128, 256)))
        say(f"   FT crossover (first N with count < pairwise): {x}")
    # ---- totals to t = 6, l3cd step counts (max-state K, phase-fixed), CD measured
    tot = {}
    for g, case, bcase in (("11", "(A) 11", "(B) 11 walk"), ("20", "(A) 20", "(B) 20")):
        Lt = LT[g]
        R, B = a_rows(case), a_rows(bcase)
        rows = []
        for (N, eps), r in sorted(R.items()):
            ftp = ft_census_A(case, N)
            pp, cp = pair_part(lay, N, "ft", Lt, "pair"), pair_part(lay, N, "ft", Lt, "count")
            ftc = {q: ftp[q] - pp[q] + cp[q] for q in FTK}
            prepT = EXT[N]["antisym"]["T"]
            n = r["n_steps_Kmax"]
            p0 = LCD.price(ftp, n, prepT, eps, "CD", "meas", CORR[case])["total"]
            rp = r.get("A_FT_pairwise_L3i2", r)   # l3cd pairwise shared-W (A) (its headline is the count layer since C6h)
            assert abs(p0 / rp["Teq_CD_meas_Kmax"] - 1) < 1e-9, (case, N, eps, p0, rp["Teq_CD_meas_Kmax"])
            p1 = LCD.price(ftc, n, prepT, eps, "CD", "meas", CORR[case])["total"]
            if "A_FT_pairwise_L3i2" in r:
                assert abs(p1 / r["Teq_CD_meas_Kmax"] - 1) < 1e-9, (case, N, eps, p1, r["Teq_CD_meas_Kmax"])
            ntp = r.get("A_NT_C6cW", r)["nt_sum_Kmax"]   # C6c-W NT (l3cd headline NT (A) is the NTA beam W since NTA)
            nts = EXT[N]["antisym"]["sum"]
            nt_pw = (ntp - nts) / n
            nt_c = nt_pw - pair_part(lay, N, "nt", Lt, "pair")["sum"] + pair_part(lay, N, "nt", Lt, "count")["sum"]
            b = B[(N, eps)]["Teq_CD_meas_Kmax"]
            rows.append(dict(N=N, eps=eps, n_steps=n, Teq_pairwise=p0, Teq_pairwise_l3cd=rp["Teq_CD_meas_Kmax"], Teq_count=p1, ratio=p1 / p0,
                             Teq_B=b, A_over_B_pairwise=p0 / b, A_over_B_count=p1 / b,
                             nt_total_pairwise=ntp, nt_total_count=n * nt_c + nts))
        tot[g] = rows
        for eps in (1e-3, 1e-2):
            rr = [x for x in rows if x["eps"] == eps]
            say(f"(A) {g} totals eps {eps:.0e} (CD meas, Kmax): " + ", ".join(
                f"N={x['N']} {x['Teq_pairwise']:.2e} (l3cd {x['Teq_pairwise_l3cd']:.2e})->{x['Teq_count']:.2e} ({x['ratio']:.2f}; A/B {x['A_over_B_pairwise']:.2f}->{x['A_over_B_count']:.2f})"
                for x in rr))
            res["crossover"][f"A{g}_below_B_eps{eps:.0e}_pairwise"] = next((x["N"] for x in rr if x["A_over_B_pairwise"] < 1), None)
            res["crossover"][f"A{g}_below_B_eps{eps:.0e}_count"] = next((x["N"] for x in rr if x["A_over_B_count"] < 1), None)
            res["crossover"][f"A{g}_best_layer_eps{eps:.0e}"] = next((x["N"] for x in rr if x["ratio"] < 1), None)
    res["totals"] = tot
    say("crossovers:", res["crossover"])
    return res


# ----------------------------------------------------------------------------- (B) at dE_tol = 0
def kmax(tr, g, N, dt="0.2"):
    fn = os.path.join(PARTS, f"kb0_{tr}_{g}_N{N}_dt{dt}.jsonl")
    if not os.path.exists(fn):
        return None
    recs = [json.loads(x) for x in open(fn)]
    if not recs:
        return None
    best = max(recs, key=lambda r: r["K_phasefixed"])
    return dict(K_pf=best["K_phasefixed"], K_raw=max(r["K"] for r in recs), state=best["state"], n_states=len(recs))


def law_census(steps, key, N):
    """a N + b C(N, 2) through the measured N = 2, 3 censuses of steps[N][key]."""
    if N in steps and key in steps[N]:
        return dict(steps[N][key])
    v2, v3 = steps[2][key], steps[3][key]
    out = {}
    for q in v2:
        b = (v3[q] - 1.5 * v2[q]) / 1.5
        out[q] = (v2[q] - b) / 2 * N + b * C2(N)
    return out


def section_B0(lay):
    lab = get("b0label.json") or {}
    stp = get("b0step.json") or []
    C5 = json.load(open(os.path.join(AN, "c5ki", "c5k2.json")))["summary"]
    res = {"label": lab, "step": stp}
    say("(B0) twirl: " + ", ".join(f"{g} modes: {v['n_classes']} classes, L = {v['L']} (A: {v['n_Z']} Z, L = {v['L_A']}); "
                                    f"G rec. err {v['check'].get('max_err_G', float('nan')):.1e}" for g, v in lab.items()))
    # pairwise (B) at 0, per step: (B) row (dE 0.3, C5k2 FT / C10h NT) + P x (pair term at 0 - at 0.3)
    dNT = {"11": 479 - 406, "20": 1704 - 1416}
    dFT = {}
    for g, key in (("11", "z3-flux"), ("20", "z4-flux")):
        c0, c3 = C5[f"{key}/0.0"]["census"], C5[f"{key}/0.3"]["census"]
        dFT[g] = {q: c0[q] - c3[q] for q in FTK}
    res["pair_term_change_0_minus_0.3"] = dict(nt=dNT, ft=dFT)
    say("  (B) pair term, dE 0 - dE 0.3: NT SUM", dNT, "FT", dFT)
    Bc = {"11": "(B) 11 walk", "20": "(B) 20"}
    Bn = {"11": "B11_nt", "20": "B20_nt"}
    out = {}
    for g in ("11", "20"):
        if g not in lab:
            continue
        Lb = lab[g]["L"]
        R = a_rows(Bc[g])
        rows = []
        steps = {r["N"]: r for r in stp if r["grid"] == g}
        for N in (2, 3, 4, 5, 6, 8, 12, 16, 24, 32):
            if (N, 1e-3) not in R:
                continue
            Pn = 2 * C2(N) - N // 2
            r = R[(N, 1e-3)]
            ftB = {q: r["T_exact" if q == "T" else q] + Pn * dFT[g][q] for q in FTK}
            ntB = EXT[N][Bn[g]]["sum"] + Pn * dNT[g]
            row = dict(N=N, pairs_per_step=Pn, pair_nt=ntB, pair_ft=step_price(ftB, 1e-10, CORR[Bc[g]]),
                       pair_ft_census=ftB)
            # collective (B0): measured at N = 2, 3 (b0step), law a N + b C(N, 2) beyond
            if 2 in steps and 3 in steps:
                def law(key, q):
                    v2, v3 = steps[2][key][q], steps[3][key][q]
                    b = (v3 - 1.5 * v2) / 1.5
                    a = (v2 - b) / 2
                    return a * N + b * C2(N)
                for key in ("nt", "ft_C6cW", "ft_shared"):
                    if key not in steps[2]:
                        continue
                    cen = {q: law(key, q) for q in ("sum",) + FTK}
                    if key == "nt":
                        row["coll_nt"] = cen["sum"]
                        row["coll_nt_count"] = cen["sum"] - pair_part(lay, N, "nt", Lb, "pair")["sum"] + \
                            pair_part(lay, N, "nt", Lb, "count")["sum"]
                    else:
                        corr = CORR["(A) 11"]
                        row[f"coll_{key}"] = step_price(cen, 1e-10, corr)
                        pp, cp = pair_part(lay, N, "ft", Lb, "pair"), pair_part(lay, N, "ft", Lb, "count")
                        row[f"coll_{key}_count"] = step_price({q: cen[q] - pp[q] + cp[q] for q in FTK}, 1e-10, corr)
            if "coll_ft_shared" not in row:
                # model: (A) shared-W step with (2 L_B0 - 1) / (2 L_A - 1) times the points (junction
                # price measured equal for (A) and (B0) on 11 modes; T_1 absorbed in the junctions)
                LA = LT[g]
                ftA = ft_census_A(f"(A) {g}", N)
                pA, pB = pair_part(lay, N, "ft", LA, "pair"), pair_part(lay, N, "ft", Lb, "pair")
                cB = pair_part(lay, N, "ft", Lb, "count")
                r_pts = (2 * Lb - 1) / (2 * LA - 1)
                base = {q: (ftA[q] - pA[q]) * r_pts for q in FTK}
                row["coll_ft_shared"] = step_price({q: base[q] + pB[q] for q in FTK}, 1e-10, CORR["(A) 11"])
                row["coll_ft_shared_count"] = step_price({q: base[q] + cB[q] for q in FTK}, 1e-10, CORR["(A) 11"])
                row["coll_ft_model"] = f"(A) {g} shared-W step x {r_pts:.2f} points"
            rows.append(row)
        out[g] = rows
        for row in rows:
            say(f"  (B0) {g} N={row['N']}: per step NT SUM pairwise {row['pair_nt']:.3g}, collective "
                f"{row.get('coll_nt', float('nan')):.3g} (count {row.get('coll_nt_count', float('nan')):.3g}); "
                f"FT T-eq pairwise {row['pair_ft']:.3g}, collective C6c-W {row.get('coll_ft_C6cW', float('nan')):.3g}, "
                f"shared-W {row.get('coll_ft_shared', float('nan')):.3g} (count {row.get('coll_ft_shared_count', float('nan')):.3g})")
    res["per_step"] = out
    # K and totals
    K = {}
    for g in ("11", "20"):
        for N in (3, 4):
            for tr in ("P", "C"):
                k = kmax(tr, g, N)
                if k:
                    K[f"{tr} {g} N{N}"] = k
    res["K"] = K
    say("  (B0) K (max over states, dt 0.2):", {k: round(v["K_pf"], 3) for k, v in K.items()})
    tot = []
    for g in ("11", "20"):
        for N in (3, 4):
            kp, kc = K.get(f"P {g} N{N}"), K.get(f"C {g} N{N}")
            row = next((r for r in out.get(g, []) if r["N"] == N), None)
            if not (kp and kc and row):
                continue
            for eps in (1e-3,):
                n_p = math.ceil(6 * math.sqrt(kp["K_pf"] / eps))
                n_c = math.ceil(6 * math.sqrt(kc["K_pf"] / eps))
                prepT = EXT[N]["antisym"]["T"]
                ftB = row["pair_ft_census"]
                pB = LCD.price(ftB, n_p, prepT, eps, "CD", "meas", CORR[Bc[g]])["total"]
                rec = dict(grid=g, N=N, eps=eps, K_pair=kp["K_pf"], K_coll=kc["K_pf"], n_pair=n_p, n_coll=n_c,
                           Teq_pair=pB, nt_pair=n_p * row["pair_nt"])
                st = {r["N"]: r for r in stp if r["grid"] == g}
                Lb = lab[g]["L"]
                if 2 in st and 3 in st:
                    for key in ("ft_shared", "ft_C6cW"):
                        if key in st[2]:
                            cen = law_census(st, key, N)
                            rec[f"Teq_coll_{key}"] = LCD.price(cen, n_c, prepT, eps, "CD", "meas", CORR["(A) 11"])["total"]
                            pp, cp = pair_part(lay, N, "ft", Lb, "pair"), pair_part(lay, N, "ft", Lb, "count")
                            cc = {q: cen[q] - pp[q] + cp[q] for q in FTK}
                            rec[f"Teq_coll_{key}_count"] = LCD.price(cc, n_c, prepT, eps, "CD", "meas", CORR["(A) 11"])["total"]
                    rec["nt_coll"] = n_c * law_census(st, "nt", N)["sum"]
                    rec["coll_over_pair_ft"] = rec.get("Teq_coll_ft_shared", rec.get("Teq_coll_ft_C6cW")) / pB
                tot.append(rec)
                say(f"  (B0) totals {g} N={N} eps {eps:.0e}: K pair {kp['K_pf']:.3f} coll {kc['K_pf']:.3f}; steps {n_p} / {n_c}; "
                    f"FT pair {pB:.3g}, coll shared-W {rec.get('Teq_coll_ft_shared', float('nan')):.3g}; NT pair {rec['nt_pair']:.3g}, coll {rec.get('nt_coll', float('nan')):.3g}")
    res["totals"] = tot
    return res


def main():
    lay = layer_tables()
    say("== per-layer census (one-body flag phases excluded)")
    for N in (2, 4, 8, 16, 32, 64, 128, 256):
        if N in lay:
            r = lay[N]
            say(f"  N={N} w={r['w']}: NT SUM g0 {r['pair_nt_g0']['sum']}->{r['count_nt_g0']['sum']}, "
                f"g1 {r['pair_nt_g1']['sum']}->{r['count_nt_g1']['sum']}; FT g0 single+general "
                f"{r['pair_ft_g0']['single'] + r['pair_ft_g0']['general']}->{r['count_ft_g0']['single'] + r['count_ft_g0']['general']}, "
                f"T {r['pair_ft_g0']['T']}->{r['count_ft_g0']['T']}; g1 diag {r['pair_ft_g1']['single'] + r['pair_ft_g1']['general']}->"
                f"{r['count_ft_g1']['single'] + r['count_ft_g1']['general']}, T {r['pair_ft_g1']['T']}->{r['count_ft_g1']['T']}")
    law = check_law(lay)
    say("== (A): count layer vs pairwise")
    A = section_A(lay)
    say("== (B) at dE_tol = 0")
    B = section_B0(lay)
    chk = dict(layer=get("layer_check.json"), point=get("point.json"), small=get("small.json"),
               b0point=get("b0point.json"), b0asm=get("b0asm.json"), b0verify=get("b0verify.json"),
               b0sweep={g: {k: v for k, v in (get(f"b0sweep_{g}.json") or {}).items() if k != "rows"}
                        for g in ("11", "20")})
    if chk["layer"]:
        say("layer check: max err", max(r["max_err"] for r in chk["layer"]), "max leak",
            max(r["max_leak"] for r in chk["layer"]), "N up to", max(r["N"] for r in chk["layer"]))
    out = dict(layer_census=[lay[N] for N in sorted(lay)], law_check=law, A=A, B0=B, verification=chk,
               note="FT T-eq: Clifford+D measured, l3cd compiled-census ratios of (A) 11; (A) FT on the shared W "
                    "(L3i2), NT on the C6c W; one-body flag phases of the pair layers merge into the U frames.")
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1, default=float)
    with open(os.path.join(HERE, "c6h.out"), "w") as f:
        f.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
