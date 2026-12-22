"""L3cd derived quantities: numbers the notes quote that follow from the current l3cd
pricing but were not stored, or were stored only under older pricing.  No new circuits.

Current conventions (as l3cd.py): FT (A) = shared W (L3i2) + C6h count-register pair layers;
FT (B) = C5k2 pair term; near term (NT) = NTA beam W, pairwise layers for (A) and the C10h pair
terms for (B).  Per-step FT prices are at delta = 1e-10 per synthesized factor, Clifford+D
measured gadgets, l3j compiled-census ratios (as l3cd's count_pair block).

  python3 analysis/l3cd/derived.py > analysis/l3cd/derived.out     (seconds)

Reads l3cd.py (imported) and the files it reads, l3cd.json, analysis/l3/l3.json,
analysis/c10h/c10h.json, analysis/c6d/c6d.json, analysis/l3e7c/l3e7c.json and qnu.countpair.
Writes derived.json.  Sections:
  per_step_FT       (A)/(B) per step vs N on 11 / 20 / 28 modes and the first N with (A) < (B)
  per_step_NT       (A)/(B) NT SUM per step with the C10h (B) pair terms; first N with (A) < (B)
  NT_totals_C10h    the NT totals of l3cd.json (L3 / C10g pair terms) redone with C10h
  NT_totals_A_over_B  (A)/(B) NT totals (beam W and C6c W) and the first N with (A) < (B)
  forward_baseline  ours / Turro et al. per step (resources figure, panel (d)) with C10h
  widths            qutrits: (A) NT, (A) FT with the count registers, (B)
  rotation_share    share of synthesized rotations in the FT totals
  grid_11_to_20     per-step cost ratios 20 modes / 11 modes, current pricing
  c6d_repriced      the Z9 x Z9 (power-of-3) twirl against the cyclic one with count layers
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(AN, ".."))
import l3cd as CD  # noqa: E402
from qnu.countpair import n_count_wires  # noqa: E402

J = json.load(open(os.path.join(HERE, "l3cd.json")))
T3 = json.load(open(os.path.join(AN, "l3", "l3.json")))["tables"]
L3B = {r["N"]: r for r in T3["L3b"]["rows"]}
L3D = {r["N"]: r for r in T3["L3d"]["rows"]}
CORR = J["census_corr"]
DELTA = 1e-10
FTK = CD.FTK
C2 = CD.C2
NGRID = sorted(L3B)


def P(N):
    """(B) pair terms per order-2 Strang step (layers-cyclic, middle merged)."""
    return 2 * C2(N) - N // 2


def fit_exact(xs, ys, basis):
    """Least-squares coefficients of ys on basis(x); asserts an exact fit."""
    import numpy as np
    A = np.array([basis(x) for x in xs], float)
    y = np.array(ys, float)
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = float(np.abs(A @ c - y).max())
    assert res < 1e-6 * max(1.0, float(np.abs(y).max())), (res, xs, ys)
    return [float(v) for v in c]


# ---------------------------------------------------------------- per-step censuses at any N
def A_ft(grid, N):
    """Headline FT (A) census: shared W (L3i2) + count layers."""
    return CD.ft_count(CD.step2_law(grid, "shared", N, FTK), grid, N)


B_KEY = {"11": "B11", "20": "B20", "28": "B28"}
B_CASE = {"11": "(B) 11 walk", "20": "(B) 20", "28": "(B) 28"}
A_CASE = {"11": "(A) 11", "20": "(A) 20", "28": "(A) 11"}   # (A) 28 uses (A) 11's ratios (l3cd A28)

# (B) L3 FT census is exactly a P(N) + b N per kind (pair terms + kinetic diagonals); fitted on L3's rows
B_LAW = {}
for g, key in B_KEY.items():
    B_LAW[g] = {k: fit_exact(NGRID, [L3B[N][f"{key}_ft"][k] for N in NGRID], lambda N: (P(N), N)) for k in FTK}


def B_ft(grid, N):
    """Headline FT (B) census: L3 census law + C5k2 pair term."""
    base = {k: B_LAW[grid][k][0] * P(N) + B_LAW[grid][k][1] * N for k in FTK}
    return CD.ft_c5k2(base, grid, N)


def step_ft(ft, case):
    return CD.step_at_delta(ft, DELTA, CORR[case])


# checks: reproduce plot_resources / l3cd count_pair on L3's grid
for g in ("11", "20", "28"):
    for N in NGRID:
        l3 = {k: L3B[N][f"{B_KEY[g]}_ft"][k] for k in FTK}
        assert all(abs(B_ft(g, N)[k] - CD.ft_c5k2(l3, g, N)[k]) < 1e-6 for k in FTK), (g, N)
for g in ("11", "20", "28"):
    for r in J["count_pair"]["per_step_CD_meas_delta1e-10"][g]:
        a = CD.step_at_delta(A_ft(g, r["N"]), DELTA, CORR["(A) 11"])
        assert abs(a / r["Teq_count"] - 1) < 1e-9, (g, r["N"])


def first_below(fa, fb, Nmax=400):
    return next((N for N in range(2, Nmax + 1) if fa(N) < fb(N)), None)


def log_cross(Ns, ratios):
    """Log-log interpolated N where the ratio crosses 1 (first sign change)."""
    for (n0, r0), (n1, r1) in zip(zip(Ns, ratios), zip(Ns[1:], ratios[1:])):
        if r0 >= 1 > r1:
            return math.exp(math.log(n0) + (math.log(n1) - math.log(n0)) * math.log(r0) / (math.log(r0) - math.log(r1)))
    return None


def per_step_ft():
    out = {}
    for g in ("11", "20", "28"):
        rows = []
        for N in list(range(2, 17)) + [24, 32, 64, 128, 256, 400]:
            a, b = step_ft(A_ft(g, N), A_CASE[g]), step_ft(B_ft(g, N), B_CASE[g])
            rows.append(dict(N=N, A=a, B=b, A_over_B=a / b))
        fN = first_below(lambda N: step_ft(A_ft(g, N), A_CASE[g]), lambda N: step_ft(B_ft(g, N), B_CASE[g]))
        out[g] = dict(rows=rows, first_N_A_below_B=fN,
                      log_interp_crossing=log_cross([r["N"] for r in rows], [r["A_over_B"] for r in rows]))
    assert out["28"]["first_N_A_below_B"] == J["A28"]["crossing"]["per_step_CD_meas_delta1e-10"]
    out["note"] = ("T-eq per order-2 step at delta = 1e-10, CD measured, compiled census ((A) 28: (A) 11 ratios); "
                   "(A) shared W L3i2 + count layers (l3cd.ft_count), (B) L3 census law a P + b N + C5k2 "
                   "(P = 2 C(N,2) - floor(N/2)); (B) beyond L3's built N is the exact law (extrapolated)")
    return out


# ---------------------------------------------------------------- near term
C10H = json.load(open(os.path.join(AN, "c10h", "c10h.json")))["summary"]
C10H_GRID = {"11": "z3-flux", "20": "z4-flux"}


def c10h_delta():
    """NT SUM change per (B) pair term at dE_tol = 0.3, C10h - C10g (L3), checked on C10h's steps."""
    d = {}
    for g, name in C10H_GRID.items():
        dN = {}
        for N in (3, 4):
            st = C10H["step"][f"{name}/N{N}/0.3/nt"]
            assert st["before"]["sum"] == L3B[N][f"{B_KEY[g]}_nt"]["sum"], (g, N)
            dN[N] = (st["after"]["sum"] - st["before"]["sum"]) / P(N)
        assert dN[3] == dN[4] and float(dN[3]).is_integer(), (g, dN)
        d[g] = int(dN[3])
    d["28"] = 0   # C10h did not touch the 28-mode pair term
    return d


DNT = c10h_delta()
A_NT_LAW = {g: fit_exact(NGRID, [L3B[N][f"{k}_nt"]["sum"] for N in NGRID], lambda N: (N, C2(N)))
            for g, k in (("11", "A11"), ("20", "A20"))}
B_NT_LAW = {g: fit_exact(NGRID, [L3B[N][f"{B_KEY[g]}_nt"]["sum"] for N in NGRID], lambda N: (P(N), N))
            for g in B_KEY}
E7 = json.load(open(os.path.join(AN, "l3e7c", "l3e7c.json")))["law"]["nt"]["sum"]


def A_nt(g, N, beam=True):
    """(A) NT SUM per order-2 step; beam: the NTA beam W (headline, l3cd.nt_beam), else the C6c W."""
    if g == "28":
        d = round(E7["a"] * N + E7["b"] * C2(N) + E7["c"])
    else:
        a, b = A_NT_LAW[g]
        d = a * N + b * C2(N)
    return CD.nt_beam(g, N, d) if beam else d


def B_nt(g, N, c10h=True):
    a, b = B_NT_LAW[g]
    return (a + (DNT[g] if c10h else 0)) * P(N) + b * N


def per_step_nt():
    out = {"c10h_change_per_pair_term": DNT, "A_law_aN_bC2": A_NT_LAW, "B_law_C10g_aP_bN": B_NT_LAW}
    for g in ("11", "20", "28"):
        rows = [dict(N=N, A=A_nt(g, N), B=B_nt(g, N), A_over_B=A_nt(g, N) / B_nt(g, N),
                     A_C6cW=A_nt(g, N, False), B_C10g=B_nt(g, N, False))
                for N in (2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 38, 41, 43, 44, 45, 62, 64, 74, 128)]
        out[g] = dict(rows=rows,
                      first_N_A_below_B=first_below(lambda N: A_nt(g, N), lambda N: B_nt(g, N)),
                      first_N_A_below_B_C6cW=first_below(lambda N: A_nt(g, N, False), lambda N: B_nt(g, N)),
                      first_N_A_below_B_C10g=first_below(lambda N: A_nt(g, N), lambda N: B_nt(g, N, False)))
    for g, N, v in (("11", 3, 2069), ("11", 4, 4112), ("20", 3, 7161), ("20", 4, 14268), ("28", 4, 21432)):
        assert abs(B_nt(g, N) - v) < 1e-6, (g, N, B_nt(g, N))
    assert out["28"]["first_N_A_below_B"] == J["A28"]["crossing"]["per_step_NT_SUM"]
    for g, v in NTA_CROSS.items():   # analysis/nta per-step crossings
        assert out[g]["first_N_A_below_B"] == v["beam"] and out[g]["first_N_A_below_B_C6cW"] == v["default"], g
    out["note"] = ("(A) NT: NTA beam W, pairwise layers (C6c-W law a N + b C(N,2) of L3, 28 modes l3e7c, with the "
                   "a N term of analysis/nta; *_C6cW: the C6c W); (B) NT: L3 (C10g) law + P(N) x C10h change per pair term")
    return out


NTA_CROSS = {g: {w: json.load(open(os.path.join(AN, "nta", "nta.json")))["per_step_crossing"][f"{g} {w}"]
                 for w in ("default", "beam")} for g in ("11", "20", "28")}


def nt_totals_A_over_B():
    """(A)/(B) NT SUM to t = 6 (l3cd rows, phase-fixed K_max steps), (B) with the C10h pair terms;
    first N of L3's grid with (A) < (B) and the log-interpolated crossing; (A) beam W and C6c W."""
    B = {(r["case"], r["N"], r["eps"]): r["nt_sum_C10h"] for r in nt_totals()["rows"] if r["K"] == "Kmax"}
    out = {}
    for g, bc in (("11", "(B) 11 walk"), ("20", "(B) 20")):
        for eps in (1e-2, 1e-3):
            rows = []
            for r in J["rows"]:
                if r["case"] != f"(A) {g}" or r["eps"] != eps:
                    continue
                b = B[(bc, r["N"], eps)]
                rows.append(dict(N=r["N"], A=r["nt_sum_Kmax"], A_C6cW=r["A_NT_C6cW"]["nt_sum_Kmax"], B=b,
                                 A_over_B=r["nt_sum_Kmax"] / b, A_over_B_C6cW=r["A_NT_C6cW"]["nt_sum_Kmax"] / b))
            rows.sort(key=lambda x: x["N"])
            Ns = [x["N"] for x in rows]
            out[f"{g} eps{eps:.0e}"] = dict(
                rows=rows,
                first_N_A_below_B=next((x["N"] for x in rows if x["A_over_B"] < 1), None),
                log_interp_crossing=log_cross(Ns, [x["A_over_B"] for x in rows]),
                first_N_A_below_B_C6cW=next((x["N"] for x in rows if x["A_over_B_C6cW"] < 1), None),
                log_interp_crossing_C6cW=log_cross(Ns, [x["A_over_B_C6cW"] for x in rows]))
    out["28"] = {k: v for k, v in J["A28"]["crossing"].items() if k.startswith("total_NT")}
    out["28_C6cW"] = {k: v for k, v in J["A_NT_C6cW"]["A28"]["crossing"].items() if k.startswith("total_NT")}
    out["note"] = ("l3cd nt_sum_Kmax ((A): NTA beam W; A_C6cW: rows[i]['A_NT_C6cW']) over the C10h (B) totals of "
                   "NT_totals_C10h; 28 modes: l3cd A28 crossings, N = 2..400 (None: no crossing)")
    return out


def nt_totals():
    rows = []
    for r in J["rows"]:
        g = {"(B) 11 walk": "11", "(B) 20": "20"}.get(r["case"])
        if not g:
            continue
        N = r["N"]
        for kk in ("Kmax", "Kraw"):
            n = r[f"n_steps_{kk}"]
            prep = r[f"nt_sum_{kk}"] - n * L3B[N][f"{B_KEY[g]}_nt"]["sum"]
            assert abs(prep - L3B[N]["antisym"]["sum"]) < 1e-6 or g == "20", (r["case"], N, prep)
            new = r[f"nt_sum_{kk}"] + n * (B_nt(g, N) - L3B[N][f"{B_KEY[g]}_nt"]["sum"])
            rows.append(dict(case=r["case"], N=N, eps=r["eps"], K=kk, n_steps=n, nt_sum_L3_C10g=r[f"nt_sum_{kk}"],
                             nt_sum_C10h=new, ratio=new / r[f"nt_sum_{kk}"]))
    return dict(rows=rows, note="l3cd.json nt_sum_* use L3's (C10g) (B) steps; here the step is C10h's, same "
                                "step counts and prep")


def forward_baseline():
    rows = []
    for N in NGRID:
        d = L3D[N]
        turro_ft = d["ft_units"] / 2 * 3 * 1.07 * CD.per_factor("CD", "meas", DELTA)[0]   # as plot_resources.py
        b11ft = step_ft(B_ft("11", N), "(B) 11 walk")
        rows.append(dict(
            N=N, qutrit_CX=d["qutrit_CX"], qubit_CNOT_a2a=d["qubit_CNOT_a2a"],
            B11_nt=B_nt("11", N), B20_nt=B_nt("20", N), A11_nt=A_nt("11", N),
            ratio_B11_over_qutrit=B_nt("11", N) / d["qutrit_CX"], ratio_B11_over_qutrit_L3=d["ratio_B11_over_qutrit"],
            ratio_B20_over_qutrit=B_nt("20", N) / d["qutrit_CX"], ratio_B20_over_qutrit_L3=d["ratio_B20_over_qutrit"],
            ratio_A11_over_qutrit=A_nt("11", N) / d["qutrit_CX"], ratio_A11_over_qutrit_L3=d["ratio_A11_over_qutrit"],
            ratio_B11_over_qubitCNOT=B_nt("11", N) / d["qubit_CNOT_a2a"],
            ratio_B11_over_qubitCNOT_L3=d["ratio_B11_over_qubitCNOT"],
            ratio_B11_FT_over_turro=b11ft / turro_ft))
    return dict(rows=rows, note="panel (d) of the resources figure; *_L3 = analysis/l3 L3d (C10g (B) steps), "
                                "the values plot_resources.py currently draws for the NT curves")


def widths():
    rows = []
    for N in NGRID:
        rows.append(dict(N=N, A_nt=L3B[N]["qutrits_A"], A_ft=L3B[N]["qutrits_A"] + n_count_wires(N),
                         count_wires=n_count_wires(N), w=CD.count_width(N),
                         B11_serial=L3B[N]["qutrits_B_serial"], B11_parallel=L3B[N]["qutrits_B_parallel"]))
        assert L3B[N]["qutrits_A"] == 8 * N
    return dict(rows=rows, note="(A): N x (5 register + 3 pool); FT adds one set of count registers "
                                "(2 w + max(w - 2, 0) + 2 wires, qnu.countpair.n_count_wires), shared by every "
                                "layer; checked: c6h point circuits have 22 / 30 qutrits at N = 2 / 3 (11 modes). "
                                "The shared W (L3i2) does not change the width (l3i parts qutrits_shared = 8 N).")


def rotation_share():
    rows = []
    for r in J["rows"]:
        if r["case"] == "(B) 11 flagsq":
            continue
        ft = dict(T=r["T_exact"], zeta9=r["zeta9"], single=r["single"], general=r["general"], nondiag=r["nondiag"])
        p = CD.price(ft, r["n_steps_Kmax"], L3B[r["N"]]["antisym"]["T"], r["eps"], "CD", "meas", CORR[r["case"]])
        assert abs(p["total"] / r["Teq_CD_meas_Kmax"] - 1) < 1e-9, (r["case"], r["N"])
        rows.append(dict(case=r["case"], N=r["N"], eps=r["eps"], rot_share=p["rot_share"],
                         nondiag_share=p["nondiag_share"]))
    A28 = []
    for r in J["A28"]["rows"]:
        if r["case"].startswith("(A)"):
            ft = dict(T=r["T_exact"], zeta9=r["zeta9"], single=r["single"], general=r["general"], nondiag=r["nondiag"])
            p = CD.price(ft, r["n_steps_Kmax"], 0, r["eps"], "CD", "meas", J["A28"]["census_corr"])  # share: prep-free
            A28.append(dict(case=r["case"], N=r["N"], eps=r["eps"], rot_share=p["rot_share"]))
    mins = {}
    for x in rows + A28:
        t = x["case"][:3]
        mins[t] = min(mins.get(t, 1.0), x["rot_share"])
    return dict(rows=rows, A28=A28, min_share=mins,
                note="synthesized-rotation share of the per-step T-eq at the totals' delta (CD measured, Kmax, "
                     "compiled census); reproduces l3cd Teq_CD_meas_Kmax (asserted)")


def grid_11_to_20():
    out = []
    for N in (3, 4, 8, 16, 32):
        a11, a20 = step_ft(A_ft("11", N), "(A) 11"), step_ft(A_ft("20", N), "(A) 20")
        b11, b20 = step_ft(B_ft("11", N), "(B) 11 walk"), step_ft(B_ft("20", N), "(B) 20")
        out.append(dict(N=N,
                        B_nt_sum=B_nt("20", N) / B_nt("11", N),
                        B_ft_T_exact=B_ft("20", N)["T"] / B_ft("11", N)["T"],
                        B_ft_Teq=b20 / b11,
                        A_nt_sum=A_nt("20", N) / A_nt("11", N),
                        A_ft_T_exact=A_ft("20", N)["T"] / A_ft("11", N)["T"],
                        A_ft_Teq=a20 / a11))
    return dict(rows=out, note="per order-2 step, 20 / 11 modes; NT: C10h (B), NTA beam W pairwise (A); FT: headline "
                               "(delta = 1e-10, CD measured, compiled census)")


def c6d_repriced():
    """Z9 x Z9 twirl (C6d, 81 points) vs the cyclic Z28 twirl, both with the count-register pair layers."""
    C = json.load(open(os.path.join(AN, "c6d", "c6d.json")))
    law = C["law"]

    def lawft(name, N):
        return {k: law[f"{name} ft"][k]["a"] * N + law[f"{name} ft"][k]["b"] * C2(N) for k in FTK}

    def layers(L, N, which):
        g0, g1 = CD.layer_at(N, f"{which}_ft_g0"), CD.layer_at(N, f"{which}_ft_g1")
        return {q: 2 * L * g0[q] + (4 * L - 1) * g1[q] for q in FTK}

    def count(name, L, N):
        ft, pp, cp = lawft(name, N), layers(L, N, "pair"), layers(L, N, "count")
        out = {k: ft[k] - pp[k] + cp[k] for k in FTK}
        assert all(v > -1e-6 for v in out.values()), (name, N)
        return out

    for N in (2, 3, 4, 5):   # cyc law = the C6c-W pairwise step of l3i parts; pair layers = the C(N,2) terms
        d = CD.step2_law("11", "default", N, FTK)
        assert all(abs(lawft("cyc", N)[k] - d[k]) < 1e-6 for k in FTK), N
        for name, L in (("cyc", 28), ("p99", 81)):
            assert abs(layers(L, N, "pair")["single"] - law[f"{name} ft"]["single"]["b"] * C2(N)) < 1e-6, (name, N)
    corr = CORR["(A) 11"]
    rows = []
    old = {(r["N"], r["eps"]): r for r in C["totals"]["rows"]}
    for r in J["rows"]:
        if r["case"] != "(A) 11":
            continue
        N, eps = r["N"], r["eps"]
        o = old[(N, eps)]
        prepT = L3B[N]["antisym"]["T"]
        cyc_c6c, p99_c6c = count("cyc", 28, N), count("p99", 81, N)
        head = A_ft("11", N)
        st = {k: CD.step_at_delta(v, DELTA, corr) for k, v in
              (("cyc_C6cW_count", cyc_c6c), ("p99_C6cW_count", p99_c6c), ("headline", head))}
        tot = {"cyc_C6cW_count": CD.price(cyc_c6c, o["n_cyc"], prepT, eps, "CD", "meas", corr)["total"],
               "p99_C6cW_count": CD.price(p99_c6c, o["n_p99"], prepT, eps, "CD", "meas", corr)["total"],
               "headline": CD.price(head, o["n_cyc"], prepT, eps, "CD", "meas", corr)["total"]}
        assert abs(tot["headline"] / r["Teq_CD_meas_Kmax"] - 1) < 1e-9, N
        rows.append(dict(
            N=N, eps=eps, n_cyc=o["n_cyc"], n_p99=o["n_p99"], step=st, total=tot,
            step_ratio_matched=st["p99_C6cW_count"] / st["cyc_C6cW_count"],
            step_ratio_vs_headline=st["p99_C6cW_count"] / st["headline"],
            total_ratio_matched=tot["p99_C6cW_count"] / tot["cyc_C6cW_count"],
            total_ratio_vs_headline=tot["p99_C6cW_count"] / tot["headline"],
            old_step_ratio_pairwise=o["step_Teq_CD_meas_1e-10_p99"] / o["step_Teq_CD_meas_1e-10_cyc"],
            old_total_ratio_pairwise_compiled=o["ratio_Teq_CD_meas_compiled"],
            nt_total_ratio=o["ratio_nt_sum_total"]))
    return dict(rows=rows, note=(
        "C6d laws (C6c W, pairwise layers) with every pair layer replaced by a count layer (2 L of g = 0, 4 L - 1 of "
        "g = 1, 2; L = 28 cyclic, 81 for Z9 x Z9).  'matched': both twirls with C6c W + count layers; "
        "'vs_headline': Z9 x Z9 (C6c W + count) against the headline cyclic step (shared W L3i2 + count) -- the "
        "shared W was built only for the cyclic twirl.  Steps to t = 6 from C6d (K ratio).  old_*: C6d as "
        "stored (pairwise layers, C6c W; the old step ratio is on the model census).  NT is unchanged."))


def main():
    R = dict(per_step_FT=per_step_ft(), per_step_NT=per_step_nt(), NT_totals_C10h=nt_totals(),
             NT_totals_A_over_B=nt_totals_A_over_B(),
             forward_baseline=forward_baseline(), widths=widths(), rotation_share=rotation_share(),
             grid_11_to_20=grid_11_to_20(), c6d_repriced=c6d_repriced())
    json.dump(R, open(os.path.join(HERE, "derived.json"), "w"), indent=1)
    f = lambda x: f"{x:.3g}"  # noqa: E731
    for g in ("11", "20", "28"):
        e = R["per_step_FT"][g]
        print(f"FT per step (A)/(B) {g}: " + ", ".join(f"N={r['N']} {f(r['A_over_B'])}" for r in e["rows"]
                                                      if r["N"] in (3, 4, 5, 6, 7, 8, 12, 16, 32, 64)),
              f"| first N (A)<(B): {e['first_N_A_below_B']} (log-interp {e['log_interp_crossing']})")
    for g in ("11", "20", "28"):
        e = R["per_step_NT"][g]
        print(f"NT per step {g}: first N (A)<(B) {e['first_N_A_below_B']} (C10g {e['first_N_A_below_B_C10g']}); "
              + ", ".join(f"N={r['N']} {f(r['A_over_B'])}" for r in e["rows"] if r["N"] in (4, 32, 64)))
    for k, e in R["NT_totals_A_over_B"].items():
        if k.endswith("eps1e-02"):
            print(f"NT total {k}: N=4 (A)/(B) {f(e['rows'][[x['N'] for x in e['rows']].index(4)]['A_over_B'])}; "
                  f"first N (A)<(B) {e['first_N_A_below_B']} (interp {e['log_interp_crossing']}); "
                  f"C6c W {e['first_N_A_below_B_C6cW']} (interp {e['log_interp_crossing_C6cW']})")
    for r in R["NT_totals_C10h"]["rows"]:
        if r["N"] == 4 and r["eps"] == 0.01:
            print(f"NT total {r['case']} N=4 eps=1e-2 {r['K']}: {f(r['nt_sum_L3_C10g'])} -> {f(r['nt_sum_C10h'])}")
    for r in R["forward_baseline"]["rows"]:
        print(f"forward N={r['N']}: B11/CX {r['ratio_B11_over_qutrit']:.1f} (L3 {r['ratio_B11_over_qutrit_L3']:.1f}), "
              f"B20/CX {r['ratio_B20_over_qutrit']:.1f}, A11/CX {r['ratio_A11_over_qutrit']:.1f}, "
              f"B11/CNOT {r['ratio_B11_over_qubitCNOT']:.1f}, B11 FT/Turro {r['ratio_B11_FT_over_turro']:.0f}")
    for r in R["widths"]["rows"]:
        print(f"width N={r['N']}: A NT {r['A_nt']}, A FT {r['A_ft']} (+{r['count_wires']}), B11 {r['B11_serial']}")
    print("min rotation share:", R["rotation_share"]["min_share"])
    for r in R["grid_11_to_20"]["rows"]:
        print("20/11 N=%d: B NT %.2f, B FT T %.2f, B FT Teq %.2f | A NT %.2f, A FT T %.2f, A FT Teq %.2f" % (
            r["N"], r["B_nt_sum"], r["B_ft_T_exact"], r["B_ft_Teq"], r["A_nt_sum"], r["A_ft_T_exact"], r["A_ft_Teq"]))
    for r in R["c6d_repriced"]["rows"]:
        if r["eps"] == 1e-3:
            print("C6d N=%d: step p99/cyc matched %.2f (old pairwise %.2f), vs headline %.2f; total matched %.2f, "
                  "vs headline %.2f (old %.2f)" % (r["N"], r["step_ratio_matched"], r["old_step_ratio_pairwise"],
                                                   r["step_ratio_vs_headline"], r["total_ratio_matched"],
                                                   r["total_ratio_vs_headline"], r["old_total_ratio_pairwise_compiled"]))
    print("wrote derived.json")


if __name__ == "__main__":
    main()
