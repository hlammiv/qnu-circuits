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

Reads analysis/l3/l3.json, analysis/l3f/l3f.json, analysis/l3h/l3h.json, analysis/l3e7c/l3e7c.json
((A) 28 census law; rows in "A28", compared with (B) 28) and analysis/l3i/parts/step2_*.json
(headline shared W, L3i2) and step_*.json (L3i, kept).
Writes l3cd.json.

Treatment (A), fault tolerant (shared W): every FT price of (A) 11 / 20 / 28 uses the
shared-W step of analysis/l3i (W confined to the physical codes, Givens junctions
between twirl points): per-step census = C6c-W census + N x (per-register change,
exactly linear in N; two-qutrit depth + a constant).  Headline: the L3i2 beam-search
junctions (analysis/l3i/l3i2.py, parts/step2_<grid>_<conf>_N<N>.json, pairs SW2_USE).
The l3j compiled-census ratios of (A) 11 are applied to the junction gates as to W
(assumption, as in l3i).  The L3i shared-W FT values (parts/step_*.json, the headline
before L3i2) are kept in "A_FT_L3i" (per (A) row, per A28 row, and the summaries at
top level, vs C5k (B)); the C6c-W FT values in "A_FT_C6cW" (likewise, vs pre-C5k (B)).  Near-term (NT SUM) rows, (B), the L3 legacy columns (LB, PG_L3, PGb, MP) and
the L3h axis rows stay on the C6c W.

Treatment (B), fault tolerant (C5k2): every FT price of (B) 11 walk / 11 flagsq / 20 / 28
uses the C5k2 FT pair term of analysis/c5ki/c5k2.py (C5k plus classical tree levels without
V gates, wider FT search) at dE_tol = 0.3: per-step census = L3 census + (2 C(N,2) - floor(N/2))
x (C5k2 - baseline per pair term), from c5k2.json ("summary" census) minus the c5ki.json
baseline, checked equal to (C5k - baseline) + c5k2.json's per-pair C5k2 - C5k ("totals").
flagsq differs from walk only in the kinetic layer, so it takes the same pair-term change.
The C5k FT values (C5k - baseline from c5ki.json, checked there against the assembled steps
at N = 3, 4 on 11, 20 modes) are kept in "B_FT_C5k" (per (B) row, and the summaries / axis
ratio / A28 comparison at top level, there with the L3i2 shared-W (A), the headline when C5k2
was adopted).  The pre-C5k FT values (C10g / L2d FT pair terms) are kept in "B_FT_preC5k"
(likewise, there with the L3i shared-W (A), the headline when C5k was adopted).  The
top-level "A_FT_L3i" summaries compare L3i shared-W (A) with C5k (B).  NT SUM and the L3
legacy columns of (B) are unchanged (C5k / C5k2 are FT only; NT SUM of (B) here is L3's C10g step, the C10h NT totals are in derived.json).
Top-level "A_FT_C6cW" summaries compare C6c-W (A) with pre-C5k (B) (both pre-adoption).

(A) 20 census (bug fix): L3's (A) 20 FT census has only units_ii / T / zeta9 at N != 3; it was split
into single / general / non-diagonal by the N = 3 ratios at every N, which is right only at N = 3
(single grows as C(N, 2), general and non-diagonal as N).  The (A) 20 census is now the exact law
a N + b C(N, 2) through the measured analysis/l3i/parts/step2_20_conf12_N2 / N3 censuses ("default"
= C6c W, every kind; T and zeta9 asserted equal to L3's at every N); the shared-W census is that plus
N x the L3i2 change (= the same law through the "shared" censuses, asserted).  (A) 11 (L3 measured /
extrapolated per kind) and (A) 28 (l3e7c law) are asserted equal to the same law and are unchanged.
The frozen blocks "A_FT_L3i" / "A_FT_C6cW" keep the values as committed when they were the headline
(their (A) 20 rows at N != 3 still carry the N = 3 split; analysis/l3i reads them).

Treatment (A), fault tolerant, headline (C6h count-register pair layers): every FT price of
(A) 11 / 20 / 28 uses the shared-W (L3i2) step with every pair layer (D1, D1', D2, D3) replaced by the
count-register layer of analysis/c6h (qnu/countpair.py): census = pairwise shared-W census - pair
layers + count layers, per order-2 step 2 L layers of type g = 0 and 4 L - 1 of type g = 1, 2
(L = 28 / 66 / 105 twirl points on 11 / 20 / 28 modes), w = smallest with (3^w - 1)/2 >= N.  Layer
censuses: analysis/c6h/parts/layer_census.json (N <= 256) and count_layers.json here (count layers at
N = 300 - 400, count_layers.py); the pairwise layer is exactly C(N, 2) x its N = 2 census, the count
layer exactly linear in N within one width w (asserted on every band; interpolated inside a band
only).  Compiled census: the l3j ratios of (A) 11 are applied to the whole step, count layers
included (their rotations are single-level diagonals on the counters, treated like W's; assumption,
as for the junctions); *_modelcensus without.  The pairwise shared-W (L3i2) FT values (with the
(A) 20 fix) are kept in "A_FT_pairwise_L3i2" (per (A) row, per A28 row, and at top level the
summaries and the A28 compare / crossings / large-N ratios vs C5k2 (B)); the top-level "B_FT_C5k"
summaries compare them with C5k (B).  Near term (NT SUM) of (A) stays pairwise (count layers pay
there only from N ~ 80, analysis/c6h).

Treatment (A), near term, headline (NTA beam W): the NT SUM per step of (A) 11 / 20 / 28 uses the
W of analysis/nta (qnu/ntbeam.py: the C6c structure with the Givens elimination chosen by a beam
search on NT SUM).  Only the a N term of the law a N + b C(N, 2) changes (nta.json "laws"; the
default law is asserted against L3's NT rows / l3e7c).  nt_sum_Kmax / nt_sum_Kraw of the (A) rows
and of A28 use it; the C6c-W values are kept in rows[i]['A_NT_C6cW'], A28.rows[i]['A_NT_C6cW'] and
the top-level "A_NT_C6cW" (A28 compare / crossings).  nt_sum_L3 (legacy, L3 step counts) and the
NT two-qutrit depth stay on the C6c W.  The frozen FT blocks keep the C6c-W NT values.
"""
import glob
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
FTK = ("T", "zeta9", "single", "general", "nondiag")


NTA = json.load(open(os.path.join(AN, "nta", "nta.json")))["laws"]


def nt_beam(grid, N, nt_default):
    """(A) NT SUM per order-2 step with the NTA beam W, from the C6c-W value (law checked)."""
    d, b = NTA[grid]["default"], NTA[grid]["beam"]
    assert d["b"] == b["b"] and abs(nt_default - (d["a"] * N + d["b"] * N * (N - 1) // 2)) < 1e-6, (grid, N)
    return nt_default - (d["a"] - b["a"]) * N


SW2_USE = {"11": "conf10", "20": "conf12", "28": "conf1"}  # L3i2 choice (analysis/l3i/l3i2.json "use")


def shared_w_change(patterns=tuple(f"step2_{g}_{c}_N*.json" for g, c in SW2_USE.items())):
    """Per-register change of the FT (A) order-2 step, shared W minus the C6c-W default, from
    analysis/l3i/parts/<pattern> (checked linear in N; depth2 change constant).  Default: the
    L3i2 step2 parts; patterns=("step_*.json",) gives L3i."""
    per = {}
    files = sorted({f for p in patterns for f in glob.glob(os.path.join(AN, "l3i", "parts", p))})
    for f in files:
        r = json.load(open(f))
        per.setdefault(r["grid"], []).append(r)
    out = {}
    for g, rs in per.items():
        d0 = {k: rs[0]["delta"][k] / rs[0]["N"] for k in FTK + ("units_ii", "sum")}
        for r in rs:
            assert all(abs(r["delta"][k] / r["N"] - d0[k]) < 1e-9 for k in d0), g
            assert r["delta"]["depth2"] == rs[0]["delta"]["depth2"], g
        out[g] = {k: int(round(v)) for k, v in d0.items()} | {
            "depth2_const": rs[0]["delta"]["depth2"], "W": rs[0]["W"], "from_N": sorted(r["N"] for r in rs)}
    return out


SW = shared_w_change()                          # headline: L3i2
SW_L3I = shared_w_change(("step_*.json",))     # L3i (kept under A_FT_L3i)


def ft_shared(ft, grid, N, sw=None):
    """(A) FT per-step census with the shared W (grid '11', '20' or '28'); sw: per-register
    change table (default SW, L3i2; SW_L3I for L3i)."""
    d = (SW if sw is None else sw)[grid]
    out = dict(ft)
    for k in FTK + ("units_ii",):
        if k in ft:
            out[k] = ft[k] + N * d[k]
            assert out[k] >= 0, (grid, N, k)
    if "depth2" in ft:
        out["depth2"] = ft["depth2"] + d["depth2_const"]
    return out


def C2(N):
    return N * (N - 1) // 2


def step2_law(grid, which, N, keys=FTK + ("units_ii",)):
    """Exact law a N + b C(N, 2) through the measured L3i2 step censuses at N = 2, 3
    (analysis/l3i/parts/step2_<grid>_<conf>_N<n>.json; which: "default" = C6c W, "shared" = L3i2)."""
    v = {n: json.load(open(os.path.join(AN, "l3i", "parts", f"step2_{grid}_{SW2_USE[grid]}_N{n}.json")))[which]
         for n in (2, 3)}
    out = {}
    for q in keys:
        b = (v[3][q] - 1.5 * v[2][q]) / 1.5    # v2 = 2a + b, v3 = 3a + 3b
        a = (v[2][q] - b) / 2
        out[q] = a * N + b * C2(N)
    return out


# ----------------------------------------------------------------------------- C6h count layers
LT_A = {"11": 28, "20": 66, "28": 105}   # (A) twirl lengths (points per order-1 sweep), analysis/c6h
LAYER_KEYS = ("sum", "depth2") + FTK


def _layer_table():
    """Per-layer censuses (c6h layer_census.json, + count layers of count_layers.json); checks the
    pairwise layer = C(N, 2) x N = 2 census (priced kinds and sum) and the count layer linear in N
    within each counter width w."""
    rows = {r["N"]: r for r in json.load(open(os.path.join(AN, "c6h", "parts", "layer_census.json")))}
    extra = os.path.join(HERE, "count_layers.json")
    for r in (json.load(open(extra)) if os.path.exists(extra) else []):
        if r["N"] in rows:
            assert all(rows[r["N"]][k] == v for k, v in r.items() if k.startswith("count_")), r["N"]
        else:
            rows[r["N"]] = {k: v for k, v in r.items() if k in ("N", "w") or k.startswith("count_")}
    for r in rows.values():
        for k, v in r.items():
            if k.startswith("pair_"):
                assert all(v[q] == rows[2][k][q] * C2(r["N"]) for q in ("sum",) + FTK), (r["N"], k)
    bands = {}
    for N in sorted(rows):
        bands.setdefault(rows[N]["w"], []).append(N)
    for w, Ns in bands.items():
        assert len(Ns) >= 2, w
        a, b = rows[Ns[0]], rows[Ns[1]]
        for N in Ns[2:]:
            for k in (k for k in a if k.startswith("count_")):
                for q in a[k]:
                    pred = a[k][q] + (N - a["N"]) * (b[k][q] - a[k][q]) / (b["N"] - a["N"])
                    assert abs(pred - rows[N][k][q]) < 1e-9, (w, N, k, q)
    return rows, bands


LAYERS, LAYER_BANDS = _layer_table()


def count_width(N):
    """Smallest w with (3^w - 1)/2 >= N (qnu.countpair.count_width)."""
    w = 1
    while (3 ** w - 1) // 2 < N:
        w += 1
    return w


def layer_at(N, key):
    """Census of one layer at N: key '<pair|count>_<nt|ft>_g<0|1>'.  Pairwise: C(N, 2) x the N = 2
    census (depth2 only at built N); count: built N, else linear inside its width band."""
    if N in LAYERS and key in LAYERS[N]:
        return dict(LAYERS[N][key])
    if key.startswith("pair_"):
        return {q: LAYERS[2][key][q] * C2(N) for q in ("sum",) + FTK}
    Ns = LAYER_BANDS.get(count_width(N))
    assert Ns and len(Ns) >= 2, f"no count-layer band for N = {N} (w = {count_width(N)})"
    lo = max([x for x in Ns if x < N] or [Ns[0]])
    hi = min([x for x in Ns if x > N and x != lo] or [x for x in Ns if x != lo][-1:])
    a, b = LAYERS[lo][key], LAYERS[hi][key]
    return {q: a[q] + (N - lo) * (b[q] - a[q]) / (hi - lo) for q in a}


def pair_layers(N, grid, mode, which):
    """All pair layers of one order-2 (A) step: 2 L of type g = 0 and 4 L - 1 of type g = 1, 2."""
    L = LT_A[grid]
    g0, g1 = layer_at(N, f"{which}_{mode}_g0"), layer_at(N, f"{which}_{mode}_g1")
    return {q: 2 * L * g0[q] + (4 * L - 1) * g1[q] for q in g0 if q in g1}


def ft_count(ft, grid, N):
    """(A) FT per-step census with the C6h count-register pair layers (headline): pairwise census ft
    (shared W, L3i2) - pair layers + count layers.  units_ii recomputed (single + 2 general +
    2 nondiag); depth2 (if present) by the same substitution at built N (layers serial; estimate)."""
    pp, cp = pair_layers(N, grid, "ft", "pair"), pair_layers(N, grid, "ft", "count")
    out = dict(ft)
    for k in FTK:
        out[k] = ft[k] - pp[k] + cp[k]
        assert out[k] >= -1e-6, (grid, N, k)
    out["units_ii"] = out["single"] + 2 * out["general"] + 2 * out["nondiag"]
    if "depth2" in ft:
        out["depth2"] = ft["depth2"] - pp["depth2"] + cp["depth2"] if "depth2" in pp else None
    return out


def c5k_change():
    """C5k: FT per-pair-term change (C5k - baseline) at dE_tol = 0.3 from analysis/c5ki/c5ki.json,
    checked against c5ki's assembled FT steps (baseline and C5k per-step census)."""
    C = json.load(open(os.path.join(AN, "c5ki", "c5ki.json")))
    out = {}
    for g, lab in (("z3-flux", "11"), ("z4-flux", "20"), ("z3-full", "28")):
        pr = C[f"pair_{g}_0.3"]
        name = min(pr, key=lambda k: pr[k]["price"])  # c5ki final_ft
        assert name == "C5k", (g, name)
        out[lab] = {k: int(pr[name][k] - pr["baseline"][k]) for k in FTK} | {
            "variant": name, "price_ratio_per_pair": pr[name]["price"] / pr["baseline"]["price"]}
        for N in (3, 4):
            st = C.get(f"step_{g}_N{N}_0.3")
            if st:
                P = 2 * (N * (N - 1) // 2) - N // 2
                assert all(st["final"]["per_step"][k] - st["baseline"]["per_step"][k] == P * out[lab][k]
                           for k in FTK), (g, N)
                out[lab].setdefault("checked_steps_N", []).append(N)
    return out


C5K = c5k_change()

B_GRIDS = (("z3-flux", "11", "(B) 11 walk"), ("z4-flux", "20", "(B) 20"), ("z3-full", "28", "(B) 28"))


def c5k2_change():
    """C5k2: FT per-pair-term change (C5k2 - baseline) at dE_tol = 0.3: the c5k2.json summary
    census minus the c5ki.json baseline, checked equal to C5K + c5k2.json's per-pair-term
    C5k2 - C5k (totals rows)."""
    C = json.load(open(os.path.join(AN, "c5ki", "c5ki.json")))
    C2 = json.load(open(os.path.join(AN, "c5ki", "c5k2.json")))
    dp = {}
    for r in C2["totals"]["rows"]:
        assert dp.setdefault(r["case"], r["delta_pair"]) == r["delta_pair"], r["case"]
    out = {}
    for g, lab, case in B_GRIDS:
        s = C2["summary"][f"{g}/0.3"]
        b = C[f"pair_{g}_0.3"]["baseline"]
        assert abs(s["baseline"] / b["price"] - 1) < 1e-12 and abs(s["c5k"] / C[f"pair_{g}_0.3"]["C5k"]["price"] - 1) < 1e-12, g
        out[lab] = {k: int(s["census"][k] - b[k]) for k in FTK} | {
            "variant": s["variant"], "price_ratio_per_pair": s["c5k2"] / s["baseline"],
            "price_ratio_vs_C5k": s["c5k2_over_c5k"]}
        assert all(out[lab][k] == C5K[lab][k] + dp[case][k] for k in FTK), (g, out[lab], dp[case])
    return out


C5K2 = c5k2_change()


def ft_pair(ft, grid, N, tab):
    """(B) FT per-step census with a per-pair-term change table (C5K, C5K2; grid '11', '20' or '28')."""
    d = tab[grid]
    P = 2 * (N * (N - 1) // 2) - N // 2
    out = dict(ft)
    for k in FTK:
        out[k] = ft[k] + P * d[k]
        assert out[k] >= 0, (grid, N, k)
    return out


def ft_c5k(ft, grid, N):
    """(B) FT per-step census with the C5k pair term (kept under B_FT_C5k)."""
    return ft_pair(ft, grid, N, C5K)


def ft_c5k2(ft, grid, N):
    """(B) FT per-step census with the C5k2 pair term (headline)."""
    return ft_pair(ft, grid, N, C5K2)


KEYMAP = {"(A) 11": "A11", "(A) 20": "A20", "(B) 11 walk": "B11", "(B) 11 flagsq": "B11q",
          "(B) 20": "B20", "(B) 28": "B28"}


def main():
    T = json.load(open(os.path.join(AN, "l3", "l3.json")))["tables"]
    F = {(r["case"], r["N"], r["eps"]): r
         for r in json.load(open(os.path.join(AN, "l3f", "l3f.json")))["totals"]["rows"]}
    H = json.load(open(os.path.join(AN, "l3h", "l3h.json")))["census"]
    ext = {r["N"]: r for r in T["L3b"]["rows"]}
    a20 = [r for r in T["L3a"] if r["case"].startswith("(A) 20") and r["N"] == 3][0]
    # legacy (L3) N = 3 kind split of (A) 20 units_ii: used only for the frozen A_FT_L3i / A_FT_C6cW blocks
    split = {k: a20[f"ft_{k}"] / a20["ft_units_ii"] for k in ("single", "general", "nondiag")}
    for N, e in ext.items():   # (A) 11 per kind and (A) 20 T / zeta9 of L3 = the step2 law (C6c W)
        lw11, lw20 = step2_law("11", "default", N), step2_law("20", "default", N)
        assert all(abs(e["A11_ft"][k] - lw11[k]) < 1e-6 * max(1, abs(lw11[k])) for k in FTK), N
        assert all(abs(e["A20_ft"][k] - lw20[k]) < 1e-6 * max(1, abs(lw20[k])) for k in ("T", "zeta9")), N
        sh = ft_shared(lw20, "20", N)
        assert all(abs(sh[k] - v) < 1e-6 for k, v in step2_law("20", "shared", N).items()), N
        if N == 3:
            assert all(abs(e["A20_ft"][k] - lw20[k]) < 1e-6 for k in ("units_ii",)), N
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
    # l3e7 maxima only where l3e6 has none: adds (A) 28 at N = 4 (dt-converged); existing values unchanged
    for r in json.load(open(os.path.join(AN, "l3e7", "l3e7.json")))["table"]:
        for kind in ("pf", "raw"):
            k = (r["treatment"], r["grid"], r["N"], kind)
            if k not in emp and r.get(kind) and r[kind].get("used") is not None:
                emp[k] = r[kind]["used"]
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

    def ft_part(ft, t, prepT, n2s):
        """Every FT-priced key of a main row, for the per-step census ft."""
        out = dict(single=ft["single"], general=ft["general"], nondiag=ft["nondiag"],
                   zeta9=ft["zeta9"], T_exact=ft["T"])
        for m, g in MODELS:
            p = price(ft, t["n_steps"], prepT, t["eps"], m, g)
            out.update({f"Teq_{m}_{g}": p["total"], f"step_{m}_{g}": p["step"],
                        f"delta_{m}_{g}": p["delta"], f"Trz_{m}_{g}": p["t_rz"],
                        f"Tref_{m}_{g}": p["t_ref"], f"nondiag_share_{m}_{g}": p["nondiag_share"]})
        for tag, n2 in n2s.items():
            for m, g in MODELS:
                out[f"Teq_{m}_{g}_{tag}"] = price(ft, n2, prepT, t["eps"], m, g, CORR.get(t["case"]))["total"]
                out[f"Teq_{m}_{g}_{tag}_modelcensus"] = price(ft, n2, prepT, t["eps"], m, g)["total"]
        return out

    rows = []
    for t in T["totals"]:
        ft = dict(ext[t["N"]][KEYMAP[t["case"]] + "_ft"])
        ft_legacy = None
        if "single" not in ft:   # (A) 20: L3 has units_ii / T / zeta9 only
            assert t["case"] == "(A) 20", t["case"]
            ft_legacy = dict(ft, **{k: ft["units_ii"] * v for k, v in split.items()})
            ft = dict(ft, **step2_law("20", "default", t["N"]))
        isA = t["case"].startswith("(A)")
        gr = t["case"].split()[1]
        if isA:
            ft_pw = ft_shared(ft, gr, t["N"])     # pairwise shared W (L3i2), kept under A_FT_pairwise_L3i2
            ft_head = ft_count(ft_pw, gr, t["N"])  # headline: C6h count-register pair layers
        else:
            ft_head = ft_c5k2(ft, gr, t["N"])
        prepT = ext[t["N"]]["antisym"]["T"]
        f = F[(t["case"], t["N"], t["eps"])]
        row = dict(case=t["case"], N=t["N"], eps=t["eps"], n_steps=t["n_steps"],
                   Teq_LB=t["Teq_LB"], Teq_PG_L3=t["Teq_PG"], Teq_MP=t["Teq_MP"],
                   Teq_PGb=f["Teq_PGb_kind5"])
        # max-over-states K (same as L3 for (A))
        nt = nt_def = ext[t["N"]][KEYMAP[t["case"]] + "_nt"]["sum"]
        if isA:   # headline NT (A): NTA beam W
            nt = nt_beam(gr, t["N"], nt_def)
        prepS = ext[t["N"]]["antisym"]["sum"]
        row.update(K_L3=t["K"], nt_sum_L3=t["n_steps"] * nt_def + prepS)
        nt_c6c = {}
        # "Kmax" = phase-fixed max over states (headline); "Kraw" = raw err_A max (footnote)
        n2s = {}
        for tag, kind in (("Kmax", "pf"), ("Kraw", "raw")):
            K = kmax(t["case"], t["N"], kind)
            if K is None:
                K, n2 = t["K"], t["n_steps"]
            else:
                n2 = math.ceil(6 * math.sqrt(K / t["eps"]))
            key = "K_max" if tag == "Kmax" else "K_raw"
            row.update({key: K, f"n_steps_{tag}": n2, f"nt_sum_{tag}": n2 * nt + prepS})
            nt_c6c[f"nt_sum_{tag}"] = n2 * nt_def + prepS
            n2s[tag] = n2
        if isA:
            row["nt_W"] = "NTA beam W (analysis/nta); nt_sum_L3: C6c W"
            row["A_NT_C6cW"] = nt_c6c
        row.update(ft_part(ft_head, t, prepT, n2s))
        row["census"] = "compiled (l3j)" if t["case"] in CORR else "model"
        if isA:
            row["ft_W"] = "shared W (l3i2); legacy LB / PG_L3 / PGb / MP: C6c W"
            row["ft_pair_layers"] = "count registers (c6h); NT SUM: pairwise"
            row["A_FT_pairwise_L3i2"] = ft_part(ft_pw, t, prepT, n2s)
            fl = ft if ft_legacy is None else ft_legacy   # frozen records (as committed)
            row["A_FT_L3i"] = ft_part(ft_shared(fl, gr, t["N"], SW_L3I), t, prepT, n2s)
            row["A_FT_C6cW"] = ft_part(fl, t, prepT, n2s)
        else:
            row["ft_pair"] = "C5k2 (c5k2); legacy LB / PG_L3 / PGb / MP and NT SUM: pre-C5k"
            row["B_FT_C5k"] = ft_part(ft_c5k(ft, t["case"].split()[1], t["N"]), t, prepT, n2s)
            row["B_FT_preC5k"] = ft_part(ft, t, prepT, n2s)
        rows.append(row)

    pick_all = {(r["case"], r["N"], r["eps"]): r for r in rows}
    args = (T, ext, kmax, CORR["(A) 11"], CORR["(B) 28"], pick_all)
    a28 = A28_rows(*args, shared=True, b_pair="c5k2", layers="count", nt_w="beam")  # headline: L3i2 W + count layers / C5k2, NT beam W
    a28_ntc6c = A28_rows(*args, shared=True, b_pair="c5k2", layers="count")  # same, NT with the C6c W (A_NT_C6cW)
    a28_pw = A28_rows(*args, shared=True, b_pair="c5k2")       # L3i2 W pairwise / C5k2 (A_FT_pairwise_L3i2)
    a28_c5k = A28_rows(*args, shared=True, b_pair="c5k")       # L3i2 W pairwise / C5k (kept under B_FT_C5k)
    a28_old = A28_rows(*args, shared=False, b_pair=None)       # C6c W / pre-C5k
    a28_preB = A28_rows(*args, shared=SW_L3I, b_pair=None)     # L3i W / pre-C5k
    a28_l3i = A28_rows(*args, shared=SW_L3I, b_pair="c5k")     # L3i W / C5k
    okeys = ("T_exact", "single", "general", "nondiag", "zeta9", "units_ii", "ft_depth2_step")
    for r, o, q, p in zip(a28["rows"], a28_old["rows"], a28_l3i["rows"], a28_pw["rows"]):
        assert (r["N"], r["eps"], r["n_steps_Kmax"]) == (o["N"], o["eps"], o["n_steps_Kmax"]) == (q["N"], q["eps"], q["n_steps_Kmax"]) \
            == (p["N"], p["eps"], p["n_steps_Kmax"])
        r["A_FT_pairwise_L3i2"] = {k: v for k, v in p.items() if k in okeys or k.startswith("Teq_")}
        r["A_FT_L3i"] = {k: v for k, v in q.items() if k in okeys or k.startswith("Teq_")}
        r["A_FT_C6cW"] = {k: v for k, v in o.items() if k in okeys or k.startswith("Teq_")}
    for r, d in zip(a28["rows"], a28_ntc6c["rows"]):
        assert (r["N"], r["eps"], r["n_steps_Kmax"]) == (d["N"], d["eps"], d["n_steps_Kmax"])
        r["A_NT_C6cW"] = {k: d[k] for k in ("nt_sum_step", "nt_sum_Kmax", "nt_sum_Kraw")}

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
    kcols = [f"Teq_{m}_{g}_Kmax" for m, g in MODELS]
    Ns_all = sorted({r["N"] for r in rows})

    def summary(a_old, b_old):
        """(A)/(B) ratios and crossings; a_old: None prices (A) with the headline (L3i2) shared W,
        a key ("A_FT_L3i", "A_FT_C6cW") with the values kept there; b_old likewise for (B): None
        is the headline (C5k2) pair term, "B_FT_C5k" / "B_FT_preC5k" the values kept there."""
        def v(case, N, c, eps=1e-3):
            r = pick[(case, N, eps)]
            for key in (a_old, b_old):
                if key and key in r and c in r[key]:
                    return r[key][c]
            return r[c]
        S = {}
        S["A_over_B11walk_N4_eps1e3"] = {c: v("(A) 11", 4, c) / v("(B) 11 walk", 4, c) for c in cols}
        # crossover: first N at which (B) 11 walk exceeds (A) 11 (eps 1e-3, L3 step counts)
        S["crossover_N_eps1e3"] = {c: next((N for N in Ns_all if v("(B) 11 walk", N, c) > v("(A) 11", N, c)), None)
                                   for c in cols}
        S["A_over_B11walk_N4_eps1e3_Kmax"] = {c: v("(A) 11", 4, c) / v("(B) 11 walk", 4, c) for c in kcols}
        S["A_over_B11walk_vsN_CDmeas_Kmax"] = {N: v("(A) 11", N, "Teq_CD_meas_Kmax") / v("(B) 11 walk", N, "Teq_CD_meas_Kmax")
                                               for N in Ns_all}
        S["A_over_B11walk_N4_eps1e3_Kraw"] = {c[:-4] + "Kraw": v("(A) 11", 4, c[:-4] + "Kraw") / v("(B) 11 walk", 4, c[:-4] + "Kraw")
                                              for c in kcols}
        S["A_over_B11walk_vsN_CDmeas_Kraw"] = {N: v("(A) 11", N, "Teq_CD_meas_Kraw") / v("(B) 11 walk", N, "Teq_CD_meas_Kraw")
                                               for N in Ns_all}
        # 20 modes, and the Kmax crossings (first N of L3's grid with (A) < (B))
        S["A20_over_B20_vsN_CDmeas_Kmax"] = {N: v("(A) 20", N, "Teq_CD_meas_Kmax") / v("(B) 20", N, "Teq_CD_meas_Kmax")
                                             for N in Ns_all}
        cr = {}
        for g, b in (("11", "(B) 11 walk"), ("20", "(B) 20")):
            for eps in (1e-2, 1e-3):
                for c in kcols + ["Teq_CD_meas_Kraw", "Teq_CD_meas_Kmax_modelcensus"]:
                    cr[f"{g} {c[4:]} eps{eps:.0e}"] = next(
                        (N for N in Ns_all if v(f"(A) {g}", N, c, eps) < v(b, N, c, eps)), None)
        S["crossing_Kmax_first_N_A_below_B"] = cr
        return S

    S = summary(None, None)                       # L3i2 shared-W + count layers (A) vs C5k2 (B): headline
    S_pw = summary("A_FT_pairwise_L3i2", None)    # L3i2 shared-W pairwise (A) vs C5k2 (B): the headline before C6h
    S_c5k = summary("A_FT_pairwise_L3i2", "B_FT_C5k")  # L3i2 pairwise (A) vs C5k (B): the headline before C5k2
    S_l3i = summary("A_FT_L3i", "B_FT_C5k")       # L3i shared-W (A) vs C5k (B): the headline before L3i2
    S_old = summary("A_FT_C6cW", "B_FT_preC5k")   # C6c W / pre-C5k (as committed under A_FT_C6cW)
    S_preB = summary("A_FT_L3i", "B_FT_preC5k")   # L3i shared-W (A) vs pre-C5k (B): the headline before C5k
    ratio, cross = S["A_over_B11walk_N4_eps1e3"], S["crossover_N_eps1e3"]
    ratio_kmax, ratio_kmax_vsN = S["A_over_B11walk_N4_eps1e3_Kmax"], S["A_over_B11walk_vsN_CDmeas_Kmax"]
    ratio_kraw, ratio_kraw_vsN = S["A_over_B11walk_N4_eps1e3_Kraw"], S["A_over_B11walk_vsN_CDmeas_Kraw"]
    ratio_axis = {f"Teq_{m}_{g}": ax[("(A) 11", "axis", 4, 1e-3)][f"Teq_{m}_{g}"]
                  / pick[("(B) 11 walk", 4, 1e-3)][f"Teq_{m}_{g}"] for m, g in MODELS}
    ratio_axis_preB, ratio_axis_c5k = ({f"Teq_{m}_{g}": ax[("(A) 11", "axis", 4, 1e-3)][f"Teq_{m}_{g}"]
                                        / pick[("(B) 11 walk", 4, 1e-3)][bk][f"Teq_{m}_{g}"] for m, g in MODELS}
                                       for bk in ("B_FT_preC5k", "B_FT_C5k"))
    # per-gate reference at 1e-10
    ref = {}
    for m, g in MODELS:
        rz, rf = per_factor(m, g, 1e-10)
        rz2, _ = per_factor(m, g, 0.5e-10)
        _, rf3 = per_factor(m, g, 1e-10 / 3)
        ref[f"{m}_{g}"] = dict(R_Z=rz, diagonal_2RZ=2 * rz2, arbitrary_3refl=3 * rf3)
    R = dict(rows=rows, census_corr=CORR, K_source="l3e6 ((A)); l3e3 leading-order ((B) 11 modes, N = 3-9); 20 / 28 modes K(4) x K11(N)/K11(4) x 1.1 (N != 4). Kmax = phase-fixed max over states (headline), Kraw = raw",
             A_over_B11walk_N4_eps1e3_Kraw=ratio_kraw, A_over_B11walk_vsN_CDmeas_Kraw=ratio_kraw_vsN,
             A_over_B11walk_N4_eps1e3_Kmax=ratio_kmax, A_over_B11walk_vsN_CDmeas_Kmax=ratio_kmax_vsN, axis=axis, A_over_B11walk_N4_eps1e3=ratio,
             Aaxis_over_B11walk_N4_eps1e3=ratio_axis, crossover_N_eps1e3=cross,
             per_gate_at_1e10=ref, A28=a28,
             A20_census_fix=dict(
                 law="a N + b C(N, 2) per kind through analysis/l3i/parts/step2_20_conf12_N2 / N3 ('default' = C6c W; "
                     "+ N x the L3i2 change = the 'shared' law)",
                 note="replaces the N = 3 kind split of units_ii (single / general / nondiag), which was right only at "
                      "N = 3; used by every (A) 20 FT value except the frozen A_FT_L3i / A_FT_C6cW blocks",
                 legacy_split_used_by_frozen_blocks=split,
                 census_C6cW={N: step2_law("20", "default", N) for N in Ns_all},
                 census_shared_L3i2={N: step2_law("20", "shared", N) for N in Ns_all}),
             count_pair=count_pair_block(CORR["(A) 11"]),
             A_FT_pairwise_L3i2=dict(S_pw, A28={k: a28_pw[k] for k in ("compare", "crossing", "ratio_A28_over_B28_large_N")},
                                     note="(A) FT priced with the pairwise pair layers on the L3i2 shared W (the headline "
                                          "before the C6h count layers; (A) 20 with the census fix); per-row values in "
                                          "rows[i]['A_FT_pairwise_L3i2'] and A28.rows[i]['A_FT_pairwise_L3i2']; (B) C5k2"),
             A20_over_B20_vsN_CDmeas_Kmax=S["A20_over_B20_vsN_CDmeas_Kmax"],
             crossing_Kmax_first_N_A_below_B=S["crossing_Kmax_first_N_A_below_B"],
             shared_W=dict(per_register_step_change=SW, use=SW2_USE,
                           source="analysis/l3i/parts/step2_<grid>_<conf>_N<N>.json (L3i2)",
                           note="(A) FT pairwise census = C6c-W census + N x change (depth2: + constant); the headline "
                                "then swaps the pair layers for count layers (count_pair). l3j compiled-census "
                                "ratios of (A) 11 applied to the junction gates as to W (assumption). (A) NT SUM uses the NTA beam W; (B), the "
                                "L3 legacy columns (LB, PG_L3, PGb, MP) and the axis rows stay on the C6c W."),
             A_FT_L3i=dict(S_l3i, A28={k: a28_l3i[k] for k in ("compare", "crossing", "ratio_A28_over_B28_large_N")},
                           per_register_step_change=SW_L3I, source="analysis/l3i/parts/step_*.json",
                           note="(A) FT priced with the L3i shared W (the headline before L3i2); per-row values in "
                                "rows[i]['A_FT_L3i'] and A28.rows[i]['A_FT_L3i']; (B) C5k"),
             A_NT_C6cW=dict(A28={k: a28_ntc6c[k] for k in ("compare", "crossing", "ratio_A28_over_B28_large_N")},
                            laws=NTA, source="analysis/nta/nta.json",
                            note="(A) NT SUM with the C6c W (the pre-NTA headline); per-row values in "
                                 "rows[i]['A_NT_C6cW'] and A28.rows[i]['A_NT_C6cW']; FT values here equal the headline"),
             A_FT_C6cW=dict(S_old, A28={k: a28_old[k] for k in ("compare", "crossing", "ratio_A28_over_B28_large_N")},
                            note="(A) FT priced with the C6c W (the pre-L3i2 headline); per-row values in rows[i]['A_FT_C6cW'] "
                                 "and A28.rows[i]['A_FT_C6cW']; (B) pre-C5k"),
             C5k=dict(per_pair_term_change=C5K, source="analysis/c5ki/c5ki.json (pair_<grid>_0.3: C5k - baseline)",
                      note="(B) FT census = L3 census + (2 C(N,2) - floor(N/2)) x change, for (B) 11 walk / flagsq / "
                           "20 / 28. NT SUM and the L3 legacy columns stay pre-C5k."),
             B_FT_preC5k=dict(S_preB, Aaxis_over_B11walk_N4_eps1e3=ratio_axis_preB, A28={k: a28_preB[k] for k in ("compare", "crossing", "ratio_A28_over_B28_large_N")},
                              note="(B) FT priced with the pre-C5k pair term (C10g / L2d), (A) with the L3i shared W: "
                                   "the headline before C5k; per-row values in rows[i]['B_FT_preC5k']"),
             C5k2=dict(per_pair_term_change=C5K2,
                       source="analysis/c5ki/c5k2.json (summary <grid>/0.3 census) - analysis/c5ki/c5ki.json "
                              "(pair_<grid>_0.3 baseline); checked = C5k change + c5k2.json totals delta_pair",
                       note="(B) FT census (headline) = L3 census + (2 C(N,2) - floor(N/2)) x change, for (B) 11 "
                            "walk / flagsq / 20 / 28. NT SUM and the L3 legacy columns stay pre-C5k."),
             B_FT_C5k=dict(S_c5k, Aaxis_over_B11walk_N4_eps1e3=ratio_axis_c5k,
                           A28={k: a28_c5k[k] for k in ("compare", "crossing", "ratio_A28_over_B28_large_N")},
                           note="(B) FT priced with the C5k pair term (c5ki), (A) with the L3i2 shared W, pairwise "
                                "layers ((A) 20 with the census fix): the headline before C5k2; per-row values in "
                                "rows[i]['B_FT_C5k']"))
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
    print("\n(A) 28 (l3e7c census law, l3e7 K, compiled-census ratios of (A) 11) vs (B) 28, Kmax:")
    for c in a28["compare"]:
        print(f"  N={c['N']:2d} eps={c['eps']:.0e} n {c['n_A28']}/{c['n_B28']}  NT SUM {c['nt_A28']:.2e}/{c['nt_B28']:.2e}"
              f"  CD meas {c['Teq_CD_meas_A28']:.2e}/{c['Teq_CD_meas_B28']:.2e} = {c['ratio_CD_meas']:.2f}"
              f"  CR meas ratio {c['ratio_CR_meas']:.2f}")
    print("  crossings:", a28["crossing"])
    print("  (A) 28 / (B) 28 at large N:", a28["ratio_A28_over_B28_large_N"])

    print("\n(A) FT with shared W: per-register change per order-2 step, shared - C6c W, L3i2 (headline) [L3i]")
    for g, d in SW.items():
        print(f"  {g}: " + ", ".join(f"{k} {d[k]:+d}" for k in FTK + ("units_ii", "sum")) + f", depth2 {d['depth2_const']:+.0f}")
        d1 = SW_L3I[g]
        print(f"  {' ' * len(g)}  [" + ", ".join(f"{k} {d1[k]:+d}" for k in FTK + ("units_ii", "sum")) + f", depth2 {d1['depth2_const']:+.0f}]")
    a28p = {(r["N"], r["eps"]): r for r in a28["rows"]}
    hc = [f"Teq_{m}_{g}_Kmax" for m, g in MODELS] + ["Teq_CD_meas_Kraw", "Teq_CD_meas_Kmax_modelcensus"]
    for eps in (1e-3, 1e-2):
        print(f"\nheadline, N = 4, eps = {eps:.0e}, to t = 6 (Kmax; compiled census unless noted; "
              "(A): pairwise L3i2 in brackets, (B): C5k)")
        print(f"{'case':12s} " + " ".join(f"{c[4:]:>22s}" for c in hc) + "  NT SUM")
        for case in ("(B) 11 walk", "(A) 11", "(A) 20", "(B) 20", "(A) 28", "(B) 28"):
            r = a28p[(4, eps)] if case == "(A) 28" else pick[(case, 4, eps)]
            old = r.get("A_FT_pairwise_L3i2") or r.get("B_FT_C5k") or {}
            tag = "pw" if "A_FT_pairwise_L3i2" in r else "C5k"
            print(f"{case:12s} " + " ".join(f"{r[c]:10.2e}" + (f" ({tag} {old[c]:8.2e})" if c in old else " " * 15) for c in hc)
                  + f"  {r['nt_sum_Kmax']:.2e}")
    cp = R["count_pair"]
    print("\n(A) FT step, count layers / pairwise (shared W L3i2, delta 1e-10, CD meas, compiled census; model census):")
    for g, rr in cp["per_step_CD_meas_delta1e-10"].items():
        print(f"  {g}: " + ", ".join(f"{x['N']}: {x['ratio']:.2f} ({x['ratio_modelcensus']:.2f})" for x in rr))
    print("  first N with count < pairwise:", cp["per_step_first_N_count_below_pairwise"])
    print("\n(A)/(B) vs N, eps 1e-3, CD meas, Kmax: count+L3i2 / C5k2 (pairwise L3i2 / C5k2) <pairwise L3i2 / C5k> "
          "{L3i W / C5k} [C6c W / pre-C5k]")
    def cmp_ratio(a):
        return {c["N"]: c["ratio_CD_meas"] for c in a["compare"] if c["eps"] == 1e-3}
    for lab, key, a28s in (("11", "A_over_B11walk_vsN_CDmeas_Kmax", None), ("20", "A20_over_B20_vsN_CDmeas_Kmax", None),
                           ("28", None, (a28, a28_pw, a28_c5k, a28_l3i, a28_old))):
        if a28s:
            v5 = [cmp_ratio(a) for a in a28s]
        else:
            v5 = [S[key], S_pw[key], S_c5k[key], S_l3i[key], S_old[key]]
        print(f"  {lab}: " + ", ".join(f"{N}: {v5[0][N]:.2f} ({v5[1][N]:.2f}) <{v5[2][N]:.2f}> {{{v5[3][N]:.2f}}} [{v5[4][N]:.2f}]"
                                       for N in Ns_all))
    print("first N (L3 grid) with (A) < (B):", S["crossing_Kmax_first_N_A_below_B"])
    print("  (pairwise L3i2 / C5k2:", S_pw["crossing_Kmax_first_N_A_below_B"], ")")
    print("  <pairwise L3i2 / C5k:", S_c5k["crossing_Kmax_first_N_A_below_B"], ">")
    print("  {L3i W / C5k:", S_l3i["crossing_Kmax_first_N_A_below_B"], "}")
    print("  [C6c W / pre-C5k:", S_old["crossing_Kmax_first_N_A_below_B"], "]")
    print("(A) 28 crossings (N <= 400):", a28["crossing"])
    print("  (pairwise L3i2 / C5k2:", a28_pw["crossing"], ")")
    print("  <pairwise L3i2 / C5k:", a28_c5k["crossing"], ">")
    print("  {L3i W / C5k:", a28_l3i["crossing"], "}")
    print("  [C6c W / pre-C5k:", a28_old["crossing"], "]")
    print("(A) 28 / (B) 28 at large N:", a28["ratio_A28_over_B28_large_N"])
    print("  (pairwise L3i2 / C5k2:", a28_pw["ratio_A28_over_B28_large_N"], ")")
    print("\nC5k2 per-pair-term FT change (C5k2 - baseline, dE_tol 0.3; headline):")
    for g, d in C5K2.items():
        print(f"  {g}: " + ", ".join(f"{k} {d[k]:+d}" for k in FTK) + f", price ratio {d['price_ratio_per_pair']:.3f}"
              f" (vs C5k {d['price_ratio_vs_C5k']:.3f}), {d['variant']}")
    print("C5k per-pair-term FT change (C5k - baseline, dE_tol 0.3):")
    for g, d in C5K.items():
        print(f"  {g}: " + ", ".join(f"{k} {d[k]:+d}" for k in FTK) + f", price ratio {d['price_ratio_per_pair']:.3f},"
              f" checked on steps N = {d.get('checked_steps_N')}")


def step_at_delta(ft, delta, corr=None, model="CD", gad="meas"):
    """T-eq of one step at a fixed per-factor synthesis error delta (c6h convention)."""
    n_rz, n_ref, z9 = 2 * (ft["single"] + ft["general"]), 3 * ft["nondiag"], ft["zeta9"]
    if corr is not None:
        z9 = z9 + corr["z9_per_diag"] * (ft["single"] + ft["general"])
        n_rz, n_ref = corr["rz"] * n_rz, corr["ref"] * n_ref
    t_rz, t_ref = per_factor(model, gad, delta)
    return ft["T"] + D4[gad] * z9 + n_rz * t_rz + n_ref * t_ref


def count_pair_block(corr):
    """C6h count layers: per-step FT T-eq, count / pairwise (shared W, L3i2), at delta = 1e-10 per factor
    (CD measured, compiled-census ratios of (A) 11), as analysis/c6h; and the per-step crossing."""
    E = json.load(open(os.path.join(AN, "l3e7c", "l3e7c.json")))["law"]["ft"]
    per = {}
    for g in ("11", "20", "28"):
        rows = []
        for N in (2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 64, 128, 256, 400):
            pw = step2_law(g, "shared", N, FTK)
            if g == "28":   # = l3e7c law + N x L3i2 change (A28_rows)
                lw = ft_shared({k: E[k]["a"] * N + E[k]["b"] * C2(N) + E[k]["c"] for k in FTK}, "28", N)
                assert all(abs(lw[k] - pw[k]) < 1e-6 * max(1, abs(pw[k])) for k in FTK), N
            ct = ft_count(pw, g, N)
            a, b = step_at_delta(pw, 1e-10, corr), step_at_delta(ct, 1e-10, corr)
            am, bm = step_at_delta(pw, 1e-10), step_at_delta(ct, 1e-10)
            rows.append(dict(N=N, w=count_width(N), Teq_pairwise=a, Teq_count=b, ratio=b / a, ratio_modelcensus=bm / am,
                             census_count={k: ct[k] for k in FTK}))
        per[g] = rows
    first = {g: next(N for N in range(2, 401) if step_at_delta(ft_count(step2_law(g, "shared", N, FTK), g, N), 1e-10, corr)
                     < step_at_delta(step2_law(g, "shared", N, FTK), 1e-10, corr)) for g in per}
    return {"per_step_CD_meas_delta1e-10": per, "per_step_first_N_count_below_pairwise": first, "twirl_L": LT_A,
            "layer_source": "analysis/c6h/parts/layer_census.json (N <= 256) + analysis/l3cd/count_layers.json "
                            "(count layers, N = 256 - 400)",
            "law": "FT (A) census = pairwise shared-W (L3i2) census - pair layers + count layers; per order-2 step "
                   "2 L layers g = 0 and 4 L - 1 of g = 1, 2; counter width w = smallest with (3^w - 1)/2 >= N",
            "compiled_census": "l3j ratios of (A) 11 applied to the whole step, count layers included (assumption, "
                               "as for the junctions); *_modelcensus without",
            "note": "NT SUM of (A) stays pairwise (count layers pay from N ~ 80, analysis/c6h)"}


def A28_rows(T, ext, kmax, corr, corrB, pick, shared=True, b_pair="c5k2", layers="pair", nt_w="default"):
    """(A) on the 28-mode full grid: per-step census from analysis/l3e7c (exact law
    a N + b C(N,2) + c), K from l3e7 at N = 4 (x K11(N)/K11(4) x 1.1 elsewhere, kmax),
    compiled-census ratios of (A) 11 (assumption, as for (A) 20).  Rows at L3's N and
    both eps; (B) 28 compared from the main rows; crossings scanned on N = 2..400 with
    the (B) 28 per-pair / per-register law of L3.  shared: FT census with the shared W
    (True: headline SW, L3i2; or a per-register table such as SW_L3I; NT unchanged);
    False gives the C6c-W FT values.  b_pair: (B) 28 FT census with the C5k2 ("c5k2",
    headline, ft_c5k2) or C5k ("c5k", ft_c5k) pair term; None gives the pre-C5k values.
    layers: "count" swaps the FT pair layers of the shared-W step for C6h count layers (headline);
    "pair" keeps the pairwise layers.  nt_w: "beam" prices the NT SUM with the NTA beam W (headline),
    "default" with the C6c W (the frozen / alternate blocks)."""
    BTAB = {"c5k2": C5K2, "c5k": C5K, None: None}[b_pair]
    E = json.load(open(os.path.join(AN, "l3e7c", "l3e7c.json")))
    law = E["law"]
    sw = SW if shared is True else (shared or None)
    wlab = "l3i2" if sw is SW else "l3i"
    LB = T["L3b"]["lawB_per_pair_per_register"]["28 0.3"]

    def c2(N):
        return N * (N - 1) // 2

    def a28(N, mode):
        d = {k: round(v["a"] * N + v["b"] * c2(N) + v["c"]) for k, v in law[mode].items()}  # exact integer law
        if mode == "nt" and nt_w == "beam":
            d["sum"] = nt_beam("28", N, d["sum"])
        if not (sw and mode == "ft"):
            return d
        d = ft_shared(d, "28", N, sw)
        return ft_count(d, "28", N) if layers == "count" else d

    def b28(N, mode, tab=None):
        P = 2 * c2(N) - N // 2
        d = {k: P * x + N * y for k, (x, y) in LB[mode].items()}
        return ft_pair(d, "28", N, tab) if (tab and mode == "ft") else d

    def prep(N):  # C9d antisymmetrizer (as analysis/l3 antisym, register length 5)
        return {"sum": c2(N) * (27 * 5 + 1) + 3 * ((N - 2) ** 2 // 4), "T": 75 * 5 * c2(N)}

    for N, e in ext.items():  # the formulas reproduce L3's rows
        assert prep(N)["T"] == e["antisym"]["T"] and prep(N)["sum"] == e["antisym"]["sum"]
        assert all(abs(b28(N, "ft")[k] - e["B28_ft"][k]) < 1e-6 for k in ("T", "single", "general", "nondiag", "zeta9"))
        assert abs(b28(N, "nt")["sum"] - e["B28_nt"]["sum"]) < 1e-6

    def total(case, N, eps, kind, model, gad, census=True):
        if case == "(A) 28":
            ft, nt, K, cr = a28(N, "ft"), a28(N, "nt")["sum"], kmax("(A) 28", N, kind), corr
        else:
            ft, nt, K, cr = b28(N, "ft", BTAB), b28(N, "nt")["sum"], kmax("(B) 28", N, kind), corrB
        n = math.ceil(6 * math.sqrt(K / eps))
        p = price(ft, n, prep(N)["T"], eps, model, gad, cr if census else None)
        return dict(K=K, n=n, nt=n * nt + prep(N)["sum"], step=p["step"], total=p["total"], delta=p["delta"])

    rows, comp = [], []
    for N in sorted(ext):
        ft, nt = a28(N, "ft"), a28(N, "nt")
        for mode, d in (("nt", nt), ("ft", ft)):  # two-qutrit depth: measured, else the N >= 3 linear law
            m = E["census"][mode].get(str(N))
            dl = E["depth2_law"][mode]
            d["depth2"] = m["depth2"] if m else dl["intercept"] + dl["slope"] * N
            if sw and mode == "ft":
                d["depth2"] += sw["28"]["depth2_const"]
                if layers == "count":   # layer substitution (layers serial; estimate)
                    pp, cp = pair_layers(N, "28", "ft", "pair"), pair_layers(N, "28", "ft", "count")
                    d["depth2"] = d["depth2"] - pp["depth2"] + cp["depth2"]
        for eps in (1e-2, 1e-3):
            row = dict(case="(A) 28", N=N, eps=eps, nt_sum_step=nt["sum"], nt_depth2_step=nt["depth2"],
                       T_exact=ft["T"], single=ft["single"], general=ft["general"], nondiag=ft["nondiag"],
                       zeta9=ft["zeta9"], units_ii=ft["units_ii"], ft_depth2_step=ft["depth2"],
                       census="compiled (l3j ratios of (A) 11, assumption)",
                       ft_W=f"shared W ({wlab})" if sw else "C6c W",
                       nt_W="NTA beam W (analysis/nta); nt_depth2_step: C6c W" if nt_w == "beam" else "C6c W")
            if layers == "count":
                row["ft_pair_layers"] = "count registers (c6h); NT SUM: pairwise; ft_depth2_step: layer substitution (estimate)"
            for tag, kind in (("Kmax", "pf"), ("Kraw", "raw")):
                for m, g in MODELS:
                    r = total("(A) 28", N, eps, kind, m, g)
                    row[f"Teq_{m}_{g}_{tag}"] = r["total"]
                    row[f"Teq_{m}_{g}_{tag}_modelcensus"] = total("(A) 28", N, eps, kind, m, g, False)["total"]
                key = "K_max" if tag == "Kmax" else "K_raw"
                row.update({key: r["K"], f"n_steps_{tag}": r["n"], f"nt_sum_{tag}": r["nt"]})
            rows.append(row)
            b = pick[("(B) 28", N, eps)]
            bkey = {"c5k2": None, "c5k": "B_FT_C5k", None: "B_FT_preC5k"}[b_pair]
            if bkey:
                b = dict(b, **b[bkey])
            c = dict(N=N, eps=eps, n_A28=row["n_steps_Kmax"], n_B28=b["n_steps_Kmax"],
                     nt_A28=row["nt_sum_Kmax"], nt_B28=b["nt_sum_Kmax"], ratio_nt=row["nt_sum_Kmax"] / b["nt_sum_Kmax"])
            for m, g in MODELS:
                c[f"Teq_{m}_{g}_A28"] = row[f"Teq_{m}_{g}_Kmax"]
                c[f"Teq_{m}_{g}_B28"] = b[f"Teq_{m}_{g}_Kmax"]
                c[f"ratio_{m}_{g}"] = row[f"Teq_{m}_{g}_Kmax"] / b[f"Teq_{m}_{g}_Kmax"]
                assert abs(total("(B) 28", N, eps, "pf", m, g)["total"] / b[f"Teq_{m}_{g}_Kmax"] - 1) < 1e-9
            c["ratio_CD_meas_Kraw"] = row["Teq_CD_meas_Kraw"] / b["Teq_CD_meas_Kraw"]
            comp.append(c)

    # first N where (A) 28 is cheaper than (B) 28
    def first(f):
        for N in range(2, 401):
            if f(N):
                return N
        return None
    cross = {
        "per_step_NT_SUM": first(lambda N: a28(N, "nt")["sum"] < b28(N, "nt")["sum"]),
        "per_step_CD_meas_delta1e-10": first(lambda N: price(a28(N, "ft"), 1, 0, 1e-10, "CD", "meas", corr)["step"]
                                         < price(b28(N, "ft", BTAB), 1, 0, 1e-10, "CD", "meas", corrB)["step"]),
    }
    for eps in (1e-2, 1e-3):
        cross[f"total_NT_SUM_eps{eps:.0e}"] = first(
            lambda N: total("(A) 28", N, eps, "pf", "CD", "meas")["nt"] < total("(B) 28", N, eps, "pf", "CD", "meas")["nt"])
        for m, g in MODELS:
            cross[f"total_{m}_{g}_eps{eps:.0e}"] = first(
                lambda N: total("(A) 28", N, eps, "pf", m, g)["total"] < total("(B) 28", N, eps, "pf", m, g)["total"])
        cross[f"total_CD_meas_Kraw_eps{eps:.0e}"] = first(
            lambda N: total("(A) 28", N, eps, "raw", "CD", "meas")["total"] < total("(B) 28", N, eps, "raw", "CD", "meas")["total"])
    large = {N: {f"eps{eps:.0e}": dict(
        CD_meas=total("(A) 28", N, eps, "pf", "CD", "meas")["total"] / total("(B) 28", N, eps, "pf", "CD", "meas")["total"],
        NT_SUM=total("(A) 28", N, eps, "pf", "CD", "meas")["nt"] / total("(B) 28", N, eps, "pf", "CD", "meas")["nt"])
        for eps in (1e-2, 1e-3)} for N in (64, 128, 256, 400)}
    return dict(rows=rows, compare=comp, crossing=cross, ratio_A28_over_B28_large_N=large, census_corr=corr,
                law_source="analysis/l3e7c/l3e7c.json", K_source="l3e7 (A) 28 N = 4: pf 1163 / raw 1276; "
                "N != 4: x K11_A(N)/K11_A(4) x 1.1", ft_pair_B28={"c5k2": "C5k2 (c5k2)", "c5k": "C5k (c5ki)", None: "pre-C5k (L2d)"}[b_pair],
                census_corr_note="(A) 11 compiled-census ratios (l3j, N = 4), as for (A) 20 (assumption)",
                ft_W=(f"shared W ({wlab}): census law + N x {wlab} per-register change" if sw else "C6c W")
                + ("; pair layers: count registers (c6h), FT only" if layers == "count" else ""))


if __name__ == "__main__":
    main()
