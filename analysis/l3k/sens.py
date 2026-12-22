"""L3k sensitivity: how far can the Trotter constants K of (A) and (B) move before the FT
(A)-vs-(B) crossings of analysis/l3cd move?

Uses l3cd's own pricing (imported, l3cd is not edited): per-step FT census of
  (A) 11 / 20   step2_law (C6c W) -> ft_shared (L3i2 shared W) -> ft_count (C6h count layers)
  (A) 28        l3e7c exact law  -> ft_shared -> ft_count
  (B) 11 / 20 / 28   L3 per-pair / per-register law (dE_tol 0.3) -> ft_c5k2 (C5k2 pair term)
priced with l3cd.price, the compiled-census ratios of l3j (as l3cd), n = ceil(6 sqrt(K / eps)),
state preparation 375 C(N, 2) T.  Every (case, N, eps, model) total at L3's N grid and every
A28 compare row are asserted equal to l3cd.json, and so are l3cd's crossings.

K model (as l3cd.kmax): 11 modes measured (l3e6 / l3e7 (A), l3e3 LO (B)), beyond the last
measured N  max(K(N_last), b_cover N, max measured);  20 / 28 modes K_g(4) x K11(N)/K11(4) x 1.1
(N != 4).  Perturbations:
  f        multiplies every modelled K of (A) (equivalently 1/f on (B)): the crossing vs f
  laws     other extrapolations beyond the measured N (affine cover for (A), flat for (B), ...)
  l3k      the new measurements of analysis/l3k/parts replace the modelled values where they exist

  python3 analysis/l3k/sens.py      -> sens.json, sens.out
"""
import functools
import glob
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(AN, "l3cd"))
import l3cd as C  # noqa: E402

T = json.load(open(os.path.join(AN, "l3", "l3.json")))["tables"]
LB = T["L3b"]["lawB_per_pair_per_register"]
EXT = {r["N"]: r for r in T["L3b"]["rows"]}
E7C = json.load(open(os.path.join(AN, "l3e7c", "l3e7c.json")))
REF = json.load(open(os.path.join(AN, "l3cd", "l3cd.json")))
MODELS = C.MODELS
NSCAN = range(2, 401)
C2 = C.C2


# ------------------------------------------------------------------ per-step census
@functools.lru_cache(maxsize=None)
def census(case, N):
    tr, g = case[1], case.split()[1]
    if tr == "A":
        if g == "28":
            ft = {k: round(v["a"] * N + v["b"] * C2(N) + v["c"]) for k, v in E7C["law"]["ft"].items()}
        else:
            ft = C.step2_law(g, "default", N)
        return C.ft_count(C.ft_shared(ft, g, N), g, N)
    P = 2 * C2(N) - N // 2
    d = {k: P * x + N * y for k, (x, y) in LB[f"{g} 0.3"]["ft"].items()}
    return C.ft_c5k2(d, g, N)


for N, e in EXT.items():   # the laws reproduce L3's census rows
    for case, key in (("(B) 11", "B11_ft"), ("(B) 20", "B20_ft"), ("(B) 28", "B28_ft")):
        P = 2 * C2(N) - N // 2
        d = {k: P * x + N * y for k, (x, y) in LB[f"{case.split()[1]} 0.3"]["ft"].items()}
        assert all(abs(d[k] - e[key][k]) < 1e-6 for k in C.FTK), (case, N)
    assert e["antisym"]["T"] == 375 * C2(N)

# compiled-census ratios (as l3cd main)
AJ = json.load(open(os.path.join(AN, "l3j", "angles.json")))


def _corr(key):
    c = AJ[key]
    ps = c["per_step"]
    rz = sum(c["rz_per_step"].values())
    refl = sum(int(k) * v for k, v in c["nondiag_refl_per_step"].items())
    return dict(rz=rz / (2 * (ps["single"] + ps["general"])), ref=refl / (3 * ps["nondiag"]),
                z9_per_diag=sum(c["one_rz_diagonals_per_step"].values()) / (ps["single"] + ps["general"]))


CORR = {"(A) 11": _corr("A11 N4"), "(A) 20": _corr("A11 N4"), "(A) 28": _corr("A11 N4"),
        "(B) 11": _corr("B11 N4"), "(B) 20": _corr("B20 N4"), "(B) 28": _corr("B20 N4")}


def total(case, N, K, eps=1e-3, model=("CD", "meas")):
    n = math.ceil(6 * math.sqrt(K / eps))
    return C.price(census(case, N), n, 375 * C2(N), eps, model[0], model[1], CORR[case])["total"]


# ------------------------------------------------------------------ K model (l3cd.kmax)
L6 = json.load(open(os.path.join(AN, "l3e6", "l3e6.json")))
EMP = {}
for r in L6["table"]:
    for kind in ("pf", "raw"):
        if r.get(kind) and r[kind].get("used") is not None:
            EMP[(r["treatment"], r["grid"], r["N"], kind)] = r[kind]["used"]
for Ns, r in json.load(open(os.path.join(AN, "l3e3", "l3e3.json")))["table"].items():
    EMP[("B", "11", int(Ns), "pf")] = r["K_pf"]
    EMP[("B", "11", int(Ns), "raw")] = r["K_raw"]
for r in json.load(open(os.path.join(AN, "l3e7", "l3e7.json")))["table"]:
    for kind in ("pf", "raw"):
        k = (r["treatment"], r["grid"], r["N"], kind)
        if k not in EMP and r.get(kind) and r[kind].get("used") is not None:
            EMP[k] = r[kind]["used"]
FITS = L6["fits"]
MARGIN = 1.1


def l3k_measured():
    """New maxima from analysis/l3k/parts: {(tr, grid, N, kind): (K, n_states, dt)}; max over
    states and over every dt run (as l3e6 'used'), LO K_inf for the (B) 11 lo runs."""
    out = {}
    for fn in glob.glob(os.path.join(HERE, "parts", "surv_*.jsonl")):
        tr, g, N, dt = re.match(r"surv_([AB])_(\d+)_N(\d+)_dt([\d.]+)\.jsonl", os.path.basename(fn)).groups()
        rs = [json.loads(x) for x in open(fn)]
        for kind, key in (("pf", "K_phasefixed"), ("raw", "K")):
            v = max(r[key] for r in rs)
            k = (tr, g, int(N), kind)
            if k not in out or v > out[k][0]:
                out[k] = (v, len(rs) if k not in out else max(len(rs), out[k][1]), float(dt))
    for fn in glob.glob(os.path.join(HERE, "parts", "lo_B_11_N*.jsonl")):
        N = int(re.search(r"N(\d+)", fn).group(1))
        rs = [json.loads(x) for x in open(fn)]
        for kind, key in (("pf", "K_phasefixed"), ("raw", "K")):
            out[("B", "11", N, kind)] = (max(r.get(key + "_inf", r[key]) for r in rs), len(rs), 0.0)
    return out


class KModel:
    """law_A / law_B: extrapolation of K11 beyond the last measured N ('cover' = l3cd,
    'affine' = a + bN cover of l3e6, 'flat' = max measured, 'lsq' = least-squares a + bN over the
    measured 5 <= N <= 9); every law is floored at the max measured K.  New 11-mode points at
    N >= 10 (near-filled grid) are reported by compare() but never enter the model.
    margin: 20 / 28 scaling margin; drop: measured keys to withhold;
    f: multiplies every modelled (A) K; extra: measured values added (dict as l3k_measured);
    g_direct: use measured 20 / 28-mode values at N != 4 where they exist (else scaled)."""

    def __init__(self, law_A="cover", law_B="cover", margin=MARGIN, f=1.0, fB=1.0, extra=None, g_direct=False,
                 drop=()):
        self.law = {"A": law_A, "B": law_B}
        self.margin, self.f, self.fB, self.g_direct = margin, f, fB, g_direct
        self.emp = dict(EMP)
        for k, v in (extra or {}).items():
            if k[1] == "11" and k[2] >= 10:   # N = 10, 11 on 11 modes: (near-)filled grid, reported, not modelled
                continue
            self.emp[k] = v[0]
        for k in drop:
            self.emp.pop(k, None)

    def k11(self, tr, N, kind="pf"):
        emp = self.emp
        if (tr, "11", N, kind) in emp:
            return emp[(tr, "11", N, kind)]
        if N < 3:
            return emp[(tr, "11", 3, kind)]
        meas = {n: v for (t, g, n, k), v in emp.items() if (t, g, k) == (tr, "11", kind)}
        nmax = max(meas)
        law = self.law[tr]
        fit = FITS[f"{tr}_{kind}"]
        if law == "cover":
            ext = fit["bN_cover"]["b"] * N
        elif law == "affine":
            ext = fit["a_bN_cover"]["a"] + fit["a_bN_cover"]["b"] * N
        elif law == "flat":
            ext = 0.0
        elif law == "lsq":                    # least-squares a + bN over measured 5 <= N <= 9
            xs = sorted(n for n in meas if 5 <= n <= 9)   # N = 10, 11 fill the 11 modes: not dilute
            xm = sum(xs) / len(xs)
            ym = sum(meas[n] for n in xs) / len(xs)
            b = sum((n - xm) * (meas[n] - ym) for n in xs) / sum((n - xm) ** 2 for n in xs)
            ext = ym + b * (N - xm)
        elif law.startswith("slope"):         # 'slope<x>': K(N_last) + x (N - N_last), x per particle
            ext = meas[nmax] + float(law[5:]) * (N - nmax)
        else:
            raise ValueError(law)
        return max(meas[nmax], ext, max(meas.values()))

    def measured(self, case, N, kind="pf"):
        tr, g = case[1], case.split()[1]
        if g == "11":
            return (tr, "11", N, kind) in self.emp
        return N == 4 or (self.g_direct and (tr, g, N, kind) in self.emp)

    def K(self, case, N, kind="pf"):
        tr, g = case[1], case.split()[1]
        if g == "11":
            K = self.k11(tr, N, kind)
        elif self.g_direct and N != 4 and (tr, g, N, kind) in self.emp:
            K = self.emp[(tr, g, N, kind)]
        else:
            m = 1.0 if N == 4 else self.margin
            K = m * self.emp[(tr, g, 4, kind)] * self.k11(tr, N, kind) / self.k11(tr, 4, kind)
        if not self.measured(case, N, kind):
            K *= self.f if tr == "A" else self.fB
        return K


def crossing(km, g, eps=1e-3, model=("CD", "meas"), Ns=NSCAN):
    """First N with (A) cheaper than (B) on grid g."""
    for N in Ns:
        if total(f"(A) {g}", N, km.K(f"(A) {g}", N), eps, model) < total(f"(B) {g}", N, km.K(f"(B) {g}", N), eps, model):
            return N
    return None


def ratio(km, g, N, eps=1e-3, model=("CD", "meas")):
    return total(f"(A) {g}", N, km.K(f"(A) {g}", N), eps, model) / total(f"(B) {g}", N, km.K(f"(B) {g}", N), eps, model)


def f_star(km, g, N, eps=1e-3, model=("CD", "meas")):
    """The multiplicative factor on K_A(N) / K_B(N) (both as modelled) at which (A) and (B) cost the
    same at this N (bisection in log f; > 1: (A) is cheaper at the model by that K margin)."""
    KA, KB = km.K(f"(A) {g}", N), km.K(f"(B) {g}", N)
    tb = total(f"(B) {g}", N, KB, eps, model)
    lo, hi = -12.0, 12.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if total(f"(A) {g}", N, KA * math.exp(mid), eps, model) < tb:
            lo = mid
        else:
            hi = mid
    return math.exp(lo)


def validate():
    km = KModel()
    cases = {"(A) 11": "(A) 11", "(A) 20": "(A) 20", "(B) 11 walk": "(B) 11", "(B) 20": "(B) 20", "(B) 28": "(B) 28"}
    worst = 0.0
    for r in REF["rows"]:
        if r["case"] not in cases:
            continue
        c = cases[r["case"]]
        assert abs(km.K(c, r["N"]) / r["K_max"] - 1) < 1e-12, (c, r["N"])
        for m, gd in MODELS:
            v = total(c, r["N"], r["K_max"], r["eps"], (m, gd))
            worst = max(worst, abs(v / r[f"Teq_{m}_{gd}_Kmax"] - 1))
    for c in REF["A28"]["compare"]:
        for m, gd in MODELS:
            for case, key in (("(A) 28", "A28"), ("(B) 28", "B28")):
                v = total(case, c["N"], km.K(case, c["N"]), c["eps"], (m, gd))
                worst = max(worst, abs(v / c[f"Teq_{m}_{gd}_{key}"] - 1))
    assert worst < 1e-9, worst
    L3N = sorted(EXT)
    cr = REF["crossing_Kmax_first_N_A_below_B"]
    for g in ("11", "20"):
        for eps in (1e-2, 1e-3):
            for m, gd in MODELS:
                assert crossing(km, g, eps, (m, gd), L3N) == cr[f"{g} {m}_{gd}_Kmax eps{eps:.0e}"], (g, eps, m, gd)
    c28 = REF["A28"]["crossing"]
    for eps in (1e-2, 1e-3):
        for m, gd in MODELS:
            assert crossing(km, "28", eps, (m, gd)) == c28[f"total_{m}_{gd}_eps{eps:.0e}"], (eps, m, gd)
    return worst


def compare(new):
    """Every measured K_pf against what the l3cd model would have predicted without it.
    11 modes: the point and every larger N of that treatment withheld (the fits stay the l3e6 ones,
    from N = 5-7), so N >= 8 is a true out-of-sample test of the extrapolation law.
    20 / 28 modes, N != 4: the scaling guess K_g(4) K11(N) / K11(4), with and without the 1.1 margin
    (l3cd never uses these points)."""
    allm = dict(EMP)
    for k, v in new.items():
        allm[k] = v[0]
    rows = []
    for (tr, g, N, kind), K in sorted(allm.items(), key=lambda t: (t[0][1], t[0][0], t[0][2])):
        if kind != "pf":
            continue
        row = dict(tr=tr, grid=g, N=N, K=K, source="l3k" if (tr, g, N, kind) in new else "before",
                   used_by_l3cd=(tr, g, N, kind) in EMP and (g == "11" or N == 4))
        if g == "11":
            if N < 4:
                continue
            drop = [k for k in allm if k[0] == tr and k[1] == "11" and k[2] >= N]
            km = KModel(extra=new, drop=drop)
            for law in ("cover", "affine", "flat"):
                km.law[tr] = law
                row[f"model_{law}"] = km.k11(tr, N)
        else:
            if N == 4:
                continue
            km = KModel(extra=new)
            guess = km.emp[(tr, g, 4, "pf")] * km.k11(tr, N) / km.k11(tr, 4)
            row["model_cover"] = guess * MARGIN
            row["guess_no_margin"] = guess
        row["meas_over_model"] = K / row["model_cover"]
        rows.append(row)
    return rows


def main():
    out = {}
    worst = validate()
    out["validation"] = f"every l3cd.json (A)/(B) 11/20/28 FT total reproduced to {worst:.1e}; crossings equal"
    L3N = sorted(EXT)
    base = KModel()
    new = l3k_measured()
    out["l3k_measured"] = {f"{k[0]} {k[1]} N{k[2]} {k[3]}": dict(K=v[0], n_states=v[1], dt=v[2]) for k, v in sorted(new.items())}
    out["measured_vs_model"] = compare(new)

    # 1. which K are measured / modelled, and the model values
    tab = {}
    for case in ("(A) 11", "(B) 11", "(A) 20", "(B) 20", "(A) 28", "(B) 28"):
        tab[case] = {N: dict(K=base.K(case, N), measured=base.measured(case, N)) for N in list(range(2, 13)) + [16, 24, 29, 32]}
    out["K_model"] = tab

    # 2. crossings at the model, on L3's N grid and on every integer N
    out["crossing_model"] = {g: dict(L3_grid=crossing(base, g, Ns=L3N), integer=crossing(base, g)) for g in ("11", "20", "28")}
    out["ratio_model"] = {g: {N: ratio(base, g, N) for N in (4, 5, 6, 7, 8, 12, 16, 24, 28, 29, 30, 32, 40)} for g in ("11", "20", "28")}

    # 3. f*: the K_A / K_B factor at which (A) = (B), per N
    out["f_star"] = {g: {N: f_star(base, g, N) for N in (4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 28, 29, 30, 32, 40, 48, 64)}
                     for g in ("11", "20", "28")}

    # 4. crossing vs a multiplicative error f on every modelled (A) K (and on every K of (A))
    fs = [0.25, 0.33, 0.5, 0.67, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 4.0]
    out["crossing_vs_f_modelled_A"] = {g: {f: crossing(KModel(f=f), g) for f in fs} for g in ("11", "20", "28")}
    out["crossing_vs_f_modelled_B"] = {g: {f: crossing(KModel(fB=f), g) for f in fs} for g in ("11", "20", "28")}

    # 5. other extrapolation laws and scaling margins
    scen = {
        "l3cd (A cover 0.566N, B cover 1.148N, margin 1.1)": KModel(),
        "A affine 1.51+0.265N": KModel(law_A="affine"),
        "B flat (max measured)": KModel(law_B="flat"),
        "A affine, B flat": KModel(law_A="affine", law_B="flat"),
        "A flat, B flat": KModel(law_A="flat", law_B="flat"),
        "data fit: a+bN least squares over measured N>=5, both": KModel(law_A="lsq", law_B="lsq"),
        "A cover, B lsq": KModel(law_B="lsq"),
        "margin 1.0": KModel(margin=1.0),
        "margin 1.25 (l3e7's +-25%)": KModel(margin=1.25),
        "20/28 measured at N != 4 where available": KModel(g_direct=True),
    }
    if new:
        scen["with l3k measurements"] = KModel(extra=new, g_direct=True)
        scen["with l3k measurements, B flat"] = KModel(extra=new, g_direct=True, law_B="flat")
        scen["with l3k measurements, A affine, B flat"] = KModel(extra=new, g_direct=True, law_A="affine", law_B="flat")
        scen["with l3k measurements, data fit (lsq) both"] = KModel(extra=new, g_direct=True, law_A="lsq", law_B="lsq")
    out["scenarios"] = {}
    for name, km in scen.items():
        out["scenarios"][name] = {g: dict(L3_grid=crossing(km, g, Ns=L3N), integer=crossing(km, g),
                                          ratio_N6=ratio(km, g, 6), ratio_N29=ratio(km, g, 29),
                                          KA6=km.K(f"(A) {g}", 6), KB6=km.K(f"(B) {g}", 6),
                                          KA29=km.K(f"(A) {g}", 29), KB29=km.K(f"(B) {g}", 29))
                                  for g in ("11", "20", "28")}
    # 6. f curve for the figure: crossing (integer N) vs f on a fine grid
    fine = [math.exp(x / 40) for x in range(-80, 81)]
    out["curve"] = {g: [[f, crossing(KModel(f=f), g)] for f in fine] for g in ("11", "20", "28")}
    json.dump(out, open(os.path.join(HERE, "sens.json"), "w"), indent=1)

    print(out["validation"])
    print("\nmeasured K_pf vs the l3cd model without that point (11: point and larger N withheld):")
    for r in out["measured_vs_model"]:
        extra = " ".join(f"{k} {r[k]:.2f}" for k in ("model_cover", "model_affine", "model_flat", "guess_no_margin")
                         if k in r)
        print(f"  ({r['tr']}) {r['grid']} N={r['N']}: {r['K']:.2f} [{r['source']}{', used' if r['used_by_l3cd'] else ''}]"
              f"  model {extra}  meas/cover {r['meas_over_model']:.2f}")
    print("crossing at the model:", out["crossing_model"])
    for g in ("11", "20", "28"):
        print(f"\n{g} modes: (A)/(B) at the model", {N: round(v, 3) for N, v in out["ratio_model"][g].items()})
        print("  f* (K_A/K_B factor to break even):", {N: round(v, 3) for N, v in out["f_star"][g].items()})
        print("  crossing vs f on modelled (A) K:", out["crossing_vs_f_modelled_A"][g])
        print("  crossing vs f on modelled (B) K:", out["crossing_vs_f_modelled_B"][g])
    print("\nscenarios (crossing L3 grid / integer; ratio N=6, N=29):")
    for name, d in out["scenarios"].items():
        print(f"  {name}:")
        for g, v in d.items():
            print(f"    {g}: {v['L3_grid']} / {v['integer']}; ratio N6 {v['ratio_N6']:.3f} N29 {v['ratio_N29']:.3f}; "
                  f"K_A, K_B N6 {v['KA6']:.2f}, {v['KB6']:.2f}; N29 {v['KA29']:.1f}, {v['KB29']:.1f}")
    if new:
        print("\nl3k measured:", out["l3k_measured"])


if __name__ == "__main__":
    main()
