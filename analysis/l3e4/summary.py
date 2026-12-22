"""L3e4 summary: state-averaged Trotter constants, the Z-measured (A) constant, and the totals
re-priced with them (analysis/l3cd logic, l3cd's own outputs untouched).

Inputs (no new Trotter runs except parts/zproj_*.jsonl of l3e4.py):
  analysis/l3e6/parts, analysis/l3e7/parts, analysis/l3e5/parts   finite-dt per-state K (via l3e7.records)
  analysis/l3e3/parts/lo_B_11_N*.jsonl                             leading-order (dt -> 0) (B) K per state
  analysis/l3cd/l3cd.json, analysis/l3/l3.json                     census, step counts, prices

Definitions (K = err(t = 6) / dt^2, err of the state at t = 6; set S = every all-e Slater state of
the (grid, N), (B) orbit representatives expanded to every orbit member):
  max      max over S (the l3cd headline)
  mean     (1/|S|) sum_s K_s: the average over computational-basis (product) initial states.  For an
           ensemble rho = sum_s p_s |s><s| the trace-norm error is <= 2 sum_s p_s err_s, so the mean
           bounds the error of ensemble (uniform-mixture) observables; phase-fixed per state is
           allowed there, the per-state phases do not enter rho.
  rms      sqrt(mean K_s^2).  For raw K this equals the Haar (2-design) RMS over pure states of the
           span of S exactly:  E_psi ||D psi||^2 = ||D P_S||_F^2 / d = (1/d) sum_s ||D s||^2.
  haar     phase-fixed Haar RMS over pure states of one total-momentum sector Z (the span of the
           sector's states in S):  E K_pf^2 = mean_s K_raw,s^2 - (|sum_s c_s|^2 + x) / (d (d + 1)),
           c_s = <s|Phi|s> (the per-state phase error, LO form), x = ||P Phi P||_F^2 in
           [sum_s |c_s|^2, d mean K_raw^2]; the lower x (larger, conservative haar) is used.
           c_s = i sign(phase_s) sqrt(K_raw^2 - K_pf^2) (finite dt; exact to O(dt^2)), or the l3e3
           LO overlap.  Reported as the dimension-weighted RMS over sectors (haar) and the worst
           sector (haar_maxZ).  A global phase removes only the trace part: a superposition turns
           the product states' state-dependent phases into relative phases.
  Z-measured (A), end of run: Z measured once at t = 6 and post-selected (prob 1 - L^2, L = out_of_Z),
           state renormalised:  err_Z^2 = 2 - 2 |<psi|f>| / sqrt(1 - L^2),  |<psi|f>| = 1 - err_pf^2 / 2.
           Per step: parts/zproj (l3e4.py).

  python3 analysis/l3e4/summary.py     -> l3e4.json, l3e4.out
"""
import glob
import importlib.util
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(AN, "l3e7"))
import l3e7 as L  # noqa: E402

spec = importlib.util.spec_from_file_location("l3cd", os.path.join(AN, "l3cd", "l3cd.py"))
CD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CD)

OUT = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.append(s)


def zof(zs):
    return (sum(z[0] for z in zs), sum(z[1] for z in zs))


def expand(g, rec_states):
    """{state: rec} on orbit representatives -> [(member state tuple, rec)] over every member."""
    out, seen = [], set()
    for s, r in rec_states.items():
        zs = L.X.parse(s)
        for op in L.group(g):
            m = tuple(sorted(op(tuple(z)) for z in zs))
            if m not in seen:
                seen.add(m)
                out.append((m, r))
    return out


# ------------------------------------------------------------------ per-state sets
def finite_sets():
    """Exhaustive finite-dt sets: key -> list of dict(Z, raw, pf, c, L) (one per state)."""
    runs = L.records()
    sets = {}
    cases = sorted({(t, g, N) for (t, g, N, dt) in runs})
    for tr, g, N in cases:
        byd = {dt: d for (t_, g_, N_, dt), d in runs.items() if (t_, g_, N_) == (tr, g, N)}
        # survey dt = the dt with most states; for (B) 28 N = 4 the finest dt per orbit
        if (tr, g, N) == ("B", "28", 4):
            pick = {}
            for dt in sorted(byd, reverse=True):
                for s, r in byd[dt].items():
                    pick[L.canon(g, L.X.parse(s))] = (dt, r)
            recs = {L.X.fmt(k): v for k, v in pick.items()}
        else:
            sdt = max(byd, key=lambda dt: len(byd[dt]))
            recs = {s: (sdt, r) for s, r in byd[sdt].items()}
        members = expand(g, recs) if tr == "B" else [(tuple(L.X.parse(s)), v) for s, v in recs.items()]
        if len(members) != math.comb(len(L.X.modes_of(g)), N):
            continue                                   # guided sample: no average
        rows = []
        for m, (dt, r) in members:
            raw, pf = r["K"], r["K_phasefixed"]
            if "phase" not in r:
                rows = None
                break
            c = math.copysign(math.sqrt(max(0.0, raw ** 2 - pf ** 2)), r["phase"])
            row = dict(Z=zof(m), raw=raw, pf=pf, c=c, dt=dt)
            e2 = (pf * dt ** 2) ** 2
            nf2 = 1.0 if tr == "A" else 1 - r["leak"] ** 2      # (A): total norm (out-of-Z included)
            row["nf2"] = nf2
            row["ov"] = (nf2 + 1 - e2) / 2 * complex(math.cos(r["phase"]), math.sin(r["phase"]))
            if tr == "A":
                row["L"] = r["out_of_Z"]
            rows.append(row)
        if rows:
            dts = sorted({x["dt"] for x in rows})
            sets[(tr, g, N, "dt" + "/".join(str(d) for d in dts))] = rows
    return sets


def lo_sets():
    sets = {}
    for fn in sorted(glob.glob(os.path.join(AN, "l3e3", "parts", "lo_B_11_N*.jsonl"))):
        if "mass" in fn:
            continue
        N = int(os.path.basename(fn).split("_N")[1].split(".")[0])
        recs = {}
        for line in open(fn):
            r = json.loads(line)
            if r.get("tag", "flav") != "flav":
                continue
            recs.setdefault(L.X.fmt(L.canon("11", L.X.parse(r["state"]))), r)
        members = expand("11", recs)
        assert len(members) == math.comb(11, N), (N, len(members))
        rows = []
        for m, r in members:
            dtk = min(r["by_dt"], key=float)
            ov = r["by_dt"][dtk]["ov_im"]
            rows.append(dict(Z=zof(m), raw=r["K_inf"], pf=r["K_phasefixed_inf"], c=ov))
        sets[("B", "11", N, "LO")] = rows
    return sets


def stats(rows):
    raw = np.array([r["raw"] for r in rows])
    pf = np.array([r["pf"] for r in rows])
    out = dict(n=len(rows), max_pf=pf.max(), mean_pf=pf.mean(), median_pf=float(np.median(pf)),
               rms_pf=math.sqrt((pf ** 2).mean()), max_raw=raw.max(), mean_raw=raw.mean(),
               rms_raw=math.sqrt((raw ** 2).mean()))
    sec = {}
    for r in rows:
        sec.setdefault(r["Z"], []).append(r)
    hz, dz, hlo, secrec = [], [], [], {}
    for Z, rs in sec.items():
        d = len(rs)
        m2 = np.mean([r["raw"] ** 2 for r in rs])
        sc = sum(r["c"] for r in rs)
        dc = sum(r["c"] ** 2 for r in rs)
        hi = m2 - (sc ** 2 + dc) / (d * (d + 1))                 # x = sum |c|^2 (larger haar)
        lo = m2 - (sc ** 2 + d * m2) / (d * (d + 1))              # x = d mean K_raw^2
        secrec[f"{Z[0]},{Z[1]}"] = dict(d=d, haar_pf=math.sqrt(max(hi, 0.0)), haar_pf_lower=math.sqrt(max(lo, 0.0)),
                                        haar_pf_dinf=math.sqrt(max(0.0, m2 - (sc / d) ** 2)))
        if "ov" in rs[0] and len({r["dt"] for r in rs}) == 1:   # exact finite-dt form, d -> infinity: 2 - 2 |mean <psi|f>| (+ norm loss)
            ex = (np.mean([r["nf2"] for r in rs]) + 1 - 2 * abs(np.mean([r["ov"] for r in rs]))) / rs[0]["dt"] ** 4
            secrec[f"{Z[0]},{Z[1]}"]["haar_pf_dinf_exact"] = math.sqrt(max(0.0, ex))
        hz.append(max(hi, 0.0))
        hlo.append(max(lo, 0.0))
        dz.append(d)
    hz, dz, hlo = np.array(hz), np.array(dz), np.array(hlo)
    out.update(haar_pf=math.sqrt((dz * hz).sum() / dz.sum()), haar_pf_lower=math.sqrt((dz * hlo).sum() / dz.sum()),
               haar_pf_maxZ=math.sqrt(hz.max()), n_sectors=len(sec), max_sector_dim=int(dz.max()), sectors=secrec,
               sectors_raw={f"{Z[0]},{Z[1]}": math.sqrt(np.mean([r["raw"] ** 2 for r in rs])) for Z, rs in sec.items()})
    ex = [v["haar_pf_dinf_exact"] / v["haar_pf_dinf"] - 1 for v in secrec.values()
          if "haar_pf_dinf_exact" in v and v["haar_pf_dinf"] > 0.05]
    if ex:
        out["check_haar_LOform_vs_exact_maxreldev"] = float(max(abs(x) for x in ex))
    # one global phase over all sectors
    d = len(rows)
    m2 = (raw ** 2).mean()
    sc = sum(r["c"] for r in rows)
    out["haar_pf_allZ"] = math.sqrt(max(0.0, m2 - (sc ** 2 + sum(r["c"] ** 2 for r in rows)) / (d * (d + 1))))
    if "L" in rows[0]:
        kz = []
        for r in rows:
            dt = r["dt"]
            e = r["pf"] * dt ** 2
            Lz = r["L"]
            ov = 1 - e ** 2 / 2
            kz.append(math.sqrt(max(0.0, 2 - 2 * ov / math.sqrt(1 - Lz ** 2))) / dt ** 2)
        kz = np.array(kz)
        out.update(max_Zend=kz.max(), mean_Zend=kz.mean(),
                   max_L_over_dt2=max(r["L"] / r["dt"] ** 2 for r in rows))
    for k in list(out):
        if isinstance(out[k], (np.floating, float)):
            out[k] = float(out[k])
    return out


# ------------------------------------------------------------------ Z-measured (A), every record
def zmeas_A():
    runs = L.records()
    out = {}
    for (tr, g, N, dt), d in sorted(runs.items()):
        if tr != "A":
            continue
        for s, r in d.items():
            e = r["K_phasefixed"] * dt ** 2
            Lz = r["out_of_Z"]
            ov = 1 - e ** 2 / 2
            kz = math.sqrt(max(0.0, 2 - 2 * ov / math.sqrt(1 - Lz ** 2))) / dt ** 2
            o = out.setdefault((g, N), {})
            # keep the finest dt per state
            er = r["K"] * dt ** 2
            kzr = math.sqrt(max(0.0, 2 - 2 * (1 - er ** 2 / 2) / math.sqrt(1 - Lz ** 2))) / dt ** 2
            if s not in o or dt < o[s]["dt"]:
                o[s] = dict(dt=dt, pf=r["K_phasefixed"], raw=r["K"], Zend=kz, Zend_raw=kzr, KL=Lz / dt ** 2)
    table = []
    for (g, N), o in sorted(out.items(), key=lambda t: (int(t[0][0]), t[0][1])):
        smax = max(o, key=lambda s: o[s]["pf"])
        zmax = max(o, key=lambda s: o[s]["Zend"])
        table.append(dict(grid=g, N=N, n_states=len(o), exhaustive=len(o) == math.comb(len(L.X.modes_of(g)), N),
                          max_pf=o[smax]["pf"], pf_state=smax, max_Zend=o[zmax]["Zend"], Zend_state=zmax,
                          Zend_of_pf_max_state=o[smax]["Zend"], KL_of_pf_max_state=o[smax]["KL"],
                          max_KL=max(v["KL"] for v in o.values()), dt_max=o[smax]["dt"],
                          ratio_Zend_over_pf=o[zmax]["Zend"] / o[smax]["pf"],
                          ratio_Zend_raw_over_raw=max(v["Zend_raw"] for v in o.values()) / max(v["raw"] for v in o.values())))
    # analysis/l3e two-state (A) runs at N = 5-8 (raw only): end-of-run Z measurement
    l3e = []
    for fn in sorted(glob.glob(os.path.join(AN, "l3e", "parts", "A_N*_dt*.json"))):
        r = json.load(open(fn))
        if "run" not in r:
            continue
        dt, e, Lz = r["dt"], r["run"]["errA_T"], r["run"]["out_of_sector_T"]
        kzr = math.sqrt(max(0.0, 2 - 2 * (1 - e ** 2 / 2) / math.sqrt(1 - Lz ** 2))) / dt ** 2
        l3e.append(dict(file=os.path.basename(fn), N=r["N"], dt=dt, K_raw=e / dt ** 2, K_raw_Zend=kzr, ratio=kzr / (e / dt ** 2)))
    # per-step projection runs
    zp = {}
    for fn in sorted(glob.glob(os.path.join(HERE, "parts", "zproj_A_*.jsonl"))):
        g, N = os.path.basename(fn).split("_")[2], int(os.path.basename(fn).split("_N")[1].split("_")[0])
        recs = [json.loads(line) for line in open(fn)]
        ref = out.get((g, N), {})
        dev = [abs(r["K_noproj"] - ref[r["state"]]["pf"]) / ref[r["state"]]["pf"] for r in recs
               if r["K_noproj"] is not None and r["state"] in ref and ref[r["state"]]["dt"] == r["dt"]]
        devz = [abs(r["K_end"] - ref[r["state"]]["Zend"]) / ref[r["state"]]["Zend"] for r in recs
                if r["K_end"] is not None and r["state"] in ref and ref[r["state"]]["dt"] == r["dt"]]
        best = max(recs, key=lambda r: r["K_step"])
        mx = table[[(t["grid"], t["N"]) for t in table].index((g, N))] if (g, N) in out else None
        pairs = [(r["K_step"], ref[r["state"]]["pf"], ref[r["state"]]["Zend"]) for r in recs if r["state"] in ref]
        zp[f"{g} N{N}"] = dict(n=len(recs), exhaustive=len(recs) == math.comb(len(L.X.modes_of(g)), N),
                              max_K_step=best["K_step"], max_state=best["state"],
                              mean_K_step=float(np.mean([r["K_step"] for r in recs])),
                              min_p_keep=min(r["p_keep"] for r in recs),
                              ratio_step_over_pf_max=best["K_step"] / mx["max_pf"] if mx else None,
                              ratio_step_over_Zend_per_state_median=float(np.median([a / c for a, b, c in pairs if c > 1e-6])) if pairs else None,
                              check_noproj_vs_l3e6_maxreldev=max(dev) if dev else None,
                              check_Kend_vs_formula_maxreldev=max(devz) if devz else None)
    return table, zp, l3e


# ------------------------------------------------------------------ re-pricing (l3cd logic)
def reprice(ratios):
    """ratios: {(tr, grid, N): {"mean": r, "haar": r, "Zend": r}} as fractions of the max-over-states
    K (pf).  At an unmeasured (grid, N) the largest ratio measured on that grid is used (on 11 modes
    if the grid has none); flagged by ratio_<kind>_measured = False."""
    R = json.load(open(os.path.join(AN, "l3cd", "l3cd.json")))
    T = json.load(open(os.path.join(AN, "l3", "l3.json")))["tables"]
    ext = {r["N"]: r for r in T["L3b"]["rows"]}
    corr = R["census_corr"]
    src = {"(A) 11": ("A", "11"), "(A) 20": ("A", "20"), "(B) 11 walk": ("B", "11"),
           "(B) 11 flagsq": ("B", "11"), "(B) 20": ("B", "20"), "(B) 28": ("B", "28")}
    rows = []
    for r in R["rows"]:
        tr, g = src[r["case"]]
        ft = {k: r[k] for k in ("single", "general", "nondiag", "zeta9")}
        ft["T"] = r["T_exact"]
        prepT = ext[r["N"]]["antisym"]["T"]
        cr = corr.get(r["case"])
        # reproduce l3cd's headline
        for m, gd in CD.MODELS:
            p = CD.price(ft, r["n_steps_Kmax"], prepT, r["eps"], m, gd, cr)["total"]
            assert abs(p / r[f"Teq_{m}_{gd}_Kmax"] - 1) < 1e-12, (r["case"], r["N"], m, gd)
        row = dict(case=r["case"], N=r["N"], eps=r["eps"], K_max=r["K_max"], n_max=r["n_steps_Kmax"],
                   Teq_CD_meas_max=r["Teq_CD_meas_Kmax"], Teq_CD_unit_max=r["Teq_CD_unit_Kmax"],
                   Teq_CR_meas_max=r["Teq_CR_meas_Kmax"], nt_sum_max=r.get("A_NT_C6cW", r)["nt_sum_Kmax"])   # C6c-W NT (as committed)
        nt_step = (r.get("A_NT_C6cW", r)["nt_sum_Kmax"] - ext[r["N"]]["antisym"]["sum"]) / r["n_steps_Kmax"]
        for kind in ("mean", "haar", "Zend"):
            gg = g if any(k[:2] == (tr, g) and kind in v for k, v in ratios.items()) else "11"
            have = sorted(N for (t_, g_, N), v in ratios.items() if (t_, g_) == (tr, gg) and kind in v)
            if not have:
                continue
            if r["N"] in have:
                Nr = r["N"]
            else:   # unmeasured N: the largest ratio measured on that grid (conservative, an assumption)
                Nr = max(have, key=lambda N: ratios[(tr, gg, N)][kind])
            rat = ratios[(tr, gg, Nr)][kind]
            K = r["K_max"] * rat
            n = math.ceil(6 * math.sqrt(K / r["eps"]))
            row.update({f"K_{kind}": K, f"ratio_{kind}": rat, f"ratio_{kind}_from": f"{tr} {gg} N={Nr}",
                        f"ratio_{kind}_measured": (gg == g and Nr == r["N"]), f"n_{kind}": n,
                        f"nt_sum_{kind}": n * nt_step + ext[r["N"]]["antisym"]["sum"]})
            for m, gd in CD.MODELS:
                row[f"Teq_{m}_{gd}_{kind}"] = CD.price(ft, n, prepT, r["eps"], m, gd, cr)["total"]
        rows.append(row)
    pick = {(r["case"], r["N"], r["eps"]): r for r in rows}
    AB = {}
    for kind in ("max", "mean", "haar"):
        AB[kind] = {N: pick[("(A) 11", N, 1e-3)][f"Teq_CD_meas_{kind}"] / pick[("(B) 11 walk", N, 1e-3)][f"Teq_CD_meas_{kind}"]
                    for N in sorted({r["N"] for r in rows}) if f"Teq_CD_meas_{kind}" in pick[("(A) 11", N, 1e-3)]}
    AB["Zend_A_vs_max_B"] = {N: pick[("(A) 11", N, 1e-3)]["Teq_CD_meas_Zend"] / pick[("(B) 11 walk", N, 1e-3)]["Teq_CD_meas_max"]
                             for N in sorted({r["N"] for r in rows})}
    return rows, AB


def main():
    sets = {**finite_sets(), **lo_sets()}
    st = {}
    say("State-averaged K (exhaustive sets; pf = phase-fixed, ratios to the max)")
    say(f"{'set':28s} {'n':>6s} {'max_pf':>8s} {'mean':>7s} {'med':>7s} {'haar':>7s} {'haarZmx':>7s} {'haarAll':>7s}"
        f" | {'mean/max':>8s} {'haar/max':>8s} | {'max_raw':>8s} {'mean/mx':>7s} {'rms/mx':>7s}")
    for k in sorted(sets, key=lambda k: (k[0], int(k[1]), k[2], k[3])):
        s = stats(sets[k])
        st[" ".join(map(str, k))] = s
        say(f"{' '.join(map(str, k)):28s} {s['n']:6d} {s['max_pf']:8.3f} {s['mean_pf']:7.3f} {s['median_pf']:7.3f} "
            f"{s['haar_pf']:7.3f} {s['haar_pf_maxZ']:7.3f} {s['haar_pf_allZ']:7.3f} | {s['mean_pf']/s['max_pf']:8.3f} "
            f"{s['haar_pf']/s['max_pf']:8.3f} | {s['max_raw']:8.3f} {s['mean_raw']/s['max_raw']:7.3f} {s['rms_raw']/s['max_raw']:7.3f}"
            + (f" | Zend max {s['max_Zend']:.3f} mean {s['mean_Zend']:.3f}" if "max_Zend" in s else ""))
    say("haar = phase-fixed Haar RMS within one Z sector (dim-weighted over sectors); haarZmx = worst sector;"
        " haarAll = one global phase over all sectors; LO-form vs exact finite-dt Haar (d -> inf), max rel dev: "
        + ", ".join(f"{k}: {v['check_haar_LOform_vs_exact_maxreldev']:.1e}" for k, v in st.items()
                    if "check_haar_LOform_vs_exact_maxreldev" in v))
    # direct Haar samples (l3e4.py haar) vs the formula
    hs = {}
    for fn in sorted(glob.glob(os.path.join(HERE, "parts", "haar_*.jsonl"))):
        _, tr, g, Ns, Zs, dts = os.path.basename(fn)[:-6].split("_")
        N, Z, dt = int(Ns[1:]), Zs[1:], float(dts[2:])
        recs = [json.loads(line) for line in open(fn)]
        k = len(recs)
        pf2 = np.array([r["K_phasefixed"] ** 2 for r in recs])
        raw2 = np.array([r["K"] ** 2 for r in recs])
        key = f"{tr} {g} {N} dt{dt}"
        sec = st.get(key, {}).get("sectors", {}).get(Z)
        hs[f"{tr} {g} N{N} Z{Z} dt{dt}"] = h = dict(
            samples=k, d=recs[0]["d"], rms_pf=math.sqrt(pf2.mean()), rms_pf_sem=pf2.std(ddof=1) / math.sqrt(k) / (2 * math.sqrt(pf2.mean())) if k > 1 else None,
            rms_raw=math.sqrt(raw2.mean()),
            formula_pf=sec["haar_pf"] if sec else None, formula_pf_lower=sec["haar_pf_lower"] if sec else None,
            formula_raw=st[key]["sectors_raw"][Z] if sec else None)
        say(f"Haar samples {tr} {g} N={N} Z=({Z}) d={h['d']} dt={dt}: {k} samples, RMS K_pf {h['rms_pf']:.3f}"
            f" (formula {h['formula_pf_lower']:.3f}..{h['formula_pf']:.3f}), RMS K_raw {h['rms_raw']:.3f} (formula {h['formula_raw']:.3f})")
    say("\nZ-measured (A), end of run (all records, finest dt per state)")
    zt, zp, l3e = zmeas_A()
    for t in zt:
        say(f"  {t['grid']:>2s} N={t['N']} {t['n_states']:5d} st {'all' if t['exhaustive'] else 'guided'}: max pf {t['max_pf']:.3f}"
            f" -> Z-measured max {t['max_Zend']:.3f} (x{t['ratio_Zend_over_pf']:.3f}); pf-max state {t['Zend_of_pf_max_state']:.3f};"
            f" max L/dt^2 {t['max_KL']:.3f}")
    say("  raw K, max Z-measured / max: " + ", ".join(f"{t['grid']} N={t['N']}: {t['ratio_Zend_raw_over_raw']:.3f}" for t in zt))
    say("  analysis/l3e two-state runs (raw): " + ", ".join(
        f"N={x['N']}{'alt' if 'alt' in x['file'] else ''} dt={x['dt']}: {x['K_raw']:.2f}->{x['K_raw_Zend']:.2f}" for x in l3e))
    say("Z projected every step (parts/zproj):")
    for k, v in zp.items():
        say(f"  {k}: {v}")
    # ratios for pricing: phase-fixed headline; (B) 11 from LO, others from finite-dt exhaustive sets
    ratios = {}
    for key, s in st.items():
        tr, g, N, src = key.split()
        N = int(N)
        if tr == "B" and g == "11" and src != "LO":
            continue
        ratios[(tr, g, N)] = dict(mean=s["mean_pf"] / s["max_pf"], haar=s["haar_pf"] / s["max_pf"])
    for t in zt:
        if t["grid"] in ("11", "20", "28"):
            ratios.setdefault(("A", t["grid"], t["N"]), {})["Zend"] = t["ratio_Zend_over_pf"]
    rows, AB = reprice(ratios)
    say("\nRe-priced totals (Clifford+D measured, T-eq to t = 6), eps = 1e-3; * = ratio measured at this (grid, N)")
    for r in rows:
        if r["eps"] != 1e-3 or r["case"] == "(B) 11 flagsq":
            continue
        line = f"  {r['case']:12s} N={r['N']:2d} K {r['K_max']:7.2f} n {r['n_max']:6d} T {r['Teq_CD_meas_max']:.2e}"
        for kind in ("mean", "haar", "Zend"):
            if f"n_{kind}" in r:
                line += (f" | {kind}{'*' if r[f'ratio_{kind}_measured'] else ' '} x{r[f'ratio_{kind}']:.3f} n {r[f'n_{kind}']:6d}"
                         f" T {r[f'Teq_CD_meas_{kind}']:.2e}")
        say(line)
    say("(A) 11 / (B) 11 walk, CD meas, eps 1e-3:")
    for k, v in AB.items():
        say(f"  {k}: " + ", ".join(f"N={N}: {x:.2f}" for N, x in v.items()))
    json.dump(dict(definitions=__doc__, stats=st, haar_samples=hs, ratios={" ".join(map(str, k)): v for k, v in ratios.items()},
                   zmeasured_end=zt, zmeasured_end_l3e_raw=l3e, zprojected_step=zp, reprice_rows=rows, A_over_B11walk_CDmeas_eps1e3=AB),
              open(os.path.join(HERE, "l3e4.json"), "w"), indent=1, default=float)
    open(os.path.join(HERE, "l3e4.out"), "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
