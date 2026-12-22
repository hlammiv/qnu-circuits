"""L3j: our rotations through the Clifford+D compiler, against the fitted T-cost model.

The compiler is NOT part of this repository.  Point CLIFFORD_D_DIR at a build of it
(the 'unified' tree: hrsa/phase_free and hrsa/phase_free_tl binaries, the Python
decomposer and costing modules in prescribed_best/, decomp_speed/, ...).  Scratch
files (theta lists, candidate pools) go to L3J_WORK; nothing from there is committed.

Sections (run from the qnu-circuits root):
  targets   angles.json (census.py) -> the targets: every distinct R_Z angle of (A) 11,
            a stratified sample of (B) 11 (10 per quarter of [0, pi/9], seed 0), and every
            distinct one-reflection gate of (A) 11 (two-level, phase_free_tl) and (B) 11.
  run TAG LEVEL DELTA [SET]   phase-free Householder search at LEVEL (= sde_3 = 2h) with
            Frobenius cap DELTA for target set SET (rz_A, rz_B, rz_Bsub, refl_A, refl_B),
            then exact rebuild, sde peeling and T counts (the compiler's own costing:
            T_meas = n_T3 + 4 (n_L4 + n_R), T_unit = n_T3 + 7 (n_L4 + n_R)).
            Results -> L3J_WORK/res_TAG.json (numbers only).
  merge     res_*.json -> l3j.json: per target and delta the cheapest compiled cost,
            the fit comparison, the generic step model, and the revised totals.

R_Z rows report two protocols:
  paper   best-error approximant at the lowest level reaching delta, cheapest of its 324
          phase copies D V D^dag (what the fits 4.5 + 6.36 L / 6.4 + 9.70 L, L = log3(1/eps),
          are fitted to, against the achieved eps);
  pool    cheapest over the first NDEC candidates (by error) with eps <= delta at that
          level, as-is, and the cheapest phase copy of the cheapest as-is candidate.
Reflections (non-diagonal gates) are counted as found, without copies (copies change
the target), against the as-found fit 13.6 + 6.37 L / 22.5 + 9.70 L.

  CLIFFORD_D_DIR=... L3J_WORK=... python3 analysis/l3j/l3j.py targets
  CLIFFORD_D_DIR=... L3J_WORK=... OMP_NUM_THREADS=4 nice -n 10 python3 analysis/l3j/l3j.py run d4_A 6 1e-4 rz_A
  python3 analysis/l3j/l3j.py merge
"""
import glob
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "l3j.json")
ANG = os.path.join(HERE, "angles.json")
NDEC = int(os.environ.get("L3J_NDEC", "150"))
MAXS = 1000
FIT = {"rz_meas": (4.5, 6.36), "rz_unit": (6.4, 9.70), "refl_meas": (13.6, 6.37), "refl_unit": (22.5, 9.70)}


def L3(e):
    return math.log(1 / e, 3)


def fit(kind, e):
    a, b = FIT[kind]
    return a + b * L3(e)


# ============================================================================ targets
def fit_reflections(U, k, rng, tries=200):
    """U = phase . R(v_1) ... R(v_k) (R(v) = I - 2 v v^dag), least squares; returns unit v's."""
    from scipy.optimize import least_squares

    def vec(x):
        return np.array([np.cos(x[0]), np.sin(x[0]) * np.cos(x[1]) * np.exp(1j * x[2]),
                         np.sin(x[0]) * np.sin(x[1]) * np.exp(1j * x[3])])

    def prod(x):
        W = np.eye(3, dtype=complex)
        for j in range(k):
            v = vec(x[4 * j:4 * j + 4])
            W = W @ (np.eye(3) - 2 * np.outer(v, v.conj()))
        return W

    def res(x):
        W = prod(x)
        ph = np.vdot(W, U)
        r = U - ph / abs(ph) * W
        return np.r_[r.real.ravel(), r.imag.ravel()]
    for _ in range(tries):
        x = least_squares(res, rng.uniform(0, 2 * np.pi, 4 * k), xtol=1e-15, ftol=1e-15, gtol=1e-15).x
        if np.linalg.norm(res(x)) < 1e-11:
            return [vec(x[4 * j:4 * j + 4]) for j in range(k)], float(np.linalg.norm(res(x)))
    raise RuntimeError("no fit")


def multi_targets(A):
    """Reflection targets of the 2- and 3-reflection non-diagonal gates (sample) and of the
    Turro et al. pair gate G(0.37): U C^dag = phase . R(v_1) ... R(v_k), C a Clifford."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("l3j_census", os.path.join(HERE, "census.py"))
    cen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cen)
    sys.path.insert(0, os.path.join(HERE, "..", ".."))
    from qnu import flavor as FL
    rng = np.random.default_rng(1)
    take = {("B11 N4", 2): 4, ("B11 N4", 3): 2, ("A11 N4", 2): 9, ("A11 N4", 3): 9,
            ("B20 N4", 2): 2, ("B20 N4", 3): 2}
    gates = []
    for (case, k), m in take.items():
        s = A[case]
        idx = [j for j, n in enumerate(s["nondiag_nrefl"]) if n == k]
        idx = sorted(idx, key=lambda j: -s["nondiag_uses"][j])[:m]
        for j in idx:
            U = np.array([[complex(*z) for z in r] for r in s["nondiag_mats"][j]])
            gates.append((f"{case} nd{j}", k, U, s["nondiag_uses"][j]))
    gates.append(("Turro G(0.37)", 3, FL.g_gate(0.37), None))
    out = []
    for name, k, U, uses in gates:
        C = np.eye(3)
        if k == 2:
            for Cc in cen.cliffords():
                W = U @ Cc.conj().T
                ev = np.linalg.eigvals(W)
                if any(abs(x ** 3 - np.prod(ev)) < 1e-8 for x in ev):
                    C = Cc
                    break
        assert cen.refl_count(U)[0] == k, name
        vs, err = fit_reflections(U @ C.conj().T, k, rng)
        for j, v in enumerate(vs):
            p = cen.refl_params(v)
            th = p["theta"] % (4 * np.pi)
            p.update(gate=name, k=k, j=j, uses=uses, fit_residual=err, theta=th,
                     eta=0.0 if abs(p["eta"]) < 1e-12 else p["eta"])
            out.append(p)
    return out


def sec_targets():
    A = json.load(open(ANG))
    rng = np.random.default_rng(0)
    t = {}
    t["rz_A"] = sorted(set(A["A11 N4"]["rz_angles"]) | set(A["A11 N3"]["rz_angles"]))
    b = np.array(sorted(set(A["B11 N4"]["rz_angles"])))
    q = np.pi / 9 / 4
    pick = []
    for k in range(4):
        pool = b[(b >= k * q) & (b < (k + 1) * q + (1e-12 if k == 3 else 0))]
        pick += list(rng.choice(pool, size=min(10, len(pool)), replace=False))
    t["rz_B"] = sorted(float(x) for x in pick)
    t["rz_Bsub"] = t["rz_B"][::4] + t["rz_A"][::3]          # 10 + 12 for the hard level
    for case, key in (("A11 N4", "refl_A"), ("B11 N4", "refl_B")):
        s = A[case]
        seen = {}
        for p, n, w in zip(s["nondiag_refl_params"], s["nondiag_nrefl"], s["nondiag_uses"]):
            if n != 1:
                continue
            k = (round(p["c1sq"], 9), round(p["c3sq"], 9), round(p["theta"] % (4 * np.pi), 9), round(p["eta"], 9))
            seen.setdefault(k, dict(p, uses=0))["uses"] += w
        t[key] = list(seen.values())
    t["refl_multi"] = multi_targets(A)
    a, b = t["rz_A"], t["rz_B"]
    def generic(x):
        r = x / (2 * np.pi / 9)
        return not any(abs(r * q - round(r * q)) < 1e-7 for q in range(1, 13))
    t["rz_pilot"] = [min((x for x in a if generic(x)), key=lambda x: abs(x - np.median(a))),
                     min((x for x in b if generic(x)), key=lambda x: abs(x - np.median(b)))]
    t["refl_pilot"] = [max(t["refl_A"], key=lambda p: p["uses"])]
    for key in ("refl_A", "refl_B", "refl_multi", "refl_pilot"):
        for p in t[key]:
            th = p["theta"] % (4 * np.pi)
            m = round(th / np.pi)
            p["theta"] = float((m % 4) * np.pi) if abs(th - m * np.pi) < 1e-9 else float(th)
            if abs(p["eta"]) < 1e-12:
                p["eta"] = 0.0
    R = json.load(open(OUT)) if os.path.exists(OUT) else {}
    R["targets"] = t
    json.dump(R, open(OUT, "w"), indent=1)
    print({k: len(v) for k, v in t.items()})


# ============================================================================ run
def cdir():
    d = os.environ.get("CLIFFORD_D_DIR")
    if not d:
        sys.exit("set CLIFFORD_D_DIR to the Clifford+D compiler build (unified tree)")
    return os.path.abspath(d)


def work():
    d = os.environ.get("L3J_WORK")
    if not d:
        sys.exit("set L3J_WORK to a scratch directory")
    os.makedirs(d, exist_ok=True)
    return os.path.abspath(d)


def _analyze(item):
    """One target's pool: rebuild, decompose, cost.  item = (path, is_rz)."""
    path, is_rz, delta = item
    import analyze_pools as ap
    import fast_decompose
    fast_decompose.install()
    from variant_search import variant_groups, variant_list
    from ingest_decompose import build_ring
    t0 = time.time()
    cands = [json.loads(l) for l in open(path)]
    cands = [c for c in cands if c["eps"] <= delta * (1 + 1e-9)]
    if not cands:
        return dict(n_pool=0)
    for i, c in enumerate(cands):
        c["_idx"] = i
    cands.sort(key=lambda c: (c["eps"], c["_idx"]))
    th = cands[0]["theta"]
    rows, nbad = [], 0
    for c in cands[:NDEC]:
        V, e = ap.rebuild(c, th)
        if V is None:
            nbad += 1
            continue
        if e > delta:
            continue
        k = ap.costs(V)
        if k:
            rows.append((float(e), c["_idx"], k, V))
    if not rows:
        return dict(n_pool=len(cands), n_rebuild_bad=nbad, n_dec=0)
    rows.sort(key=lambda r: r[:2])
    e0, _, k0, V0 = rows[0]
    rec = dict(n_pool=len(cands), n_dec=len(rows), n_rebuild_bad=nbad, level=2 * cands[0]["f"],
               best_eps=e0, best=dict((m, k0[m]) for m in ("N_D", "n_T3", "n_L4", "n_R", "T_meas", "T_unit")))
    for m in ("T_meas", "T_unit"):
        r = min(rows, key=lambda r: (r[2][m], r[0]))
        rec[f"pool_{m}"] = r[2][m]
        rec[f"pool_{m}_eps"] = r[0]
    if is_rz:
        def copies(V):
            g = [list(map(int, V[i][j].num.coefs)) for i in range(3) for j in range(3)]
            f = V[0][0].denom_pow3
            best = {}
            for d, _t in variant_list("conj"):
                k = ap.costs(build_ring(variant_groups(g, d, False), f))
                if k:
                    for m in ("T_meas", "T_unit"):
                        best[m] = min(best.get(m, 1e9), k[m])
            return best
        cb = copies(V0)
        rec.update(paper_T_meas=min(cb["T_meas"], k0["T_meas"]), paper_T_unit=min(cb["T_unit"], k0["T_unit"]))
        for m in ("T_meas", "T_unit"):
            r = min(rows, key=lambda r: (r[2][m], r[0]))
            c2 = copies(r[3]) if r is not rows[0] else cb
            rec[f"pool_{m}_copy"] = min(c2[m], r[2][m], rec[f"paper_{m}"])
    rec["s_analyze"] = round(time.time() - t0, 1)
    return rec


def sec_run(tag, level, delta, tset):
    level, delta = int(level), float(delta)
    U = cdir()
    W = work()
    sys.path[:0] = [os.path.join(U, "prescribed_best"), os.path.join(U, "twolevel")]
    import candpool
    T = json.load(open(OUT))["targets"][tset]
    f = level // 2
    eps_arg = "%.6g" % (delta * 2 ** 0.5 * 1.0005)
    procs = int(os.environ.get("OMP_NUM_THREADS", "2"))
    P01 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=complex)
    # groups of targets sharing one binary call (one env per reflection modulus)
    if tset.startswith("rz"):
        gs = int(os.environ.get("L3J_GROUP", "8"))
        allt = [(i, th) for i, th in enumerate(T)]
        groups = [("phase_free", {}, allt[j:j + gs]) for j in range(0, len(allt), gs)]
    else:
        groups = []
        for i, p in enumerate(T):
            if p["c3sq"] < 1e-6:   # two-level up to least-squares noise in the fitted factor
                groups.append(("phase_free_tl", {"PF_C1SQ": repr(p["c1sq"])}, [(i, p["theta"])]))
            else:
                groups.append(("phase_free_full", {"PF_C1SQ": repr(p["c1sq"]), "PF_C3SQ": repr(p["c3sq"])},
                               [(i, (p["theta"], p["eta"]))]))
    out = {}
    resf = os.path.join(W, f"res_{tag}.json")
    if os.path.exists(resf):
        out = json.load(open(resf))
    from multiprocessing import Pool
    sh = os.environ.get("L3J_SHARD")  # "k/n/start": groups >= start with gi % n == k; shard 0 also owns gi < start
    sk, sn, s0 = map(int, sh.split("/")) if sh else (0, 1, 0)
    for gi, (binary, env, items) in enumerate(groups):
        if (gi < s0 and sk != 0) or (gi >= s0 and gi % sn != sk):
            continue
        if all(str(i) in out for i, _ in items):
            continue
        d = os.path.join(W, f"pf_{tag}_{gi}")
        subprocess.run(["rm", "-rf", d])
        os.makedirs(d)
        tf = os.path.join(W, f"targets_{tag}_{gi}.txt")
        with open(tf, "w") as fh:
            for _, th in items:
                fh.write((" ".join(repr(x) for x in th) if isinstance(th, tuple) else repr(th)) + "\n")
        e = dict(os.environ, **env)
        t0 = time.time()
        r = subprocess.run([os.path.join(U, "hrsa", binary), tf, eps_arg, str(f), str(MAXS), d, repr(delta)]
                           + ([os.environ["L3J_CHUNK"]] if os.environ.get("L3J_CHUNK") else []),
                           env=e, capture_output=True, text=True)
        wall = time.time() - t0
        if r.returncode:
            msg = (r.stdout[-500:] + r.stderr[-500:]).strip()
            print(f"[{tag}] group {gi} {binary} FAILED: {msg}", flush=True)
            for i, _ in items:
                out[str(i)] = dict(failed=msg, target=_, level_searched=level, delta=delta)
            json.dump(out, open(resf, "w"))
            continue
        os.environ.update(env)
        if binary == "phase_free_tl":
            import tl_target
            tgt = lambda th: tl_target.target(th)          # noqa: E731
        elif binary == "phase_free_full":
            sys.path.insert(0, os.path.join(U, "twolevel", "full"))
            import full_target
            tgt = lambda th: full_target.target(*th)       # noqa: E731
        else:
            tgt = lambda th: np.diag([np.exp(-0.5j * th), np.exp(0.5j * th), 1])  # noqa: E731
        import analyze_pools as ap
        import exact_check as ec
        if binary == "phase_free_tl":
            ap.TARGET = lambda c, th: ec.target_tl(th)                         # noqa: E731
        elif binary == "phase_free_full":
            ap.TARGET = lambda c, th: ec.target_full(th, c["eta"])             # noqa: E731
        paths = []
        for j, (i, th) in enumerate(items):
            p = os.path.join(d, f"pool_{j:04d}.jsonl")
            Tm = tgt(th)
            with open(p, "w") as fo:
                for c in candpool.parse(open(os.path.join(d, f"t{j:04d}.txt")).read()):
                    u = np.array(c["x"])
                    eps = float(np.linalg.norm(P01 @ (np.eye(3) - np.outer(u, u.conj())) - Tm))
                    rec = dict(theta=th[0] if isinstance(th, tuple) else th, f=c["f"], nums=c["nums"],
                               exps=c["exps"], D=0, eps=eps)
                    if isinstance(th, tuple):
                        rec["eta"] = th[1]
                    fo.write(json.dumps(rec) + "\n")
            paths.append((p, tset.startswith("rz"), delta))
        with Pool(procs) as pool:
            recs = pool.map(_analyze, paths, chunksize=1)
        for (i, th), rec in zip(items, recs):
            rec.update(target=th, level_searched=level, delta=delta, s_search_group=round(wall, 1),
                       n_group=len(items), threads=procs)
            out[str(i)] = rec
        json.dump(out, open(resf, "w"), indent=1)
        print(f"[{tag}] group {gi} {binary} {env} n={len(items)} search {wall:.0f}s "
              f"found {sum(1 for r in recs if r.get('n_dec'))}/{len(items)}", flush=True)
    json.dump(dict(out, _meta=dict(tag=tag, level=level, delta=delta, set=tset)), open(resf, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "targets":
        sec_targets()
    elif a[0] == "run":
        sec_run(*a[1:5])
    elif a[0] == "merge":
        import l3j_merge
        l3j_merge.main()
