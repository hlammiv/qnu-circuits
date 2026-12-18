"""L3j census: the synthesized single-qutrit gates of the built FT steps, with their angles.

Cases (FT, merged with qnu.twirl.merge_1q, as the L3 census):
  B11  (B) 11 walk: C10g wrapped-label step, z3-flux, dE = 0.3, variant 'both', MBU
       branch 1; per step = multiset(2R steps) - multiset(R steps), divided by R.
  B20  (B) 20: the same on z4-flux, variant 'flag' (the C10g FT choice).
  A11  (A) 11: the C6c collective order-2 step (preset W, fused, kg, walk kinetic).
N = 3 and 4, dt = 0.1 (the census dt of L3; the dt-dependent 'rot' angles move with
dt, the 'fix' ones do not).

Per synthesized gate (kinds of qnu.twirl.census):
  diagonal (single / general): phases p, R_Z content.  R_Z^{(ij)}(t) = phase -t/2 on i,
    +t/2 on j.  Clifford+D holds every signed zeta_9 diagonal, so phases count modulo
    pi/9 (up to a global phase).  A diagonal is E . R_Z (one R_Z) iff
    p_i + p_j - 2 p_k = 0 mod pi/9 for some k; else it is two R_Z.  Angles are reduced
    to the canonical interval [0, pi/9] (t ~ t + 2 pi/9 ~ -t up to Clifford+D); a one-R_Z
    diagonal has t = 2 (p_j - p_k).  For two-R_Z diagonals the split (a, b) is not unique
    (any signed zeta_9 diagonal can be moved between the factors); we take
    R^{(01)}(a) R^{(12)}(b) with a = (4 d1 + 2 d2)/3, b = (2 d1 + 4 d2)/3, d = phase steps.
  nondiag: kept as the matrix (mod global phase); 'two-level' if one basis state is
    fixed up to phase.
Writes angles.json next to this file (angles only).

  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 timeout 3600 python3 -W ignore analysis/l3j/census.py'
"""
import collections
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
AN = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, "angles.json")
DT = 0.1
P9 = math.pi / 9
TOL = 1e-8


def load_mod(name, rel, argv=None):
    spec = importlib.util.spec_from_file_location(name, os.path.join(AN, rel))
    m = importlib.util.module_from_spec(spec)
    old = sys.argv
    sys.argv = argv or [rel]
    spec.loader.exec_module(m)
    sys.argv = old
    return m


def canon(t):
    """R_Z angle class: t ~ t + 2 pi/9 ~ -t  ->  [0, pi/9]."""
    t = t % (2 * P9)
    return min(t, 2 * P9 - t)


def near0(x, per):
    r = x % per
    return min(r, per - r) < TOL


def diag_rz(U):
    """R_Z angles (canonical) of a non-exact diagonal: list of 1 or 2 angles."""
    p = np.angle(np.diag(U))
    for k in range(3):
        i, j = [m for m in range(3) if m != k]
        if near0(p[i] + p[j] - 2 * p[k], P9):
            return [canon(2 * (p[j] - p[k]))], k
    # two R_Z: R^{(01)}(a) R^{(12)}(b): phases (-a/2, a/2 - b/2, b/2)
    d1, d2 = p[1] - p[0], p[2] - p[1]
    a, b = (4 * d1 + 2 * d2) / 3, (2 * d1 + 4 * d2) / 3
    return [canon(a), canon(b)], None


def e_cost(U):
    """Cheapest exact residual E of a one-R_Z diagonal D = E . R_Z (T, meas / unit gadgets)."""
    from qnu import resources as rs
    p = np.angle(np.diag(U))
    best = None
    for k in range(3):
        i, j = [m for m in range(3) if m != k]
        if not near0(p[i] + p[j] - 2 * p[k], P9):
            continue
        for m in range(18):
            e = np.zeros(3)
            e[j] = -math.pi * m / 9
            e[i] = p[i] + p[j] - 2 * p[k] + math.pi * m / 9
            kind = rs.classify_diag(e)["kind"]
            c = {"clifford": (0, 0), "T": (1, 1), "zeta9": (4, 7)}[kind]
            best = c if best is None or c < best else best
    return best


_CL = None


def cliffords():
    global _CL
    if _CL is None:
        from qnu import resources as rs
        _CL = [np.asarray(C) for C in rs.clifford_group_1q()]
    return _CL


def refl_count(U):
    """Fewest Householder reflections R(v) = I - 2 v v^dag with U = phase . R(v1) ... R(vk) . C,
    C a single-qutrit Clifford (Cliffords conjugate reflections into reflections, so any
    Clifford word with k reflections has this form).  k = 1: U C^dag has spectrum mu (-1, 1, 1);
    k = 2: U C^dag has an eigenvalue e with e^3 = det (det 1 and eigenvalue 1 after a phase);
    else 3.  Returns (k, params of R(v) for k = 1)."""
    best = (3, None)
    for C in cliffords():
        W = U @ C.conj().T
        ev, vec = np.linalg.eig(W)
        for i in range(3):
            j, k = [m for m in range(3) if m != i]
            if abs(ev[j] - ev[k]) < 1e-8 and abs(ev[i] + ev[j]) < 1e-8:
                v = vec[:, i] / np.linalg.norm(vec[:, i])
                return 1, refl_params(v)
        if best[0] > 2 and any(abs(x ** 3 - np.prod(ev)) < 1e-8 for x in ev):
            best = (2, None)
    return best


def refl_params(v):
    """R(v) ~ Clifford . P01 (I - t t^dag), t = (c1 e^{i th/2}, -c2, c3 e^{i eta}) (full Householder form;
    c3 = 0 is the two-level form).  Levels permuted (a Clifford) so |t3| is smallest."""
    order = np.argsort(-np.abs(v))           # largest two first
    w = v[order] * np.sqrt(2)
    w = w * np.exp(1j * (np.pi - np.angle(w[1]))) if abs(w[1]) > 1e-12 else w
    c1sq, c3sq = float(abs(w[0]) ** 2), float(abs(w[2]) ** 2)
    th = float(2 * np.angle(w[0])) if abs(w[0]) > 1e-12 else 0.0
    eta = float(np.angle(w[2])) if abs(w[2]) > 1e-12 else 0.0
    return dict(perm=[int(x) for x in order], c1sq=c1sq, c3sq=c3sq if c3sq > 1e-14 else 0.0,
                theta=th % (4 * math.pi), eta=eta)


def nd_key(U):
    i = np.unravel_index(np.argmax(np.abs(U)), U.shape)
    V = U * np.exp(-1j * np.angle(U[i]))
    return tuple(np.round(np.r_[V.real.ravel(), V.imag.ravel()], 9))


def two_level(U):
    for k in range(3):
        if abs(abs(U[k, k]) - 1) < 1e-9:
            return True
    return False


def gates(C):
    """Synthesized uncontrolled 1q gates of an (already merged) circuit: list of (kind, U, rot)."""
    from qnu import resources as rs
    out = []
    for op in C.ops:
        if op.U is None or op.U.shape != (3, 3) or op.controls:
            continue
        r = rs.classify_1q(op.U)
        if r["kind"] == "approx":
            d = np.diag(op.U)
            eq = any(abs(d[i] - d[j]) < 1e-9 for i, j in ((0, 1), (0, 2), (1, 2)))
            out.append(("single" if eq else "general", op.U, op.label.startswith("rot")))
        elif r["kind"] == "other":
            out.append(("nondiag", op.U, op.label.startswith("rot")))
    return out


def gkey(kind, U):
    if kind == "nondiag":
        return ("nondiag",) + nd_key(U)
    p = np.angle(np.diag(U))
    return (kind,) + tuple(np.round(((p - p[0] + 1e-12) % (2 * math.pi)), 9))


def summarize(per_step, R):
    """per_step: Counter key -> count over R steps, plus a key -> (kind, U, rot) map."""
    cnt, rep = per_step
    kinds = collections.Counter()
    rz_ang = collections.Counter()      # canonical angle -> uses per step
    n_rz = collections.Counter()        # kind -> R_Z per step
    one_rz = collections.Counter()
    rot = collections.Counter()
    nd_list, nd_two = [], 0
    nrefl = collections.Counter()
    diag_one_refl = collections.Counter()
    ecost = [0.0, 0.0]
    for key, c in cnt.items():
        kind, U, isrot = rep[key]
        w = c / R
        kinds[kind] += w
        rot[(kind, isrot)] += w
        if kind == "nondiag":
            nr, prm = refl_count(U)
            nd_list.append((U, w, nr, prm))
            nd_two += two_level(U) * w
            nrefl[nr] += w
            continue
        angs, k = diag_rz(U)
        if len(angs) == 2 and refl_count(U)[0] == 1:
            diag_one_refl[kind] += w
        if len(angs) == 1:
            ec = e_cost(U)
            ecost[0] += ec[0] * w
            ecost[1] += ec[1] * w
        n_rz[kind] += len(angs) * w
        if len(angs) == 1:
            one_rz[kind] += w
        for a in angs:
            rz_ang[round(a, 10)] += w
    # 'zero': exact (should not occur); 'rational': t = 2 pi k / (9 q) with q <= 12 (not exact in
    # Clifford+D, but repeated structural angles)
    rat = 0.0
    for a, w in rz_ang.items():
        x = a / (2 * P9)
        if any(abs(x * q - round(x * q)) < 1e-7 for q in range(1, 13)) and a > TOL:
            rat += w
    special = {"zero": sum(w for a, w in rz_ang.items() if a < TOL), "rational_2pi_9q": rat}
    return dict(
        per_step={k: kinds[k] for k in ("single", "general", "nondiag")},
        per_step_rot={f"{k}_{'rot' if r else 'fix'}": v for (k, r), v in rot.items()},
        distinct_gates={k: sum(1 for kk in cnt if rep[kk][0] == k) for k in ("single", "general", "nondiag")},
        rz_per_step=dict(n_rz), one_rz_diagonals_per_step=dict(one_rz),
        rz_distinct_angles=len(rz_ang), rz_special=special,
        rz_angles=sorted(rz_ang), rz_angle_uses=[rz_ang[a] for a in sorted(rz_ang)],
        nondiag_two_level_per_step=nd_two,
        nondiag_distinct=len(nd_list),
        nondiag_refl_per_step={str(k): v for k, v in sorted(nrefl.items())},
        diag_two_rz_but_one_refl_per_step=dict(diag_one_refl),
        one_rz_residual_T_per_step={"meas": ecost[0], "unit": ecost[1]},
        nondiag_mats=[[[[float(z.real), float(z.imag)] for z in row] for row in U] for U, *_ in nd_list],
        nondiag_uses=[x[1] for x in nd_list], nondiag_nrefl=[x[2] for x in nd_list],
        nondiag_refl_params=[x[3] for x in nd_list])


def multiset(gl):
    cnt, rep = collections.Counter(), {}
    for kind, U, isrot in gl:
        k = gkey(kind, U)
        cnt[k] += 1
        rep.setdefault(k, (kind, U, isrot))
    return cnt, rep


def census_B(N, g="z3-flux", var="both"):
    from qnu import grid, hamiltonians as HM, assembly_b as AB, ftmbu as FM, twirl as TW
    cg = load_mod("c10g_mod", os.path.join("c10g", "c10g.py"))
    M = [tuple(z) for z in grid.modes(*cg.GRIDS[g])]
    P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
    po = dict(cg.candidates(g, 0.3)[var], z_label="wrapped", ft_opt="mbu")
    asm = AB.build_assembly_b(M, P, N, DT, 0.3, mode="ft", W_cache=cg.CACHE, pair_design="mux2",
                              pair_opts=po)
    R = len(asm.orders)
    g1 = gates(TW.merge_1q(FM.realize(asm.circuit(R, with_prep=True), 1)))
    g2 = gates(TW.merge_1q(FM.realize(asm.circuit(2 * R, with_prep=True), 1)))
    c1, r1 = multiset(g1)
    c2, r2 = multiset(g2)
    diff = c2 - c1
    neg = c1 - c2
    rep = {**r1, **r2}
    return (diff, rep), R, sum(neg.values())


def census_A(N):
    from qnu import grid, hamiltonians as HM, twirl as TW, twirl_opt as TO, assembly as AY
    from qnu import kinetic as KN
    P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
    tw = TW.build_twirl(grid.modes(3, True))
    Wd = TO.preset_W(tw, "ft")
    n = grid.n_trits_needed(tw.modes)
    L = TW.make_layout(N, n, max(Wd.n_anc, 2 * n - 1))
    bodies = AY.point_bodies(tw, P, DT, N, "ft", 2, Wd, L, "kg")
    bodies = {k: TO.fuse_sums(v) for k, v in bodies.items()}
    C = AY._kin(tw, P, DT, L, "walk", KN.find_walk(tw.modes, n))
    for _ in range(tw.L - 1):
        C.extend(bodies["fwd"])
    C.extend(bodies["mid"])
    for _ in range(tw.L - 1):
        C.extend(bodies["bwd"])
    return multiset(gates(TW.merge_1q(C))), 1, 0


def main():
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    which = sys.argv[1:] or ["B11 3", "B11 4", "A11 3", "A11 4"]
    ref = {("B11", 3): (105, 951, 255), ("B11", 4): (210, 1868, 510),
           ("A11", 4): (2004, 932, 9464), ("B20", 4): (304, 8326, 1120)}
    for w in which:
        case, N = w.split()[0], int(w.split()[1])
        t0 = time.time()
        if case == "B20":
            ms, R, neg = census_B(N, "z4-flux", "flag")
        else:
            ms, R, neg = (census_B if case == "B11" else census_A)(N)
        s = summarize(ms, R)
        s.update(R=R, negative_diff=neg, dt=DT, s=round(time.time() - t0, 1))
        r = ref.get((case, N))
        if r:
            got = tuple(round(s["per_step"][k], 6) for k in ("single", "general", "nondiag"))
            s["matches_L3_census"] = got == r
        out[f"{case} N{N}"] = s
        json.dump(out, open(OUT, "w"))
        print(f"{case} N={N}: per step {s['per_step']}  distinct gates {s['distinct_gates']}  "
              f"R_Z/step {s['rz_per_step']} one-R_Z diag {s['one_rz_diagonals_per_step']}  "
              f"distinct R_Z angles {s['rz_distinct_angles']} special {s['rz_special']}  "
              f"nondiag distinct {s['nondiag_distinct']} two-level/step {s['nondiag_two_level_per_step']}  "
              f"refl/step {s['nondiag_refl_per_step']} diag->1refl {s['diag_two_rz_but_one_refl_per_step']} "
              f"E-cost {s['one_rz_residual_T_per_step']}  match L3 {s.get('matches_L3_census')}  ({s['s']} s)", flush=True)


if __name__ == "__main__":
    main()
