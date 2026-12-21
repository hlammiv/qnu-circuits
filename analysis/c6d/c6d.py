"""C6d: cheaper collective-step groups for treatment (A).

Two ideas from the notes' todo, costed and checked:
  (1) a power-of-3 twirl: the twirl group Z_9 x Z_9 (81 points on 11 modes, against the
      lattice-optimal cyclic Z_28) makes every T_k a product of single-trit phases in units
      of 2 pi / 9, i.e. exact Clifford + T (qnu.twirl.build_twirl(product=(9, 9)), opt-in);
  (2) larger-rank commuting groups: fewer, bigger product-diagonal groups per step
      (operator-Schmidt-rank bound, merging twirl points, and the cost of a rank-r basis change).

Sections (run from the qnu-circuits root; one json per job in parts/):
  labels                 per grid: cyclic L, the smallest power-of-3 twirl and its exponent
  census  --tw= --N= --modes=
                         per-step census (order 2, kg, C6c preset W, SUM fusion, walk kinetic,
                         dt = 0.1, merge_1q), as analysis/c6c/costs.py step_census; the product
                         twirl adds the outer generator after every 9th point (qnu.assembly)
  verify  --tw= --N= --modes=
                         assembled order-2 circuit (antisymmetrizer, frames, kinetic, 2 steps at
                         dt = 0.2) vs the classical collective product of the same twirl
  trotter --tw= --N= --dt= --states=all|top<k>|file
                         K = err(6)/dt^2 per all-e Slater state (analysis/l3e6 (A) definition:
                         lean Fock collective product, raw and phase-fixed, weight outside the
                         Z sector added in quadrature)
  rank                   operator Schmidt rank of G, the point-merging overlap, rank-r W costs
  fit                    laws a N + b C(N,2), Trotter ratios, totals (L3cd pricing); c6d.json
tw: 'cyc' = default cyclic twirl (L = 28 on 11 modes), 'p99' = Z_9 x Z_9 (L = 81).
"""
import importlib.util
import itertools
import json
import math
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
AN = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
PARTS = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "c6d.json")
KEYS = ["sum", "depth2", "T", "t_depth", "zeta9", "single", "general", "nondiag", "units_ii",
        "rot", "fix"]
GRIDS = {f"z{z}-{'flux' if fl else 'full'}": (z, fl) for z in (2, 3, 4, 5) for fl in (True, False)}
G11 = (3, True)
TWS = {"cyc": None, "p99": (9, 9)}
# cyclic (lattice-optimal) L of the larger grids, from analysis/c10f (min_lattice_index is run
# here for the grids up to 30 modes)
L_C10F = {"z2-flux": 6, "z3-flux": 28, "z4-flux": 66, "z5-flux": 125, "z2-full": 35, "z3-full": 105,
          "z4-full": 183, "z5-full": 323}

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def load_mod(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(AN, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def put(name, obj):
    os.makedirs(PARTS, exist_ok=True)
    with open(os.path.join(PARTS, name), "w") as f:
        json.dump(obj, f, indent=1, default=float)


def C2(N):
    return N * (N - 1) // 2


def twirl(name, modes=None):
    from qnu import grid, twirl as TW
    modes = grid.modes(*G11) if modes is None else modes
    return TW.build_twirl(modes, product=TWS[name])


# ------------------------------------------------------------------ labels
def labels_section():
    """Cyclic L (smallest sublattice index) and power-of-3 twirls on every c10f grid."""
    from qnu import grid, twirl as TW
    out = {}
    for g, spec in GRIDS.items():
        M = grid.modes(*spec)
        t0 = time.time()
        _, labs = TW.nonnull_labels(M)
        L = TW.min_lattice_index(M)[0] if len(M) <= 30 else L_C10F[g]
        D = np.array(sorted({tuple(x - y) for x in labs for y in labs if tuple(x - y) != (0, 0)}))
        # every HNF sublattice [[a, b], [0, d]] of index 3^m that avoids all differences of
        # non-null Z: quotient Z_d1 x Z_d2 (d1 | d2), exponent d2; up to index 3^6 (exponent <= 9 needs
        # index <= 81)
        best = {}
        for m in range(1, 7):
            idx = 3 ** m
            if idx < len(labs):
                continue
            for a in (3 ** i for i in range(m + 1)):
                d = idx // a
                m0 = D[:, 0] % a == 0
                q = D[:, 0] // a
                for b in range(d):
                    if np.any(m0 & ((D[:, 1] - b * q) % d == 0)):
                        continue
                    d1 = math.gcd(math.gcd(a, b), d)
                    best.setdefault(idx, set()).add((d1, idx // d1))
            if best and idx >= 81:
                break
        p3 = min(best) if best else None
        exact = sorted(idx for idx, s in best.items() if any(e <= 9 for _, e in s))
        r = dict(M=len(M), n_nonnull=len(labs), L_cyclic=int(L), smallest_pow3_index=p3,
                 pow3_quotients={str(k): sorted([list(x) for x in v]) for k, v in sorted(best.items())},
                 exact_index=(exact[0] if exact else None),
                 exact_quotient=(min((x for x in best[exact[0]] if x[1] <= 9), key=lambda x: x[1])
                                 if exact else None),
                 ratio_points=((exact[0] / L) if exact else None),
                 max_abs_Z=[int(np.abs(labs[:, 0]).max()), int(np.abs(labs[:, 1]).max())],
                 s=round(time.time() - t0, 1))
        if exact:          # the label itself (exhaustive search over the product group)
            d1, e = r["exact_quotient"]
            a1, a2 = TW.find_label_product(M, d1, e)
            tw = TW.build_twirl(M, product=(d1, e))
            rc = TW.check_reconstruction(tw) if len(M) <= 30 else {}
            r.update(label=[a1.tolist(), a2.tolist()], L_product=tw.L,
                     recon_err_G=rc.get("max_err_G"))
        out[g] = r
        log(f"[labels] {g}: {r}")
    put("labels.json", out)


# ------------------------------------------------------------------ census
def step_circuit(tw, N, mode, dt=0.1):
    """K(dt) + body of one order-2 step, built as qnu.assembly.build_assembly does (same
    bodies, fusion, outer-generator layers) but without the N <= 3 state preparation."""
    from qnu import grid, twirl as TW, twirl_opt as TO, assembly as AY, kinetic as KN
    from qnu import hamiltonians as HM
    from qnu.qutrit_sim import Circuit
    P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
    Wd = TO.preset_W(tw, mode)
    n = grid.n_trits_needed(tw.modes)
    L = TW.make_layout(N, n, max(Wd.n_anc, 2 * n - 1))
    bodies = AY.point_bodies(tw, P, dt, N, mode, 2, Wd, L, "kg")
    bodies = {k: TO.fuse_sums(v) for k, v in bodies.items()}
    if tw.a_out is not None:
        bodies["Tout^dag"] = TW.T_layer_outer(tw, L, -1)
        bodies["Tout"] = TW.T_layer_outer(tw, L, +1)
    kin = AY._kin(tw, P, dt, L, "walk", KN.find_walk(tw.modes, n))
    asm = AY.Assembly(tw, P, N, mode, 2, dt, L, Wd, None, None, None, None, kin, None, bodies,
                      "walk", {"points_per_step": 2 * tw.L - 1})
    return Circuit(L.k).extend(kin).extend(asm.body()), asm


def census_section():
    from qnu import twirl as TW
    for name in opts.get("tw", "cyc,p99").split(","):
        tw = twirl(name)
        for mode in opts.get("modes", "nt,ft").split(","):
            for N in map(int, opts.get("N", "2,3,4").split(",")):
                t0 = time.time()
                C, asm = step_circuit(tw, N, mode)
                c = TW.census(TW.merge_1q(C))
                r = dict({k: int(c[k]) for k in KEYS}, qutrits=int(asm.k), L=tw.L,
                         points=asm.info["points_per_step"], s=round(time.time() - t0, 1),
                         rss_gb=round(rss_gb(), 2))
                put(f"census_{name}_{mode}_N{N}.json", r)
                log(f"[census] {name} {mode} N={N}: {r}")


# ------------------------------------------------------------------ verify
def verify_section():
    from qnu import twirl_opt as TO, hamiltonians as HM, assembly as AY, evolution as EV
    P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
    dt = 0.2
    for name in opts.get("tw", "p99").split(","):
        tw = twirl(name)
        M = tw.modes
        m = len(M)
        for mode in opts.get("modes", "nt").split(","):
            Wd = TO.preset_W(tw, mode)
            for N in map(int, opts.get("N", "2").split(",")):
                t0 = time.time()
                asm = AY.build_assembly(M, P, N, dt, order=2, mode=mode, tw=tw, Wd=Wd, fuse=True)
                orbs = [tuple(range(N)), tuple(sorted([0, m + 5] + list(range(1, N - 1)))),
                        tuple(sorted([3, 2 * m + 7] + list(range(4, 4 + N - 2))))]
                res = AY.run_evolution(asm, 2, rows0=AY.sorted_rows(asm, orbs))
                psi0 = np.stack([AY.slater_state(o, 3 * m) for o in orbs], 1)
                errs, leaks, anti = {}, {}, {}
                for j in (1, 2):
                    ref = EV.trotter_evolve_collective(M, P, N, psi0, dt * j, j, 2, twirl=tw)
                    out = res["states"][j]
                    errs[j] = float(np.abs(out - ref).max())
                    leaks[j] = float(np.max(res["leak"][j]))
                    anti[j] = float(np.abs(out - EV.apply_antisymmetrizer(out, 3 * m, N)).max())
                r = dict(tw=name, L=tw.L, mode=mode, N=N, dt=dt, orbitals=[list(o) for o in orbs],
                         max_err=errs, register_leak=leaks, max_dev_antisym=anti,
                         prep_leak=float(np.max(res["prep_leak"])), qutrits=int(asm.k),
                         s=round(time.time() - t0, 1), rss_gb=round(rss_gb(), 2))
                put(f"verify_{name}_{mode}_N{N}.json", r)
                log(f"[verify] {r}")
                assert max(errs.values()) < 1e-10 and max(leaks.values()) < 1e-12, r


# ------------------------------------------------------------------ trotter
def trotter_section():
    """(A) K per state, as analysis/l3e6 surv (A): lean Fock collective, t = 6, order 2."""
    import fcntl
    import scipy.sparse.linalg as spla
    L6 = load_mod("l3e6_mod", "l3e6/l3e6.py")
    from qnu import evolution as EV
    name = opts.get("tw", "p99")
    N = int(opts["N"])
    dt = float(opts.get("dt", "0.2"))
    g = "11"
    modes = L6.modes_of(g)
    zi = {z: i for i, z in enumerate(modes)}
    sel = opts.get("states", "all")
    if sel == "all":
        states = L6.all_states(g, N)
    elif sel.startswith("top"):            # the top-k states of the l3e6 cyclic run (phase-fixed K)
        k = int(sel[3:])
        rows = [json.loads(x) for x in open(os.path.join(AN, "l3e6", "parts", f"surv_A_11_N{N}_dt0.2.jsonl"))]
        rows.sort(key=lambda r: -r["K_phasefixed"])
        keep = {r["state"] for r in rows[:k]}
        rows.sort(key=lambda r: -r["K"])
        keep |= {r["state"] for r in rows[:k]}
        states = [L6.parse(s) for s in sorted(keep)]
    else:
        states = [L6.parse(s) for s in sel.split("|")]
    part, parts = int(opts.get("part", 0)), int(opts.get("parts", 1))
    fn = os.path.join(PARTS, f"trot_{name}_N{N}_dt{dt}.jsonl")
    os.makedirs(PARTS, exist_ok=True)
    done = set()
    if os.path.exists(fn):
        done = {json.loads(x)["state"] for x in open(fn)}
    todo = [zs for i, zs in enumerate(states) if i % parts == part and L6.fmt(sorted(zs)) not in done]
    log(f"trotter {name} N={N} dt={dt}: {len(todo)} states")
    if not todo:
        return
    tw = twirl(name, modes)
    C = EV._Collective(modes, L6.P, 2, tw, dE_tol=None)
    F = L6.L3E.LeanFockCollective(C, list(range(3 * tw.L)), N)
    T = L6.T
    n = int(round(T / dt))
    todo.sort(key=lambda zs: (sum(z[0] for z in zs), sum(z[1] for z in zs)))
    cur = None
    for zs in todo:
        zs = sorted(zs)
        Z = (sum(z[0] for z in zs), sum(z[1] for z in zs))
        t0 = time.time()
        if cur is None or cur[0] != Z:
            S = L6.NB.sector_basis(modes, N, Z)
            H, _ = L6.NB.sector_H(modes, L6.P, N, Z, dE_tol=None, sector=S, max_bytes=2 ** 31)
            cur = (Z, S, H.tocsc(), F.FS.index_occ(S.occ))
        _, S, H, idx = cur
        v0 = S.basis_state(sorted(zi[z] for z in zs))
        vt = spla.expm_multiply(-1j * T * H, v0)
        x = np.zeros(F.FS.dim, complex)
        x[idx] = v0
        v = F.run(x, T, n, 2)
        f = v[idx]
        outZ2 = max(0.0, np.linalg.norm(v) ** 2 - np.linalg.norm(f) ** 2)
        raw, pf, ph = L6.errs(f, vt, outZ2)
        rec = dict(state=L6.fmt(zs), tw=name, L=tw.L, N=N, dt=dt, K=raw / dt ** 2,
                   K_phasefixed=pf / dt ** 2, out_of_Z=math.sqrt(outZ2), seconds=time.time() - t0)
        with open(fn, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            fh.write(json.dumps(rec) + "\n")
        log(f"{name} N={N} {rec['state']}: K {rec['K']:.4f} pf {rec['K_phasefixed']:.4f} ({rec['seconds']:.0f} s)")


# ------------------------------------------------------------------ rank
def rank_section():
    """(2) larger-rank groups: bounds and costs."""
    from qnu import grid, twirl as TW, stateprep as SP, resources as RS
    from qnu.qutrit_sim import Circuit
    out = {}
    # (a) operator Schmidt rank of G across the particle cut; every product-diagonal group
    #     sum_ab phi_ab |v_a><v_a| (x) |v_b><v_b| with r special columns has Schmidt rank <= r,
    #     and all groups sharing one r-dim frame space (cheap flag rotations, as the 3 groups of
    #     a twirl point) have Schmidt rank <= r^2 together.
    for g in ("z2-flux", "z3-flux", "z4-flux", "z3-full"):
        M = grid.modes(*GRIDS[g])
        m = len(M)
        G = TW.mom_G(M, allow_large=True)
        R = G.reshape(m, m, m, m).transpose(0, 2, 1, 3).reshape(m * m, m * m)
        sv = np.linalg.svd(R, compute_uv=False)
        sr = int(np.sum(sv > 1e-10 * sv[0]))
        tw = TW.build_twirl(M)
        out[g] = dict(M=m, schmidt_rank_G=sr, rank_G=int(np.linalg.matrix_rank(G, 1e-10)),
                      L_cyclic=tw.L, groups_cyclic=3 * tw.L,
                      bound_frames_rank2=math.ceil(sr / 4), bound_groups_rank2=math.ceil(sr / 2),
                      bound_groups_fullrank=math.ceil(sr / m), bound_frames_fullrank=math.ceil(sr / m ** 2))
        log(f"[rank] SR {g}: {out[g]}")
    # (b) merging two twirl points into one rank-4 frame with the same 3 group types needs
    #     V_k orthogonal to V_k' = T_delta V_k: all of sum_p x_p y_p chi(p) = 0 for x, y in
    #     {chat, shat}.  Minimum over every character chi(p) = exp(i theta . p) (a fine grid of
    #     the torus, which contains every twirl character) of the largest overlap.
    mer = {}
    for g in ("z3-flux", "z3-full"):
        M = np.array(grid.modes(*GRIDS[g]), dtype=float)
        tw = TW.build_twirl([tuple(map(int, z)) for z in M])
        ch, sh = tw.chat, tw.shat
        th = np.linspace(-np.pi, np.pi, 721)
        tx, ty = np.meshgrid(th, th, indexing="ij")
        best = (9.0, None)
        for i in range(len(th)):
            chi = np.exp(1j * (np.outer(tx[i], M[:, 0]) + np.outer(ty[i], M[:, 1])))   # (721, M)
            ov = np.stack([np.abs(chi @ (ch * ch)), np.abs(chi @ (sh * sh)), np.abs(chi @ (ch * sh))], 1)
            mx = ov.max(1)
            j = int(np.argmin(mx))
            if mx[j] < best[0]:
                best = (float(mx[j]), [float(tx[i, j]), float(ty[i, j])])
        # the twirl characters themselves (delta = 1 .. L-1)
        kmin = min(max(abs(np.sum(x * y * tw.T(d))) for x, y in ((ch, ch), (sh, sh), (ch, sh)))
                   for d in range(1, tw.L))
        mer[g] = dict(min_over_torus_of_max_overlap=best[0], theta=best[1],
                      min_over_twirl_chars=float(kmin))
        log(f"[rank] merge {g}: {mer[g]}")
    out["merge_points"] = mer
    # (c) cost of a rank-r basis change on the 11-mode register (generic Givens synthesis,
    #     qnu.twirl.synth_isometry): r random orthonormal complex columns on the physical codes,
    #     start codes = the codes of r modes; and the C6 two-column W (generic, no reflection)
    M = grid.modes(*G11)
    n = grid.n_trits_needed(M)
    nq = 2 * n
    codes = [SP.z1_code(z, n) for z in M]
    dim = 3 ** nq
    rng = np.random.default_rng(7)
    rows = []
    for r in (2, 3, 4, 6, 8, 11):
        for mode in ("nt", "ft"):
            for seed in range(2):
                A = rng.normal(size=(len(M), r)) + 1j * rng.normal(size=(len(M), r))
                Q, _ = np.linalg.qr(A)
                cols = []
                for j in range(r):
                    v = np.zeros(dim, complex)
                    for z, c in zip(range(len(M)), codes):
                        v[TW._code_index(c)] = Q[z, j]
                    cols.append((codes[j], v))
                t0 = time.time()
                steps, alpha = TW.synth_isometry(cols, nq, mode)
                m_max = max([len(s.ctrls) for s in steps] + [0])
                n_anc = m_max if mode == "ft" else max(m_max - 2, 0)
                Wd = TW.WData(steps, codes[0], codes[1], 0, tuple(alpha[:2]), n_anc, {})
                C = TW.W_circuit(Wd, list(range(nq)), list(range(nq, nq + n_anc)), nq + n_anc, mode)
                c = TW.census(TW.merge_1q(C))
                # exactness of the synthesized W on its r columns
                err = 0.0
                for j, (c0, v) in enumerate(cols):
                    rr, aa, _ = SP.sim_sparse(C, np.array([list(c0) + [0] * n_anc]), np.ones(1), np.zeros(1, int))
                    got = np.zeros(dim, complex)
                    for row, amp in zip(rr, aa):
                        assert not np.any(row[nq:])
                        got[TW._code_index(row[:nq])] += amp
                    err = max(err, float(np.abs(got - np.exp(1j * alpha[j]) * v).max()))
                row = dict(r=r, mode=mode, seed=seed, steps=len(steps), sum=int(c["sum"]), T=int(c["T"]),
                           nondiag=int(c["nondiag"]), single=int(c["single"]), general=int(c["general"]),
                           zeta9=int(c["zeta9"]), units_ii=int(c["units_ii"]), err=err,
                           s=round(time.time() - t0, 1))
                rows.append(row)
                log(f"[rank] W r={r}: {row}")
    # reference: the C6 two-column W (generic synthesis) and the C6c preset W
    from qnu import twirl_opt as TO
    tw = TW.build_twirl(M)
    ref = {}
    for mode in ("nt", "ft"):
        for nm, Wd in (("C6 generic", TW.build_W(tw, mode, reflect=False)), ("C6c preset", TO.preset_W(tw, mode))):
            C = TW.W_circuit(Wd, list(range(nq)), list(range(nq, nq + Wd.n_anc)), nq + Wd.n_anc, mode)
            c = TW.census(TW.merge_1q(C))
            ref[f"{nm} {mode}"] = {k: int(c[k]) for k in ("sum", "T", "nondiag", "single", "general", "units_ii")}
    out["W_rank_r"] = rows
    out["W_ref"] = ref
    # (d) packing m twirl points into one rank-2m frame: inside the frame, point k's groups need
    #     V_k brought onto two flag levels by a unitary on the 2-qutrit flag register (9 levels);
    #     consecutive points need J_{k+1}^dag J_k, a generic unitary on the flag register.
    #     Cost of a random 2-column isometry and of a random unitary on 2 qutrits (8 levels used).
    flag = []
    for ncol in (2, 8):
        for mode in ("nt", "ft"):
            A = rng.normal(size=(8, ncol)) + 1j * rng.normal(size=(8, ncol))
            Q, _ = np.linalg.qr(A)
            fc = [c for c in itertools.product(range(3), repeat=2) if c != (0, 0)]
            cols = []
            for j in range(ncol):
                v = np.zeros(9, complex)
                for i, c in enumerate(fc):
                    v[TW._code_index(c)] = Q[i, j]
                cols.append((fc[j], v))
            steps, alpha = TW.synth_isometry(cols, 2, mode)
            m_max = max([len(s.ctrls) for s in steps] + [0])
            n_anc = m_max if mode == "ft" else max(m_max - 2, 0)
            Wd = TW.WData(steps, fc[0], fc[1], 0, tuple(alpha[:2]), n_anc, {})
            C = TW.W_circuit(Wd, [0, 1], list(range(2, 2 + n_anc)), 2 + n_anc, mode)
            c = TW.census(TW.merge_1q(C))
            flag.append(dict(cols=ncol, mode=mode, sum=int(c["sum"]), T=int(c["T"]),
                             nondiag=int(c["nondiag"]), units_ii=int(c["units_ii"])))
            log(f"[rank] flag-register isometry {flag[-1]}")
    out["flag_register_isometry"] = flag
    put("rank.json", out)


# ------------------------------------------------------------------ fit
def fit_section():
    """Laws, Trotter ratios and totals; writes c6d.json."""
    R = {}
    lab = json.load(open(os.path.join(PARTS, "labels.json")))
    R["labels"] = lab
    cen = {}
    for f in sorted(os.listdir(PARTS)):
        if f.startswith("census_"):
            _, name, mode, Ns = f[:-5].split("_")
            cen.setdefault((name, mode), {})[int(Ns[1:])] = json.load(open(os.path.join(PARTS, f)))
    laws = {}
    for (name, mode), rows in cen.items():
        Ns = sorted(rows)
        A = np.array([[N, C2(N), 1.0] for N in Ns])
        law = {}
        for k in KEYS:
            y = np.array([rows[N][k] for N in Ns], float)
            if k in ("depth2", "t_depth"):
                continue
            c, *_ = np.linalg.lstsq(A[:, :2], y, rcond=None)
            res = float(np.abs(A[:, :2] @ c - y).max())
            law[k] = dict(a=float(c[0]), b=float(c[1]), max_resid=res)
        laws[f"{name} {mode}"] = law
    R["census"] = {f"{n} {m}": {str(N): r for N, r in sorted(rows.items())} for (n, m), rows in cen.items()}
    R["law"] = laws
    # the cyclic census must reproduce analysis/l3 census_A11 (same circuit)
    l3 = json.load(open(os.path.join(AN, "l3", "l3.json")))["census_A11"]
    chk = {}
    for (name, mode), rows in cen.items():
        if name != "cyc":
            continue
        for N, r in rows.items():
            ref = l3.get(f"{mode} N{N}")
            if ref:
                chk[f"{mode} N{N}"] = all(int(ref[k]) == r[k] for k in KEYS)
    R["cyc_matches_l3"] = chk
    # verification
    R["verify"] = {f[7:-5]: json.load(open(os.path.join(PARTS, f)))
                   for f in sorted(os.listdir(PARTS)) if f.startswith("verify_")}
    # Trotter: K per state, cyclic (l3e6 runs, reproduced here on a subset) vs p99
    trot = {}
    for f in sorted(os.listdir(PARTS)):
        if f.startswith("trot_"):
            _, name, Ns, dts = f[:-6].split("_")
            for line in open(os.path.join(PARTS, f)):
                r = json.loads(line)
                trot.setdefault((int(Ns[1:]), dts[2:]), {}).setdefault(name, {})[r["state"]] = r
    l6 = {}
    for N in (3, 4, 5):
        p = os.path.join(AN, "l3e6", "parts", f"surv_A_11_N{N}_dt0.2.jsonl")
        if os.path.exists(p):
            l6[N] = {json.loads(x)["state"]: json.loads(x) for x in open(p)}
    tro = {}
    for (N, dt), d in sorted(trot.items()):
        p = d.get("p99", {})
        c = dict(d.get("cyc", {}))
        repro = None
        if dt == "0.2" and N in l6 and c:
            repro = max(abs(c[s]["K"] - l6[N][s]["K"]) / l6[N][s]["K"] for s in c if s in l6[N])
        if dt == "0.2" and N in l6:
            for s, r in l6[N].items():
                c.setdefault(s, r)
        common = sorted(set(p) & set(c))
        if not common:
            continue
        ent = dict(n_states_p99=len(p), n_common=len(common), cyc_reproduces_l3e6_rel=repro)
        for key in ("K", "K_phasefixed"):
            rp = np.array([p[s][key] for s in common])
            rc = np.array([c[s][key] for s in common])
            ent[key] = dict(max_p99=float(rp.max()), max_cyc=float(rc.max()),
                            ratio_of_max=float(rp.max() / rc.max()),
                            ratio_median=float(np.median(rp / rc)), ratio_min=float((rp / rc).min()),
                            ratio_max=float((rp / rc).max()),
                            argmax_p99=common[int(np.argmax(rp))], argmax_cyc=common[int(np.argmax(rc))])
            if dt == "0.2" and N in l6:     # p99 max (states run) over the cyclic max over ALL states
                ent[key]["max_cyc_all_states"] = max(r[key] for r in l6[N].values())
                ent[key]["ratio_to_global_cyc_max"] = float(rp.max()) / ent[key]["max_cyc_all_states"]
        ent["all_states"] = len(common) == len(l6.get(N, {})) if dt == "0.2" else None
        tro[f"N{N} dt{dt}"] = ent
    R["trotter"] = tro
    # totals: L3cd pricing of the (A) 11 rows, cyclic vs p99 (laws above, K scaled by the
    # measured max-over-states ratio)
    if ("p99", "ft") in cen and ("cyc", "ft") in cen and tro:
        R["totals"] = totals(laws, tro)
    if os.path.exists(os.path.join(PARTS, "rank.json")):
        R["rank"] = json.load(open(os.path.join(PARTS, "rank.json")))
    json.dump(R, open(OUT, "w"), indent=1, default=float)
    log("wrote", OUT)


def totals(laws, tro):
    LC = load_mod("l3cd_mod", "l3cd/l3cd.py")
    J = json.load(open(os.path.join(AN, "l3cd", "l3cd.json")))
    corr = J["census_corr"]["(A) 11"]
    ext = {r["N"]: r for r in json.load(open(os.path.join(AN, "l3", "l3.json")))["tables"]["L3b"]["rows"]}
    # K_p99(N) = the largest phase-fixed K of any p99 run at that N (all dt); ratio to the
    # cyclic K_max that l3cd uses (max over all states and dt, analysis/l3e6)
    kp = {}
    for key, e in tro.items():
        N = int(key.split()[0][1:])
        kp[N] = max(kp.get(N, 0.0), e["K_phasefixed"]["max_p99"])
    kc = {r["N"]: r["K_max"] for r in J["rows"] if r["case"] == "(A) 11"}
    ratios = {N: kp[N] / kc[N] for N in kp}
    rmax = max(ratios.values())
    rows = []
    for r in J["rows"]:
        if r["case"] != "(A) 11":
            continue
        N, eps = r["N"], r["eps"]
        prepT, prepS = ext[N]["antisym"]["T"], ext[N]["antisym"]["sum"]
        out = dict(N=N, eps=eps, K_cyc=r["K_max"], n_cyc=r["n_steps_Kmax"])
        q = ratios.get(N, rmax)
        out["K_ratio_used"] = q
        out["K_p99"] = r["K_max"] * q
        out["n_p99"] = math.ceil(6 * math.sqrt(out["K_p99"] / eps))
        for name in ("cyc", "p99"):
            n = out[f"n_{name}"]
            ftl = laws[f"{name} ft"]
            ntl = laws[f"{name} nt"]
            ft = {k: ftl[k]["a"] * N + ftl[k]["b"] * C2(N) for k in ("T", "zeta9", "single", "general", "nondiag")}
            nt_sum = ntl["sum"]["a"] * N + ntl["sum"]["b"] * C2(N)
            out[f"step_sum_{name}"] = nt_sum
            out[f"step_T_{name}"] = ft["T"]
            out[f"step_rzfac_{name}"] = 2 * (ft["single"] + ft["general"])
            out[f"step_refl_{name}"] = 3 * ft["nondiag"]
            out[f"nt_sum_total_{name}"] = n * nt_sum + prepS
            for m, g in LC.MODELS:
                out[f"Teq_{m}_{g}_{name}"] = LC.price(ft, n, prepT, eps, m, g)["total"]
                out[f"Teq_{m}_{g}_{name}_compiled"] = LC.price(ft, n, prepT, eps, m, g, corr)["total"]
            out[f"step_Teq_CD_meas_1e-10_{name}"] = LC.price(ft, 1, 0, 1e-10 * 1, "CD", "meas")["step"]
        # sanity: the cyclic totals reproduce l3cd (same law, same K, same pricing); C6c-W (A),
        # kept by l3cd under A_FT_C6cW since its L3i2 adoption
        out["cyc_vs_l3cd_CDmeas_compiled"] = out["Teq_CD_meas_cyc_compiled"] / r.get("A_FT_C6cW", r)["Teq_CD_meas_Kmax"]
        for k in ("nt_sum_total", "Teq_CD_meas", "Teq_CD_meas_compiled", "Teq_CR_meas"):
            if k.endswith("_compiled"):
                out[f"ratio_{k}"] = out[f"{k[:-9]}_p99_compiled"] / out[f"{k[:-9]}_cyc_compiled"]
            else:
                out[f"ratio_{k}"] = out[f"{k}_p99"] / out[f"{k}_cyc"]
        rows.append(out)
    return dict(rows=rows, K_ratios_measured=ratios, K_p99_max=kp, K_cyc_l3cd=kc, K_ratio_beyond=rmax,
                note="K_p99 = K_max(cyc, l3cd) x (largest p99 phase-fixed K of any run at that N / cyclic K_max) (N with "
                     "no p99 run: the largest measured ratio); laws from the census; pricing "
                     "analysis/l3cd price() (model census and (A) 11 compiled ratios)")


if __name__ == "__main__":
    sec = args[0] if args else "fit"
    {"labels": labels_section, "census": census_section, "verify": verify_section,
     "trotter": trotter_section, "rank": rank_section, "fit": fit_section}[sec]()
