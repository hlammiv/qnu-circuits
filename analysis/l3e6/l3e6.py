"""L3e6: phase-fixed, max-over-states Trotter constants for (A) and (B).

K = err(6) / dt^2 at t = 6, order 2, mu = 0.3, dm21 = 0.3, dm31 = 1 (as l3e / l3e5):
  (A) the collective step (kg order) on the whole Fock space (l3e LeanFockCollective);
      err includes the weight outside the Z sector, as l3e.
  (B) the windowed H_eff (dE_tol = 0.3), pairwise Strang, layers-cyclic, on the product-space
      momentum sector (l3e2 LeanPairwise, complex128); err_A = ||P_A psi - psi_exact||.
  raw K: err as defined;  phase-fixed K: min over one global phase of the same norm.
States: all-e Slater determinants (N distinct modes of the grid, flavor e).

Grids: "11" = grid.modes(3, flux) (the L3 grid), "20" = grid.modes(4, flux), "28" = grid.modes(3)
(the analysis/l2d production grids).

Usage (from the qnu-circuits root):
  python3 analysis/l3e6/l3e6.py surv A|B <grid> N dt <states> [part parts]
      runs every state of <states> ("all", "file:<path>" with one "zx,zy;zx,zy;..." per line,
      or a single "zx,zy;..." list) not yet in parts/surv_<A|B>_<grid>_N<N>_dt<dt>.jsonl
      (the file is appended per state, so runs can be split by part / parts and resumed)
  python3 analysis/l3e6/l3e6.py check <grid>
      (A) lean Fock collective vs qnu.evolution._Collective at N = 2 on the grid
  python3 analysis/l3e6/l3e6.py rank <grid> N <A|B> <key> [count]
      prints the states ranked by a predictor (key: lam, F, lamA, FA, varV), mirror pairs removed
Threads: NUMBA_NUM_THREADS for (B); (A) is single-threaded.
"""
import fcntl
import importlib.util
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(AN, ".."))
from qnu import grid as GR, nbody as NB, weights as W, pairwise as PW  # noqa: E402
from qnu import twirl as TW, evolution as EV  # noqa: E402


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(AN, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L3E2 = _load("l3e2_mod", "l3e2/l3e2.py")
L3E = L3E2.L3E
C6 = L3E.C6
P, T = L3E.P, L3E.T
DE = 0.3
CYCLE = "layers-cyclic"
GRIDS = {"11": (3, True), "20": (4, True), "28": (3, False)}
PARTS = os.path.join(HERE, "parts")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def modes_of(g):
    return [tuple(z) for z in GR.modes(*GRIDS[g])]


def all_states(g, N):
    return [list(c) for c in itertools.combinations(modes_of(g), N)]


def parse(s):
    return [tuple(int(x) for x in p.split(",")) for p in s.split(";")]


def fmt(zs):
    return ";".join(f"{a},{b}" for a, b in zs)


# ------------------------------------------------------------------ predictors
_CL = {}


def classes(g, dE=DE):
    """[(lambda, [unordered mode pairs])] of the pair term (dE=None: whole Z blocks)."""
    if (g, dE) not in _CL:
        out = []
        for b in W.z_blocks(modes_of(g)):
            cl = [list(range(b.size))] if dE is None else W.energy_classes(b.energies, dE)
            for c in cl:
                lam = float(np.sum(np.abs(b.fvals[c]) ** 2))
                if lam > 1e-12:
                    out.append((lam, sorted({tuple(sorted(b.pairs[i])) for i in c})))
        _CL[(g, dE)] = out
    return _CL[(g, dE)]


def predictors(g, zs):
    """lam: sum over occupied mode pairs of the class weight (dE 0.3); F: sum over momentum-changing
    classes of lambda x #occupied pairs x #empty partner pairs (l3e5).  lamA, FA: the same with
    the whole Z blocks (bare interaction, (A))."""
    m = set(map(tuple, zs))
    out = {}
    for key, dE in (("", DE), ("A", None)):
        lam_of, F = {}, 0.0
        for lam, ps in classes(g, dE):
            for p in ps:
                lam_of[p] = lam
            if len(ps) > 1:
                occ = sum(1 for p in ps if p[0] in m and p[1] in m)
                emp = sum(1 for p in ps if p[0] not in m and p[1] not in m)
                F += lam * occ * emp
        out["lam" + key] = float(sum(lam_of.get(tuple(sorted(p)), 0.0) for p in itertools.combinations(sorted(m), 2)))
        out["F" + key] = float(F)
    return out


def rank(g, N, key, count=10):
    seen, out = set(), []
    for zs in sorted(all_states(g, N), key=lambda z: -predictors(g, z)[key]):
        mir = tuple(sorted((a, -b) for a, b in zs))
        if mir in seen:
            continue
        seen.add(tuple(sorted(zs)))
        out.append(zs)
        if len(out) == count:
            break
    return out


def var_V(g, N, states):
    """Variance of the bare interaction H_nunu in each initial state (the (A) predictor):
    <V^2> - <V>^2 on the Fock sector.  Returns a list in the order of `states`."""
    modes = modes_of(g)
    zi = {z: i for i, z in enumerate(modes)}
    cache, out = {}, []
    for zs in states:
        Z = (sum(z[0] for z in zs), sum(z[1] for z in zs))
        if Z not in cache:
            S = NB.sector_basis(modes, N, Z)
            HV, _ = NB.sector_H(modes, P, N, Z, include_kin=False, dE_tol=None, sector=S, max_bytes=2**31)
            cache = {Z: (S, HV)}
        S, HV = cache[Z]
        v = S.basis_state(sorted(zi[tuple(z)] for z in zs))
        hv = HV @ v
        out.append(float(np.vdot(hv, hv).real - np.vdot(v, hv).real ** 2))
    return out


def rank_varV(g, N, count):
    st = sorted(all_states(g, N), key=lambda zs: (sum(z[0] for z in zs), sum(z[1] for z in zs)))
    vv = var_V(g, N, st)
    seen, out = set(), []
    for k in np.argsort(vv)[::-1]:
        zs = sorted(st[k])
        if tuple(sorted((a, -b) for a, b in zs)) in seen:
            continue
        seen.add(tuple(zs))
        out.append((zs, vv[k]))
        if len(out) == count:
            break
    return out


# ------------------------------------------------------------------ runners
class _CachedPW:
    """PW.PairwiseProduct built once per (grid, N) and reused for every Z (its eigh of h2 is the
    expensive part on the 28-mode grid)."""
    def __init__(self):
        self.orig = PW.PairwiseProduct
        self.cache = {}

    def __call__(self, modes, params, N, **kw):
        k = (tuple(map(tuple, modes)), N, kw.get("dE_tol"))
        if k not in self.cache:
            self.cache[k] = self.orig(modes, params, N, **kw)
        return self.cache[k]


PW.PairwiseProduct = _CachedPW()


class RankFockSpace(L3E.LeanFockSpace):
    """L3E.LeanFockSpace with the colex rank sum_k C(o_k, k+1) in place of the int64 occupation
    mask (which overflows for more than 63 orbitals, e.g. the 28-mode grid).  The colex order is
    the order of the masks as binary numbers, so the determinant order, the monotone partner maps
    and everything downstream are unchanged; the rank of a determinant is its index."""

    def __init__(self, n, N):
        self.n, self.N = n, N
        self.occ = L3E.combos(n, N)
        self.dim = len(self.occ)
        assert self.dim == math.comb(n, N)
        Ctab = np.array([[math.comb(o, k + 1) for k in range(N)] for o in range(n + 1)], dtype=np.int64)
        self._C = Ctab
        r = self.rank(self.occ)
        o = np.argsort(r)
        self.occ = self.occ[o]
        assert np.array_equal(r[o], np.arange(self.dim))
        self.adj = []
        for p in range(n - 1):
            hp = (self.occ == p).any(axis=1)
            hq = (self.occ == p + 1).any(axis=1)
            a = np.flatnonzero(hp & ~hq)
            k = np.argmax(self.occ[a] == p, axis=1)
            b = a + Ctab[p + 1, k] - Ctab[p, k]
            assert np.all(np.diff(b) > 0)
            self.adj.append((a.astype(np.int32), b.astype(np.int32), np.flatnonzero(hp & hq).astype(np.int32)))

    def rank(self, occ):
        occ = np.sort(np.asarray(occ, dtype=np.int64), axis=1)
        return sum(self._C[occ[:, k], k] for k in range(occ.shape[1]))

    def index(self, masks):
        raise NotImplementedError("use index_occ")

    def index_occ(self, occ):
        return self.rank(occ)


L3E.LeanFockSpace = RankFockSpace          # used by L3E.LeanFockCollective (all grids)


def collective(g, N):
    modes = modes_of(g)
    tw = TW.build_twirl(modes, None)
    C = EV._Collective(modes, P, 2, tw, dE_tol=None)
    return L3E.LeanFockCollective(C, C6.group_order("kg", tw.L), N), tw


def errs(f, vt, extra2=0.0):
    ov = np.vdot(vt, f)
    raw = math.sqrt(np.linalg.norm(f - vt) ** 2 + extra2)
    pf = math.sqrt(np.linalg.norm(f * np.exp(-1j * np.angle(ov)) - vt) ** 2 + extra2)
    return raw, pf, float(np.angle(ov))


def surv(tr, g, N, dt, states, part=0, parts=1):
    modes = modes_of(g)
    zi = {z: i for i, z in enumerate(modes)}
    fn = os.path.join(PARTS, f"surv_{tr}_{g}_N{N}_dt{dt}.jsonl")
    os.makedirs(PARTS, exist_ok=True)
    done = set()
    if os.path.exists(fn):
        for line in open(fn):
            done.add(json.loads(line)["state"])
    todo = [zs for k, zs in enumerate(states) if k % parts == part and fmt(sorted(zs)) not in done]
    log(f"surv {tr} grid {g} N={N} dt={dt}: {len(todo)} states to run (part {part}/{parts})")
    if not todo:
        return
    todo.sort(key=lambda zs: (sum(z[0] for z in zs), sum(z[1] for z in zs)))
    n = int(round(T / dt))
    dE = DE if tr == "B" else None
    F = None
    if tr == "A":
        t0 = time.time()
        F, tw = collective(g, N)
        log(f"(A) collective: Fock dim {F.FS.dim}, L {tw.L}, {time.time()-t0:.0f} s")
    cur = None
    for zs in todo:
        zs = sorted(zs)
        Z = (sum(z[0] for z in zs), sum(z[1] for z in zs))
        t0 = time.time()
        if cur is None or cur[0] != Z:
            S = NB.sector_basis(modes, N, Z)
            H, _ = NB.sector_H(modes, P, N, Z, dE_tol=dE, sector=S, max_bytes=2**31)
            H = H.tocsc()
            if tr == "B":
                lp = L3E2.LeanPairwise(modes, P, N, Z, DE, dtype=np.complex128)
                lp.fock_setup(S)
                for (i, j) in lp.pw.pairs:
                    lp.tasks(i, j)
                cur = (Z, S, H, lp)
            else:
                cur = (Z, S, H, F.FS.index_occ(S.occ))
        _, S, H, aux = cur
        v0 = S.basis_state(sorted(zi[z] for z in zs))
        vt = spla.expm_multiply(-1j * T * H, v0)
        if tr == "B":
            lp = aux
            x = lp.from_fock(v0)
            lp.run(x, T, n, cycle=CYCLE)
            f = lp.to_fock(x)
            n2 = L3E2.norm2(x)
            a_, b_ = L3E2._supp_sums(x, f, lp.occ, lp.perms, lp.signs, lp.lookup, lp.M, lp.F, lp.w)
            leak = math.sqrt(max(0.0, n2 - a_ + b_))
            raw, pf, ph = errs(f, vt)
            extra = dict(leak=leak, state_dim=lp.dim)
        else:
            idx = aux
            x = np.zeros(F.FS.dim, complex)
            x[idx] = v0
            v = F.run(x, T, n, 2)
            f = v[idx]
            outZ2 = max(0.0, np.linalg.norm(v) ** 2 - np.linalg.norm(f) ** 2)
            raw, pf, ph = errs(f, vt, outZ2)
            extra = dict(out_of_Z=math.sqrt(outZ2))
        rec = dict(state=fmt(zs), modes=[list(z) for z in zs], Z=list(Z), fock_dim=S.dim, K=raw / dt ** 2,
                   K_phasefixed=pf / dt ** 2, phase=ph, seconds=time.time() - t0, **extra,
                   **predictors(g, zs))
        with open(fn, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            fh.write(json.dumps(rec) + "\n")
        log(f"{tr} {g} N={N} {fmt(zs)}: K {rec['K']:.4f} pf {rec['K_phasefixed']:.4f} ({rec['seconds']:.0f} s)")


def check(g):
    """(A) lean Fock collective vs qnu.evolution._Collective (product space) at N = 2, 3 steps."""
    modes = modes_of(g)
    M = len(modes)
    n = 3 * M
    tw = TW.build_twirl(modes, None)
    C = EV._Collective(modes, P, 2, tw, dE_tol=None)
    F = L3E.LeanFockCollective(C, C6.group_order("kg", tw.L), 2)
    rng = np.random.default_rng(1)
    o = sorted(rng.choice(M, 2, replace=False).tolist())
    psi = np.zeros(n * n, complex)
    psi[o[0] * n + o[1]] = 1 / math.sqrt(2)
    psi[o[1] * n + o[0]] = -1 / math.sqrt(2)
    a = C.run(psi, 0.6, 3, 2).reshape(n, n)
    x = np.zeros(F.FS.dim, complex)
    x[F.FS.index_occ([o])] = 1
    b = F.run(x, 0.6, 3, 2)
    occ = F.FS.occ.astype(int)
    diff = float(np.abs(b - math.sqrt(2) * a[occ[:, 0], occ[:, 1]]).max())
    log(f"check (A) grid {g}: lean Fock vs _Collective at N = 2: max diff {diff:.1e} (L = {tw.L})")
    return diff


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "surv":
        tr, g, N, dt, st = a[1], a[2], int(a[3]), float(a[4]), a[5]
        if st == "all":
            states = all_states(g, N)
        elif st.startswith("file:"):
            states = [parse(line.strip()) for line in open(st[5:]) if line.strip()]
        else:
            states = [parse(st)]
        part, parts = (int(a[6]), int(a[7])) if len(a) > 7 else (0, 1)
        surv(tr, g, N, dt, states, part, parts)
    elif a[0] == "check":
        check(a[1])
    elif a[0] == "rank":
        if a[4] == "varV":
            for zs, v in rank_varV(a[1], int(a[2]), int(a[5]) if len(a) > 5 else 10):
                print(fmt(zs))
        else:
            for zs in rank(a[1], int(a[2]), a[4], int(a[5]) if len(a) > 5 else 10):
                print(fmt(zs))
    else:
        raise SystemExit(__doc__)
