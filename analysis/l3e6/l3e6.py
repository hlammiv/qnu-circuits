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
  python3 analysis/l3e6/l3e6.py checkfast <grid> [N]
      FastFockCollective (batched / parallel: must be bit-identical; 2col frames: ~1e-14) vs
      the lean Fock collective, 2 steps on 3 random states
  python3 analysis/l3e6/l3e6.py rank <grid> N <A|B> <key> [count]
      prints the states ranked by a predictor (key: lam, F, lamA, FA, varV), mirror pairs removed
Threads: NUMBA_NUM_THREADS for (B); (A) is single-threaded unless QNU_A_PAR=1.

Opt-in speed-ups of surv (environment variables, so that callers such as l3e7 / l3k need no
change; unset = the original code path):
  QNU_A_BATCH=k     (A): k states per Trotter run (multi-RHS); bit-identical K.  Pays only once
                    one Fock vector is far out of cache (dim >~ 1e6, e.g. 11 modes N >= 6);
                    at dim ~1e5 - 2e5 it is ~2x slower per state (measured), keep k = 1 there
  QNU_A_PAR=1       (A): parallel rotation kernel (NUMBA_NUM_THREADS threads); bit-identical K;
                    no gain below dim ~1e5 (thread start-up per rotation)
  QNU_A_FRAMES=2col (A): two-column frame transitions (FastFockCollective); K equal to ~1e-12
  QNU_EXACT_BATCH=1 (A, with QNU_A_BATCH): one expm_multiply per Z for the states of a batch;
                    vt equal to ~1e-15
  QNU_VT_CACHE=dir  cache the exact vt (independent of dt) per (grid, N, state) as .npy in dir;
                    a cache hit is the stored array of the same computation (bit-identical)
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


def collective(g, N, fast=None):
    """(A) lean Fock collective of the grid; fast = dict(frames=, par=) builds the
    FastFockCollective instead."""
    modes = modes_of(g)
    tw = TW.build_twirl(modes, None)
    C = EV._Collective(modes, P, 2, tw, dE_tol=None)
    order = C6.group_order("kg", tw.L)
    if fast is not None:
        return FastFockCollective(C, order, N, **fast), tw
    return L3E.LeanFockCollective(C, order, N), tw


# ------------------------------------------------------------------ fast (A): opt-in
import numba  # noqa: E402


def _mk_kernels(parallel):
    rng = numba.prange if parallel else range

    @numba.njit(parallel=parallel, nogil=True)
    def rot(V, a, b, both, g00, g01, g10, g11, det):
        K = V.shape[1]
        for k in rng(a.shape[0]):
            i, j = a[k], b[k]
            for c in range(K):
                x, y = V[i, c], V[j, c]
                V[i, c] = g00 * x + g01 * y
                V[j, c] = g10 * x + g11 * y
        for k in rng(both.shape[0]):
            for c in range(K):
                V[both[k], c] *= det

    @numba.njit(parallel=parallel, nogil=True)
    def phase(V, a, both, d):
        K = V.shape[1]
        for k in rng(a.shape[0]):
            for c in range(K):
                V[a[k], c] *= d
        for k in rng(both.shape[0]):
            for c in range(K):
                V[both[k], c] *= d
    return rot, phase


_KERNELS = {}


def _kernels(par):
    if par not in _KERNELS:
        _KERNELS[par] = _mk_kernels(par)
    return _KERNELS[par]


def _two_col_elim(Cm, tol=1e-14):
    """Adjacent Givens rotations [(p, G)] (applied in list order) and the unitary W with
    W[:, :2] = Cm (Cm: M x 2, orthonormal columns): (M-1) + (M-2) rotations eliminate the
    two columns to the first two unit vectors, then one 2 x 2 phase.  W^dag is the product
    of the rotations; only W's first two columns are fixed, the rest is the completion
    this elimination produces."""
    Cw = np.array(Cm, dtype=complex)
    m = Cw.shape[0]
    low = Cw[2:]
    low[np.abs(low) < tol] = 0.0
    rots = []
    for j in (0, 1):
        for i in range(m - 1, j, -1):
            a, b = Cw[i - 1, j], Cw[i, j]
            if abs(b) < 1e-15:
                continue
            r = math.hypot(abs(a), abs(b))
            G = np.array([[np.conj(a), np.conj(b)], [-b, a]]) / r
            Cw[[i - 1, i], :] = G @ Cw[[i - 1, i], :]
            rots.append((i - 1, G))
    d0, d1 = Cw[0, 0] / abs(Cw[0, 0]), Cw[1, 1] / abs(Cw[1, 1])     # unit phases: W stays unitary
    rots.append((0, np.diag([np.conj(d0), np.conj(d1)])))
    Wd = np.eye(m, dtype=complex)
    for p, G in rots:
        Wd[[p, p + 1], :] = G @ Wd[[p, p + 1], :]
    return rots, Wd.conj().T


class FastFockCollective(L3E.LeanFockCollective):
    """L3E.LeanFockCollective with
      * multi-RHS runs: v of shape (dim, k), every factor applied to all k columns in one
        kernel call (same per-element arithmetic as the 1-D kernel: bit-identical);
      * par=True: numba prange over the rotation pairs (the pair sets of one rotation are
        disjoint, so race-free; bit-identical);
      * frames="2col" (opt-in, equal to ~1e-14): the group factor depends on the frame only
        through its first two columns (the group phase sees rotated modes 0, 1 only), so the
        frame drifts: a transition to the next group costs the 2M - 2 rotations per flavor of
        _two_col_elim instead of a general M x M basis change (~1.4-1.6x fewer rotations).
    frames="qr" uses the recipes of the parent class (the same rotations in the same order)."""

    def __init__(self, C, order, N, frames="qr", par=False):
        super().__init__(C, order, N)
        if frames not in ("qr", "2col"):
            raise ValueError(frames)
        self.frames, self.par = frames, bool(par)
        self._rot, self._phase = _kernels(self.par)
        self._two = {}

    def _apply(self, recipe, V):
        R, left = recipe
        FS = self.FS
        for q, dq in left:
            if q < FS.n - 1:
                a, _, both = FS.adj[q]
            else:
                _, a, both = FS.adj[q - 1]
            self._phase(V, a, both, dq)
        for arg in R.args:
            self._rot(V, *arg)

    def run(self, v, t, n_steps, order=2):
        """v: (dim,) or (dim, k); returns the same shape."""
        v = np.asarray(v, dtype=complex)
        one = v.ndim == 1
        V = np.array(v.reshape(len(v), -1), dtype=complex, order="C")
        if self.frames == "2col":
            self._run_2col(V, t, n_steps, order)
        else:
            self._run_qr(V, t, n_steps, order)
        return V[:, 0].copy() if one else V

    def _run_qr(self, V, t, n_steps, order):
        # FK.FockCollective.run, factor by factor
        C = self.C
        dt = t / n_steps
        seq = EV._step_sequence(len(self.groups) + 1, order)
        Fq = None
        for _ in range(n_steps):
            for term, frac in seq:
                tau = frac * dt
                if term == 0:
                    K = C._kin(tau)
                    key = ("K", round(tau, 15), Fq)
                    if Fq is not None:
                        K = K @ np.kron(np.eye(3), self.Q[Fq])
                    self._apply(self._recipe(key, K, False), V)
                    Fq = None
                    continue
                i = term - 1
                A = self.Q[i].conj().T if Fq is None else self.Q[i].conj().T @ self.Q[Fq]
                self._apply(self._recipe(("G", i, Fq), A, True), V)
                Fq = i
                V *= self.phase(self.groups[i][0], tau)[:, None]
        if Fq is not None:
            self._apply(self._recipe(("G", Fq, "end"), self.Q[Fq], True), V)

    def _run_2col(self, V, t, n_steps, order):
        C, FS, M = self.C, self.FS, self.M
        dt = t / n_steps
        seq = EV._step_sequence(len(self.groups) + 1, order)
        Fr = None
        for _ in range(n_steps):
            for pos, (term, frac) in enumerate(seq):
                tau = frac * dt
                if term == 0:
                    key = ("K", pos, round(tau, 15), Fr is None)
                    if key not in self._two:
                        K = C._kin(tau)
                        if Fr is not None:
                            K = K @ np.kron(np.eye(3), Fr)
                        self._two[key] = FS.prepare(K, 1)
                    self._apply(self._two[key], V)
                    Fr = None
                    continue
                i = term - 1
                key = ("G", pos, Fr is None)
                if key not in self._two:
                    Bn = self.Q[i][:, :2]
                    rots, W = _two_col_elim(Bn if Fr is None else Fr.conj().T @ Bn)
                    R3 = [(f * M + p, G) for f in range(3) for p, G in rots]
                    self._two[key] = ((L3E._Rots(R3, FS.rot_args(R3)), []), W if Fr is None else Fr @ W)
                rec, Fr = self._two[key]
                self._apply(rec, V)
                V *= self.phase(self.groups[i][0], tau)[:, None]
        if Fr is not None:
            self._apply(FS.prepare(Fr, 3), V)


def errs(f, vt, extra2=0.0):
    ov = np.vdot(vt, f)
    raw = math.sqrt(np.linalg.norm(f - vt) ** 2 + extra2)
    pf = math.sqrt(np.linalg.norm(f * np.exp(-1j * np.angle(ov)) - vt) ** 2 + extra2)
    return raw, pf, float(np.angle(ov))


def _vt_path(g, N, dE, zs):
    d = os.environ.get("QNU_VT_CACHE")
    if not d:
        return None
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"vt_{g}_N{N}_dE{dE}_T{T}_{fmt(sorted(zs)).replace(';', '_')}.npy")


def exact_vt(H, v0, g, N, dE, zs):
    """exp(-i T H) v0 (expm_multiply); with QNU_VT_CACHE=<dir> stored per (grid, N, dE, state)
    and reused for every dt (vt does not depend on dt)."""
    fn = _vt_path(g, N, dE, zs)
    if fn is not None and os.path.exists(fn):
        return np.load(fn)
    vt = spla.expm_multiply(-1j * T * H, v0)
    if fn is not None:
        tmp = fn + f".{os.getpid()}.tmp.npy"
        np.save(tmp, vt)
        os.replace(tmp, fn)
    return vt


def _fast_opts():
    """The opt-in (A) speed-ups requested by environment variables, or None."""
    k = int(os.environ.get("QNU_A_BATCH", "1"))
    par = os.environ.get("QNU_A_PAR", "0") == "1"
    frames = os.environ.get("QNU_A_FRAMES", "qr")
    xb = os.environ.get("QNU_EXACT_BATCH", "0") == "1"
    if k <= 1 and not par and frames == "qr":
        return None
    return dict(batch=max(1, k), par=par, frames=frames, exact_batch=xb)


def _surv_A_fast(g, N, dt, todo, fn, n, modes, zi):
    """surv for (A) with the _fast_opts speed-ups: the same records (keys, K definitions);
    seconds = the state's exact evolution + its share of the batched Trotter run."""
    o = _fast_opts()
    t0 = time.time()
    F, tw = collective(g, N, fast=dict(frames=o["frames"], par=o["par"]))
    log(f"(A) fast collective {o}: Fock dim {F.FS.dim}, L {tw.L}, {time.time()-t0:.0f} s")
    cur = None
    for b0 in range(0, len(todo), o["batch"]):
        bt = [sorted(zs) for zs in todo[b0:b0 + o["batch"]]]
        items = []
        for zs in bt:
            Z = (sum(z[0] for z in zs), sum(z[1] for z in zs))
            if cur is None or cur[0] != Z:
                S = NB.sector_basis(modes, N, Z)
                H, _ = NB.sector_H(modes, P, N, Z, dE_tol=None, sector=S, max_bytes=2**31)
                cur = (Z, S, H.tocsc(), F.FS.index_occ(S.occ))
            items.append(dict(zs=zs, Z=Z, S=cur[1], H=cur[2], idx=cur[3],
                              v0=cur[1].basis_state(sorted(zi[z] for z in zs))))
        # exact references
        if o["exact_batch"]:
            for Z in dict.fromkeys(it["Z"] for it in items):
                grp = [it for it in items if it["Z"] == Z]
                t1 = time.time()
                todo_x = [it for it in grp if _vt_path(g, N, None, it["zs"]) is None
                          or not os.path.exists(_vt_path(g, N, None, it["zs"]))]
                for it in grp:
                    if it not in todo_x:
                        it["vt"] = exact_vt(None, None, g, N, None, it["zs"])
                if todo_x:
                    Vt = spla.expm_multiply(-1j * T * grp[0]["H"], np.stack([it["v0"] for it in todo_x], 1))
                    for i, it in enumerate(todo_x):
                        it["vt"] = Vt[:, i].copy()
                        p = _vt_path(g, N, None, it["zs"])
                        if p is not None:
                            np.save(p, it["vt"])
                for it in grp:
                    it["s_exact"] = (time.time() - t1) / len(grp)
        else:
            for it in items:
                t1 = time.time()
                it["vt"] = exact_vt(it["H"], it["v0"], g, N, None, it["zs"])
                it["s_exact"] = time.time() - t1
        X = np.zeros((F.FS.dim, len(items)), complex)
        for i, it in enumerate(items):
            X[it["idx"], i] = it["v0"]
        t1 = time.time()
        V = F.run(X, T, n, 2)
        del X
        s_run = (time.time() - t1) / len(items)
        for i, it in enumerate(items):
            v = np.ascontiguousarray(V[:, i])
            f = v[it["idx"]]
            outZ2 = max(0.0, np.linalg.norm(v) ** 2 - np.linalg.norm(f) ** 2)
            raw, pf, ph = errs(f, it["vt"], outZ2)
            zs, Z = it["zs"], it["Z"]
            rec = dict(state=fmt(zs), modes=[list(z) for z in zs], Z=list(Z), fock_dim=it["S"].dim, K=raw / dt ** 2,
                       K_phasefixed=pf / dt ** 2, phase=ph, seconds=it["s_exact"] + s_run,
                       out_of_Z=math.sqrt(outZ2), **predictors(g, zs))
            with open(fn, "a") as fh:
                fcntl.flock(fh, fcntl.LOCK_EX)
                fh.write(json.dumps(rec) + "\n")
            log(f"A {g} N={N} {fmt(zs)}: K {rec['K']:.4f} pf {rec['K_phasefixed']:.4f} ({rec['seconds']:.0f} s)")
        del V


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
    if tr == "A" and _fast_opts() is not None:
        return _surv_A_fast(g, N, dt, todo, fn, n, modes, zi)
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
        vt = exact_vt(H, v0, g, N, dE, zs)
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


def checkfast(g, N=3, n_steps=2, dt=0.2, k=3):
    """FastFockCollective vs L3E.LeanFockCollective on k random normalised states:
    frames 'qr' batched and parallel must be bit-identical (max diff exactly 0), frames
    '2col' (batched, parallel) equal to ~1e-14.  Returns {variant: max |diff|}."""
    modes = modes_of(g)
    tw = TW.build_twirl(modes, None)
    C = EV._Collective(modes, P, 2, tw, dE_tol=None)
    order = C6.group_order("kg", tw.L)
    ref = L3E.LeanFockCollective(C, order, N)
    rng = np.random.default_rng(5)
    X = rng.normal(size=(ref.FS.dim, k)) + 1j * rng.normal(size=(ref.FS.dim, k))
    X /= np.linalg.norm(X, axis=0)
    t = dt * n_steps
    t0 = time.time()
    R = np.stack([ref.run(X[:, i], t, n_steps, 2) for i in range(k)], 1)
    out = {"_seconds_ref": time.time() - t0}
    for name, kw in (("qr", dict(frames="qr", par=False)), ("qr_par", dict(frames="qr", par=True)),
                     ("2col_par", dict(frames="2col", par=True))):
        F = FastFockCollective(C, order, N, **kw)
        t0 = time.time()
        B = F.run(X, t, n_steps, 2)
        out["_seconds_" + name] = time.time() - t0
        out[name] = float(np.abs(B - R).max())
        if name == "qr":
            out["qr_1d"] = float(np.abs(F.run(X[:, 0], t, n_steps, 2) - R[:, 0]).max())
    log(f"checkfast (A) grid {g} N={N}: {out}")
    return out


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
    elif a[0] == "checkfast":
        checkfast(a[1], int(a[2]) if len(a) > 2 else 3)
    elif a[0] == "rank":
        if a[4] == "varV":
            for zs, v in rank_varV(a[1], int(a[2]), int(a[5]) if len(a) > 5 else 10):
                print(fmt(zs))
        else:
            for zs in rank(a[1], int(a[2]), a[4], int(a[5]) if len(a) > 5 else 10):
                print(fmt(zs))
    else:
        raise SystemExit(__doc__)
