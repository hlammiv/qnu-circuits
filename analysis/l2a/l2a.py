"""L2a: the assembled (A) circuit (collective leak-free step) at N = 4 on 11
modes vs exact evolution, as analysis/m1 did for N = 3.

Circuit: qnu.assembly with N = 4 (4 x [5 register + 3 pool] = 32 qutrits),
order 2, ordering 'kg'.  The prep is the C9d antisymmetrizer
qnu.antisym.antisymmetrizer_n (N = 4; qnu.assembly.prep_circuit covers N <= 3
only), built here on the same layout with three pool ancillas, plus an optional
fixed flavor gate per register; it runs with the sparse simulator and its
output rows are loaded into the assembly (run_evolution(prep=False)).
W: 'c6c' = qnu.twirl_opt.preset_W + SUM fusion (analysis/c6c), 'c6' = the
default qnu.twirl.build_W (analysis/c6, m1).

Usage (from the qnu-circuits root):
  python3 analysis/l2a/l2a.py plain [full]       the prep on its own; one step of the full
                                                 32-qutrit circuit (C6c W, rotated-flavor
                                                 state) through the plain gate-by-gate
                                                 sparse simulator vs the flavor-split
                                                 simulator used below and vs the
                                                 classical product [and vs the unsplit
                                                 ProductSupportSim, fast and stock]
  python3 analysis/l2a/l2a.py run <W> <dt> [tmax] circuit run t in [0, 6] (or [0, tmax]), three states;
                                                 writes parts/run_<W>_<dt>.json and the
                                                 states at t = 0..6 to scratch/
  python3 analysis/l2a/l2a.py classical <dt>     classical collective product, states at
                                                 t = 0..6 to scratch/, parts/classical_<dt>.json
  python3 analysis/l2a/l2a.py compare            |circuit - classical| -> parts/compare.json
  python3 analysis/l2a/l2a.py exact              fine exact series, parts/exact.json
  python3 analysis/l2a/l2a.py merge              parts/* -> l2a.json
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, twirl as TW, twirl_opt as TO  # noqa: E402
from qnu import evolution as EV, nbody as NB, antisym as AS  # noqa: E402
from qnu import assembly as AY, stateprep as SP  # noqa: E402

PARTS = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "l2a.json")
m = grid.modes(3, True)
M, N = len(m), 4
n_sp = 3 * M
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
T = 6.0
ORDER = 2
T_REC = 0.2                     # record grid for the series
zi = {tuple(z): i for i, z in enumerate(m)}
lo = [zi[z] for z in [(1, -1), (1, 0), (1, 1), (3, 0)]]          # Z = (6, 0), as l1c / l1f
R2 = 1 / math.sqrt(2)
VGATE = np.array([[R2, -R2, 0], [R2, R2, 0], [0, 0, 1]], dtype=complex)  # |e> -> (|e>+|mu>)/sqrt2
STATES = {"eeee": (tuple(sorted(lo)), None),
          "eemumu": (tuple(sorted([lo[0], lo[2], M + lo[1], M + lo[3]])), None),
          "coh": (tuple(sorted(lo)), VGATE)}
NAMES = list(STATES)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)


def psi0_all():
    return np.stack([AY.slater_state(o, n_sp, g, M) for o, g in STATES.values()], axis=1)


def sector():
    occ = STATES["eeee"][0]
    Z = tuple(int(x) for x in np.sum([m[o % M] for o in occ], axis=0))
    H_S, S = NB.sector_H(m, P, N, Z)
    Q = NB.first_quantized_isometry(S)
    return Z, H_S, S, Q


def make_W(name, tw):
    if name == "c6c":
        return TO.preset_W(tw, "nt"), True
    if name == "c6":
        return None, False
    raise ValueError(name)


def _prep_n(spec, L, mode="nt", *, flavor_gate=None):
    """C9d antisymmetrizer (any N) on the assembly layout, ancillas = first pool
    qutrit of registers 0, 1, 2, then the optional flavor gate per register."""
    na = AS.antisym_n_ancillas(L.N)
    anc = [L.anc[r][0] for r in range(na)]
    C = AS.antisymmetrizer_n(spec, L.N, mode="native" if mode == "nt" else "p9",
                             regs=L.regs, ancillas=anc, k=L.k).circuit
    if flavor_gate is not None:
        for r in range(L.N):
            C.gate(np.asarray(flavor_gate, dtype=complex), [L.regs[r][0]], label="fix:orbital")
    return C


_prep_orig = AY.prep_circuit


def _prep_patched(spec, L, mode="nt", *, flavor_gate=None):
    if L.N <= 3:
        return _prep_orig(spec, L, mode, flavor_gate=flavor_gate)
    return _prep_n(spec, L, mode, flavor_gate=flavor_gate)


# qnu.assembly.prep_circuit stops at N = 3; build_assembly calls it, so route
# N = 4 to the C9d network here (script-local, qnu/ is not modified).
AY.prep_circuit = _prep_patched


# ----------------------------------------------------------------------------
# Fast path for ProductSupportSim cross runs (script-local; enable_fast_cross()).
# At N = 4 the stock cross run (one fancy-indexed copy of the whole support
# tensor per nonzero of its unitary V) dominates: > 15 min per order-2 step.
# A cross run of this circuit is a product of (i) pair and one-body phase
# rotations on the flag wires (SUM, rot, SUM, ...: diagonal overall) and (ii)
# single-wire basis changes ('fix:U', the 2 x 2 frames between group types).
# The run is split at the non-diagonal single-wire gates: each maximal chunk in
# between is applied, if its unitary is diagonal, as ONE broadcast
# multiplication by V[x, x] (x = the cross-wire digits of all groups; rows and
# supports unchanged); each single-wire gate is applied as a local segment of
# its group (the stock local path).  Anything else falls back to the stock
# method.  Exact; checked against the stock simulator and the plain
# gate-by-gate simulator in sec_plain.
_cross_orig = AY.ProductSupportSim._apply_cross


def _chunk_diag(self, ops):
    key = ("Xd", tuple(id(o) for o in ops))
    hit = self._cache.get(key)
    if hit is None:
        xw = sorted({q for op in ops for q in tuple(op.controls) + tuple(op.targets)})
        pos = {q: i for i, q in enumerate(xw)}
        Cx = AY.Circuit(len(xw))
        for op in ops:
            Cx.ops.append(AY.qs.Op("gate", U=op.U, targets=tuple(pos[q] for q in op.targets),
                                   controls=tuple(pos[q] for q in op.controls),
                                   control_values=op.control_values, label=op.label))
        V = AY.qs.circuit_unitary(Cx, len(xw))
        off = V - np.diag(np.diag(V))
        hit = (np.diag(V).copy() if np.abs(off).max() < 1e-15 else None, xw, ops)
        self._cache[key] = hit
    return hit


def _apply_diag(self, d, xw, ckey):
    pkey = ("Xdph", ckey, tuple(r.tobytes() for r in self.rows), tuple(r.shape for r in self.rows))
    ph = self._cache.get(pkey)
    if ph is None:
        G = len(self.groups)
        nx = len(xw)
        idx = np.zeros((1,) * G, dtype=np.int64)
        for i, q in enumerate(xw):
            g = self.gof[q]
            dig = self.rows[g][:, self.lpos[q]].astype(np.int64) * 3 ** (nx - 1 - i)
            shp = [1] * G
            shp[g] = len(dig)
            idx = idx + dig.reshape(shp)
        ph = d[idx][..., None]
        self._cache[pkey] = ph
    self.psi *= ph
    self.stats["cross_diag"] = self.stats.get("cross_diag", 0) + 1


_local_orig = AY.ProductSupportSim._apply_local


def _apply_local_fast(self, Mx, blocks, g):
    """Same map as the stock _apply_local, as one GEMM on the group axis moved
    to the front (the stock batched matmul is slow when the axis is not first)."""
    if blocks != 1:
        return _local_orig(self, Mx, blocks, g)
    psi = self.psi
    if Mx.shape[0] == Mx.shape[1] == psi.shape[g] > 4:
        # identity outside a few rows / columns (e.g. the 2 x 2 frame on the
        # flag wire): update only those slices, Y[S] = Mx[S, S] X[S]
        off = Mx - np.eye(len(Mx))
        S = np.nonzero(np.any(off != 0, axis=0) | np.any(off != 0, axis=1))[0]
        if len(S) <= len(Mx) // 4:
            X = np.take(psi, S, axis=g)
            Y = np.moveaxis(np.tensordot(Mx[np.ix_(S, S)], X, axes=([1], [g])), 0, g)
            out = psi.copy()
            sl = [slice(None)] * psi.ndim
            sl[g] = S
            out[tuple(sl)] = Y
            self.stats["local_sparse"] = self.stats.get("local_sparse", 0) + 1
            return out
    if g == 0:
        return _local_orig(self, Mx, blocks, g)
    sh = psi.shape
    X = np.moveaxis(psi, g, 0).reshape(sh[g], -1)
    Y = (Mx @ X).reshape((Mx.shape[0],) + sh[:g] + sh[g + 1:])
    return np.ascontiguousarray(np.moveaxis(Y, 0, g))


def _cross_fast(self, ops):
    self.stats["cross"] += 1
    chunk = []

    def flush_chunk():
        if not chunk:
            return
        d, xw, _ = _chunk_diag(self, chunk)
        if d is None:
            _cross_orig(self, list(chunk))
            self.stats["cross"] -= 1
        else:
            _apply_diag(self, d, xw, tuple(id(o) for o in chunk))
        chunk.clear()

    for op in ops:
        w = tuple(op.controls) + tuple(op.targets)
        if len(w) == 1 and np.abs(op.U - np.diag(np.diag(op.U))).max() > 0:
            flush_chunk()
            self._flush(self.gof[w[0]], [op])
        else:
            chunk.append(op)
    flush_chunk()


def enable_fast_cross(on=True):
    AY.ProductSupportSim._apply_cross = _cross_fast if on else _cross_orig
    AY.ProductSupportSim._apply_local = _apply_local_fast if on else _local_orig


def prep4(asm, flavor_gate=None):
    return _prep_n(asm.spec, asm.layout, asm.mode, flavor_gate=flavor_gate)


def prep_rows(asm):
    rr, aa, tt = [], [], []
    for i, (o, g) in enumerate(STATES.values()):
        r, a, _ = SP.sim_sparse(prep4(asm, g), AY.sorted_rows(asm, [o]), np.ones(1))
        rr.append(r)
        aa.append(a)
        tt.append(np.full(len(r), i))
    return np.concatenate(rr), np.concatenate(aa), np.concatenate(tt)


def mode_populations(psi):
    """<n_{alpha, m}> = sum_i <P_alpha (x) |m><m|>_i : (3, M, batch)."""
    w = np.abs(psi.reshape((n_sp,) * N + (-1,))) ** 2
    out = np.zeros((n_sp, w.shape[-1]))
    for i in range(N):
        out += w.sum(axis=tuple(a for a in range(N) if a != i))
    return out.reshape(3, M, -1)


# ----------------------------------------------------------------------------
def sec_plain():
    tw = TW.build_twirl(m)
    Wd, fuse = make_W("c6c", tw)
    asm = AY.build_assembly(m, P, N, 0.2, order=ORDER, mode="nt", tw=tw, Wd=Wd, fuse=fuse)
    psi0 = psi0_all()
    out = {"qutrits": asm.k}
    # prep alone: every state
    r, a, tg = prep_rows(asm)
    v = np.zeros((n_sp ** N, len(NAMES)), dtype=complex)
    idx = TW.decode_rows(tw, asm.layout, r)
    bad = idx < 0
    np.add.at(v, (idx[~bad], tg[~bad]), a[~bad])
    out["prep_err"] = float(np.abs(v - psi0).max())
    out["prep_leak"] = float(np.sum(np.abs(a[bad]) ** 2))
    out["prep_ops"] = len(prep4(asm).ops)
    log(f"[plain] prep (C9d N=4, {out['prep_ops']} ops) vs Slater states: {out['prep_err']:.1e}, "
        f"leak {out['prep_leak']:.1e}")
    # one full step of the rotated-flavor state, prep included in the plain run
    o, g = STATES["coh"]
    rows0 = AY.sorted_rows(asm, [o])
    cl = EV.trotter_evolve_collective(m, P, N, psi0[:, 2], 0.2, 1, ORDER, twirl=tw)
    C = prep4(asm, g).extend(asm.circuit(1, with_prep=False))
    out["n_ops"] = len(C.ops)
    if "noplain" in sys.argv:
        # the plain sparse simulator needs > 9e7 rows (> 8 GB) here: compare every
        # other simulator with the classical collective product instead
        vp, ref = cl, "classical"
    else:
        t0 = time.time()
        rp, ap, _ = SP.sim_sparse(C, rows0, np.ones(1))
        idx = TW.decode_rows(tw, asm.layout, rp)
        bad = idx < 0
        vp = np.zeros(n_sp ** N, dtype=complex)
        np.add.at(vp, idx[~bad], ap[~bad])
        out.update(plain_rows=len(rp), plain_leak=float(np.sum(np.abs(ap[bad]) ** 2)),
                   seconds_plain=time.time() - t0)
        log(f"[plain] plain sparse simulator, one order-2 step dt 0.2 ({len(C.ops)} ops, {asm.k} qutrits, "
            f"{len(rp)} rows): leak {out['plain_leak']:.1e}, {out['seconds_plain']:.0f} s")
        out["plain_vs_classical"] = float(np.abs(vp - cl).max())
        ref = "plain"
    out["reference"] = ref
    rr, aa, _ = SP.sim_sparse(prep4(asm, g), rows0, np.ones(1))
    tags = np.zeros(len(rr), int)
    t0 = time.time()
    sym = run_sym(asm, 1, rr, aa, tags, [0, 1], label="[plain split]")
    out.update(seconds_split=time.time() - t0, **{f"split_vs_{ref}": float(np.abs(sym["states"][1][:, 0] - vp).max())},
               split_t0_vs_psi0=float(np.abs(sym["states"][0][:, 0] - psi0[:, 2]).max()),
               split_leak=float(sym["leak"][1][0]), split_norm_err=sym["split_norm_err"],
               flavor_change=sym["flavor_change"])
    log(f"[plain] flavor-split simulator vs {ref} {out[f'split_vs_{ref}']:.1e} (t=0 readout vs Slater "
        f"{out['split_t0_vs_psi0']:.1e}), leak {out['split_leak']:.1e}, {out['seconds_split']:.0f} s")
    dump(out, os.path.join(PARTS, "plain.json"))
    if "full" in sys.argv:     # the unsplit ProductSupportSim, fast cross path and stock
        for tag, on in (("fast", True), ("stock", False)):
            enable_fast_cross(on)
            t0 = time.time()
            f = AY.run_evolution(asm, 1, rows0=rr, amps0=aa, tags0=tags, prep=False, record=[1])
            out[f"{tag}_vs_{ref}"] = float(np.abs(f["states"][1][:, 0] - vp).max())
            out[f"seconds_{tag}"] = time.time() - t0
            log(f"[plain] unsplit ProductSupportSim ({tag} cross path) vs {ref} {out[f'{tag}_vs_{ref}']:.1e}, "
                f"{out[f'seconds_{tag}']:.0f} s")
            dump(out, os.path.join(PARTS, "plain.json"))
        enable_fast_cross(True)


def sec_exact():
    Z, H_S, S, Q = sector()
    psi0 = psi0_all()
    v0 = Q.conj().T @ psi0
    BE = EV.BlockEvolver(H_S)
    ts = np.round(np.arange(0, T + 1e-9, 0.05), 10)
    ser = {nm: dict(N_alpha=[], echo=[], n_e_mode=[]) for nm in NAMES}
    for t in ts:
        ex = Q @ np.stack([BE.evolve(v0[:, i], t) for i in range(len(NAMES))], axis=1)
        Na = AY.flavor_populations(ex, M, N)
        ec = AY.loschmidt(psi0, ex)
        ne = mode_populations(ex)[0]
        for i, nm in enumerate(NAMES):
            ser[nm]["N_alpha"].append(Na[:, i].tolist())
            ser[nm]["echo"].append(float(ec[i]))
            ser[nm]["n_e_mode"].append(ne[:, i].tolist())
    dump(dict(t=ts.tolist(), sector_Z=Z, sector_dim=S.dim, init_norm_in_sector=np.linalg.norm(v0, axis=0).tolist(),
              series=ser), os.path.join(PARTS, "exact.json"))
    log(f"[exact] sector {Z} dim {S.dim}, norms {np.linalg.norm(v0, axis=0)}")


# ----------------------------------------------------------------------------
# Flavor-sector split of the gate-level simulation.  Between frame_in and the
# tail the circuit runs in the mass basis, and no gate there changes a flavor
# digit (K is diagonal, the twirl is the identity on flavor; checked at every
# readout).  So the state splits into 81 mass configurations c = (a_1..a_4),
# each evolved by the same gates.  The circuit also commutes with register
# permutations and the state is antisymmetric, so P_c psi = sgn(s) T_s P_s psi
# for the sorted configuration s of c (T_s = register transposition).  We
# therefore run the 15 sorted configurations (each a ProductSupportSim on the
# rows with those flavor digits; tensor ~ 20^4 instead of 60^4) and rebuild
# the full output as sum_s sum_{c ~ s} sgn * transpose(output_s).
def _sorted_configs():
    import itertools as it
    return [c for c in it.combinations_with_replacement(range(3), N)]


def _arrangements(s):
    """{c: (axes, sign)} for the distinct register arrangements c of the
    sorted configuration s; axes[m] = the register of s that goes to m."""
    import itertools as it
    out = {}
    for ax in it.permutations(range(N)):
        c = tuple(s[a] for a in ax)
        if c not in out:
            inv = sum(1 for x in range(N) for y in range(x + 1, N) if ax[x] > ax[y])
            out[c] = (ax, -1 if inv % 2 else 1)
    return out


def run_sym(asm, n_steps, rows0, amps0, tags0, record, label=""):
    L = asm.layout
    groups, xw = AY._groups(L)
    B = int(np.max(tags0)) + 1
    sim = AY.ProductSupportSim(L.k, groups, xw)
    sim.load_rows(rows0, amps0, tags0, B)
    res = {"states": {}, "leak": {}, "flavor_change": 0.0}
    res["prep_state"], res["prep_leak"] = sim.to_product(asm.tw, L)
    sim.run(asm.frame_in)
    fpos = [groups[g].index(L.regs[g][0]) for g in range(N)]
    subs = {}
    tot = np.zeros(B)
    for s in _sorted_configs():
        sel = [np.nonzero(sim.rows[g][:, fpos[g]] == s[g])[0] for g in range(N)]
        if any(len(x) == 0 for x in sel):
            continue
        sub = sim.copy()
        sub.rows = [sim.rows[g][sel[g]] for g in range(N)]
        sub.psi = np.ascontiguousarray(sim.psi[np.ix_(*sel)])
        subs[s] = sub
    arr = {s: _arrangements(s) for s in subs}
    # all 81 configurations accounted for, weight check at the split
    full = sim.norm2()
    for s, sub in subs.items():
        tot += len(arr[s]) * sub.norm2()
    res["split_norm_err"] = float(np.abs(tot - full).max())
    del sim
    tail = asm.tail()
    Bd = asm.body()

    def readout(tl):
        v = np.zeros((n_sp,) * N + (B,), dtype=complex)
        lk = np.zeros(B)
        for s, sub in subs.items():
            fd = max(float(np.any(sub.rows[g][:, fpos[g]] != s[g])) for g in range(N))
            res["flavor_change"] = max(res["flavor_change"], fd)
            c = sub.copy().run(tl)
            vs, ls = c.to_product(asm.tw, L)
            vs = vs.reshape((n_sp,) * N + (B,))
            for _, (ax, sg) in arr[s].items():
                v += sg * np.transpose(vs, tuple(ax) + (N,))
            lk += len(arr[s]) * ls
        return v.reshape(n_sp ** N, B), lk

    if 0 in record:
        res["states"][0], res["leak"][0] = readout(asm.frame_out)
    t0 = time.time()
    for j in range(1, n_steps + 1):
        for sub in subs.values():
            if asm.order == 1:
                sub.run(asm.kin_full)
            else:
                sub.run(asm.kin_half if j == 1 else asm.kin_full)
            sub.run(Bd)
        if j in record:
            res["states"][j], res["leak"][j] = readout(tail)
        if j <= 2 or j % 10 == 0:
            log(f"{label} step {j}/{n_steps}, {(time.time() - t0) / j:.1f} s/step, "
                f"supports {[len(r_) for r_ in next(iter(subs.values())).rows]}")
    res["pruned"] = float(sum(sub.pruned for sub in subs.values()))
    res["n_configs"] = len(subs)
    return res


T_CMP = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]       # states saved for circuit vs classical
SCR = os.path.join(HERE, "scratch")                # large state files (not kept)


def _metrics(t, v, ex, psi0, extra=None):
    pa = EV.apply_antisymmetrizer(v, n_sp, N)
    Na, Nx = AY.flavor_populations(v, M, N), AY.flavor_populations(ex, M, N)
    ne, nx = mode_populations(v)[0], mode_populations(ex)[0]
    ec, ecx = AY.loschmidt(psi0, v), AY.loschmidt(psi0, ex)
    d = dict(t=t, err=np.linalg.norm(v - ex, axis=0).tolist(),
             err_A=np.linalg.norm(pa - ex, axis=0).tolist(),
             leak_A=np.linalg.norm(v - pa, axis=0).tolist(),
             antisym_maxdev=np.abs(v - pa).max(axis=0).tolist(),
             fidelity=(np.abs(np.sum(ex.conj() * v, axis=0)) ** 2).tolist(),
             N_alpha=Na.T.tolist(), dN_alpha_max=np.abs(Na - Nx).max(axis=0).tolist(),
             n_e_mode=ne.T.tolist(), dn_e_mode_max=np.abs(ne - nx).max(axis=0).tolist(),
             echo=ec.tolist(), d_echo=np.abs(ec - ecx).tolist())
    d.update(extra or {})
    return d


class _Exact:
    def __init__(self):
        Z, H_S, S, self.Q = sector()
        self.psi0 = psi0_all()
        self.v0 = self.Q.conj().T @ self.psi0
        self.BE = EV.BlockEvolver(H_S)

    def __call__(self, t):
        return self.Q @ np.stack([self.BE.evolve(self.v0[:, i], t) for i in range(len(NAMES))], axis=1)


def sec_run(wname, dt, tmax=None):
    dt = float(dt)
    tmax = T if tmax is None else float(tmax)
    n = int(round(tmax / dt))
    every = int(round(T_REC / dt))
    rec = list(range(0, n + 1, every))
    enable_fast_cross(True)
    tw = TW.build_twirl(m)
    Wd, fuse = make_W(wname, tw)
    t0 = time.time()
    asm = AY.build_assembly(m, P, N, dt, order=ORDER, mode="nt", tw=tw, Wd=Wd, fuse=fuse)
    r, a, tg = prep_rows(asm)
    log(f"[run {wname} {dt}] built, {asm.k} qutrits, {asm.info['points_per_step']} points/step, "
        f"{len(asm.body().ops)} body ops, prep rows {len(r)}, {time.time() - t0:.0f} s")
    run = run_sym(asm, n, r, a, tg, rec, label=f"[run {wname} {dt}]")
    t_circ = time.time() - t0
    EX = _Exact()
    prep_err = float(np.abs(run["prep_state"] - EX.psi0).max())
    os.makedirs(SCR, exist_ok=True)
    rows = []
    for j in rec:
        t = round(j * dt, 12)
        v = run["states"][j]
        if any(abs(t - tc) < 1e-9 for tc in T_CMP):
            np.save(os.path.join(SCR, f"circ_{wname}_{dt}_t{t:g}.npy"), v)
        rows.append(_metrics(t, v, EX(t), EX.psi0, dict(j=j, leak_reg=np.maximum(run["leak"][j], 0.0).tolist())))
        run["states"][j] = None
    out = dict(W=wname, fuse=fuse, dt=dt, n_steps=n, order=ORDER, qutrits=asm.k,
               points_per_step=asm.info["points_per_step"], body_ops=len(asm.body().ops),
               prep_err=prep_err, prep_leak=float(np.max(run["prep_leak"])), pruned=run["pruned"],
               split_norm_err=run["split_norm_err"], flavor_change=run["flavor_change"],
               n_configs=run["n_configs"], seconds_circuit=t_circ, seconds_total=time.time() - t0, series=rows)
    fin = rows[-1]
    log(f"[run {wname} {dt}] t={tmax:g}: err_A {np.round(fin['err_A'], 6)}, max leak_A "
        f"{max(max(r_['leak_A']) for r_ in rows):.1e}, max reg leak {max(max(r_['leak_reg']) for r_ in rows):.1e}, "
        f"prep err {prep_err:.1e}, split {run['split_norm_err']:.1e}, {time.time() - t0:.0f} s")
    out["tmax"] = tmax
    dump(out, os.path.join(PARTS, f"run_{wname}_{dt}" + ("" if tmax == T else f"_tmax{tmax:g}") + ".json"))


def sec_classical(dt):
    """The classical collective product (qnu.evolution, ordering kg, order 2) at
    the T_CMP times; states to scratch/, err_A vs exact to parts/."""
    dt = float(dt)
    tw = TW.build_twirl(m)
    col = EV._Collective(m, P, N, tw, None, True, "kg")
    EX = _Exact()
    cl = EX.psi0.copy()
    os.makedirs(SCR, exist_ok=True)
    rows = []
    t0 = time.time()
    tprev = 0.0
    for tc in T_CMP:
        k = int(round((tc - tprev) / dt))
        if k:
            cl = col.run(cl, k * dt, k, ORDER)
        tprev = tc
        np.save(os.path.join(SCR, f"cl_{dt}_t{tc:g}.npy"), cl)
        ex = EX(tc)
        pa = EV.apply_antisymmetrizer(cl, n_sp, N)
        rows.append(dict(t=tc, err_A=np.linalg.norm(pa - ex, axis=0).tolist(),
                         leak_A=np.linalg.norm(cl - pa, axis=0).tolist()))
        log(f"[classical {dt}] t={tc}: err_A {np.round(rows[-1]['err_A'], 6)}, {time.time() - t0:.0f} s")
    dump(dict(dt=dt, series=rows, seconds=time.time() - t0), os.path.join(PARTS, f"classical_{dt}.json"))


def sec_compare():
    """|circuit - classical| at the T_CMP times for every saved pair."""
    out = {}
    for f in sorted(os.listdir(SCR)):
        if not f.startswith("circ_"):
            continue
        _, w, dt, tt = f[:-4].split("_")
        g = os.path.join(SCR, f"cl_{dt}_{tt}.npy")
        if not os.path.exists(g):
            continue
        d = float(np.abs(np.load(os.path.join(SCR, f)) - np.load(g)).max())
        out.setdefault(f"{w} {float(dt)}", {})[tt[1:]] = d
    for k, v in out.items():
        log(f"[compare] {k}: max |circuit - classical| over t in {sorted(v)}: {max(v.values()):.1e}")
    dump(out, os.path.join(PARTS, "compare.json"))


def sec_merge():
    res = dict(setup=dict(grid="11 modes (zmax 3, flux)", N=N, mu=P.mu, dm21=P.dm21, dm31=P.dm31,
                          angles_deg=[math.degrees(x) for x in P.angles], deltaCP_deg=math.degrees(P.deltaCP),
                          T=T, order=ORDER, ordering="kg",
                          states={k: dict(orbitals=v[0], modes=[list(m[o % M]) for o in v[0]],
                                          flavors=[o // M for o in v[0]], flavor_gate=v[1] is not None)
                                  for k, v in STATES.items()}))
    for f in sorted(os.listdir(PARTS)):
        d = json.load(open(os.path.join(PARTS, f)))
        if f == "plain.json":
            res["plain"] = d
        elif f == "exact.json":
            res["exact"] = d
        elif f.startswith("run_"):
            key = f"{d['W']} {d['dt']}" + ("" if d.get("tmax", T) == T else f" tmax{d['tmax']:g}")
            res.setdefault("runs", {})[key] = d
        elif f.startswith("classical_"):
            res.setdefault("classical", {})[str(d["dt"])] = d
        elif f == "compare.json":
            res["circuit_vs_classical"] = d
    summ = {}
    cmp_ = res.get("circuit_vs_classical", {})
    for key, d in res.get("runs", {}).items():
        s = d["series"]
        ck = " ".join(key.split()[:2])
        summ[key] = dict(t_end=s[-1]["t"], err_A_end=s[-1]["err_A"], fidelity_end=s[-1]["fidelity"],
                         max_d_classical=max(cmp_[ck].values()) if ck in cmp_ else None,
                         d_classical_times=sorted(float(x) for x in cmp_.get(ck, {})),
                         max_leak_A=max(max(r["leak_A"]) for r in s),
                         max_antisym_dev=max(max(r["antisym_maxdev"]) for r in s),
                         max_leak_reg=max(max(r["leak_reg"]) for r in s),
                         max_dN_alpha=max(max(r["dN_alpha_max"]) for r in s),
                         max_dn_e_mode=max(max(r["dn_e_mode_max"]) for r in s),
                         max_d_echo=max(max(r["d_echo"]) for r in s),
                         prep_err=d["prep_err"], split_norm_err=d["split_norm_err"],
                         flavor_change=d["flavor_change"], seconds=d["seconds_total"])

    def slope(dts_, errs):
        x = np.log(dts_)
        y = np.log(np.array(errs))
        return [float(np.polyfit(x, y[:, i], 1)[0]) for i in range(y.shape[1])]
    for w in ("c6c", "c6"):
        ks = sorted([k for k in summ if k.startswith(w + " ") and "tmax" not in k], key=lambda k: -float(k.split()[1]))
        if len(ks) >= 2:
            summ[f"{w} slope err_A(6)"] = slope([float(k.split()[1]) for k in ks], [summ[k]["err_A_end"] for k in ks])
    cl = res.get("classical", {})
    if len(cl) >= 2:
        ks = sorted(cl, key=lambda k: -float(k))
        summ["classical err_A(6)"] = {k: cl[k]["series"][-1]["err_A"] for k in ks}
        summ["classical slope err_A(6)"] = slope([float(k) for k in ks], [cl[k]["series"][-1]["err_A"] for k in ks])
    res["summary"] = summ
    dump(res, OUT)
    for k, v in summ.items():
        print(k, v)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"plain": lambda: sec_plain(), "exact": lambda: sec_exact(), "merge": lambda: sec_merge(),
     "run": lambda: sec_run(*a[1:4]), "classical": lambda: sec_classical(a[1]),
     "compare": lambda: sec_compare()}[a[0]]()
