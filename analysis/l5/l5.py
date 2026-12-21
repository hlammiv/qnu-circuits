"""L5: emulator runs of the assembled circuits.

  python3 analysis/l5/l5.py <section> [options]

Run from the qnu-circuits root.  Every section writes one file in parts/;
``merge`` builds l5.json.

Sections
--------
a2          L5a, N = 2: (A) collective (qnu.assembly), (B) pairwise with
            dE_tol = None (the model-(A) Hamiltonian; at N = 2 a single pair
            term) and dE_tol = 0.3 (model (B)), order 2, dt = 0.4 and 0.2 to
            t = 6.  Exact gate-level simulation of the whole circuit, then
            sampled shots (1e3 and 1e4) of the register readout, against exact
            Fock-sector evolution of the same model.
a4b         L5a, N = 4: (B) dE_tol = None and 0.3, dt = 0.4 and 0.2 (compiled
            gate-level simulator).
a4a         L5a, N = 4: (A) collective, dt = 0.4 (ProductSupportSim, ~1 h).
b  scale=S lam=L kind=phys|id state=eμ|ee [traj=400] [spt=10] [nsteps=15]
            L5b: noisy trajectories (qnu.noise) of the N = 2 (B, dE_tol = None)
            circuit, dt = 0.4, steps 1..nsteps; noise = BASE.scaled(S * L)
            (readout unscaled); kind 'id' runs the identity circuit (dt = 0,
            same gates) for decoherence renormalization.
counts      L5c: gate counts / durations of the N = 2 circuits (11-mode and
            4-mode grids), (A) and (B).
merge       parts -> l5.json.
"""
import json
import math
import os
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, evolution as EV, nbody as NB  # noqa: E402
from qnu import assembly as AY, assembly_b as AB, twirl as TW, stateprep as SP  # noqa: E402
from qnu import noise as NZ  # noqa: E402

PARTS = os.path.join(HERE, "parts")
os.makedirs(PARTS, exist_ok=True)
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
T_END = 6.0
M11 = [tuple(z) for z in grid.modes(3, True)]
M = len(M11)
ZI = {z: i for i, z in enumerate(M11)}
NSP = 3 * M

# initial states: (sorted orbitals s = alpha M + m)
LO2 = [(1, -1), (1, 1)]                                  # Z = (2, 0)
LO4 = [(1, -1), (1, 0), (1, 1), (3, 0)]                  # Z = (6, 0)  (L2a)


def orbs(lo, flav):
    return tuple(sorted(a * M + ZI[z] for z, a in zip(lo, flav)))


STATES = {2: {"ee": orbs(LO2, (0, 0)), "eμ": orbs(LO2, (0, 1))},
          4: {"eeee": orbs(LO4, (0, 0, 0, 0)), "eeμμ": orbs(LO4, (0, 1, 0, 1))}}   # as L2a

# ---------------------------------------------------------------- noise model
# Representative current superconducting-qutrit numbers (see RESULTS.md):
#   2q: CZ-dagger process fidelity 0.973, 580 ns (Goss et al. 2022);
#   1q: 1e-3 error, 50 ns; T1(1->0) = 60 us, T1(2->1) = 30 us;
#   readout: 2-6 % assignment error, |2> -> |1> the largest.
RO = ((0.97, 0.03, 0.01),
      (0.02, 0.95, 0.06),
      (0.01, 0.02, 0.93))
BASE = NZ.NoiseModel(p1=1e-3, p2=0.027, t1g=0.05, t2g=0.58, T1_10=60.0, T1_21=30.0, readout=RO)
DT_B = 0.4


def log(*a):
    print(*a, flush=True)


def _js(o):
    return o.tolist() if hasattr(o, "tolist") else float(o)


def dump(obj, name):
    with open(os.path.join(PARTS, name), "w") as fh:
        json.dump(obj, fh, default=_js)


def opts_of(argv):
    return dict(a.split("=", 1) for a in argv if "=" in a)


# ---------------------------------------------------------------- observables
def obs_from_psi(psi, N):
    """Exact observables of a product-space vector: n_alpha (3,) = N_alpha / N,
    mode occupations (M,) (sum = N)."""
    p = np.abs(np.asarray(psi).reshape((3, M) * N)) ** 2
    p = p / p.sum()
    nf, nm = np.zeros(3), np.zeros(M)
    for r in range(N):
        ax_f = tuple(a for a in range(2 * N) if a != 2 * r)
        ax_m = tuple(a for a in range(2 * N) if a != 2 * r + 1)
        nf += p.sum(axis=ax_f)
        nm += p.sum(axis=ax_m)
    return nf / N, nm


def shots_from_psi(psi, N, S, rng):
    """S shots of the register readout: (S, N) flavor, (S, N) mode."""
    p = np.abs(np.asarray(psi).ravel()) ** 2
    p = p / p.sum()
    idx = rng.choice(p.size, size=S, p=p)
    s = np.stack(np.unravel_index(idx, (NSP,) * N), axis=1)
    return s // M, s % M


def shot_obs(flav, mode, N, w=None):
    """Means and standard errors of n_alpha and mode occupations from shots."""
    S = len(flav)
    xf = np.stack([(flav == a).mean(axis=1) for a in range(3)], axis=1)        # (S, 3)
    xm = np.stack([(mode == m).sum(axis=1) for m in range(M)], axis=1)         # (S, M)
    se = lambda x: x.std(axis=0, ddof=1) / math.sqrt(max(S, 1))  # noqa: E731
    return dict(n=xf.mean(0), n_se=se(xf), occ=xm.mean(0), occ_se=se(xm), shots=S)


def exact_series(N, orb_list, dE, times):
    """{state: (len(times), n_sp^N)} exact evolution of the Slater determinants."""
    psi0 = np.stack([AY.slater_state(o, NSP) for o in orb_list], axis=1)
    T0 = psi0[:, 0].reshape((NSP,) * N)
    occ = np.unravel_index(np.argmax(np.abs(T0)), T0.shape)
    Z = tuple(int(x) for x in np.sum([M11[o % M] for o in occ], axis=0))
    H_S, S = NB.sector_H(M11, P, N, Z, dE_tol=dE)
    Q = NB.first_quantized_isometry(S)
    v0 = Q.conj().T @ psi0
    BE = EV.BlockEvolver(H_S)
    out = []
    for i in range(psi0.shape[1]):
        V = BE.evolve_times(v0[:, i], times)                  # (nt, dim)
        out.append(np.asarray((Q @ V.T).T))
    return out, Z, S.dim, psi0


# ============================================================================ L5a
def l5a_compare(N, circ, dE, dt, states_by_step, orb_list, names, rng, extra=None, exact=None):
    """Shot emulation of recorded circuit outputs vs exact.  ``exact`` =
    (ex, Z, dim, psi0) overrides the Slater-determinant reference."""
    n = int(round(T_END / dt))
    times = dt * np.arange(n + 1)
    ex, Z, dim, psi0 = exact if exact is not None else exact_series(N, orb_list, dE, times)
    rec = dict(N=N, circuit=circ, dE=dE, dt=dt, n_steps=n, sector=Z, dim=dim, t=times,
               states={}, **(extra or {}))
    for i, name in enumerate(names):
        r = dict(exact_n=[], exact_occ=[], exact_echo=[], circ_n=[], circ_occ=[], circ_echo=[],
                 fid_vs_exact=[], norm=[], shots={})
        for S in (1000, 10000):
            r["shots"][S] = dict(n=[], n_se=[], occ=[], occ_se=[], echo=[], echo_se=[])
        for j in range(n + 1):
            v = states_by_step[j][:, i]
            nrm = float(np.linalg.norm(v))
            nf, nm = obs_from_psi(ex[i][j], N)
            cf, cm = obs_from_psi(v, N)
            echo_ex = float(abs(np.vdot(psi0[:, i], ex[i][j])) ** 2)
            echo_c = float(abs(np.vdot(psi0[:, i], v)) ** 2)
            r["exact_n"].append(nf); r["exact_occ"].append(nm); r["exact_echo"].append(echo_ex)
            r["circ_n"].append(cf); r["circ_occ"].append(cm); r["circ_echo"].append(echo_c)
            r["fid_vs_exact"].append(float(abs(np.vdot(ex[i][j], v)) ** 2 / nrm ** 2))
            r["norm"].append(nrm)
            for S in (1000, 10000):
                f, m = shots_from_psi(v, N, S, rng)
                o = shot_obs(f, m, N)
                hits = rng.random(S) < echo_c / nrm ** 2
                d = r["shots"][S]
                d["n"].append(o["n"]); d["n_se"].append(o["n_se"])
                d["occ"].append(o["occ"]); d["occ_se"].append(o["occ_se"])
                d["echo"].append(hits.mean()); d["echo_se"].append(hits.std(ddof=1) / math.sqrt(S))
        en, cn = np.array(r["exact_n"]), np.array(r["circ_n"])
        r["max_err_n_circ"] = float(np.abs(en - cn).max())
        r["max_err_occ_circ"] = float(np.abs(np.array(r["exact_occ"]) - np.array(r["circ_occ"])).max())
        for S in (1000, 10000):
            d = r["shots"][S]
            dn = np.abs(np.array(d["n"]) - en)
            pull = dn / np.maximum(np.array(d["n_se"]), 1e-12)
            pull_c = np.abs(np.array(d["n"]) - cn) / np.maximum(np.array(d["n_se"]), 1e-12)
            d["max_err_n"] = float(dn.max())
            d["median_pull_vs_circuit"] = float(np.median(pull_c[1:]))
            d["frac_within_2se_vs_circuit"] = float(np.mean(pull_c[1:] <= 2))
            d["frac_within_2se_vs_exact"] = float(np.mean(pull[1:] <= 2))
        rec["states"][name] = r
        log(f"  {circ} N={N} dE={dE} dt={dt} {name}: max|n circ-exact| {r['max_err_n_circ']:.2e}, "
            f"F(6) {r['fid_vs_exact'][-1]:.4f}, 1e4 shots max|n-exact| "
            f"{r['shots'][10000]['max_err_n']:.3f}, within 2se of circuit "
            f"{r['shots'][10000]['frac_within_2se_vs_circuit']:.2f}")
    return rec


def run_b(N, dE, dt, names):
    asm = AB.build_assembly_b(M11, P, N, dt, dE, order=2)
    orb_list = [STATES[N][s] for s in names]
    n = int(round(T_END / dt))
    r = AB.run_compiled(asm, n, rows0=AB.sorted_rows_b(asm, orb_list))
    extra = dict(prep_leak=float(r["prep_leak"].max()), piece_leak=float(r["piece_leak"]),
                 k=asm.k)
    return r["states"], orb_list, extra


def run_a(N, dt, names):
    asm = AY.build_assembly(M11, P, N, dt, order=2)
    orb_list = [STATES[N][s] for s in names]
    n = int(round(T_END / dt))
    r = AY.run_evolution(asm, n, rows0=AY.sorted_rows(asm, orb_list))
    extra = dict(prep_leak=float(np.max(r["prep_leak"])),
                 leak=max(float(np.max(v)) for v in r["leak"].values()), k=asm.k)
    return r["states"], orb_list, extra


def sec_a(N, which):
    rng = np.random.default_rng(100 + N)
    names = list(STATES[N])
    out = []
    for circ, dE, dt in which:
        t0 = time.time()
        if circ == "A":
            st, ol, ex = run_a(N, dt, names)
        else:
            st, ol, ex = run_b(N, dE, dt, names)
        ex["seconds"] = time.time() - t0
        out.append(l5a_compare(N, circ, dE, dt, st, ol, names, rng, ex))
        log(f"[a{N}] {circ} dE={dE} dt={dt} done in {time.time() - t0:.0f} s")
    return out


def sec_a4a(dt=0.4):
    """N = 4 (A): the L2a gate-level machinery (C9d prep, C6c W with SUM fusion,
    flavor-split ProductSupportSim), imported from analysis/l2a/l2a.py
    unchanged; the L2a states eeee, eemumu, coherent."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("l2a_mod", os.path.join(HERE, "..", "l2a", "l2a.py"))
    L2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(L2)
    L2.enable_fast_cross(True)
    t0 = time.time()
    tw = TW.build_twirl(M11)
    Wd, fuse = L2.make_W("c6c", tw)
    asm = AY.build_assembly(M11, P, 4, dt, order=2, mode="nt", tw=tw, Wd=Wd, fuse=fuse)
    r, a, tg = L2.prep_rows(asm)
    n = int(round(T_END / dt))
    run = L2.run_sym(asm, n, r, a, tg, list(range(n + 1)), label="[a4a]")
    psi0 = L2.psi0_all()
    Z, H_S, S, Q = L2.sector()
    BE = EV.BlockEvolver(H_S)
    v0 = Q.conj().T @ psi0
    times = dt * np.arange(n + 1)
    ex = [np.asarray((Q @ BE.evolve_times(v0[:, i], times).T).T) for i in range(psi0.shape[1])]
    extra = dict(prep_leak=float(np.max(run["prep_leak"])), k=asm.k, W="c6c", fuse=fuse,
                 leak=max(float(np.max(v)) for v in run["leak"].values()),
                 split_norm_err=run["split_norm_err"], seconds=time.time() - t0)
    names = ["eeee", "eemumu", "coh"]
    rec = l5a_compare(4, "A", None, dt, run["states"], None, names, np.random.default_rng(404),
                      extra, exact=(ex, Z, S.dim, psi0))
    return [rec]


# ============================================================================ L5b
class Decoder:
    """Shot decoding for the N-register (B) layout."""

    def __init__(self, asm):
        self.asm = asm
        self.N, self.n = asm.N, asm.n
        self.lut = -np.ones(3 ** (2 * asm.n), dtype=np.int64)
        for i, z in enumerate(asm.modes):
            c = 0
            for l in reversed(SP.z1_code(z, asm.n)):
                c = 3 * c + l
            self.lut[c] = i
        self.z = np.array(asm.modes)

    def decode(self, S):
        """flavor (S, N), mode (S, N; -1 = invalid code), anc_clean (S,)."""
        a = self.asm
        fl = np.stack([S[:, R[0]] for R in a.regs], axis=1).astype(np.int64)
        md = []
        for R in a.regs:
            c = np.zeros(len(S), dtype=np.int64)
            for q in reversed(R[1:]):
                c = 3 * c + S[:, q]
            md.append(self.lut[c])
        md = np.stack(md, axis=1)
        anc = ~np.any(S[:, a.shared] != 0, axis=1)
        return fl, md, anc

    def flags(self, fl, md, anc, Z0):
        valid = np.all(md >= 0, axis=1)
        zs = self.z[np.maximum(md, 0)].sum(axis=1)
        zok = valid & np.all(zs == np.array(Z0), axis=1)
        s = fl * M + np.maximum(md, 0)
        pauli = np.ones(len(fl), bool)
        for i in range(self.N):
            for j in range(i + 1, self.N):
                pauli &= s[:, i] != s[:, j]
        return dict(anc=anc, code=valid, Z=zok, pauli=pauli, all=anc & valid & zok & pauli)


def d_values(N, Z0):
    """Decoherence values of n_alpha and occupations: uniform over the
    register configurations that pass the code / Z / Pauli post-selection."""
    import itertools
    cfg = [c for c in itertools.product(range(NSP), repeat=N)
           if len(set(c)) == N and tuple(np.sum([M11[s % M] for s in c], axis=0)) == tuple(Z0)]
    c = np.array(cfg)
    occ = np.array([(c % M == m).sum(axis=1).mean() for m in range(M)])
    nf = np.array([(c // M == a).mean() for a in range(3)])
    return nf, occ, len(cfg)


def identity_version(C, C2):
    """The identity circuit for decoherence renormalization (Turro et al.:
    'same structure, identity action'): C with every gate whose matrix depends
    on dt (differs from the same gate of C2, built at another dt) replaced by
    the identity.  All fixed gates (W, adders, flags, frames, SUMs) stay, so
    the noise acts on the same gate sequence; the dt-dependent gates are the
    diagonal phase rotations, which are virtual on the hardware model."""
    if len(C.ops) != len(C2.ops):
        raise ValueError("circuits differ in structure")
    out = type(C)(C.k)
    for a, b in zip(C.ops, C2.ops):
        if a.targets != b.targets or a.U.shape != b.U.shape:
            raise ValueError("circuits differ in structure")
        if np.allclose(a.U, b.U, atol=1e-12):
            out.ops.append(a)
        else:
            out.ops.append(type(a)("gate", U=np.eye(a.U.shape[0], dtype=complex), targets=a.targets,
                                   controls=a.controls, control_values=a.control_values,
                                   label="id:" + a.label))
    return out


def overlap_fid(sim, ref):
    """mean over trajectories of |<ref|traj>|^2 (both on the full k qutrits)."""
    pw = 3 ** np.arange(sim.k - 1, -1, -1, dtype=np.int64)
    rk = ref.rows.astype(np.int64) @ pw
    ra = ref.amps[ref.tags == 0]
    rk = rk[ref.tags == 0]
    order = np.argsort(rk)
    rk, ra = rk[order], ra[order]
    sk = sim.rows.astype(np.int64) @ pw
    pos = np.clip(np.searchsorted(rk, sk), 0, len(rk) - 1)
    hit = rk[pos] == sk
    ov = np.zeros(sim.B, dtype=complex)
    np.add.at(ov, sim.tags[hit], np.conj(ra[pos[hit]]) * sim.amps[hit])
    return float(np.mean(np.abs(ov) ** 2)), np.abs(ov) ** 2


def sec_b(o):
    scale, lam = float(o["scale"]), float(o.get("lam", 1))
    kind, state = o.get("kind", "phys"), o.get("state", "eμ")
    n_traj, spt, nst = int(o.get("traj", 400)), int(o.get("spt", 10)), int(o.get("nsteps", 15))
    seed = int(o.get("seed", 0))
    fam = o.get("fam", "all")
    model = BASE.scaled(scale * lam)
    if fam == "gate":            # gate errors only (no T1)
        model = NZ.NoiseModel(**{**model.__dict__, "T1_10": math.inf, "T1_21": math.inf})
    elif fam == "T1":            # T1 only (no gate errors)
        model = NZ.NoiseModel(**{**model.__dict__, "p1": 0.0, "p2": 0.0})
    fmin = float(o.get("fmin", 0.005))
    dt = DT_B
    asm = AB.build_assembly_b(M11, P, 2, dt, None, order=2)
    rows0 = AB.sorted_rows_b(asm, [STATES[2][state]])
    dec = Decoder(asm)
    Z0 = tuple(int(x) for x in np.sum([M11[s % M] for s in STATES[2][state]], axis=0))
    rng = np.random.default_rng(zlib.crc32(f"{fam}/{scale}/{lam}/{kind}/{state}/{seed}".encode()))
    prune = float(o.get("prune", 1e-8))
    sim = NZ.TrajectorySim(asm.k, model, n_traj, rows0, rng=rng, prune=prune)
    ref = NZ.TrajectorySim(asm.k, NZ.NoiseModel(), 1, rows0)
    segs = asm.segments(nst)
    tail = asm.tail()
    if kind == "id":
        asm2 = AB.build_assembly_b(M11, P, 2, dt / 2, None, order=2)
        segs = [(nm, identity_version(C, C2), j) for (nm, C, j), (_, C2, _) in
                zip(segs, asm2.segments(nst))]
        tail = identity_version(tail, asm2.tail())
    inv_prep = asm.prep.inverse()
    rec = dict(scale=scale, lam=lam, kind=kind, state=state, n_traj=n_traj, spt=spt, dt=dt,
               prune=prune, fam=fam, fmin=fmin,
               model={k: v for k, v in model.__dict__.items()}, Z0=Z0, steps=[])
    t0 = time.time()
    done = 0

    def readout(j):
        c = sim.copy().run(tail)
        cr = ref.copy().run(tail)
        F, _ = overlap_fid(c, cr)
        e = c.copy().run(inv_prep)
        e.finish()
        c.finish()
        S = c.sample(spt)
        Sr = c.sample(spt, readout=False)
        Se = e.sample(spt)
        fl, md, anc = dec.decode(S)
        fg = dec.flags(fl, md, anc, Z0)
        flr, mdr, ancr = dec.decode(Sr)
        fgr = dec.flags(flr, mdr, ancr, Z0)
        echo = np.all(Se == rows0[0], axis=1)
        # flavor histograms per register (all shots and post-selected)
        h_all = [np.bincount(fl[:, r], minlength=3) for r in range(2)]
        h_ps = [np.bincount(fl[fg["all"], r], minlength=3) for r in range(2)]
        occ_ps = [int(((md[fg["all"]] == m).sum())) for m in range(M)]
        occ_all = [int(((md == m).sum())) for m in range(M)]
        h_ps_noro = [np.bincount(flr[fgr["all"], r], minlength=3) for r in range(2)]
        # per-trajectory groups for bootstrap: counts per trajectory
        traj = np.repeat(np.arange(n_traj), spt)
        nfe_t = np.stack([np.bincount(traj, (fl == a).mean(axis=1), minlength=n_traj)
                          for a in range(3)])
        nfe_ps_t = np.stack([np.bincount(traj, fg["all"] * (fl == a).mean(axis=1),
                                         minlength=n_traj) for a in range(3)])
        acc_t = np.bincount(traj, fg["all"], minlength=n_traj)
        echo_t = np.bincount(traj, echo, minlength=n_traj)
        rec["steps"].append(dict(
            j=j, t=j * DT_B, F=F, duration_us=c.duration, max_rows=sim.max_rows,
            mean_err=float(sim.n_err.mean()), mean_jump=float(sim.n_jump.mean()),
            pruned_max=float(c.pruned.max()), rows=len(sim.rows),
            accept={k: float(v.mean()) for k, v in fg.items()},
            accept_noro=float(fgr["all"].mean()),
            h_all=[h.tolist() for h in h_all], h_ps=[h.tolist() for h in h_ps],
            h_ps_noro=[h.tolist() for h in h_ps_noro],
            occ_ps=occ_ps, occ_all=occ_all, echo=float(echo.mean()),
            nfe_t=nfe_t.tolist(), nfe_ps_t=nfe_ps_t.tolist(), acc_t=acc_t.tolist(),
            echo_t=echo_t.tolist()))
        log(f"  step {j}: F {F:.3f} acc {fg['all'].mean():.3f} echo {echo.mean():.3f} "
            f"n_e(ps) {np.sum([h[0] for h in h_ps]) / max(1, np.sum(h_ps)):.3f} "
            f"rows {len(sim.rows)} errs {sim.n_err.mean():.1f} jumps {sim.n_jump.mean():.1f} "
            f"{time.time() - t0:.0f} s")
        return F

    tail = TW.merge_1q(tail)
    for name, C, j in segs:
        if name == "frame_out" or (name.startswith("K(0.5)") and done == nst):
            continue
        C = TW.merge_1q(C)
        sim.run(C)
        ref.run(C)
        if j:
            done = j
            if readout(j) < fmin:
                break
    rec["seconds"] = time.time() - t0
    dump(rec, f"b_{fam}_{state}_{kind}_s{scale:g}_l{lam:g}_seed{seed}.json")


# ============================================================================ L5c
def sec_counts():
    out = {}
    M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]
    for gname, modes in (("11-mode", M11), ("4-mode", M4)):
        for circ, dE in (("B", None), ("B", 0.3), ("A", None)):
            t0 = time.time()
            try:
                if circ == "A":
                    asm = AY.build_assembly(modes, P, 2, DT_B, order=2)
                    cnt = lambda n: AY.count_assembly(asm, n)  # noqa: E731
                else:
                    asm = AB.build_assembly_b(modes, P, 2, DT_B, dE, order=2)
                    cnt = lambda n: AB.count_b(asm, n)  # noqa: E731
            except Exception as e:      # noqa: BLE001
                log(gname, circ, dE, "failed", repr(e))
                continue
            c1, c2 = cnt(1), cnt(2)
            per = {k: c2[k] - c1[k] for k in ("sum", "depth2", "n1", "n_ops")}
            off = {k: c1[k] - per[k] for k in per}
            # duration of the schedule (noise-free clock of qnu.noise, BASE durations)
            dur = []
            for nst in (1, 2):
                C = asm.circuit(nst)
                S = NZ.TrajectorySim(asm.k, NZ.NoiseModel(t1g=BASE.t1g, t2g=BASE.t2g), 1,
                                     np.zeros((1, asm.k), np.int8))
                S.run(TW.merge_1q(C))
                dur.append(S.duration)
            key = f"{gname}/{circ}/{dE}"
            out[key] = dict(per_step=per, offset=off, qutrits=asm.k,
                            duration_us_per_step=dur[1] - dur[0],
                            duration_us_offset=2 * dur[0] - dur[1])
            log(key, out[key], f"{time.time() - t0:.0f} s")
    dump(out, "counts.json")


# ============================================================================ merge
def _ro_correct(h, Ainv):
    """Single-qutrit readout correction of a flavor histogram (clipped, renormalized)."""
    v = Ainv @ np.asarray(h, float)
    v = np.clip(v, 0, None)
    return v / max(v.sum(), 1e-300)


def _pipelines(st, Ainv):
    """n_alpha (3,) per pipeline from one recorded step of sec_b."""
    h_all, h_ps = np.array(st["h_all"], float), np.array(st["h_ps"], float)
    raw = h_all.sum(0) / h_all.sum()
    ps = h_ps.sum(0) / max(h_ps.sum(), 1)
    psro = np.mean([_ro_correct(h, Ainv) for h in h_ps], axis=0)
    # bootstrap standard error of the post-selected n_alpha over trajectories
    rng = np.random.default_rng(1)
    nt, acc = np.array(st["nfe_ps_t"], float), np.array(st["acc_t"], float)
    B = acc.size
    bs = []
    for _ in range(200):
        i = rng.integers(0, B, B)
        bs.append(nt[:, i].sum(1) / max(acc[i].sum(), 1))
    se = np.std(bs, axis=0)
    return dict(raw=raw, ps=ps, psro=psro, se=se)


def summarize(parts, a2):
    """L5b pipelines vs exact and vs the noiseless circuit, per noise setting."""
    A = np.array(RO, float)
    Ainv = NZ.readout_inverse(A)
    ref = next(r for r in a2 if r["circuit"] == "B" and r["dE"] is None and abs(r["dt"] - DT_B) < 1e-9)
    R = ref["states"]["eμ"]
    ex_n, circ_n = np.array(R["exact_n"]), np.array(R["circ_n"])
    ex_echo, circ_echo = np.array(R["exact_echo"]), np.array(R["circ_echo"])
    ex_occ, circ_occ = np.array(R["exact_occ"]), np.array(R["circ_occ"])
    n0, occ0 = ex_n[0], ex_occ[0]
    d = 1 / 3
    _, d_occ, _ = d_values(2, (2, 0))
    asm = AB.build_assembly_b(M11, P, 2, DT_B, None, order=2)
    lv = AB.sorted_rows_b(asm, [STATES[2]["eμ"]])[0]
    ro_echo = float(np.prod([A[l, l] for l in lv]))          # P(read rows0 | rows0)
    out = {}
    runs = {(p["fam"], p["scale"], p["lam"], p["kind"]): p for k, p in parts.items()
            if k.startswith("b_")}
    for (fam, sc, lam, kind), p in sorted(runs.items()):
        if kind != "phys" or lam != 1:
            continue
        key = f"{fam}/{sc:g}"
        idr = runs.get((fam, sc, 1.0, "id"))
        zr = {l: runs.get((fam, sc, l, "phys")) for l in (1.0, 2.0, 3.0)}
        steps = []
        for st in p["steps"]:
            j = st["j"]
            pl = _pipelines(st, Ainv)
            row = dict(j=j, t=st["t"], F=st["F"], accept=st["accept"]["all"],
                       accept_flags=st["accept"], accept_noro=st["accept_noro"],
                       mean_err=st["mean_err"], mean_jump=st["mean_jump"],
                       pruned_max=st.get("pruned_max", 0.0), se=pl["se"].tolist(),
                       echo_raw=st["echo"], echo_exact=float(ex_echo[j]), echo_circ=float(circ_echo[j]),
                       n_exact=ex_n[j].tolist(), n_circ=circ_n[j].tolist())
            for name in ("raw", "ps", "psro"):
                row[f"n_{name}"] = pl[name].tolist()
            shots = p["n_traj"] * p["spt"]
            occ_raw = np.array(st["occ_all"], float) / shots
            occ_ps = np.array(st["occ_ps"], float) / max(st["accept"]["all"] * shots, 1)
            row.update(occ_exact=ex_occ[j].tolist(), occ_circ=circ_occ[j].tolist(),
                       o_raw=occ_raw.tolist(), o_ps=occ_ps.tolist(),
                       echo_ro=st["echo"] / ro_echo)
            if idr is not None:
                sid = next((x for x in idr["steps"] if x["j"] == j), None)
                if sid is not None:
                    pid = _pipelines(sid, Ainv)["psro"]
                    dr = NZ.decoherence_renorm(pl["psro"], pid, n0, d)
                    row["n_psro_dr"] = dr.tolist()
                    row["dr_factor"] = ((n0 - d) / (pid - d)).tolist()
                    row["echo_dr"] = st["echo"] / max(sid["echo"], 1e-300)
                    row["F_id"] = sid["F"]
                    oid = np.array(sid["occ_ps"], float) / max(sid["accept"]["all"] * shots, 1)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        fac = np.where(np.abs(oid - d_occ) > 1e-9, (occ0 - d_occ) / (oid - d_occ), 1.0)
                    row["o_ps_dr"] = (d_occ + fac * (occ_ps - d_occ)).tolist()
            ovals = []
            for l in (1.0, 2.0):
                r_ = zr[l]
                sl = None if r_ is None else next((x for x in r_["steps"] if x["j"] == j), None)
                if sl is None:
                    break
                ovals.append(np.array(sl["occ_ps"], float) / max(sl["accept"]["all"] * shots, 1))
            if len(ovals) == 2:
                row["o_zne_lin"] = (2 * ovals[0] - ovals[1]).tolist()
            vals = []
            for l in (1.0, 2.0, 3.0):
                r_ = zr[l]
                sl = None if r_ is None else next((x for x in r_["steps"] if x["j"] == j), None)
                if sl is None:
                    break
                vals.append(_pipelines(sl, Ainv)["psro"])
            if len(vals) >= 2:
                row["n_zne_lin"] = [NZ.richardson([1, 2], [v[a] for v in vals[:2]]) for a in range(3)]
            if len(vals) == 3:
                row["n_zne_rich"] = [NZ.richardson([1, 2, 3], [v[a] for v in vals]) for a in range(3)]
            for k_ in [k for k in row if k.startswith("n_") and k not in ("n_exact", "n_circ")]:
                v = np.array(row[k_])
                row["err_" + k_[2:]] = float(np.abs(v - ex_n[j]).max())
                row["errc_" + k_[2:]] = float(np.abs(v - circ_n[j]).max())
            for k_ in [k for k in row if k.startswith("o_")]:
                v = np.array(row[k_])
                row["oerr_" + k_[2:]] = float(np.abs(v - ex_occ[j]).max())
            for k_ in ("echo_raw", "echo_ro", "echo_dr"):
                if k_ in row:
                    row["eerr_" + k_[5:]] = float(abs(row[k_] - ex_echo[j]))
            steps.append(row)
        out[key] = dict(fam=fam, scale=sc, p2=p["model"]["p2"], p1=p["model"]["p1"],
                        T1_10=p["model"]["T1_10"], T1_21=p["model"]["T1_21"], steps=steps,
                        seconds=p.get("seconds"), n_traj=p["n_traj"], spt=p["spt"])
    return out


def sec_merge():
    res = {"setup": dict(grid="z_max=3 flux, 11 modes", mu=P.mu, dm21=P.dm21, dm31=P.dm31,
                         T=T_END, base_noise=BASE.__dict__, readout=RO, dt_noise=DT_B,
                         states={str(k): {s: list(v) for s, v in d.items()}
                                 for k, d in STATES.items()})}
    parts = {}
    for f in sorted(os.listdir(PARTS)):
        parts[f[:-5]] = json.load(open(os.path.join(PARTS, f)))
    for k in ("a2", "a4b", "a4a", "counts"):
        if k in parts:
            res[k] = parts[k]
    if "a2" in parts:
        res["l5b"] = summarize(parts, parts["a2"])
        res["l5b_runs"] = {k: {kk: v for kk, v in p.items() if kk != "steps"} |
                           {"steps": [{kk: vv for kk, vv in s_.items()
                                       if kk not in ("nfe_t", "nfe_ps_t", "acc_t", "echo_t")}
                                      for s_ in p["steps"]]}
                           for k, p in parts.items() if k.startswith("b_")}
    nf, occ, ncfg = d_values(2, (2, 0))
    res["d_values_N2"] = dict(n=nf, occ=occ, n_configs=ncfg)
    with open(os.path.join(HERE, "l5.json"), "w") as fh:
        json.dump(res, fh, default=_js)
    log("merged", len(parts))


if __name__ == "__main__":
    sec = sys.argv[1]
    o = opts_of(sys.argv[2:])
    if sec == "a2":
        dump(sec_a(2, [("A", None, 0.4), ("A", None, 0.2), ("B", None, 0.4), ("B", None, 0.2),
                       ("B", 0.3, 0.4), ("B", 0.3, 0.2)]), "a2.json")
    elif sec == "a4b":
        dump(sec_a(4, [("B", None, 0.4), ("B", None, 0.2), ("B", 0.3, 0.4), ("B", 0.3, 0.2)]),
             "a4b.json")
    elif sec == "a4a":
        dump(sec_a4a(float(o.get("dt", 0.4))), "a4a.json")
    elif sec == "b":
        sec_b(o)
    elif sec == "counts":
        sec_counts()
    elif sec == "merge":
        sec_merge()
    else:
        raise SystemExit(__doc__)
