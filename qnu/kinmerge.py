"""C2e: merging the kinetic diagonals into the boundary phases of the (B)
pair terms (opt-in; nothing else in the package changes).

In the mass basis a (B) Trotter step is N kinetic diagonals D_r(tau) (one per
register, C2 walk) and pair terms P_ij = A^dag Phi [...] Phi^dag A
(:func:`qnu.muxw.pair_term_mux2`, ``phase='union'``).  D_r commutes with every
pair term that does not touch register r, and with the adder A of a pair
term whose z1 slot is r (A only writes the z2 register).  So D_r can be moved
next to Phi^dag (start of the first pair term touching r after the kinetic
layer) or next to Phi (end of the last one before it), provided r sits in that
pair term's z1 slot (P_ij is symmetric in i, j, so the slot is a free
choice per pair-term instance).  There the two diagonals are merged:

  * every form of the z1 trits alone that Phi's SUM walk already visits
    (``free`` forms) carries part of D at no SUM cost; when Phi has a phase
    gate at that point the two rotations fuse (:func:`qnu.twirl.merge_1q`);
  * D's single-wire phases on the z1 trits fuse with Phi's;
  * the rest of D is a C2d walk (:func:`qnu.kinetic.search_walk`) that only
    has to span D's phase space (``span``) on top of the single-wire and free
    forms.

Placement (:func:`merge_plan`): given the z1 register of every pair-term
instance, D_r of a kinetic layer is absorbed iff the last instance touching r
before the layer, or the first one after it, has z1 = r (end / start merge);
the z1 choices maximise the number absorbed (coordinate descent, 24
deterministic restarts).  Unabsorbed D stay standalone C2 walks.

Verification is by exact gate-level simulation (every piece compiled from its
gates on all physical rows, as :func:`qnu.assembly_b.run_compiled`):
:func:`run_merged` vs :func:`qnu.assembly_b.classical_states`
(``tests/test_kinmerge.py``, ``analysis/c2de``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import assembly_b as AB
from . import kinetic as KN
from . import pairterm as PTm
from . import qutrit_sim as qs
from . import stateprep as SP
from . import twirl as TW
from .qutrit_sim import Circuit, SUM, SUM_DAG

__all__ = ["track_forms", "free_forms", "merge_boundary", "merge_plan", "MergedB",
           "build_merged_b", "run_merged", "census_merged"]


# ----------------------------------------------------------------------------
# forms visited by a diagonal walk circuit
# ----------------------------------------------------------------------------
def track_forms(C: Circuit, wires: Sequence[int]) -> list:
    """[(pos, wire, form, is_phase)] for a circuit of SUM / SUM^dag and
    single-qutrit diagonals: before op ``pos`` (pos = len(ops): at the end)
    wire holds the linear form ``form`` (coefficients over ``wires``);
    ``is_phase`` marks the op at ``pos`` being a 1q gate on that wire."""
    wires = list(wires)
    idx = {w: i for i, w in enumerate(wires)}
    F = {w: tuple(1 if j == i else 0 for j in range(len(wires))) for w, i in idx.items()}
    out = []
    for pos, op in enumerate(C.ops):
        if op.controls:
            raise ValueError("controlled op in a diagonal")
        if len(op.targets) == 1:
            w = op.targets[0]
            if w in idx:
                out.append((pos, w, F[w], True))
            continue
        c, t = op.targets
        if np.array_equal(op.U, SUM):
            s = 1
        elif np.array_equal(op.U, SUM_DAG):
            s = 2
        else:
            raise ValueError("two-qutrit gate is not SUM / SUM^dag")
        F[t] = tuple((a + s * b) % 3 for a, b in zip(F[t], F[c]))
        out.append((pos + 1, t, F[t], False))
    if any(F[w] != tuple(1 if j == idx[w] else 0 for j in range(len(wires))) for w in wires):
        raise ValueError("circuit does not return every wire to its input value")
    return out


def free_forms(C: Circuit, Zw: Sequence[int], z1w: Sequence[int]) -> dict:
    """{register form (length 1 + len(z1w), mass coefficient 0, scaled so the
    first nonzero is 1): (pos, wire, scale, has_phase)} for the z1-only forms
    with >= 2 nonzero coefficients that C visits; a slot with a phase gate is
    preferred (its rotation fuses with D's)."""
    nZ = len(Zw)
    out: dict = {}
    for pos, w, f, ph in track_forms(C, list(Zw) + list(z1w)):
        if any(f[:nZ]):
            continue
        g = f[nZ:]
        nz = [x for x in g if x]
        if len(nz) < 2:
            continue
        s = 1 if nz[0] == 1 else 2               # form = s^-1 * (wire value)
        key = (0,) + tuple((s * x) % 3 for x in g)
        if key not in out or (ph and not out[key][3]):
            out[key] = (pos, w, s, ph)
    return out


# ----------------------------------------------------------------------------
# one merged boundary diagonal
# ----------------------------------------------------------------------------
def merge_boundary(C_phi: Circuit, a_wire: int, Zw: Sequence[int], z1w: Sequence[int],
                   modes, params, tau: float, n: int, *, span: str = "V4",
                   search: dict | None = None, use_free: bool = True) -> tuple:
    """Phi-type diagonal C_phi on (Zw, z1w) times D(tau) on (a_wire, z1w) as
    one circuit.  Returns (Circuit, info).  ``span``: C2d span of the extra
    walk ('all' reproduces the all-function condition of C2)."""
    z1w = list(z1w)
    W = 1 + len(z1w)
    ff = free_forms(C_phi, Zw, z1w) if use_free else {}
    sk = dict(search or {})
    walk = KN.search_walk(modes, n, span=span, params=params if span == "params" else None,
                          free=tuple(sorted(ff)), **sk)
    single, lph, fph = KN.walk_angles_free(modes, params, tau, walk)
    reg = [a_wire] + z1w
    ins: dict = {}                       # pos -> [ops] inserted before op pos
    n_fused = 0
    for f, v in zip(walk.free, fph):
        if np.max(np.abs(v - v[0])) < 1e-15 and abs(v[0]) < 1e-15:
            continue
        pos, w, s, ph = ff[f]
        # the wire holds u with f.x = s u (s = s^-1 in Z_3): gate entry u is v[s u]
        vv = np.array([v[(s * u) % 3] for u in range(3)])
        at = pos + 1 if ph else pos
        n_fused += int(ph)
        ins.setdefault(at, []).append(qs.Op("gate", U=qs.phase(vv), targets=(w,), label="rot:Ph"))
    # single-wire phases: fuse with C_phi's own single-wire gate where it has one
    unit_slots = {}
    nZ = len(Zw)
    for pos, w, f, ph in track_forms(C_phi, list(Zw) + z1w):
        if ph and w in z1w and f == tuple(1 if j == nZ + z1w.index(w) else 0
                                         for j in range(nZ + len(z1w))):
            unit_slots.setdefault(w, pos + 1)
    for i, w in enumerate(reg):
        v = single[i]
        at = unit_slots.get(w, 0)
        n_fused += int(w in unit_slots)
        ins.setdefault(at, []).append(qs.Op("gate", U=qs.phase(v), targets=(w,), label="rot:Ph"))
    out = Circuit(C_phi.k)
    for pos, op in enumerate(C_phi.ops):
        out.ops.extend(ins.get(pos, []))
        out.ops.append(op)
    out.ops.extend(ins.get(len(C_phi.ops), []))
    # the remaining walk on the register wires
    j0 = 0
    for piv, path, lines in walk.walks:
        th = {q: lph[j0 + j] for j, q in enumerate(lines)}
        j0 += len(lines)
        P = reg[piv]
        for a, b in zip(path[:-1], path[1:]):
            j = next(jj for jj in range(W) if a[jj] != b[jj])
            g = SUM if (b[j] - a[j]) % 3 == 1 else SUM_DAG
            out.gate(g, [reg[j], P], label="SUM" if g is SUM else "SUM^dag")
            if b in th:
                out.gate(qs.phase(th.pop(b)), [P], label="rot:Ph_line")
    info = {"walk_sum": walk.n_sum, "walk_lines": walk.n_lines, "n_free": len(walk.free),
            "n_free_available": len(ff), "n_fused_slots": n_fused}
    return out, info


# ----------------------------------------------------------------------------
# placement
# ----------------------------------------------------------------------------
def merge_plan(asm: AB.AssemblyB, n_steps: int) -> list:
    """Events of an n-step (B) run (prep and frames excluded):
    ('K', r, f) standalone kinetic diagonal on register r, or
    ('P', a, b, frac, start_f, end_f): pair term with register a in the z1
    slot and D_a(start_f dt) merged at its start / D_a(end_f dt) at its end
    (None = not merged)."""
    seq = []
    for j in range(1, n_steps + 1):
        seq.append(("K", asm.lead_K(j)))
        seq += [("P", a, b, fr) for (a, b), fr in asm.step_items(j)]
    if asm.order == 2:
        seq.append(("K", 0.5))
    inst = []                                   # [a, b, frac, z1, start, end]
    events = []                                 # ('K', layer index) or ('P', inst index)
    for e in seq:
        if e[0] == "P":
            inst.append([e[1], e[2], e[3], None, None, None])
            events.append(("P", len(inst) - 1))
        else:
            events.append(("K", e[1]))
    # (K layer, register) -> (previous instance, next instance) touching it
    need = []
    for t, ev in enumerate(events):
        if ev[0] != "K":
            continue
        for r in range(asm.N):
            prev = next((events[s][1] for s in range(t - 1, -1, -1) if events[s][0] == "P"
                         and r in inst[events[s][1]][:2]), None)
            nxt = next((events[s][1] for s in range(t + 1, len(events)) if events[s][0] == "P"
                        and r in inst[events[s][1]][:2]), None)
            need.append((t, r, ev[1], prev, nxt))
    # given the z1 register of every instance, (K, r) is absorbed iff its
    # previous or next instance has z1 = r; maximise the number absorbed by
    # coordinate descent on the z1 choices (deterministic restarts)
    by_inst: dict = {}
    for q, (_, _, _, pv, nx) in enumerate(need):
        for x in (pv, nx):
            if x is not None:
                by_inst.setdefault(x, []).append(q)

    def score(z):
        return sum(1 for (_, r, _, pv, nx) in need
                   if (pv is not None and z[pv] == r) or (nx is not None and z[nx] == r))
    rng = np.random.default_rng(0)
    best = None
    for rep in range(24):
        z = [it[0] if (rep == 0 or rng.random() < 0.5) else it[1] for it in inst]
        sc = score(z)
        improved = True
        while improved:
            improved = False
            for x in range(len(inst)):
                z[x] = inst[x][1] if z[x] == inst[x][0] else inst[x][0]
                s2 = score(z)
                if s2 > sc:
                    sc, improved = s2, True
                else:
                    z[x] = inst[x][1] if z[x] == inst[x][0] else inst[x][0]
        if best is None or sc > best[0]:
            best = (sc, list(z))
    z = best[1]
    standalone = []
    for t, r, f, pv, nx in need:
        if pv is not None and z[pv] == r and inst[pv][5] is None:
            inst[pv][5] = f
        elif nx is not None and z[nx] == r and inst[nx][4] is None:
            inst[nx][4] = f
        else:
            standalone.append((t, r, f))
    for x, it in enumerate(inst):
        it[3] = z[x]
    out = []
    sa = {}
    for t, r, f in standalone:
        sa.setdefault(t, []).append((r, f))
    for t, ev in enumerate(events):
        if ev[0] == "K":
            out += [("K", r, f) for r, f in sa.get(t, [])]
        else:
            a, b, fr, z1, s, e = inst[ev[1]]
            other = b if z1 == a else a
            out.append(("P", z1, other, fr, s, e))
    return out


# ----------------------------------------------------------------------------
# merged assembly
# ----------------------------------------------------------------------------
@dataclass
class MergedB:
    asm: AB.AssemblyB
    span: str
    search: dict
    pieces: dict = field(default_factory=dict)      # (frac, s, e) -> local Circuit
    info: dict = field(default_factory=dict)

    def local_pair(self, frac: float, s, e) -> Circuit:
        key = (frac, s, e)
        if key not in self.pieces:
            asm = self.asm
            PT = asm.pair_terms[frac]
            L = PT.layout
            names = list(PT.pieces)
            tot = sum(len(PT.pieces[nm].ops) for nm in names)
            if tot != len(PT.circuit.ops) or "Phi^dag" not in names or "Phi" not in names:
                raise ValueError("pair term must be mux2 with phase='union'")
            C = Circuit(L.k)
            for nm in names:
                P = PT.pieces[nm]
                f = s if nm == "Phi^dag" else (e if nm == "Phi" else None)
                if f is not None:
                    P, inf = merge_boundary(P, L.a1, list(L.Z), list(L.z1), asm.modes, asm.params,
                                            f * asm.dt, asm.n, span=self.span, search=self.search)
                    self.info[(frac, nm, f)] = inf
                C.extend(P)
            self.pieces[key] = C
        return self.pieces[key]

    def events(self, n_steps: int) -> list:
        return merge_plan(self.asm, n_steps)

    def circuit(self, n_steps: int, *, with_frames: bool = True) -> Circuit:
        asm = self.asm
        C = Circuit(asm.k)
        if with_frames:
            C.extend(asm.frame_in)
        for ev in self.events(n_steps):
            if ev[0] == "K":
                _, r, f = ev
                C.extend(SP.remap(asm.kin_local[f], asm.kin_wire_map(r), asm.k))
            else:
                _, a, b, fr, s, e = ev
                C.extend(SP.remap(self.local_pair(fr, s, e), asm.pair_wire_map(a, b, fr), asm.k))
        if with_frames:
            C.extend(asm.frame_out)
        return C


def build_merged_b(asm: AB.AssemblyB, *, span: str = "V4", search: dict | None = None) -> MergedB:
    """C2e on an assembled (B) circuit (pair_design 'mux2', kinetic 'walk')."""
    if asm.info.get("kinetic_design") != "walk":
        raise ValueError("kinetic merge needs kinetic_design='walk'")
    return MergedB(asm, span, dict(search or {}))


def run_merged(mb: MergedB, n_steps: int, psi0: np.ndarray) -> tuple:
    """Exact gate-level run of the merged n-step circuit (frames included) on
    a product-space state psi0 ((3M)^N, batch); every piece compiled from its
    gates on all physical rows.  Returns (state, max piece leak)."""
    asm = mb.asm
    S = AB._Compiled(asm)
    N, n_sp = asm.N, S.n_sp
    v = np.asarray(psi0, dtype=complex)
    v = v[:, None] if v.ndim == 1 else v
    B = v.shape[1]
    T = v.reshape((n_sp,) * N + (B,))
    T = S.all1(T, S.pmns(True))
    for ev in mb.events(n_steps):
        if ev[0] == "K":
            _, r, f = ev
            T = S.app1(T, S.one(("K", f), asm.kin_local[f]), r)
        else:
            _, a, b, fr, s, e = ev
            key = ("PM", fr, s, e)
            if key not in S.cache:
                S.cache[key] = _compile_pair(S, asm, fr, mb.local_pair(fr, s, e))
            T = S.app2(T, S.cache[key], a, b)
    T = S.all1(T, S.pmns(False))
    return T.reshape(n_sp ** N, B), S.max_leak


def _compile_pair(S, asm, frac, C):
    L = asm.pair_terms[frac].layout
    M, n3 = asm.M, S.n_sp
    rows0 = PTm.phys_rows(asm.modes, L)
    others = [q for q in range(L.k) if q not in [L.a1, L.a2] + list(L.z1) + list(L.z2)]

    def pidx(r):
        m1 = np.array([S.lut.get(tuple(int(x) for x in c), -1) for c in r[:, L.z1]])
        m2 = np.array([S.lut.get(tuple(int(x) for x in c), -1) for c in r[:, L.z2]])
        ok = (m1 >= 0) & (m2 >= 0) & ~np.any(r[:, others] != 0, axis=1)
        return np.where(ok, (r[:, L.a1].astype(np.int64) * M + m1) * n3
                        + r[:, L.a2].astype(np.int64) * M + m2, -1)
    Mx, lk = AB._compile(C, rows0, pidx)
    S.max_leak = max(S.max_leak, float(lk.max()))
    return Mx


def census_merged(mb: MergedB, *, merge: bool = True, branch: int = 1) -> dict:
    """Per-step census averaged over one relabeling cycle, as
    :func:`qnu.assembly_b.census_per_step`: (c(2R) - c(R)) / R."""
    from . import ftmbu as FM
    R = len(mb.asm.orders)
    cs = []
    for ns in (R, 2 * R):
        C = FM.realize(mb.circuit(ns), branch)
        cs.append(TW.census(TW.merge_1q(C) if merge else C))
    keys = [k for k, v in cs[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return {"per_step": {k: (cs[1][k] - cs[0][k]) / R for k in keys}, "R": R}
