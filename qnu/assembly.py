"""L1: the assembled, exactly leak-free Trotter circuit for Hamiltonian (A).

Time order of the whole circuit (N registers [flavor, zx trits, zy trits] plus
a clean ancilla pool per register, :func:`qnu.twirl.make_layout`):

    prep     antisymmetrizer on a sorted product basis state (N = 2: the C9 sign
             step; N = 3: :func:`qnu.antisym.antisymmetrizer3`), optionally
             followed by one fixed single-qutrit gate on every flavor qutrit
             (a Slater determinant of rotated orbitals);
    frame_in U_PMNS^dag on every flavor qutrit (C2: the run stays in the mass
             basis), then D_h^dag on every momentum register (C6 half-angle
             frame);
    steps    order 1: [K(dt), (T_1^dag W X(dt) W^dag)^L] per step;
             order 2: K(dt/2), body, K(dt), body, ..., body, K(dt/2), with
             body = forward sweep of L points at dt/2, merged middle point,
             backward sweep (the inverse of the forward sweep at -dt/2);
             this is ordering 'kg' (the default).  Ordering 'gk' (all L points
             of group type 0, then type 1, then type 2; analysis/c6e) uses
             points that carry one group each, X_g = U_g^dag D_g U_g, so a
             step has 3L (order 1) or 6L - 1 (order 2) points and costs about 2.9x
             kg in gates, more than its accuracy gain (analysis/l1c);
    frame_out D_h, then U_PMNS.

K(tau) = the C2 mass-basis kinetic diagonal D(tau) on every register (design
'walk' by default).  The interaction is the C6 collective twirl, which acts as
the identity on flavor, so it commutes with U_PMNS^{(x)N}; every factor is
S_N-invariant, so the circuit cannot leave the antisymmetric space.

Second order (palindromic, :func:`qnu.evolution._step_sequence`): the classical
factor sequence is K/2, G_{0,0}/2, ..., G_{L-1,1}/2, G_{L-1,2}, G_{L-1,1}/2, ...,
G_{0,0}/2, K/2.  With P(tau) = [W^dag, F, X(tau), F^dag, W, T^dag] the forward
sweep is P(tau)^L and the backward sweep is (P(-tau)^-1)^L =
[T, W^dag, F, X(-tau)^-1, F^dag, W]^L.  At the junction T^dag T, W W^dag and
F^dag F cancel and the two D3 layers merge, so a second-order step has 2L - 1
points (not 2L), and adjacent K(dt/2) merge into K(dt) between steps.

Simulation (:class:`ProductSupportSim`)
---------------------------------------
Exact gate-level simulation without dense 3^24 objects.  The wires are split
into register groups (register + its ancilla pool).  Gates inside one group are
collected into segments and applied as small matrices computed by running the
actual gates (:func:`qnu.stateprep.sim_sparse`) on every local basis row in the
current support; gates that couple groups must act only on the flag wires
("cross wires") and are applied as their exact unitary on those wires.  The
state is a tensor over the per-group supports (at most ~50 rows per group on
11 modes).  No gate is replaced by its target: every matrix comes from the gate
list.  It agrees with the plain sparse simulator on the full circuit
(``tests/test_assembly.py``, ``analysis/m1``).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import grid
from . import hamiltonians as HM
from . import qutrit_sim as qs
from . import twirl as TW
from . import antisym as AS
from . import kinetic as KN
from . import stateprep as SP
from . import evolution as EV
from .qutrit_sim import Circuit

__all__ = [
    "Assembly", "build_assembly", "prep_circuit", "frame_circuits", "point_bodies",
    "ProductSupportSim", "run_evolution", "sorted_rows", "product_state",
    "slater_state", "flavor_populations", "loschmidt", "census_parts", "count_assembly",
]


# ----------------------------------------------------------------------------
# building blocks
# ----------------------------------------------------------------------------
def prep_circuit(spec: AS.RegSpec, L: TW.RegLayout, mode: str = "nt", *,
                 flavor_gate: np.ndarray | None = None) -> Circuit:
    """Antisymmetrizer on the layout's registers, using clean pool ancillas
    (N = 2: :func:`qnu.antisym.sign_step`; N = 3: :func:`antisymmetrizer3`),
    then ``flavor_gate`` (3 x 3) on every flavor qutrit if given.
    mode 'nt' -> native gates, 'ft' -> Clifford + P9."""
    am = "native" if mode == "nt" else "p9"
    k = L.k
    if L.N == 3:
        C = AS.antisymmetrizer3(spec, mode=am, regs=L.regs,
                                ancillas=(L.anc[0][0], L.anc[1][0], L.anc[2][0]), k=k).circuit
    elif L.N == 2:
        ss = AS.sign_step(spec, mode=am)
        q = spec.nq
        wmap = {**{i: L.regs[0][i] for i in range(q)}, **{q + i: L.regs[1][i] for i in range(q)},
                2 * q: L.anc[0][0], 2 * q + 1: L.anc[1][0]}
        C = SP.remap(ss.circuit, wmap, k)
    else:
        raise NotImplementedError("antisymmetrizer circuits exist for N = 2, 3")
    if flavor_gate is not None:
        for r in range(L.N):
            C.gate(np.asarray(flavor_gate, dtype=complex), [L.regs[r][0]], label="fix:orbital")
    return C


def frame_circuits(tw: TW.Twirl, params: HM.Params, L: TW.RegLayout) -> tuple:
    """(frame_in, frame_out): U_PMNS^dag then D_h^dag; D_h then U_PMNS."""
    k = L.k
    fin = Circuit(k)
    for r in range(L.N):
        fin.extend(KN.pmns_circuit(params, L.regs[r][0], k, dagger=True))
    fin.extend(TW.Dh_layer(tw, L, -1))
    fout = Circuit(k).extend(TW.Dh_layer(tw, L, +1))
    for r in range(L.N):
        fout.extend(KN.pmns_circuit(params, L.regs[r][0], k))
    return fin, fout


def _kin(tw, params, tau, L, design, walk=None) -> Circuit:
    C = Circuit(L.k)
    for r in range(L.N):
        C.extend(KN.kinetic_step(tw.modes, params, tau, L.n, design=design, wires=L.regs[r],
                                 k=L.k, mass_basis=True, walk=walk))
    return C


def _cat(pieces) -> Circuit:
    C = None
    for _, P in pieces:
        C = Circuit(P.k) if C is None else C
        C.extend(P)
    return C


def _type_point(pieces, g: int, inv: bool = False) -> list:
    """One gk point of group type g from the pieces of a kg point:
    [W^dag, flags, U_g^dag, D_g, U_g, flags^dag, W, T^dag] (U_0 = 1)."""
    d = dict(pieces)
    if g == 0:
        mid = [("D1", d["D1"])]
    elif g == 1:
        mid = [("U2^dag", d["U2^dag"]), ("D2", d["D2"]), ("U2", d["U2^dag"].inverse())]
    else:
        mid = [("U3^dag", d["U3"].inverse()), ("D3", d["D3"]), ("U3", d["U3"])]
    return ([("W^dag", d["W^dag"]), ("flags", d["flags"])] + mid
            + [("flags^dag", d["flags^dag"]), ("W", d["W"]), ("T^dag", d["T^dag"])])


def point_bodies(tw: TW.Twirl, params: HM.Params, dt: float, N: int, mode: str, order: int,
                 Wd: TW.WData, L: TW.RegLayout, ordering: str = "kg", *,
                 frames: str = "nondiag") -> dict:
    """The interaction part of one Trotter step as named point circuits.

    ordering 'kg' (twirl point outer, group type inner; analysis/m1):
      order 1: {'point': P(dt)}, body = point x L;
      order 2: {'fwd': P(dt/2), 'mid': merged junction, 'bwd': P(-dt/2)^-1},
      body = fwd x (L-1), mid, bwd x (L-1).
    ordering 'gk' (group type outer; :func:`qnu.evolution.collective_group_order`):
      P_g(tau) = [W^dag, flags, U_g^dag, D_g(tau), U_g, flags^dag, W, T^dag];
      order 1: {'p0', 'p1', 'p2'} at dt, body = p0 x L, p1 x L, p2 x L;
      order 2: {'f0', 'f1', 'f2'} = P_g(dt/2), {'b0', 'b1', 'b2'} = P_g(-dt/2)^-1,
      'mid' = the merged junction of the last type-2 point (T^dag T, W W^dag,
      flags^dag flags and U_3 U_3^dag cancel; one D3 at dt);
      body = f0 x L, f1 x L, f2 x (L-1), mid, b2 x (L-1), b1 x L, b0 x L.
      A gk point carries one group instead of three, so W and the flags are
      applied 3x as often as in kg (cost: analysis/l1c).
    ``frames`` is passed to :func:`qnu.twirl.point_pieces` ('pg': L3h)."""
    if ordering not in ("kg", "gk"):
        raise ValueError("ordering must be 'kg' or 'gk'")
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    if ordering == "gk":
        if order == 1:
            pieces, _, _ = TW.point_pieces(tw, params, dt, N, mode, Wd=Wd, layout=L,
                                           frames=frames)
            return {f"p{g}": _cat(_type_point(pieces, g)) for g in range(TW.N_GROUPS)}
        tau = dt / 2
        pf, _, _ = TW.point_pieces(tw, params, tau, N, mode, Wd=Wd, layout=L,
                                   frames=frames)
        pm, _, _ = TW.point_pieces(tw, params, -tau, N, mode, Wd=Wd, layout=L,
                                   frames=frames)
        p2, _, _ = TW.point_pieces(tw, params, 2 * tau, N, mode, Wd=Wd, layout=L,
                                   frames=frames)
        out = {}
        for g in range(TW.N_GROUPS):
            out[f"f{g}"] = _cat(_type_point(pf, g))
            out[f"b{g}"] = _cat(_type_point(pm, g)).inverse()
        f2 = _type_point(pf, 2)
        names = [n for n, _ in f2]
        assert names == ["W^dag", "flags", "U3^dag", "D3", "U3", "flags^dag", "W", "T^dag"], names
        out["mid"] = _cat(f2[:3] + [("D3(dt)", dict(p2)["D3"])] + f2[4:-1])
        return out
    if order == 1:
        pieces, _, _ = TW.point_pieces(tw, params, dt, N, mode, Wd=Wd, layout=L,
                                       frames=frames)
        return {"point": _cat(pieces)}
    tau = dt / 2
    pf, _, _ = TW.point_pieces(tw, params, tau, N, mode, Wd=Wd, layout=L,
                               frames=frames)
    pm, _, _ = TW.point_pieces(tw, params, -tau, N, mode, Wd=Wd, layout=L,
                               frames=frames)
    p2, _, _ = TW.point_pieces(tw, params, 2 * tau, N, mode, Wd=Wd, layout=L,
                               frames=frames)
    f = dict(pf)
    b = [(name + "^-1", P.inverse()) for name, P in reversed(pm)]
    names_f = [n for n, _ in pf]
    assert names_f == ["W^dag", "flags", "D1", "U2^dag", "D2", "U3^dag U2", "D3", "U3",
                       "flags^dag", "W", "T^dag"], names_f
    bd = dict(b)
    mid = [("W^dag", f["W^dag"]), ("flags", f["flags"]), ("D1", f["D1"]),
           ("U2^dag", f["U2^dag"]), ("D2", f["D2"]), ("U3^dag U2", f["U3^dag U2"]),
           ("D3(dt)", dict(p2)["D3"]),                       # D3(tau) D3(tau) merged
           ("U2^dag U3", bd["U3^dag U2^-1"]), ("D2'", bd["D2^-1"]), ("U2", bd["U2^dag^-1"]),
           ("D1'", bd["D1^-1"]), ("flags^dag", f["flags^dag"]), ("W", f["W"])]
    return {"fwd": _cat(pf), "mid": _cat(mid), "bwd": _cat(b)}


@dataclass
class Assembly:
    """All parts of the assembled circuit; :meth:`segments` and :meth:`circuit`
    put them in time order for n steps."""
    tw: TW.Twirl
    params: HM.Params
    N: int
    mode: str
    order: int
    dt: float
    layout: TW.RegLayout
    Wd: TW.WData
    spec: AS.RegSpec
    prep: Circuit
    frame_in: Circuit
    frame_out: Circuit
    kin_full: Circuit
    kin_half: Circuit | None
    bodies: dict
    kinetic_design: str = "walk"
    info: dict = field(default_factory=dict)
    ordering: str = "kg"

    @property
    def k(self) -> int:
        return self.layout.k

    def body(self) -> Circuit:
        """Interaction part of one step (shares Op objects between points).
        With ``info['sink']`` (L3h) the body is passed through
        :func:`qnu.twirl.sink_diagonals` once and cached."""
        if self.info.get("sink"):
            B = self.__dict__.get("_sunk_body")
            if B is None:
                B = self.__dict__["_sunk_body"] = TW.sink_diagonals(self._body())
            return B
        return self._body()

    def _body(self) -> Circuit:
        C = Circuit(self.k)
        L = self.tw.L
        if self.ordering == "gk":
            b = self.bodies
            if self.order == 1:
                for g in range(TW.N_GROUPS):
                    for _ in range(L):
                        C.extend(b[f"p{g}"])
                return C
            for name, reps in (("f0", L), ("f1", L), ("f2", L - 1), ("mid", 1), ("b2", L - 1),
                               ("b1", L), ("b0", L)):
                for _ in range(reps):
                    C.extend(b[name])
            return C
        # product twirl (C6d): the outer generator after every L_in-th point
        # (forward), undone before the mirrored point (backward)
        tout, tin = self.bodies.get("Tout^dag"), self.bodies.get("Tout")
        if self.order == 1:
            for m in range(self.tw.L):
                C.extend(self.bodies["point"])
                if tout is not None and TW.outer_after(self.tw, m):
                    C.extend(tout)
            return C
        for m in range(self.tw.L - 1):
            C.extend(self.bodies["fwd"])
            if tout is not None and TW.outer_after(self.tw, m):
                C.extend(tout)
        C.extend(self.bodies["mid"])
        for m in reversed(range(self.tw.L - 1)):
            if tin is not None and TW.outer_after(self.tw, m):
                C.extend(tin)
            C.extend(self.bodies["bwd"])
        return C

    def segments(self, n_steps: int, *, with_prep: bool = True) -> list:
        """[(name, Circuit, readout)] in time order; ``readout`` = j > 0 marks
        the point where j steps are complete: the j-step circuit is the prefix
        up to there followed by :meth:`tail`."""
        B = self.body()
        segs = []
        if with_prep:
            segs.append(("prep", self.prep, 0))
        segs.append(("frame_in", self.frame_in, 0))
        for j in range(1, n_steps + 1):
            if self.order == 1:
                segs.append(("K(dt)", self.kin_full, 0))
            elif j == 1:
                segs.append(("K(dt/2)", self.kin_half, 0))
            else:
                segs.append(("K(dt)", self.kin_full, 0))
            segs.append(("body", B, j))
        if self.order == 2:
            segs.append(("K(dt/2)", self.kin_half, 0))
        segs.append(("frame_out", self.frame_out, 0))
        return segs

    def tail(self) -> Circuit:
        """What follows the last body: [K(dt/2)] + frame_out."""
        C = Circuit(self.k)
        if self.order == 2:
            C.extend(self.kin_half)
        return C.extend(self.frame_out)

    def circuit(self, n_steps: int, *, with_prep: bool = True) -> Circuit:
        C = Circuit(self.k)
        for _, P, _ in self.segments(n_steps, with_prep=with_prep):
            C.extend(P)
        return C


def build_assembly(modes, params: HM.Params, N: int, dt: float, *, order: int = 1,
                   mode: str = "nt", tw: TW.Twirl | None = None, Wd: TW.WData | None = None,
                   kinetic_design: str = "walk", flavor_gate: np.ndarray | None = None,
                   ordering: str = "kg", fuse: bool = False, frames: str = "nondiag",
                   sink: bool = False) -> Assembly:
    """Build every part of the circuit for N neutrinos, step dt, order 1 or 2,
    mode 'nt' (native SUM gates) or 'ft' (Clifford + P9 where exact).
    ``ordering``: order of the 3L collective groups in a step, as in
    :func:`qnu.evolution.trotter_evolve_collective` ('kg' default, the
    analysis/m1 circuit; 'gk' needs 3x the W / flag layers per step).
    ``fuse`` (C6c, default False): apply the exact SUM fusion
    :func:`qnu.twirl_opt.fuse_sums` to every point body.  A cheaper W
    (:func:`qnu.twirl_opt.build_W_opt`, incl. pruned flags) is passed as ``Wd``.
    L3h (opt-in, FT): ``frames='pg'`` emits the fixed frames of W and U_g as
    Clifford + diagonal words (no non-diagonal rotation; same operators), and
    ``sink=True`` passes each step body through
    :func:`qnu.twirl.sink_diagonals` (exact)."""
    if kinetic_design != "walk":
        raise NotImplementedError("only the ancilla-free walk kinetic design fits the pool")
    tw = TW.build_twirl(modes) if tw is None else tw
    if tw.a_out is not None and ordering != "kg":
        raise NotImplementedError("product twirls (C6d) are assembled in ordering 'kg' only")
    Wd = TW.build_W(tw, mode) if Wd is None else Wd
    n = grid.n_trits_needed(tw.modes)
    dm = len(tuple(tw.modes[0]))   # C10i: 3 on 3D grids
    L = TW.make_layout(N, n, max(Wd.n_anc, 2 * n - 1)) if dm == 2 else \
        TW.make_layout(N, n, max(Wd.n_anc, dm * n - 1), d=dm)
    spec = AS.RegSpec(n, dm)
    walk = KN.find_walk(tw.modes, n)
    prep = prep_circuit(spec, L, mode, flavor_gate=flavor_gate)
    fin, fout = frame_circuits(tw, params, L)
    kin_full = _kin(tw, params, dt, L, kinetic_design, walk)
    kin_half = _kin(tw, params, dt / 2, L, kinetic_design, walk) if order == 2 else None
    bodies = point_bodies(tw, params, dt, N, mode, order, Wd, L, ordering, frames=frames)
    if fuse:
        from . import twirl_opt as TO
        bodies = {name: TO.fuse_sums(B) for name, B in bodies.items()}
    if tw.a_out is not None:                      # C6d product twirl (opt-in via tw)
        bodies["Tout^dag"] = TW.T_layer_outer(tw, L, -1)
        bodies["Tout"] = TW.T_layer_outer(tw, L, +1)
    npt = tw.L if ordering == "kg" else TW.N_GROUPS * tw.L
    return Assembly(tw, params, N, mode, order, dt, L, Wd, spec, prep, fin, fout,
                    kin_full, kin_half, bodies, kinetic_design,
                    {"points_per_step": npt if order == 1 else 2 * npt - 1, "fuse": fuse,
                     "frames": frames, "sink": sink}, ordering)


# ----------------------------------------------------------------------------
# states
# ----------------------------------------------------------------------------
def sorted_rows(asm: Assembly, orbitals: Sequence[Sequence[int]]) -> np.ndarray:
    """Register rows (n_states, k) of sorted orbital tuples (s = alpha M + m,
    strictly increasing), all ancillas |0>: the inputs of ``asm.prep``."""
    orb = np.asarray(orbitals, dtype=np.int64).reshape(-1, asm.N)
    if np.any(np.diff(orb, axis=1) <= 0):
        raise ValueError("orbitals must be strictly increasing")
    return TW.phys_rows_N(asm.tw, asm.layout, orb)


def product_state(orbital_vectors: Sequence[np.ndarray]) -> np.ndarray:
    """kron of single-particle vectors (product space (3M)^N)."""
    v = np.ones(1, dtype=complex)
    for o in orbital_vectors:
        v = np.kron(v, np.asarray(o, dtype=complex))
    return v


def slater_state(orbitals: Sequence[int], n_sp: int, flavor_gate=None, M: int | None = None):
    """Normalised Slater determinant of the basis orbitals (sorted), each
    optionally rotated by ``flavor_gate`` on its flavor index (needs M), as a
    product-space vector: the exact image of :func:`prep_circuit`."""
    vecs = []
    for o in orbitals:
        v = np.zeros(n_sp, dtype=complex)
        v[o] = 1.0
        if flavor_gate is not None:
            v = np.kron(np.asarray(flavor_gate), np.eye(M)) @ v
        vecs.append(v)
    N = len(vecs)
    psi = EV.apply_antisymmetrizer(product_state(vecs), n_sp, N) * math.sqrt(math.factorial(N))
    return psi


def flavor_populations(psi: np.ndarray, M: int, N: int) -> np.ndarray:
    """N_alpha = sum_i <psi| P_alpha^(i) |psi> (flavor basis) for product-space
    vectors (dim,) or (dim, batch).  Returns (3,) or (3, batch)."""
    psi = np.asarray(psi)
    vec = psi.ndim == 1
    P = psi.reshape((3, M) * N + (-1,))
    w = np.abs(P) ** 2
    out = np.zeros((3, w.shape[-1]))
    for i in range(N):
        axes = tuple(a for a in range(2 * N) if a != 2 * i)
        out += w.sum(axis=axes)
    return out[:, 0] if vec else out


def loschmidt(psi0: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """|<psi0|psi(t)>|^2 (columns)."""
    return np.abs(np.sum(np.conj(psi0) * psi, axis=0)) ** 2


# ----------------------------------------------------------------------------
# randomized circuit checks
# ----------------------------------------------------------------------------
def probe_vectors(dim: int, k: int, *, seed: int = 0, antisym: tuple | None = None) -> np.ndarray:
    """k complex Gaussian probe vectors, (dim, k), each normalised.  ``antisym =
    (n_sp, N)``: projected onto the antisymmetric subspace first (a Gaussian
    vector of that subspace)."""
    rng = np.random.default_rng(seed)
    G = rng.normal(size=(dim, k)) + 1j * rng.normal(size=(dim, k))
    if antisym is not None:
        G = EV.apply_antisymmetrizer(G, *antisym)
    return G / np.linalg.norm(G, axis=0)


def probe_stats(out: np.ndarray, ref: np.ndarray, probes: np.ndarray, dim_sub: int) -> dict:
    """Randomized check of two linear maps U, V on a space of dimension dim_sub
    (all product columns: n_sp^N; antisymmetric space: C(n_sp, N)) from their
    images out = U g_i, ref = V g_i of Gaussian probes g_i in that space.

    With E = U - V restricted to the space, E ||E g||^2 / ||g||^2 ~= ||E||_F^2 / dim_sub
    (exact in expectation for the unnormalised Gaussian), so
      frob_est = sqrt(dim_sub * mean_i ||E g_i||^2 / ||g_i||^2)
    estimates ||E||_F, which bounds every column error ||E e_c|| and so the
    element-wise max |U - V| of a full-column check.  A single bad column of
    error eps still shows up as about eps / sqrt(dim_sub) per probe.  Returns
    max_rel = max_i ||E g_i|| / ||g_i||, frob_est and max_abs = max |out - ref|
    over the probe images (not comparable to the full-column max_err)."""
    d = np.asarray(out) - np.asarray(ref)
    rel = np.linalg.norm(d, axis=0) / np.linalg.norm(probes, axis=0)
    return dict(max_rel=float(rel.max()), frob_est=float(math.sqrt(dim_sub * np.mean(rel ** 2))),
                max_abs=float(np.abs(d).max()))


# ----------------------------------------------------------------------------
# simulator
# ----------------------------------------------------------------------------
class ProductSupportSim:
    """Exact simulation of a circuit on wires 0..k-1 partitioned into ``groups``
    (lists of wires), where gates touching several groups act only on
    ``cross_wires``.  The state is a tensor psi[r_0, ..., r_{G-1}, batch] over
    the per-group supports ``rows[g]`` (local basis rows, int8).

    Local segments: the actual gates are run on every support row with
    :func:`qnu.stateprep.sim_sparse` (its tolerance, 1e-13, applies), giving a
    small matrix; cross runs (maximal runs of gates on cross wires that contain
    a multi-group gate): their exact unitary on the cross wires
    (:func:`qnu.qutrit_sim.circuit_unitary`, at most 7 wires) applied to the
    cross-wire digits of the rows.  Rows whose total weight drops below
    ``prune`` are removed and their weight is accumulated in ``self.pruned``."""

    def __init__(self, k: int, groups, cross_wires, *, prune: float = 1e-26):
        self.k = k
        self.groups = [list(g) for g in groups]
        allw = sorted(w for g in self.groups for w in g)
        if allw != list(range(k)):
            raise ValueError("groups must partition the wires 0..k-1")
        self.gof = {w: i for i, g in enumerate(self.groups) for w in g}
        self.lpos = {w: g.index(w) for g in self.groups for w in g}
        self.X = set(int(x) for x in cross_wires)
        self.prune_tol = prune
        self.pruned = 0.0
        self.rows = None
        self.psi = None
        self._cache = {}
        self.stats = {"local": 0, "cross": 0, "compile": 0}

    # -- state in / out ------------------------------------------------------
    def load_rows(self, rows, amps, tags, n_batch: int | None = None):
        """From global sparse rows (n, k) with amplitudes and batch tags."""
        rows = np.asarray(rows, dtype=np.int8)
        tags = np.asarray(tags, dtype=np.int64)
        B = int(tags.max()) + 1 if n_batch is None else n_batch
        loc, inv = [], []
        for g in self.groups:
            u, iv = np.unique(rows[:, g], axis=0, return_inverse=True)
            loc.append(u)
            inv.append(iv.reshape(-1))
        psi = np.zeros(tuple(len(u) for u in loc) + (B,), dtype=complex)
        np.add.at(psi, tuple(inv) + (tags,), np.asarray(amps, dtype=complex))
        self.rows, self.psi = loc, psi
        return self

    def copy(self) -> "ProductSupportSim":
        o = ProductSupportSim.__new__(ProductSupportSim)
        o.__dict__.update(self.__dict__)
        o.rows = [r.copy() for r in self.rows]
        o.psi = self.psi.copy()
        o.stats = dict(self.stats)
        return o

    def norm2(self) -> np.ndarray:
        G = len(self.groups)
        return np.sum(np.abs(self.psi) ** 2, axis=tuple(range(G)))

    # -- running --------------------------------------------------------------
    def run(self, C: Circuit) -> "ProductSupportSim":
        pend = {g: [] for g in range(len(self.groups))}
        run_ops = None
        for op in C.ops:
            if op.kind != "gate":
                raise ValueError("permutation ops not supported")
            w = tuple(op.controls) + tuple(op.targets)
            gs = {self.gof[q] for q in w}
            inX = all(q in self.X for q in w)
            if run_ops is not None:
                if inX:
                    run_ops.append(op)
                    continue
                self._apply_cross(run_ops)
                run_ops = None
            if len(gs) > 1:
                if not inX:
                    raise NotImplementedError(f"gate {op.label!r} couples groups off the cross wires")
                for g in pend:
                    self._flush(g, pend[g])
                    pend[g] = []
                run_ops = [op]
                continue
            pend[next(iter(gs))].append(op)
        if run_ops is not None:
            self._apply_cross(run_ops)
        for g in pend:
            self._flush(g, pend[g])
        return self

    def _compile(self, g: int, ops: list, rows: np.ndarray) -> tuple:
        """(new rows, matrix (R_new x R), n_spectator_blocks).  If the gates do
        not touch a prefix of the group's columns and the rows are a product
        (spectator rows) x (active rows), only the active part is compiled
        and the matrix acts on it for every spectator value (exact: untouched
        wires cannot influence the gates)."""
        grp = self.groups[g]
        touched = sorted({self.lpos[q] for op in ops for q in tuple(op.controls) + tuple(op.targets)})
        Cl = Circuit(len(grp))
        for op in ops:
            Cl.ops.append(qs.Op("gate", U=op.U, targets=tuple(self.lpos[q] for q in op.targets),
                                controls=tuple(self.lpos[q] for q in op.controls),
                                control_values=op.control_values, label=op.label))
        nsp = min(touched)                        # untouched prefix columns 0..nsp-1
        blocks = 1
        act = rows
        if nsp > 0:
            su = np.unique(rows[:, :nsp], axis=0)
            au = np.unique(rows[:, nsp:], axis=0)
            if len(su) * len(au) == len(rows):    # rows sorted: product in lexicographic order
                prod = np.concatenate([np.repeat(su, len(au), axis=0), np.tile(au, (len(su), 1))], 1)
                if np.array_equal(prod, rows):
                    blocks = len(su)
                    act = rows[:len(au)]           # spectator value su[0]
        R = len(act)
        orow, oamp, otag = SP.sim_sparse(Cl, act, np.ones(R), np.arange(R))
        if blocks > 1:
            if np.any(orow[:, :nsp] != act[0, :nsp]):
                raise AssertionError("an untouched wire changed")
        new, inv = np.unique(orow, axis=0, return_inverse=True)
        Mx = np.zeros((len(new), R), dtype=complex)
        np.add.at(Mx, (inv.reshape(-1), otag), oamp)
        if blocks > 1:
            na = new[:, nsp:]
            new = np.concatenate([np.repeat(su, len(na), axis=0), np.tile(na, (blocks, 1))], 1)
        return new, Mx, blocks

    def _flush(self, g: int, ops: list) -> None:
        if not ops:
            return
        self.stats["local"] += 1
        rows = self.rows[g]
        key = (g, tuple(id(o) for o in ops), rows.tobytes(), rows.shape)
        hit = self._cache.get(key)
        if hit is None:
            self.stats["compile"] += 1
            new, Mx, blocks = self._compile(g, ops, rows)
            hit = {"new": new, "Mx": Mx, "blocks": blocks, "keep": None, "ops": ops}
            self._cache[key] = hit
        Mx, blocks = hit["Mx"], hit["blocks"]
        keep = hit["keep"]
        if keep is not None:
            # apply only the rows that were empty last time, and verify the rest stays empty
            main = self._apply_local(Mx[keep], blocks, g)
            drop = self._apply_local(Mx[~keep], blocks, g)
            dw = float(np.sum(np.abs(drop) ** 2))
            if dw < self.prune_tol:
                self.pruned += dw
                self.psi = main
                kk = np.tile(keep, blocks)
                self.rows[g] = hit["new"][kk]
                return
        self.psi = self._apply_local(Mx, blocks, g)
        self.rows[g] = hit["new"]
        G = len(self.groups)
        w = np.sum(np.abs(self.psi) ** 2, axis=tuple(a for a in range(G + 1) if a != g))
        wb = w.reshape(blocks, -1).sum(axis=0)
        hit["keep"] = wb >= self.prune_tol
        self._prune(g, w)          # same psi: reuse the weights (bit-identical)

    def _apply_local(self, Mx: np.ndarray, blocks: int, g: int) -> np.ndarray:
        psi = np.ascontiguousarray(self.psi)
        sh = psi.shape
        pre = int(np.prod(sh[:g], dtype=np.int64)) * blocks
        post = int(np.prod(sh[g + 1:], dtype=np.int64))
        X = psi.reshape(pre, sh[g] // blocks, post)          # a view: no transpose
        Y = np.matmul(Mx, X)
        return Y.reshape(sh[:g] + (blocks * Mx.shape[0],) + sh[g + 1:])

    def _prune(self, g: int, w: np.ndarray | None = None) -> None:
        """Drop rows of group g with weight < prune_tol; ``w`` = the per-row weights
        of the current psi if the caller already has them."""
        G = len(self.groups)
        if w is None:
            w = np.sum(np.abs(self.psi) ** 2, axis=tuple(a for a in range(G + 1) if a != g))
        keep = w >= self.prune_tol
        if keep.all():
            return
        self.pruned += float(w[~keep].sum())
        self.psi = np.compress(keep, self.psi, axis=g)
        self.rows[g] = self.rows[g][keep]

    def _apply_cross(self, ops: list) -> None:
        self.stats["cross"] += 1
        key = ("X", tuple(id(o) for o in ops))
        hit = self._cache.get(key)
        if hit is None:
            xw = sorted({q for op in ops for q in tuple(op.controls) + tuple(op.targets)})
            pos = {q: i for i, q in enumerate(xw)}
            Cx = Circuit(len(xw))
            for op in ops:
                Cx.ops.append(qs.Op("gate", U=op.U, targets=tuple(pos[q] for q in op.targets),
                                    controls=tuple(pos[q] for q in op.controls),
                                    control_values=op.control_values, label=op.label))
            V = qs.circuit_unitary(Cx, len(xw))
            V[np.abs(V) < 1e-15] = 0.0
            hit = (V, xw, ops)
            self._cache[key] = hit
        V, xw, _ = hit
        pkey = ("Xplan", key[1], tuple(r.tobytes() for r in self.rows),
                tuple(r.shape for r in self.rows))
        plan = self._cache.get(pkey)
        if plan is None:
            plan = self._cross_plan(V, xw)
            self._cache[pkey] = plan
        new_rows, pads, entries = plan
        if any(pads):
            self.psi = np.pad(self.psi, [(0, p) for p in pads] + [(0, 0)])
        out = np.zeros_like(self.psi)
        for c, dst, src in entries:
            out[dst] += c * self.psi[src]
        self.psi = out
        for g, r in enumerate(new_rows):
            self.rows[g] = r
        for g in {self.gof[q] for q in xw}:
            self._prune(g)

    def _cross_plan(self, V: np.ndarray, xw: list) -> tuple:
        """Index plan of a cross run on the current rows: (new rows per group,
        padding per group, [(coefficient, dst index tuple, src index tuple)])."""
        G = len(self.groups)
        nx = len(xw)
        gx = {}
        for i, q in enumerate(xw):
            gx.setdefault(self.gof[q], []).append((i, self.lpos[q]))
        digits = np.array(list(itertools.product(range(3), repeat=nx)), dtype=np.int64)
        nzo, nzi = np.nonzero(V)
        new_rows = [r for r in self.rows]
        pads = [0] * G
        info = {}
        for g, lst in gx.items():
            rows = self.rows[g]
            cols = [p for _, p in lst]
            dpos = [i for i, _ in lst]
            xv = np.zeros(len(rows), dtype=np.int64)
            for p in cols:
                xv = 3 * xv + rows[:, p]
            rest = rows.copy()
            rest[:, cols] = 0
            ru, rid = np.unique(rest, axis=0, return_inverse=True)
            rid = rid.reshape(-1)

            def gval(cfg_idx):
                v = np.zeros(len(cfg_idx), dtype=np.int64)
                for d in dpos:
                    v = 3 * v + digits[cfg_idx, d]
                return v
            a_in, b_out = gval(nzi), gval(nzo)
            trans = {}
            for a, b in zip(a_in.tolist(), b_out.tolist()):
                trans.setdefault(a, set()).add(b)
            table = -np.ones((len(ru), 3 ** len(cols)), dtype=np.int64)
            table[rid, xv] = np.arange(len(rows))
            add_rest, add_x = [], []
            for a, bs in trans.items():
                have = np.nonzero(table[:, a] >= 0)[0]
                for b in sorted(bs):
                    miss = have[table[have, b] < 0]
                    add_rest.extend(miss.tolist())
                    add_x.extend([b] * len(miss))
                    table[miss, b] = -2            # reserve
            if add_rest:
                extra = ru[np.array(add_rest)].copy()
                xs = np.array(add_x, dtype=np.int64)
                for j, p in enumerate(reversed(cols)):
                    extra[:, p] = (xs // 3 ** j) % 3
                start = len(rows)
                rows = np.concatenate([rows, extra.astype(np.int8)])
                table[np.array(add_rest), xs] = np.arange(start, len(rows))
                pads[g] = len(extra)
                new_rows[g] = rows
            info[g] = (table, a_in, b_out)
        sizes = [len(r) for r in new_rows]
        idx_cache = {}
        entries = []
        for e, (o, i) in enumerate(zip(nzo, nzi)):
            src, dst = [], []
            for g in range(G):
                if g in info:
                    table, a_in, b_out = info[g]
                    a, b = int(a_in[e]), int(b_out[e])
                    ck = (g, a, b)
                    if ck not in idx_cache:
                        have = np.nonzero((table[:, a] >= 0) & (table[:, b] >= 0))[0]
                        idx_cache[ck] = (table[have, a], table[have, b])
                    s_, d_ = idx_cache[ck]
                else:
                    s_ = d_ = np.arange(sizes[g])
                src.append(s_)
                dst.append(d_)
            if any(len(s) == 0 for s in src):
                continue
            entries.append((V[o, i], np.ix_(*dst), np.ix_(*src)))
        return new_rows, pads, entries

    # -- readout ----------------------------------------------------------------
    def to_product(self, tw: TW.Twirl, L: TW.RegLayout) -> tuple:
        """(product-space states (n_sp^N, batch), leak norm^2 per state):
        amplitude on unphysical codes or dirty ancillas counts as leak."""
        M = tw.M
        n_sp = 3 * M
        lut = {SP.z1_code(z, L.n): i for i, z in enumerate(tw.modes)}
        idx, ok = [], []
        for r in range(L.N):
            grp = self.groups[r]
            rows = self.rows[r]
            reg = [grp.index(w) for w in L.regs[r]]
            anc = [grp.index(w) for w in grp if w not in L.regs[r]]
            m = np.array([lut.get(tuple(int(x) for x in c[1:]), -1) for c in rows[:, reg]])
            good = (m >= 0) & ~np.any(rows[:, anc] != 0, axis=1) if anc else (m >= 0)
            idx.append(rows[:, reg[0]].astype(np.int64) * M + np.maximum(m, 0))
            ok.append(good)
        B = self.psi.shape[-1]
        out = np.zeros((n_sp,) * L.N + (B,), dtype=complex)
        sel = [np.nonzero(o)[0] for o in ok]
        sub = self.psi[np.ix_(*sel)] if all(len(s) for s in sel) else np.zeros((0,) * L.N + (B,))
        if sub.size:
            out[np.ix_(*[i[s] for i, s in zip(idx, sel)])] = sub
        tot = self.norm2()
        good = np.sum(np.abs(sub) ** 2, axis=tuple(range(L.N))) if sub.size else np.zeros(B)
        return out.reshape(n_sp ** L.N, B), tot - good


def _groups(L: TW.RegLayout) -> tuple:
    groups = [list(L.regs[r]) + list(L.anc[r]) for r in range(L.N)]
    xw = [L.flag_wires(r)[1] for r in range(L.N)]
    return groups, xw


def run_evolution(asm: Assembly, n_steps: int, *, rows0=None, amps0=None, tags0=None,
                  psi0: np.ndarray | None = None, record: Sequence[int] | None = None,
                  prep: bool = True) -> dict:
    """Simulate the assembled circuit for ``n_steps`` steps and read out the
    j-step circuit output for every j in ``record`` (default: all).

    Input: either sorted product rows (``rows0`` from :func:`sorted_rows`; the
    prep circuit runs with :func:`qnu.stateprep.sim_sparse`), or a product-space
    state ``psi0`` ((n_sp^N,) or (n_sp^N, batch)), in which case the prep is
    skipped and ``psi0`` is loaded on clean ancillas.  With ``prep=False`` the
    rows (``amps0``, ``tags0`` = state index) are loaded as they are, e.g. the
    outputs of different prep circuits run by the caller.
    Returns {'states': {j: (n_sp^N, batch)}, 'leak': {j: register leak per
    state}, 'prep_leak', 'pruned', 'stats'}."""
    L = asm.layout
    groups, xw = _groups(L)
    sim = ProductSupportSim(L.k, groups, xw)
    record = set(range(n_steps + 1) if record is None else record)
    res = {"states": {}, "leak": {}}
    if psi0 is None:
        rows0 = np.asarray(rows0)
        tags0 = np.arange(len(rows0)) if tags0 is None else np.asarray(tags0)
        amps0 = np.ones(len(rows0)) if amps0 is None else amps0
        B = int(tags0.max()) + 1
        if prep:
            r, a, t = SP.sim_sparse(asm.prep, rows0, amps0, tags0)
        else:
            r, a, t = rows0, amps0, tags0
        sim.load_rows(r, a, t, B)
        v, lk = sim.to_product(asm.tw, L)
        res["prep_state"], res["prep_leak"] = v, lk
    else:
        P = np.asarray(psi0, dtype=complex)
        P = P[:, None] if P.ndim == 1 else P
        n_sp = 3 * asm.tw.M
        T = P.reshape((n_sp,) * L.N + (P.shape[1],))
        nz = np.nonzero(np.abs(T) > 0)
        sidx = np.stack(nz[:L.N], axis=1)
        rows = TW.phys_rows_N(asm.tw, L, sidx)
        sim.load_rows(rows, T[nz], nz[L.N], P.shape[1])
    sim.run(asm.frame_in)
    tail = asm.tail()
    if 0 in record:
        c = sim.copy().run(asm.frame_out)
        res["states"][0], res["leak"][0] = c.to_product(asm.tw, L)
    B = asm.body()
    for j in range(1, n_steps + 1):
        if asm.order == 1:
            sim.run(asm.kin_full)
        else:
            sim.run(asm.kin_half if j == 1 else asm.kin_full)
        sim.run(B)
        if j in record:
            c = sim.copy().run(tail)
            res["states"][j], res["leak"][j] = c.to_product(asm.tw, L)
    res["pruned"] = sim.pruned
    res["stats"] = sim.stats
    return res


# ----------------------------------------------------------------------------
# costs
# ----------------------------------------------------------------------------
def census_parts(asm: Assembly, *, merge: bool = True) -> dict:
    """Census (:func:`qnu.twirl.census`, after :func:`qnu.twirl.merge_1q`) of
    every part: prep, frame_in, frame_out, kinetic (one K(dt) layer), one
    point, and one full step (K(dt) + body, merged as built)."""
    def cz(C):
        return TW.census(TW.merge_1q(C) if merge else C)
    out = {"prep": cz(asm.prep), "frame_in": cz(asm.frame_in), "frame_out": cz(asm.frame_out),
           "kinetic": cz(asm.kin_full)}
    for name, P in asm.bodies.items():
        out[f"point:{name}"] = cz(P)
    step = Circuit(asm.k).extend(asm.kin_full).extend(asm.body())
    out["step"] = cz(step)
    return out


def count_assembly(asm: Assembly, n_steps: int, *, merge: bool = True,
                   with_prep: bool = True) -> dict:
    """Census of the whole n-step circuit as built (merged single-qutrit gates
    across all boundaries), including the two-qutrit depth."""
    C = asm.circuit(n_steps, with_prep=with_prep)
    c = TW.census(TW.merge_1q(C) if merge else C)
    c["n_ops"] = len(C.ops)
    c["qutrits"] = asm.k
    return c
