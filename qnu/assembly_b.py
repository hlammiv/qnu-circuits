"""L1c: the assembled Trotter circuit for treatment (B) (pairwise product).

The (B) analogue of :mod:`qnu.assembly` (M1, treatment (A)).  Gap-clustered
energy windows (dE_tol > 0) have no collective twirl, so (B) runs the leaky
pairwise product of :class:`qnu.pairwise.PairwiseProduct` with a zero-gate
relabeling schedule (L1f, L1h).  Time order of the whole circuit on N
registers [flavor, zx trits, zy trits] plus ONE shared ancilla block:

    prep      C9d antisymmetrizer (:func:`qnu.antisym.antisymmetrizer_n`) on a
              sorted product basis state, ancillas from the shared block,
              optionally one fixed flavor gate per register (Slater
              determinant of rotated orbitals);
    frame_in  U_PMNS^dag on every flavor qutrit (the run stays in the mass
              basis: H_nunu is U (x) U invariant, so the pair terms are
              unchanged and the kinetic factor is the C2 diagonal D);
    steps     step j uses the pair order w_j = pair_order_cycle(N, cycle)[(j-1) % R];
              order 1: K(dt), P_w1(dt), P_w2(dt), ...;
              order 2: K(dt/2), Strang palindrome of w_j, K(dt/2), with the
              K halves of adjacent steps merged into K(dt);
    frame_out U_PMNS.

Pair factor P_ij(tau) = exp(-i tau H_nunu(dE_tol)) on registers (i, j): the
C5 pair term A^dag W M W^dag A with the mux-layered W (one W layer per class
index, :func:`qnu.pairterm.pair_term_circuit` with design='mux') and the fitted
flavor stage; NT: native adder, FT: the exact Clifford+T adder.  All pair
terms share one ancilla block (Z pads, adder ancillas, pool), which is clean
between factors.  Relabeling only changes which registers a pair term
addresses.  Within a step, a pair factor is merged with a later factor of the
same pair when every factor between them acts on disjoint registers (N = 4,
layered order: P03/2 P12 P03/2 = P03 P12, 10 pair terms per Strang step).

K(tau) = C2 mass-basis kinetic diagonal, design 'walk' (no ancillas), as in
:mod:`qnu.assembly`; ``kinetic_design='flags'`` (L1c2): C2's FT design
(energy-class flags, exact Clifford+T plus one single-level angle per
distinct phase), run register by register on the first 2n+1 qutrits of the
shared block (clean between pieces).

Simulation.  :func:`run_compiled` is an exact gate-level simulation in which
every distinct piece (pair term, kinetic layer, frame, all as built) is
compiled ONCE into its matrix on the physical inputs by running its actual
gates (:func:`qnu.stateprep.sim_sparse`) on every physical basis row with
clean ancillas (two-register pieces: all (3M)^2 rows; one-register pieces:
all 3M rows), recording any amplitude that leaves the physical, clean-ancilla
subspace as leak.  The N-register state is then a (3M,)*N tensor.
:func:`run_direct` runs the whole assembled circuit with ``sim_sparse`` on the
global rows (slow; used to check the compiled path).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import grid
from . import hamiltonians as HM
from . import antisym as AS
from . import kinetic as KN
from . import pairterm as PTm
from . import pairwise as PW
from . import stateprep as SP
from . import twirl as TW
from .qutrit_sim import Circuit

__all__ = ["AssemblyB", "build_assembly_b", "step_pair_items", "sorted_rows_b",
           "run_compiled", "run_direct", "decode_rows_b", "classical_states",
           "count_b", "census_per_step"]


def step_pair_items(pairs: Sequence[tuple], order: int) -> list:
    """Interior (pair factors) of one step for pair order ``pairs``:
    [((i, j), frac)], merged where a later factor of the same pair commutes
    back past factors on disjoint registers.  Mathematically equal to the
    pair part of :func:`qnu.pairwise.step_sequence`."""
    seq = [(tuple(it[1]), float(it[2])) for it in PW.step_sequence(list(pairs), order, False)]
    out = []
    for p, f in seq:
        merged = False
        for q in range(len(out) - 1, -1, -1):
            pq, fq = out[q]
            if pq == p:
                out[q] = (p, fq + f)
                merged = True
                break
            if set(pq) & set(p):
                break
        if not merged:
            out.append((p, f))
    return out


@dataclass
class AssemblyB:
    modes: list
    params: HM.Params
    N: int
    dE_tol: object
    dt: float
    order: int
    mode: str
    cycle: object
    n: int
    regs: list                    # N registers [flavor, zx, zy]
    shared: list                  # shared ancilla block
    k: int
    prep: Circuit
    frame_in: Circuit
    frame_out: Circuit
    pair_terms: dict              # frac -> PairTerm (two-register circuit, own layout)
    kin_local: dict               # frac -> Circuit on one register (wires 0..2n)
    orders: list                  # per-step pair orders (cycle)
    info: dict = field(default_factory=dict)

    @property
    def M(self) -> int:
        return len(self.modes)

    @property
    def d(self) -> int:
        """Momentum components (C10i: 3 on 3D grids)."""
        return len(self.modes[0])

    # -- schedule -------------------------------------------------------------
    def step_items(self, j: int) -> list:
        """Pair factors of step j (1-based)."""
        return step_pair_items(self.orders[(j - 1) % len(self.orders)], self.order)

    def lead_K(self, j: int) -> float:
        return 1.0 if (self.order == 1 or j > 1) else 0.5

    @property
    def tail_K(self):
        return 0.5 if self.order == 2 else None

    # -- pieces on the N-register wires -----------------------------------------
    def kin_wire_map(self, r: int) -> dict:
        """Local kinetic wires -> global: 0..2n on register r, the local
        ancillas (2n+1, ... ; 'flags' design) on the shared block."""
        w = len(self.regs[r])
        m = {q: self.regs[r][q] for q in range(w)}
        for q in range(w, self.kin_k):
            m[q] = self.shared[q - w]
        return m

    @property
    def kin_k(self) -> int:
        return max((C.k or 0) for C in self.kin_local.values())

    def kin_circuit(self, frac: float) -> Circuit:
        C = Circuit(self.k)
        loc = self.kin_local[frac]
        for r in range(self.N):
            C.extend(SP.remap(loc, self.kin_wire_map(r), self.k))
        return C

    def pair_wire_map(self, i: int, j: int, frac: float) -> dict:
        L = self.pair_terms[frac].layout
        ri, rj = self.regs[i], self.regs[j]
        wmap = {L.a1: ri[0], L.a2: rj[0]}
        for q in range(self.d * self.n):
            wmap[L.z1[q]] = ri[1 + q]
        for q, w in enumerate(L.z2):
            wmap[w] = rj[1 + q]
        rest = [w for w in range(L.k) if w not in wmap]
        if len(rest) > len(self.shared):
            raise ValueError("not enough shared ancillas")
        for w, s in zip(rest, self.shared):
            wmap[w] = s
        return wmap

    def pair_circuit(self, i: int, j: int, frac: float) -> Circuit:
        PT = self.pair_terms[frac]
        return SP.remap(PT.circuit, self.pair_wire_map(i, j, frac), self.k)

    def segments(self, n_steps: int, *, with_prep: bool = True) -> list:
        """[(name, Circuit, readout)] in time order; readout j > 0 marks the end
        of step j's pair factors (the j-step circuit is the prefix + :meth:`tail`)."""
        segs = [("prep", self.prep, 0)] if with_prep else []
        segs.append(("frame_in", self.frame_in, 0))
        pc = {}
        for j in range(1, n_steps + 1):
            f = self.lead_K(j)
            segs.append((f"K({f:g})", self.kin_circuit(f), 0))
            items = self.step_items(j)
            for t, ((a, b), fr) in enumerate(items):
                key = (a, b, fr)
                if key not in pc:
                    pc[key] = self.pair_circuit(a, b, fr)
                segs.append((f"P{a}{b}({fr:g})", pc[key], j if t == len(items) - 1 else 0))
        if self.order == 2:
            segs.append(("K(0.5)", self.kin_circuit(0.5), 0))
        segs.append(("frame_out", self.frame_out, 0))
        return segs

    def tail(self) -> Circuit:
        C = Circuit(self.k)
        if self.order == 2:
            C.extend(self.kin_circuit(0.5))
        return C.extend(self.frame_out)

    def circuit(self, n_steps: int, *, with_prep: bool = True) -> Circuit:
        C = Circuit(self.k)
        for _, P, _ in self.segments(n_steps, with_prep=with_prep):
            C.extend(P)
        return C


def build_assembly_b(modes, params: HM.Params, N: int, dt: float, dE_tol, *, order: int = 2,
                     mode: str = "nt", cycle="layers-cyclic", n_pool: int = 4,
                     flavor_gate: np.ndarray | None = None, W_cache: dict | None = None,
                     kinetic_design: str = "walk", pair_design: str = "mux",
                     pair_opts: dict | None = None, kinetic_opts: dict | None = None) -> AssemblyB:
    """Build the (B) circuit for N >= 2 neutrinos, step dt, window dE_tol
    (None = treatment (A) with the pairwise product), order 1 or 2, mode 'nt'
    (native adder, NT flavor fit, native antisymmetrizer) or 'ft' (Clifford+T
    adder, Clifford+P9 antisymmetrizer).  ``cycle``: relabeling schedule of
    :func:`qnu.pairwise.pair_order_cycle`.  ``pair_design``: 'mux' (default,
    the C5 mux-layered pair term) or 'mux2' (the C5w pair term,
    :func:`qnu.muxw.pair_term_mux2`, options ``pair_opts``, e.g. the L1c2
    FT options ``ft_opt`` / ``ft_negate``).  ``kinetic_design``: 'walk'
    (default, no ancillas), 'flags' (C2's FT design) or 'flagsq' (L1c2,
    quadratic class indicators; ``kinetic_opts={'mbu': True}`` for
    measurement-based uncompute); the last two run register by register on
    the shared block.  For 'walk', ``kinetic_opts={'span': 'V4'}`` (or 'V3',
    'params', plus :func:`qnu.kinetic.search_walk` options) uses the C2d walk
    that spans only D's phase space (default: the C2 all-function walk).  Circuits with measurement-based uncompute are in
    deferred form; :func:`count_b` counts the executed branch
    (:func:`qnu.ftmbu.realize`)."""
    if kinetic_design not in ("walk", "flags", "flagsq"):
        raise NotImplementedError("kinetic_design must be 'walk', 'flags' or 'flagsq'")
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    modes = [tuple(z) for z in modes]
    n = grid.n_trits_needed(modes)
    dm = len(modes[0])   # C10i: 3 on 3D grids
    w = 1 + dm * n
    regs = [list(range(r * w, (r + 1) * w)) for r in range(N)]
    orders = PW.pair_order_cycle(N, cycle)
    fracs = sorted({fr for o in orders for _, fr in step_pair_items(o, order)})
    adder = "ours" if mode == "nt" else "ours_ft"
    cache = {} if W_cache is None else W_cache
    pts = {}
    for fr in fracs:
        if pair_design == "mux":
            pts[fr] = PTm.pair_term_circuit(modes, params, fr * dt, dE_tol=dE_tol, design="mux",
                                            mode=mode, adder=adder, flavor="fit", n_pool=n_pool,
                                            W_cache=cache)
        elif pair_design == "mux2":
            from . import muxw as MW
            pts[fr] = MW.pair_term_mux2(modes, params, fr * dt, dE_tol=dE_tol, adder=adder,
                                        n_pool=n_pool, W_cache=cache, **(pair_opts or {}))
        else:
            raise ValueError(pair_design)
    L0 = next(iter(pts.values())).layout
    n_sh = max(L0.k - 2 * w, AS.antisym_n_ancillas(N))
    if kinetic_design == "flags":
        n_sh = max(n_sh, KN.flags_ancillas(n))
    if kinetic_design == "flagsq":
        n_sh = max(n_sh, KN.flagsq_ancillas(n, modes, (kinetic_opts or {}).get("indicators", "auto")))
    shared = list(range(N * w, N * w + n_sh))
    k = N * w + n_sh
    spec = AS.RegSpec(n, dm)
    am = "native" if mode == "nt" else "p9"
    prep = AS.antisymmetrizer_n(spec, N, mode=am, regs=regs,
                                ancillas=shared[:AS.antisym_n_ancillas(N)], k=k).circuit
    if flavor_gate is not None:
        for r in range(N):
            prep.gate(np.asarray(flavor_gate, dtype=complex), [regs[r][0]], label="fix:orbital")
    fin, fout = Circuit(k), Circuit(k)
    for r in range(N):
        fin.extend(KN.pmns_circuit(params, regs[r][0], k, dagger=True))
        fout.extend(KN.pmns_circuit(params, regs[r][0], k))
    kin = {}
    if kinetic_design == "walk":
        ko = dict(kinetic_opts or {})
        if ko.get("span", "all") != "all":     # C2d (opt-in): walk spanning only D's phase space
            sp = ko.pop("span")
            walk = KN.search_walk(modes, n, span=sp, params=params if sp == "params" else None,
                                  **ko)
        else:
            walk = KN.find_walk(modes, n)
        for f in ({1.0, 0.5} if order == 2 else {1.0}):
            kin[f] = KN.kinetic_step(modes, params, f * dt, n, design="walk",
                                     wires=list(range(w)), k=w, mass_basis=True, walk=walk)
    else:   # 'flags' / 'flagsq' (exact Clifford+T + one angle per phase), ancillas from the block
        na = (KN.flags_ancillas(n) if kinetic_design == "flags" else
              KN.flagsq_ancillas(n, modes, (kinetic_opts or {}).get("indicators", "auto")))
        for f in ({1.0, 0.5} if order == 2 else {1.0}):
            kin[f] = KN.kinetic_step(modes, params, f * dt, n, design=kinetic_design,
                                     wires=list(range(w)), ancillas=list(range(w, w + na)),
                                     k=w + na, mass_basis=True, **(kinetic_opts or {}))
    info = {"pairs_per_step": [len(step_pair_items(o, order)) for o in orders],
            "cycle_length": len(orders), "n_shared": n_sh, "fracs": fracs,
            "kinetic_design": kinetic_design}
    return AssemblyB(modes, params, N, dE_tol, dt, order, mode, cycle, n, regs, shared, k,
                     prep, fin, fout, pts, kin, orders, info)


# ----------------------------------------------------------------------------
# states
# ----------------------------------------------------------------------------
def sorted_rows_b(asm: AssemblyB, orbitals) -> np.ndarray:
    """Register rows (n_states, k) of sorted orbital tuples (s = alpha M + m)."""
    orb = np.asarray(orbitals, dtype=np.int64).reshape(-1, asm.N)
    if np.any(np.diff(orb, axis=1) <= 0):
        raise ValueError("orbitals must be strictly increasing")
    codes = np.array([SP.z1_code(z, asm.n) for z in asm.modes], dtype=np.int8)
    rows = np.zeros((len(orb), asm.k), dtype=np.int8)
    for r in range(asm.N):
        rows[:, asm.regs[r][0]] = orb[:, r] // asm.M
        rows[:, asm.regs[r][1:]] = codes[orb[:, r] % asm.M]
    return rows


def decode_rows_b(asm: AssemblyB, rows, amps, tags, n_batch: int) -> tuple:
    """Global rows -> (product-space states (n_sp^N, batch), leak norm^2 per
    state); dirty ancillas or unphysical codes count as leak."""
    M, n_sp = asm.M, 3 * asm.M
    lut = {SP.z1_code(z, asm.n): i for i, z in enumerate(asm.modes)}
    rows = np.asarray(rows)
    regw = [q for R in asm.regs for q in R]
    others = [q for q in range(asm.k) if q not in regw]
    ok = ~np.any(rows[:, others] != 0, axis=1) if others else np.ones(len(rows), bool)
    idx = np.zeros(len(rows), dtype=np.int64)
    for r in range(asm.N):
        m = np.array([lut.get(tuple(int(x) for x in c), -1) for c in rows[:, asm.regs[r][1:]]])
        ok &= m >= 0
        idx = idx * n_sp + rows[:, asm.regs[r][0]].astype(np.int64) * M + np.maximum(m, 0)
    out = np.zeros((n_sp ** asm.N, n_batch), dtype=complex)
    np.add.at(out, (idx[ok], np.asarray(tags)[ok]), np.asarray(amps)[ok])
    leak = np.zeros(n_batch)
    np.add.at(leak, np.asarray(tags)[~ok], np.abs(np.asarray(amps)[~ok]) ** 2)
    return out, leak


# ----------------------------------------------------------------------------
# compiled exact simulation
# ----------------------------------------------------------------------------
def _compile(C: Circuit, rows0: np.ndarray, phys_index) -> tuple:
    """Run the gates of C on every row of rows0 (sim_sparse); returns
    (matrix (n_phys, n_rows) on the physical clean-ancilla outputs, leak per
    column)."""
    R = len(rows0)
    r, a, t = SP.sim_sparse(C, rows0, np.ones(R), np.arange(R))
    idx = phys_index(r)
    ok = idx >= 0
    Mx = np.zeros((R, R), dtype=complex)
    np.add.at(Mx, (idx[ok], t[ok]), a[ok])
    leak = np.zeros(R)
    np.add.at(leak, t[~ok], np.abs(a[~ok]) ** 2)
    return Mx, leak


class _Compiled:
    def __init__(self, asm: AssemblyB):
        self.asm = asm
        M, n = asm.M, asm.n
        self.n_sp = 3 * M
        self.codes = [SP.z1_code(z, n) for z in asm.modes]
        self.lut = {c: i for i, c in enumerate(self.codes)}
        self.cache = {}
        self.max_leak = 0.0

    def _one_rows(self, k_loc=None):
        w = 1 + self.asm.d * self.asm.n
        rows = np.zeros((self.n_sp, max(w, k_loc or 0)), dtype=np.int8)
        for s in range(self.n_sp):
            rows[s, 0] = s // self.asm.M
            rows[s, 1:w] = self.codes[s % self.asm.M]
        return rows

    def one(self, key, C_local: Circuit) -> np.ndarray:
        """33 x 33 matrix of a one-register circuit on wires 0..2n."""
        if key not in self.cache:
            M = self.asm.M

            w = 1 + self.asm.d * self.asm.n

            def pidx(r):
                m = np.array([self.lut.get(tuple(int(x) for x in c), -1) for c in r[:, 1:w]])
                ok = (m >= 0) & ~np.any(r[:, w:] != 0, axis=1)
                return np.where(ok, r[:, 0].astype(np.int64) * M + m, -1)
            Mx, lk = _compile(C_local, self._one_rows(C_local.k), pidx)
            self.max_leak = max(self.max_leak, float(lk.max()))
            self.cache[key] = Mx
        return self.cache[key]

    def pair(self, frac: float) -> np.ndarray:
        key = ("P", frac)
        if key not in self.cache:
            PT = self.asm.pair_terms[frac]
            L = PT.layout
            M, n3 = self.asm.M, self.n_sp
            rows0 = PTm.phys_rows(self.asm.modes, L)
            others = [q for q in range(L.k) if q not in [L.a1, L.a2] + L.z1 + L.z2]

            def pidx(r):
                m1 = np.array([self.lut.get(tuple(int(x) for x in c), -1) for c in r[:, L.z1]])
                m2 = np.array([self.lut.get(tuple(int(x) for x in c), -1) for c in r[:, L.z2]])
                ok = (m1 >= 0) & (m2 >= 0) & ~np.any(r[:, others] != 0, axis=1)
                return np.where(ok, (r[:, L.a1].astype(np.int64) * M + m1) * n3
                                + r[:, L.a2].astype(np.int64) * M + m2, -1)
            Mx, lk = _compile(PT.circuit, rows0, pidx)
            self.max_leak = max(self.max_leak, float(lk.max()))
            self.cache[key] = Mx
        return self.cache[key]

    def pmns(self, dagger: bool) -> np.ndarray:
        C = KN.pmns_circuit(self.asm.params, 0, 1 + self.asm.d * self.asm.n, dagger=dagger)
        return self.one(("U", dagger), C)

    @staticmethod
    def app1(T, U, i):
        X = np.moveaxis(T, i, 0)
        sh = X.shape
        return np.moveaxis((U @ X.reshape(sh[0], -1)).reshape(sh), 0, i)

    def app2(self, T, U, i, j):
        X = np.moveaxis(T, (i, j), (0, 1))
        sh = X.shape
        Y = (U @ X.reshape(sh[0] * sh[1], -1)).reshape(sh)
        return np.moveaxis(Y, (0, 1), (i, j))

    def all1(self, T, U):
        for r in range(self.asm.N):
            T = self.app1(T, U, r)
        return T


def run_compiled(asm: AssemblyB, n_steps: int, *, rows0=None, psi0=None,
                 record: Sequence[int] | None = None, callback=None) -> dict:
    """Exact gate-level simulation with per-piece compiled matrices (module
    docstring).  Input: sorted rows (``rows0``, :func:`sorted_rows_b`; the prep
    circuit runs on the global rows with sim_sparse) or a product-space state
    ``psi0`` ((n_sp^N,) or (n_sp^N, batch); prep skipped).  Returns
    {'states': {j: (n_sp^N, batch)}, 'prep_state', 'prep_leak', 'piece_leak'
    (max leaked norm^2 of any compiled column)}; ``callback(j, state)`` is
    called after every step with the read-out state (tail applied)."""
    S = _Compiled(asm)
    N, n_sp = asm.N, S.n_sp
    record = set(range(n_steps + 1) if record is None else record)
    res = {"states": {}}
    if psi0 is None:
        rows0 = np.asarray(rows0)
        B = len(rows0)
        r, a, t = SP.sim_sparse(asm.prep, rows0, np.ones(B), np.arange(B))
        v, lk = decode_rows_b(asm, r, a, t, B)
        res["prep_state"], res["prep_leak"] = v, lk
    else:
        v = np.asarray(psi0, dtype=complex)
        v = v[:, None] if v.ndim == 1 else v
        B = v.shape[1]
    T = v.reshape((n_sp,) * N + (B,))
    T = S.all1(T, S.pmns(True))
    Kh = S.one(("K", 0.5), asm.kin_local[0.5]) if asm.order == 2 else None
    Uo = S.pmns(False)

    def readout(T):
        X = T if Kh is None else S.all1(T, Kh)
        return S.all1(X, Uo).reshape(n_sp ** N, B)
    if 0 in record:                                   # frame_in, frame_out only
        res["states"][0] = S.all1(T, Uo).reshape(n_sp ** N, B)
    for j in range(1, n_steps + 1):
        f = asm.lead_K(j)
        T = S.all1(T, S.one(("K", f), asm.kin_local[f]))
        for (a, b), fr in asm.step_items(j):
            T = S.app2(T, S.pair(fr), a, b)
        if j in record or callback is not None:
            out = readout(T)
            if j in record:
                res["states"][j] = out
            if callback is not None:
                callback(j, out)
    res["piece_leak"] = S.max_leak
    return res


def run_direct(asm: AssemblyB, n_steps: int, rows0) -> tuple:
    """The whole n-step circuit (prep, frames, steps) with sim_sparse on the
    global rows.  Returns (states (n_sp^N, batch), leak norm^2 per state)."""
    rows0 = np.asarray(rows0)
    B = len(rows0)
    r, a, t = SP.sim_sparse(asm.circuit(n_steps), rows0, np.ones(B), np.arange(B))
    return decode_rows_b(asm, r, a, t, B)


def classical_states(asm: AssemblyB, psi0: np.ndarray, n_steps: int) -> dict:
    """{j: PairwiseProduct(..., dE_tol).run(psi0, j dt, j, order, cycle=asm.cycle)}."""
    pw = PW.PairwiseProduct(asm.modes, asm.params, asm.N, dE_tol=asm.dE_tol)
    out = {0: np.asarray(psi0, dtype=complex)}

    def cb(k, t, v):
        out[k] = pw.to_vector(v).copy()
    pw.run(psi0, asm.dt * n_steps, n_steps, order=asm.order, cycle=asm.cycle, callback=cb)
    return out


# ----------------------------------------------------------------------------
# costs
# ----------------------------------------------------------------------------
def count_b(asm: AssemblyB, n_steps: int, *, with_prep: bool = True, merge: bool = True,
            branch: int = 1) -> dict:
    """Census (:func:`qnu.twirl.census` after :func:`qnu.twirl.merge_1q`) of the
    whole n-step circuit as built; measurement-based uncomputes are counted on
    the executed branch with every outcome = ``branch``
    (:func:`qnu.ftmbu.realize`; identity without them)."""
    from . import ftmbu as FM
    C = FM.realize(asm.circuit(n_steps, with_prep=with_prep), branch)
    c = TW.census(TW.merge_1q(C) if merge else C)
    c["n_ops"] = len(C.ops)
    c["qutrits"] = asm.k
    touched = {q for op in C.ops for q in tuple(op.controls) + tuple(op.targets)}
    c["qutrits_touched"] = len(touched | {q for R in asm.regs for q in R})
    return c


def census_per_step(asm: AssemblyB, *, merge: bool = True, branch: int = 1) -> dict:
    """Per-step cost averaged over one relabeling cycle (R steps) and the
    offset (prep + frames + the extra K(dt/2)): measured on the n = R and
    n = 2R circuits, per step = (c(2R) - c(R)) / R, offset = c(R) - R per step."""
    R = len(asm.orders)
    c1, c2 = count_b(asm, R, merge=merge, branch=branch), count_b(asm, 2 * R, merge=merge,
                                                                  branch=branch)
    keys = [kk for kk, v in c1.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
            and kk not in ("qutrits", "qutrits_touched")]
    per = {kk: (c2[kk] - c1[kk]) / R for kk in keys}
    off = {kk: c1[kk] - R * per[kk] for kk in keys}
    return {"per_step": per, "offset": off, "R": R, "qutrits": asm.k,
            "qutrits_touched": c1["qutrits_touched"], "ancillas": asm.k - asm.N * (1 + asm.d * asm.n)}
