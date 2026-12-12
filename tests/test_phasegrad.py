"""L3f: qutrit phase-gradient rotations (qnu.phasegrad).  Exact sparse
simulation in deferred-measurement form; T counts on the executed branch
(ftmbu.realize), equal for both outcomes."""
import itertools

import numpy as np
import pytest

from qnu import phasegrad as PG
from qnu import ftmbu as FM
from qnu import twirl as TW
from qnu import stateprep as SP


def _T(C, m=1):
    return TW.census(FM.realize(C, m))["T"]


def _act(C, L, b, xs=(0, 1, 2), with_phi=True):
    """Run C on |x>|0..>|Phi>|0..> for each x; return {x: {row: amp}}."""
    gr, ga = PG.gradient_vector(b) if with_phi else (np.zeros((1, b - 1), int), np.ones(1))
    rows, amps, tags = [], [], []
    for x in xs:
        for r_, a_ in zip(gr, ga):
            row = np.zeros(L.k, dtype=np.int64)
            row[L.x] = x
            row[L.phi] = r_
            rows.append(row)
            amps.append(a_)
            tags.append(x)
    R, A, Tg = SP.sim_sparse(C, np.array(rows), np.array(amps), np.array(tags))
    out = {}
    for x in xs:
        d = {}
        for row, a in zip(map(tuple, R[Tg == x]), A[Tg == x]):
            d[row] = d.get(row, 0) + a
        out[x] = ({k: v for k, v in d.items() if abs(v) > 1e-12},
                  {tuple(r): a for r, a, t in zip(rows, amps, tags) if t == x})
    return out


def _phase_err(out, phases):
    err = 0.0
    for x, (got, ref) in out.items():
        keys = set(got) | set(ref)
        e = np.exp(1j * phases[x])
        err = max(err, max(abs(got.get(k, 0) - e * ref.get(k, 0)) for k in keys))
    return err


def test_bal_digits_and_coeffs():
    for n in (1, 2, 4):
        N = 3 ** n
        for a in range(-(N - 1) // 2, (N - 1) // 2 + 1):
            d = PG.bal_digits(a, n)
            assert sum(v * 3 ** i for i, v in enumerate(d)) == a
    for lv in itertools.product(range(3), repeat=3):
        al, be, ga = PG.digit_coeffs(lv)
        assert all((al + be * x + ga * x * x) % 3 == lv[x] for x in range(3))


@pytest.mark.parametrize("b", [2, 3, 4, 5])
def test_prep(b):
    L = PG.layout(b)
    C = PG.prep_circuit(L)
    R, A, _ = SP.sim_sparse(C, np.zeros((1, L.k), dtype=np.int64), np.ones(1))
    gr, ga = PG.gradient_vector(b)
    got = {tuple(r[L.phi]): a for r, a in zip(R, A) if abs(a) > 1e-12}
    ref = {tuple(r): a for r, a in zip(gr, ga)}
    assert set(got) == set(ref)
    assert max(abs(got[k] - ref[k]) for k in ref) < 1e-12
    pc = PG.prep_counts(b)
    assert (pc["T"], pc["rotations"]) == (1, b - 2)


@pytest.mark.parametrize("b", [2, 3, 4, 5])
@pytest.mark.parametrize("mbu", [True, False])
def test_rotation_general(b, mbu):
    rng = np.random.default_rng(10 * b + mbu)
    L = PG.layout(b)
    for _ in range(3):
        ph = rng.uniform(0, 2 * np.pi, 3)
        C, info = PG.pg_rotation(ph, L, mbu=mbu, skip_zero=False)
        out = _act(C, L, b)
        assert _phase_err(out, info["phases_impl"]) < 1e-12     # exact, ancillas clean, Phi kept
        assert info["delta"] <= PG.delta_bound(b) + 1e-15
        D = np.exp(1j * (np.array(info["phases_impl"]) - ph))
        g = D.mean() / abs(D.mean())
        assert np.abs(D - g).max() <= PG.delta_bound(b) + 1e-12
        assert _T(C, 1) == _T(C, 2) == PG.t_count_formula(b, mbu=mbu, need_s=info["need_s"])


@pytest.mark.parametrize("b", [3, 4, 5])
def test_rotation_single_skip_zero_and_global(b):
    rng = np.random.default_rng(b)
    L = PG.layout(b)
    N = 3 ** b
    for v in range(3):
        ph = np.zeros(3)
        ph[v] = rng.uniform(0, 2 * np.pi)
        C, info = PG.pg_rotation(ph, L)
        assert _phase_err(_act(C, L, b), info["phases_impl"]) < 1e-12
        assert info["delta"] <= PG.delta_bound(b, "single") + 1e-15
        assert _T(C) <= PG.t_count_formula(b)
        # keep_global: each phase within pi/N, no global offset
        Cg, ig = PG.pg_rotation(ph, L, keep_global=True)
        assert _phase_err(_act(Cg, L, b), ig["phases_impl"]) < 1e-12
        d = np.angle(np.exp(1j * (np.array(ig["phases_impl"]) - ph)))
        assert np.abs(d).max() <= np.pi / N + 1e-12


def test_zero_digits_drop_T():
    b = 4
    L = PG.layout(b)
    N = 3 ** b
    a = 1 + 9             # digits (1, 0, 1, 0): two zero digits
    ph = [0.0, 2 * np.pi * a / N, 0.0]
    C, info = PG.pg_rotation(ph, L)
    assert info["a"] == [0, a, 0] and info["zero_digits"] == [1, 3]
    assert _phase_err(_act(C, L, b), info["phases_impl"]) < 1e-12
    assert _T(C) == PG.t_count_formula(b) - 12


def test_special_form_needs_no_square():
    b = 4
    L = PG.layout(b)
    t = 0.3711
    C, info = PG.pg_rotation([0.0, -t, t], L, keep_global=True)
    assert not info["need_s"]
    assert _T(C) == PG.t_count_formula(b, need_s=False)
    assert _phase_err(_act(C, L, b), info["phases_impl"]) < 1e-12


def test_end_to_end_with_prep():
    b = 3
    L = PG.layout(b)
    P = PG.prep_circuit(L)
    ph = [0.4, 1.9, -2.2]
    R, info = PG.pg_rotation(ph, L)
    C = PG.prep_circuit(L).extend(R).extend(P.inverse())
    out = _act(C, L, b, with_phi=False)
    assert _phase_err(out, info["phases_impl"]) < 1e-12


def test_nondiag_five_rotations():
    from scipy.stats import unitary_group
    b = 3
    L = PG.layout(b)
    U = unitary_group.rvs(3, random_state=np.random.default_rng(5))
    diags = PG.df_decompose(U, 5)
    assert diags is not None and np.abs(PG.df_product(diags) - U).max() < 1e-9
    C, info = PG.pg_unitary(U, L)
    # columns of the circuit on |x>|Phi> must be U_impl (up to the global phase)
    gr, ga = PG.gradient_vector(b)
    M = np.zeros((3, 3), dtype=complex)
    for x in range(3):
        rows = []
        for r_ in gr:
            row = np.zeros(L.k, dtype=np.int64)
            row[L.x] = x
            row[L.phi] = r_
            rows.append(row)
        Rr, A, _ = SP.sim_sparse(C, np.array(rows), ga)
        ref = {tuple(r): a for r, a in zip(rows, ga)}
        for y in range(3):
            # project onto |y>|0..>|Phi>|0..>
            acc = 0
            for r, a in zip(Rr, A):
                key = list(r)
                if key[L.x] != y:
                    continue
                key[L.x] = x
                acc += np.conj(ref.get(tuple(key), 0)) * a
            M[y, x] = acc
    assert np.abs(M.conj().T @ M - np.eye(3)).max() < 1e-12     # ancillas clean, Phi kept
    Ui = info["U_impl"]
    g = np.trace(Ui.conj().T @ M)
    assert np.abs(M - g / abs(g) * Ui).max() < 1e-12
    gu = np.trace(U.conj().T @ Ui)
    assert np.linalg.norm(Ui - gu / abs(gu) * U, 2) <= 5 * PG.delta_bound(b) + 1e-9
    assert _T(C) <= 5 * PG.t_count_formula(b)
