"""L1c2: Clifford+T pieces with fewer T and measurement-based uncompute
(qnu.ftmbu).  Every circuit is simulated exactly in its deferred-measurement
form (unitary), on all inputs, with clean ancillas; T counts are taken on the
executed branch (ftmbu.realize) and checked equal for both outcomes."""
import itertools

import numpy as np
import pytest

from qnu import arith as ar
from qnu import arith_bcrs as bc
from qnu import ftmbu as FM
from qnu import stateprep as SP
from qnu import twirl as TW
from qnu import flavor as FL


def _outs(C, ins):
    ins = np.array(ins, dtype=np.int8)
    r, a, t = SP.sim_sparse(C, ins, np.ones(len(ins)), np.arange(len(ins)))
    out = []
    for j in range(len(ins)):
        d = {}
        for row, amp in zip(map(tuple, r[t == j]), a[t == j]):
            d[row] = d.get(row, 0) + amp
        out.append({kk: v for kk, v in d.items() if abs(v) > 1e-12})
    return out


def _T(C, m):
    return TW.census(FM.realize(C, m))["T"]


FUNCS = {"carry": ar.bt_carry, "carry'": ar._carry_f_prime,
         "quad": lambda a, b: (a * a + 2 * b * b + a * b + 1) % 3,
         "cubic": lambda a, b: (a * a * b + 2 * a + b) % 3,
         "both": lambda a, b: (a * a * b + a * b * b + b * b) % 3}


def test_carry_has_one_cubic_monomial():
    lam, uv, sq, la, lb, c0 = FM.cubic_rep(ar.bt_carry)
    assert lam and not sq


@pytest.mark.parametrize("name", list(FUNCS))
@pytest.mark.parametrize("mbu", [False, True])
@pytest.mark.parametrize("sign", [1, -1])
def test_shift2_exact(name, mbu, sign):
    f = FUNCS[name]
    C = FM.shift2(f, 0, 1, 2, 4, w=3, sign=sign, mbu=mbu)
    ins = [(a, b, c, 0) for a, b, c in itertools.product(range(3), repeat=3)]
    for i, o in zip(ins, _outs(C, ins)):
        tgt = (i[0], i[1], (i[2] + sign * f(i[0], i[1])) % 3, 0)
        assert list(o) == [tgt] and abs(o[tgt] - 1) < 1e-12
    assert _T(C, 1) == _T(C, 2)
    if name.startswith("carry"):
        assert _T(C, 1) == (9 if mbu else 12)                # C1 form: 18


@pytest.mark.parametrize("name", list(FUNCS))
@pytest.mark.parametrize("c", [1, 2])
def test_phase2_exact(name, c):
    f = FUNCS[name]
    C = FM.phase2(f, 0, 1, c, 3, w=2)
    ins = [(a, b, 0) for a, b in itertools.product(range(3), repeat=2)]
    for i, o in zip(ins, _outs(C, ins)):
        assert list(o) == [i] and abs(o[i] - np.exp(2j * np.pi * c * f(i[0], i[1]) / 3)) < 1e-12
    lam = FM.cubic_rep(f)[0]
    assert _T(C, 1) == _T(C, 2) == (3 if lam else 0)


@pytest.mark.parametrize("mbu", [False, True])
def test_adder_component(mbu):
    """3-trit Z, 2-trit addend (the pair-term adder): A = our ripple adder
    exactly (global phase included), A^dag A = 1 with clean ancillas."""
    n, na, k = 3, 2, 7
    ref = ar.ripple_adder(n, na, cell="half")
    ins = [a + b + (0, 0, 0) for a in itertools.product(range(3), repeat=2)
           for b in itertools.product(range(3), repeat=2)]
    R = _outs(SP.remap(ref.circuit, {q: q for q in range(6)}, k), ins)
    A, Ad = FM.adder_component(n, na, [0, 1], [2, 3, 4], [5], 6, k, mbu=mbu, pad_clean=[4])
    O = _outs(A, ins)
    for o, r_ in zip(O, R):
        assert list(o) == list(r_) and abs(list(o.values())[0] - 1) < 1e-12
    back = _outs(Ad, [list(o)[0] for o in O])
    for b_, i in zip(back, ins):
        assert list(b_) == [i] and abs(b_[i] - 1) < 1e-12
    assert TW.census(bc.ours_ripple_adder_exact_ft(n, na).circuit)["T"] == 72
    assert (_T(A, 1), _T(Ad, 1)) == ((30, 18) if mbu else (48, 48))
    assert (_T(A, 2), _T(Ad, 2)) == (_T(A, 1), _T(Ad, 1))


@pytest.mark.parametrize("mbu", [False, True])
def test_ctrl_negate_ft(mbu):
    C = FM.ctrl_negate_ft(0, 1, 2, 3, mbu=mbu)
    ins = [(f, t, 0) for f in (0, 1) for t in range(3)]
    for i, o in zip(ins, _outs(C, ins)):
        tgt = (i[0], (-i[1]) % 3 if i[0] else i[1], 0)
        assert list(o) == [tgt] and abs(o[tgt] - 1) < 1e-12
    assert _T(C, 1) == _T(C, 2) == (6 if mbu else 12)


def test_tree_uncompute_mbu():
    ctrl, anc, k = [0, 1, 2, 3], [4, 5, 6], 7
    vals = [0, 2, 1, 0]
    tc, flags = FL.zero_flag_tree(ctrl, vals, anc, k)
    C = tc.__class__(k).extend(tc).extend(FM.tree_uncompute_mbu(ctrl, vals, anc, k))
    ins = [tuple(x) + (0, 0, 0) for x in itertools.product(range(3), repeat=4)]
    for i, o in zip(ins, _outs(C, ins)):
        assert list(o) == [i] and abs(o[i] - 1) < 1e-12
    assert _T(FM.tree_uncompute_mbu(ctrl, vals, anc, k), 1) == 0 and _T(tc, 1) == 18


def test_realize_identity_without_gadgets():
    C = FM.shift2(ar.bt_carry, 0, 1, 2, 4, w=3)
    assert FM.realize(C) is C and not FM.has_mbu(C)
