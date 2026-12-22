"""Shared fixtures for the qnu test suite.

Memory policy (see README): run as
    bash -c 'ulimit -v 3500000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 1200 python3 -m pytest -q'
Nothing here forms a dense matrix above qnu.MAX_DENSE_DIM.  Session fixtures
only cache small grids and sparse 11-mode operators (product dim 1089).
"""
import ast
import os
import sys

import numpy as np
import pytest
import scipy.sparse as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from qnu import grid  # noqa: E402
from qnu import hamiltonians as HM  # noqa: E402

# name -> (zmax, flux, expected mode count)
GRIDS = {"11": (3, True, 11), "28": (3, False, 28), "35": (5, True, 35)}


def spmax(A) -> float:
    """max |entry| of a sparse or dense array (0 for empty)."""
    if sp.issparse(A):
        A = A.tocoo()
        return float(np.abs(A.data).max()) if A.nnz else 0.0
    A = np.asarray(A)
    return float(np.abs(A).max()) if A.size else 0.0


#: test modules (2D mux2 pair terms) that run the FFT OMP engine: it gives the
#: same circuits op for op as the dense default (qnu.muxw, C5i; rechecked on
#: 11 / 20 / 28 modes and the 4-mode assemblies) and is 1-10x faster there.
#: test_c5ki checks both engines itself; 3D grids stay dense (FFT is slower).
FFT_MODULES = {"test_muxw", "test_c5k2", "test_assembly_b"}


@pytest.fixture(autouse=True)
def _omp_engine(request):
    if request.module.__name__.rsplit(".", 1)[-1] not in FFT_MODULES:
        yield
        return
    from qnu import muxw as MW
    old = MW.set_omp_engine("fft")
    try:
        yield
    finally:
        MW.set_omp_engine(old)


@pytest.fixture(scope="session")
def legacy_t6():
    """Imports and function definitions only, taken from legacy/t6_dictionary.py.
    Its module-level code writes CSVs to a hard-coded path, so it is not run."""
    src = open(os.path.join(ROOT, "legacy", "t6_dictionary.py")).read()
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "t6_defs", "exec"), ns)
    return ns


@pytest.fixture(scope="session")
def m11():
    return grid.modes(3, True)


@pytest.fixture(scope="session")
def m28():
    return grid.modes(3, False)


@pytest.fixture(scope="session")
def m35():
    return grid.modes(5, True)


@pytest.fixture(scope="session")
def P03():
    """PDG-like angles and deltaCP, with a coupling large enough to matter."""
    return HM.Params(mu=0.3)


@pytest.fixture(scope="session")
def ops11(m11, P03):
    """Sparse 11-mode two-neutrino operators (product dim 1089)."""
    Hk = HM.H_kin(m11, P03)
    Hn = HM.H_nunu(m11, P03)
    Hn_nn = HM.H_nunu(m11, P03, normal_ordered=False)
    d = {"H_kin": Hk, "H_nunu": Hn, "H_nunu_notNO": Hn_nn, "H_full": HM.H_full(m11, P03)}
    for tol in (0.0, 0.3, 1.0, 1e9):
        d[f"H_eff1_{tol:g}"] = HM.H_eff1(m11, P03, tol)
    return d
