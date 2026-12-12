"""L1i2: HiGHS through scipy's bundled bindings, to set solver options that
scipy.optimize.milp does not expose (heuristic effort, threads, ...)."""
import numpy as np
from scipy.optimize._highspy import _core as hc


def solve(A, lo, hi, lb, ub, time_limit=3600.0, options=None, integer=True):
    A = A.tocsc()
    n, m = A.shape[1], A.shape[0]
    lp = hc.HighsLp()
    lp.num_col_, lp.num_row_ = n, m
    lp.col_cost_ = np.zeros(n)
    lp.col_lower_ = np.broadcast_to(np.asarray(lb, float), (n,)).copy()
    lp.col_upper_ = np.broadcast_to(np.asarray(ub, float), (n,)).copy()
    lp.row_lower_ = np.where(np.isfinite(lo), lo, -hc.kHighsInf).astype(float)
    lp.row_upper_ = np.where(np.isfinite(hi), hi, hc.kHighsInf).astype(float)
    lp.a_matrix_.format_ = hc.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A.indices.astype(np.int32)
    lp.a_matrix_.value_ = A.data.astype(float)
    if integer:
        lp.integrality_ = [hc.HighsVarType.kInteger] * n
    h = hc._Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("threads", 1)
    for k, v in (options or {}).items():
        h.setOptionValue(k, v)
    h.passModel(lp)
    h.run()
    st = h.getModelStatus()
    name = h.modelStatusToString(st)
    x = None
    if st == hc.HighsModelStatus.kOptimal:
        x = np.array(h.getSolution().col_value)
    return name, x
