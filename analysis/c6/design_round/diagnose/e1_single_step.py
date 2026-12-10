# E1: single-step operator norms of leak and in-space error for several schemes, N=3
def _prod(m, seqs, dt, v):
    for s in seqs: v = m.run(s, dt, v)
    return v
from lib import *
import json
rng = np.random.default_rng(1)
res = {}
for label, modes, P, kin, dEt in [
        ('M4_csyT10_A', grid.modes(2, True), HM.Params.csy(10.0), True, None),
        ('M4_csyT10_A_nokin', grid.modes(2, True), HM.Params.csy(10.0), False, None),
        ('M4_csyT10_B0', grid.modes(2, True), HM.Params.csy(10.0), True, 0.0),
        ('M5_defaultPMNS_mu0.1_A', grid.modes(3, True)[:5], HM.Params(mu=0.1), True, None)]:
    m = Model(modes, P, 3, dE_tol=dEt, kin=kin)
    Q = antisym_basis(m)
    pr = m.pairs
    S3 = m.perms
    C3 = [(0,1,2),(1,2,0),(2,0,1)]
    schemes = {
      'first(12,13,23)': lambda dt, v: m.run(seq_first(pr, kin), dt, v),
      'first(13,12,23)': lambda dt, v: m.run(seq_first(pr, kin, [1,0,2]), dt, v),
      'altFR_2steps': lambda dt, v: m.run(seq_first(pr, kin)[::-1] if False else
                       list(reversed(seq_first(pr, kin))), dt, m.run(seq_first(pr, kin), dt, v)),
      'strang': lambda dt, v: m.run(seq_strang(pr, kin), dt, v),
      'suzuki4': lambda dt, v: m.run(seq_suzuki4(pr, kin), dt, v),
      'S3avg_first(6 sub-steps dt/6)': lambda dt, v: _prod(m, [relabel(seq_first(pr, kin), s) for s in S3], dt/6, v),
      'C3twirl_strang_pal(6 steps)': lambda dt, v: _prod(m, [relabel(seq_strang(pr, kin), s) for s in C3+C3[::-1]], dt, v),
      'C3twirl_first(3 steps)': lambda dt, v: _prod(m, [relabel(seq_first(pr, kin), s) for s in C3], dt, v),
    }
    nsteps = {'altFR_2steps':2,'C3twirl_strang_pal(6 steps)':6,'C3twirl_first(3 steps)':3}
    out = {}
    for name, f in schemes.items():
        rows = []
        for dt in [0.4, 0.2, 0.1, 0.05]:
            T = dt*nsteps.get(name, 1)
            UQ = f(dt, Q.copy()); UeQ = m.exact(Q.copy(), T)
            rows.append((dt, *op_norms(m, UQ, UeQ)))
        r = np.array(rows)
        sl_leak = np.polyfit(np.log(r[:,0]), np.log(np.maximum(r[:,1],1e-300)), 1)[0]
        sl_err = np.polyfit(np.log(r[:,0]), np.log(np.maximum(r[:,2],1e-300)), 1)[0]
        out[name] = dict(rows=rows, slope_leak=sl_leak, slope_inspace=sl_err)
        print(label, f'{name:32s}', ' '.join(f'dt={a:.2f}: L={b:.2e} E={c:.2e}' for a,b,c,_ in rows),
              f'| slopes leak {sl_leak:.2f} in-space {sl_err:.2f}', flush=True)
    res[label] = out
json.dump(res, open('e1_single_step.json','w'), indent=1, default=float)
