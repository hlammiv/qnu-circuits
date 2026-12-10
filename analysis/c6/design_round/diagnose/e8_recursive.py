# E8: recursive (nested) palindromic C3 twirl of Strang, N=3: leak order per cycle
from lib import *
modes = grid.modes(3, True)[:5]
m = Model(modes, HM.Params(mu=0.1), 3)
Q = antisym_basis(m)
pr = m.pairs; S = seq_strang(pr)
C3 = [(0,1,2),(1,2,0),(2,0,1)]
comp = lambda g, s: tuple(g[s[i]] for i in range(3))
lvl1 = C3 + C3[::-1]
lvl2 = [comp(g, s) for g in (C3 + C3[::-1]) for s in lvl1]
for name, sigs in [('strang x1', [(0,1,2)]), ('twirl L1 (6)', lvl1), ('twirl L2 (36)', lvl2)]:
    rows = []
    for dt in [0.2, 0.1, 0.05]:
        w = Q.copy()
        for s in sigs: w = m.run(relabel(S, s), dt, w)
        ex = m.exact(Q.copy(), dt*len(sigs))
        rows.append((dt, *op_norms(m, w, ex)[:2]))
    r = np.array(rows)
    print(f'{name:14s}', ' '.join(f'dt={a}: L={b:.2e} E={c:.2e}' for a, b, c in rows),
          '| slope leak %.2f' % np.polyfit(np.log(r[:,0]), np.log(r[:,1]), 1)[0], flush=True)
