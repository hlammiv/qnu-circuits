from ref import *
import sympy
from sympy.matrices.normalforms import smith_normal_form
from sympy import ZZ
def invs(A):
    S = smith_normal_form(A, domain=ZZ); r = A.rank()
    return [abs(S[i, i]) for i in range(r)]
for zmax, flux, dE in [(3, True, 0.3), (3, True, 1.0), (2, False, 1.0)]:
    modes = grid.modes(zmax, flux=flux); M = len(modes)
    G, nn = Gmom(modes, dE); F, _, _ = Fvec(modes)
    def vec(i):
        v = [0]*M; v[i//M] += 1; v[i%M] += 1; return v
    rel = []; reps = []
    for Z, ci, c in nn:
        cc = [i for i in c if abs(F[i]) > 1e-12]; r0 = vec(cc[0]); reps.append((Z, ci, r0))
        for i in cc[1:]: rel.append([a-b for a, b in zip(vec(i), r0)])
    # dedupe relations
    rel = [list(x) for x in {tuple(r) for r in rel}]
    R = sympy.Matrix(rel).T; rk = R.rank(); iv = invs(R)
    out = []
    for a in range(len(reps)):
        for b in range(a+1, len(reps)):
            d = sympy.Matrix([x-y for x, y in zip(reps[a][2], reps[b][2])])
            Rd = R.row_join(d)
            if Rd.rank() == rk:
                inZ = (np.prod(invs(Rd)) == np.prod(iv))
                out.append((reps[a][:2], reps[b][:2], 'in Z-span' if inZ else 'torsion-separable'))
    print(M, dE, 'invariants', iv, out, flush=True)
