from ref import *
# sanity: 2mu G (x) Pi_sym vs library H_nunu, N=2
for zmax, flux in [(1, False), (3, True), (2, False)]:
    modes = grid.modes(zmax, flux=flux); M = len(modes); n = 3*M
    for dE in [None, 0.0, 0.3]:
        G, nn = Gmom(modes, dE)
        P = Params = HM.Params(mu=0.3)
        # Pi_sym flavor
        S = np.zeros((9, 9))
        for a in range(3):
            for b in range(3): S[b*3+a, a*3+b] = 1
        Pis = (np.eye(9)+S)/2
        Gt = G.reshape(M, M, M, M)
        h = 2*0.3*np.einsum('pqrs,abcd->apbqcrds', Gt, Pis.reshape(3,3,3,3)).reshape(n*n, n*n)
        hl = HM.H_nunu(modes, P, dE_tol=dE).toarray()
        print(zmax, flux, M, dE, 'own-vs-lib max diff', abs(h-hl).max(), 'nonnull classes', len(nn))
