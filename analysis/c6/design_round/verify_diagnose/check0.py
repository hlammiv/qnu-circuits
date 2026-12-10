from vlib import *
# sanity: Hsp equals tensor Hv, H commutes with perms, exact stays antisym
rng=np.random.default_rng(5)
modes=grid.modes(3,True)[:4]; s=Sys(modes,HM.Params(mu=0.1),3)
v=rng.normal(size=(s.n,)*3)+1j*rng.normal(size=(s.n,)*3)
print('Hsp vs Hv', np.linalg.norm((s.Hsp()@v.ravel()).reshape(v.shape)-s.Hv(v)))
a=s.A(v); a/=np.linalg.norm(a)
print('exact leak', s.leak(s.exact(a,5.0)))
# h2 kills pair-symmetric
n=s.n; Sw=HM.swap_operator(n).toarray(); print('h2 (1+SW)', np.abs(s.h2@(np.eye(n*n)+Sw)).max())
