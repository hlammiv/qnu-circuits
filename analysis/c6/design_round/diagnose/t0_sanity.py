from lib import *
rng=np.random.default_rng(0)
m=Model(grid.modes(2,True), HM.Params(), 3, kin=False)
v=rand_antisym(m,rng)
print('H antisym-preserving:', leak(m,m.H(v)))
w=m.exact(v,1.0); print('exact leak',leak(m,w), np.linalg.norm(w))
# relabel convention check
sig=(1,2,0); inv=np.argsort(sig)
x=rng.normal(size=(m.n,)*3)+0j
a=m.permute(m.app2(m.U2(0.3), m.permute(x,inv),0,1),sig)
b=m.app2(m.U2(0.3),x,sig[0],sig[1]); print('relabel conv', np.abs(a-b).max())
for dt in [0.4,0.2,0.1,0.05]:
    print(dt, leak(m, m.run(seq_first(m.pairs,False),dt,v)))
# compare to first_quantized_H
from qnu import nbody
Hf=nbody.first_quantized_H(m.modes,m.P,3,include_kin=False)
print('H vs ref', np.abs(Hf@v.ravel()-m.H(v).ravel()).max())
m2=Model(grid.modes(2,True), HM.Params(), 3)
Hf=nbody.first_quantized_H(m.modes,m.P,3)
print('H vs ref kin', np.abs(Hf@v.ravel()-m2.H(v).ravel()).max())
