import numpy as np, itertools
w=np.exp(2j*np.pi/3); F=np.array([[w**(j*k) for j in range(3)] for k in range(3)])/np.sqrt(3)
d=np.linalg.det(F); print('det F =',np.round(d,12),' arg/(2pi)=',np.angle(d)/(2*np.pi))
S=np.diag([1,1,w]); T=np.diag([1,np.exp(2j*np.pi/9),np.exp(-2j*np.pi/9)])
print('det S',np.round(np.linalg.det(S),6),' det T',np.round(np.linalg.det(T),6))
# random words in <F,S,T>: check det in mu_12 (4th roots x cube roots), never a primitive 9th-root factor
rng=np.random.default_rng(0); G=[F,S,T]; dets=set()
for _ in range(3000):
    U=np.eye(3,dtype=complex)
    for g in rng.integers(0,3,30): U=G[g]@U
    a=np.angle(np.linalg.det(U))/(2*np.pi)*36; dets.add(int(np.round(a))%36)
print('det(word) in units of 2pi/36:',sorted(dets),' (multiples of 3 <=> trivial 9-part beyond mu_3)')
# diag phases found in words (up to global phase): which diagonal words appear?
