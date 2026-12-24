"""Qutrit block form W' T^dag W'^dag against the shared-W junction (Q2c batching study).

For the L3i2 pair of each grid (11: conf10, 20: conf12, 28: conf1): the confined W'
(best of 16 seeded greedy runs, l3i2.Search.best_W) and its FT census, and the linear
T^dag on the trits (per component and trit k: diag(1, e^{i th}, e^{-i th}),
th = -2 pi a_c 3^k / L), classified per gate.  Output parts/block_W.json.
Run from the qnu-circuits root: python3 analysis/l3i/block_w.py
"""
import sys, os, importlib.util, json, math
sys.argv=[sys.argv[0]]
HERE=os.path.join(os.getcwd(),"analysis","l3i")
spec=importlib.util.spec_from_file_location("l3i2", os.path.join(HERE,"l3i2.py"))
M=importlib.util.module_from_spec(spec); sys.modules["l3i2"]=M; spec.loader.exec_module(M)
import numpy as np
from qnu import grid
from qnu import qutrit_sim as qs
out={}
conf={"11":10,"20":12,"28":1}
for g,pi in conf.items():
    tw,n=M.grid_setup(g); M.CTX_set(tw=tw,n=n,s=None)
    pool=M._Pool(2); S=M.Search(tw,n,pool)
    a,b=M.L3.special_pairs(tw,n)[pi]
    Wteq,Wd,plan=S.best_W(a,b,16); pool.close()
    c=M.L3.reg_census(Wd.steps,n,Wd.n_anc)
    # linear T^dag on the trits: per component c, trit k: diag(1, e^{i th}, e^{-i th}), th = -2 pi a_c 3^k / L
    kinds={"general":0,"single":0,"zeta9":0,"T":0,"clifford":0}
    from qnu import resources as rs
    for comp in range(2):
        for k in range(n):
            th=-2*math.pi*float(tw.a[comp])*3**k/tw.L_inner
            U=np.diag([1,np.exp(1j*th),np.exp(-1j*th)])
            r=rs.classify_1q(U)["kind"]
            if r=="approx": kinds["general"]+=1
            else: kinds[r if r in kinds else "clifford"]+=1
    out[g]={"pair":pi,"W_teq":Wteq,"W_steps":len(Wd.steps),"W_census":{k:int(c[k]) for k in ("T","zeta9","single","general","nondiag")},"Tdag":kinds}
    print(g,out[g],flush=True)
json.dump(out,open("analysis/l3i/parts/block_W.json","w"),indent=1)
