th = lam * 0.37                      # theta = lambda t
G = phase([-th, -th / 2, -th / 2]) @ givens(1, 2, th)
c = Circuit(3).extend(W.inverse())                   # W^dag on r (wire 0)
c.gate(SUM, [2, 1]).gate(SUM, [1, 2])                # V on flavors (wires 1, 2)
c.controlled(G, [0], [0], [2])                       # only G is controlled, r = 0
c.gate(SUM_DAG, [1, 2]).gate(SUM_DAG, [2, 1])        # V^dag
c.extend(W)
