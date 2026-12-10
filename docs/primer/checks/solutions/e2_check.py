def build_UF(th):
    V = Circuit(2).gate(SUM, [1, 0]).gate(SUM, [0, 1])
    G = phase([-th, -th / 2, -th / 2]) @ givens(1, 2, th)
    return Circuit(2).extend(V).gate(G, [1]).extend(V.inverse())
