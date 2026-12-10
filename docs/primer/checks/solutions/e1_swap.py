# SWAP = (X12 x 1) SUM_{0->1} SUM^dag_{1->0} SUM_{0->1}   (matrix order)
S = (Circuit(2).gate(SUM, [0, 1]).gate(SUM_DAG, [1, 0]).gate(SUM, [0, 1])
     .gate(X12, [0]))
