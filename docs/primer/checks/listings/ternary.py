import numpy as np
from qnu.grid import bt_encode, encode_levels, decode_levels, index_to_levels
from qnu.qutrit_sim import Circuit, X12, basis_state
print(bt_encode(7, 3), encode_levels(7, 3))        # -> [1, -1, 1] [1, 2, 1]
neg = Circuit(3).gate(X12, [0]).gate(X12, [1]).gate(X12, [2])
out = neg.apply(basis_state(encode_levels(7, 3)))
lv = index_to_levels(int(np.argmax(abs(out))), 3)
print(lv, decode_levels(lv))                       # -> [2, 1, 2] -7
