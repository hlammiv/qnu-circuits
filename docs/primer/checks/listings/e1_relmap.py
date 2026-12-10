T = np.zeros((9, 9))                       # target |x,y> -> |x+y, x-y>
for x in range(3):
    for y in range(3):
        T[3 * ((x + y) % 3) + (x - y) % 3, 3 * x + y] = 1
print(np.allclose(circuit_unitary(V, 2), T, atol=1e-12))       # -> True
