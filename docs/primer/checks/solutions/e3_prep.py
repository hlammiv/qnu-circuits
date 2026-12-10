def prep(v):
    """W with W|0> = v (unit 3-vector): R01, then R12, then Ph (circuit order)."""
    a, b, cc = v
    th1 = 2 * np.arccos(min(1.0, abs(a)))
    th2 = 2 * np.arctan2(abs(cc), abs(b))
    ph = [np.angle(a), np.angle(b) + np.pi / 2, np.angle(cc) + np.pi]
    return (Circuit(1).gate(givens(0, 1, th1), [0]).gate(givens(1, 2, th2), [0])
            .gate(phase(ph), [0]))
_rng = np.random.default_rng(7)
_f = _rng.normal(size=3) + 1j * _rng.normal(size=3)
W = prep(_f / np.linalg.norm(_f))
