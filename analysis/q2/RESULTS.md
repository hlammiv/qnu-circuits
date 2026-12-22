# Q2a: qubit resources from the stored qutrit censuses (estimate)

`q2.py` (seconds, no new circuits) applies the per-gate qubit costs of `analysis/q1` to the
headline censuses of `analysis/l3cd` (11 / 20 / 28 modes, N = 3-32, eps = 1e-3 and 1e-2).
Each qutrit is two qubits (|11> unused).  Output: `q2.json`, `q2.out`.

## Results

- **Width.** 2 x qutrits: full 64 / 76 qubits at N = 4 (near term / FT), 512 / 536 at N = 32;
  near-shell 52-56 at N = 4, 354 at N = 32.
- **Near term.** CNOT = 13 x SUM from the SUM gates alone, 13.3 x SUM with the Q1 calibration
  (the other gates of the Q1 near-shell step add 2.5%).  The ratio is the same for both
  treatments, so the near-term crossings are those of the qutrit SUM counts.  Caveat: the
  calibration comes from a near-shell step; the full step's W has more non-monomial
  single-qutrit gates (2 CNOT each), so 13.3 may be low for full.
- **Fault tolerant (upper-bound estimate).** Qubit T-equivalents to t = 6 over the qutrit
  Clifford+D totals, Ross-Selinger, SUM proxy:
  - near-shell 2.2 (11 modes), 1.6-1.7 (20, 28 modes); RUS about half of that.
  - full 15-27, growing with N.
  - On qubits full is not below near-shell for any N <= 32 on any grid (qutrit: N = 6, 6, 32).
- **Why full is so much worse.** The FT full step is built mostly from exact qutrit Clifford+T
  (adders, flags, count registers: 70 026 qutrit T per step at N = 4, 11 modes).  In the
  embedding each qutrit T is a phase of 2 pi / 9 and becomes 2 synthesized qubit rotations.
  The same holds, less strongly, for the C5k2 near-shell pair term, which trades rotations for
  qutrit T: on the pre-C5k census near-shell would be close to Q1's 0.9.
- **So this is an upper bound** for a translation of circuits optimized for qutrits.  A fair qubit
  number needs qubit-native arithmetic for the adders, flags and count registers (Q2b / Q2c).

## Assumptions (see the q2.py docstring)

- Rotations per step = 2 T_exact + zeta9 + single + 2 general + r x nondiag, r = 2 (full, real
  Givens) or the Q1 average 1.38 (near-shell).  Rotation T from delta = eps / (n x rotations).
- The FT censuses do not store SUM or qutrit-Clifford counts.  "lower" sets the FT SUM to 0,
  "proxy" uses the near-term SUM per step (12 T each); they differ by 2-6%.  Qutrit Cliffords
  that become qubit rotations (F, S) are not counted.
- Antisymmetrizer included (l = 5, Eq. antisym-cost of the paper).
