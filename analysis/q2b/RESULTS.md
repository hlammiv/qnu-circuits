# Q2b: the full (A) order-2 step on qubits, gate by gate

Driver `q2b.py` (see its docstring for the translation).  Parts in `parts/`, logs in `logs/`,
non-monomial fits cached in `q2b_fits.json`.  Per step = census(2 steps) - census(1 step),
prep excluded.  For N > 3 the builders get an empty prep (antisymmetrizers exist only for
N = 2, 3), which does not change the per-step numbers.

## Gate set (`parts/gateset_11_N2.json`)

11 modes, N = 2: the NT step contains only SUM-type and single-qutrit gates, the FT step only
SUM-type, single-qutrit and MBU Fourier gates.  No unsupported operations.

## Per-step costs, 11 modes

| N | mode | qubits | CNOT | CNOT depth | T | non-Clifford depth | rotations | qutrit SUM |
|---|------|--------|---------|---------|---------|---------|---------|---------|
| 3 | NT   | 48     | 263,592 | 92,660  | 232,344 | 64,234  | 22,884  | 19,362  |
| 4 | NT   | 64     | 364,482 | 99,245  | 321,816 | 69,127  | 31,848  | 26,818  |
| 3 | FT   | 60     | 1,104,944 | 484,135 | 1,004,934 | 352,321 | 161,969 | 79,696 |
| 4 | FT   | 76     | 1,507,091 | 595,546 | 1,368,764 | 425,767 | 219,832 | 108,417 |

- CNOT per qutrit SUM is 13.6 (NT) and 13.9 (FT), close to the 13 CNOT of one translated SUM;
  the rest comes from the single-qutrit gates.
- The SUM gates (12 T each) give all of the NT qubit T count and 95% of the FT one.
- The qubit rotation count is much larger than the qutrit one (FT N = 3: 161,969 against
  1,225).  The step has 50,952 diagonal and 17,930 non-monomial single-qutrit gates per step
  (FT N = 3), and on qubits these become arbitrary-angle rotations; the split per gate type
  has not been tabulated.
- From N = 3 to 4 the NT CNOT count grows by 1.38 and the FT CNOT count by 1.36.

## Caveats

- The FT step uses the C6c FT W.  The shared W of `analysis/l3i` (the headline FT step) is not
  built by a public builder, so its change is not in these numbers.
- Only the 11-mode grid was translated.
