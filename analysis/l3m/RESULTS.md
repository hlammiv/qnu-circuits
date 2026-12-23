# L3m: census of the (A) step on 20 and 28 modes for more N

Census only (no state vector) of the assembled (A) order-2 step, the same circuit as `c10f stepa`
(kg ordering, walk kinetic, census after merge_1q), at N other than 3. The N = 3 rows reproduce
`c10f/c10f.json` stepa exactly (asserted). Each N takes 3 to 26 s.

    python3 -W ignore analysis/l3m/l3m.py z4-flux nt 3 4 5 6 8     (and ft; z3-full nt/ft 3 4)
    python3 analysis/l3m/l3m.py merge                               -> l3m.json, log l3m.out

## 20 modes (z4-flux, L = 66)

| N | NT SUM | FT SUM | FT T | FT units (ii) | units / law |
|---|---|---|---|---|---|
| 3 | 104244 | 257514 | 228726 | 66207 | 1 |
| 4 | 141362 | 345722 | 304968 | 89856 | 1.0059 |
| 5 | 179665 | 435115 | 381210 | 114295 | 1.0117 |
| 6 | 219153 | 525693 | 457452 | 139524 | 1.0173 |
| 8 | 301684 | 710404 | 609936 | 192352 | 1.0282 |

- The law a N + b C(N,2) through N = 2 and 3 (the one L3 used for the 20-mode rows) reproduces the
  NT SUM, FT SUM and FT T counts exactly at N = 4 to 8.
- The rotation units grow slightly faster than the law, 0.6% above it at N = 4 and 2.8% at N = 8,
  as the single-level rotations do on 11 modes.

## 28 modes (z3-full, L = 105)

| N | NT SUM | NT units | FT SUM | FT T | FT units |
|---|---|---|---|---|---|
| 3 | 260337 | 140676 | 501105 | 440154 | 115584 |
| 4 | 350890 | 190084 | 671914 | 586872 | 156628 |

No change to `qnu/`.
