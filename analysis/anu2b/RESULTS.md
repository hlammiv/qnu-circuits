# ANU2b (part 1): the νν̄ step with the NT beam W

`reprice.py` repeats the ANU2 cost census on 11 modes with the NT beam W of `qnu.ntbeam` (`beam_W`) in place of the C6c preset W. NT SUM is counted on built point circuits after `merge_1q`. The run takes 2 s on one core.

## Answer

- **The C6c row reproduces ANU2 exactly.** It gives 126 SUM per register, 152 per νν̄ pair and 9 per like-species pair.
- **The beam W lowers only the per-register part, from 126 to 118 SUM per point.** This holds on the crossed label (L = 40) and on the νν label (L = 28) alike. The pair parts (152 and 9) do not change, because they act only on flag and flavor qutrits.
- **Order-2 step (2L − 1 points), mixed system with Nν = Nν̄ = N/2 on the crossed label, against N ν on the νν label:**

  | N | νν, C6c | mixed, C6c | ratio | νν, beam | mixed, beam | ratio |
  |---|---|---|---|---|---|---|
  | 2 | 14 355 | 31 916 | 2.22 | 13 475 | 30 652 | **2.27** |
  | 4 | 30 690 | 89 270 | 2.91 | 28 930 | 86 742 | **3.00** |
  | 8 | 69 300 | 280 292 | 4.04 | 65 780 | 275 236 | **4.18** |
  | 32 | 467 280 | 3 563 216 | 7.63 | 453 200 | 3 542 992 | **7.82** |

  - The ratio goes up a little. The beam W lowers the per-register term, and that term is a larger share of the pure νν step than of the mixed step.
  - Paper sentence: 2.2 to 2.9 and 7.6 become 2.3 to 3.0 and 7.8.
- **Not repriced: FT.** The FT headline of the νν step uses the shared W and count registers (l3cd), which are built for the νν pair structure. The νν̄ pair layer has no count-register form yet (ANU2b part 2, C6h layer for νν̄ pairs).
- The per-register drop here (−8) is smaller than the −10 per point in NTA (2 W + 2 flags only). The two censuses count different pieces, and I have not traced the gap.

# ANU2b (part 2): count-register νν̄ layer and the ν̄ν̄ groups

`qnu/countpair_nb.py`, `anu2b.py` (parts `count`, `bb`, `cost`), `tests/test_countpair_nb.py`. All runs on one core.

## Answer

- **Count layer (NT): exact, but it does not pay in SUM.**
  - For each flavor, the pair phase of group m is c_A·A_x·Ā_x + c_d·d_x·d̄_x. Here A counts the in-V registers, d sums bal(flag), c_A = −ang(γ_m − ¼)/2 and c_d = ang/8. With γ = (½, ¼, ¼), only group m = 0 needs the A counts.
  - The layer alone matches the pairwise phase to ≤ 3×10⁻¹⁴ for every input class up to 4+4 (`count.out`, 12 unit tests).
  - One whole point with the layer matches the exact group factors on 4 modes, 1+1 (all 144 inputs) and 2+1 (all 1728), to 9×10⁻¹⁴ with zero leak (count wires included).
  - The 11-mode point checks were stopped. The 2+1 check on 4 modes alone took 2 h on one core.
  - Cost per point on 11 modes, beam W, Nν = Nν̄ = N/2 (`anu2b_cost.json`):

    | N | SUM pairwise → count | rotations pairwise → count |
    |---|---|---|
    | 2 | 388 → 3 452 | 100 → 96 |
    | 8 | 3 376 → 17 840 | 1 504 → 384 |
    | 32 | 42 688 → 118 592 | 23 680 → 1 536 |

  - NT SUM: the count layer is 8.9× more at N = 2 and still 2.8× more at N = 32 (the trend crosses near N ≈ 100), as for C6h. Keep the pairwise layer for NT.
  - Rotations: 15× fewer at N = 32. Rotations set the FT cost, so the **FT version** is the piece worth building. It needs an exact Clifford+T form of the temporary [x = x₀]·f (two controls). Not written yet.
- **ν̄ν̄ groups (never tested in ANU2): verified.**
  - Like-species groups on ν̄ registers use the conjugate columns at −k, the ν̄ frame of the shared point.
  - Their sum over points reproduces H_ν̄ν̄ = conj(H_νν) on antisymmetric states to 9×10⁻⁸. That is the finite-difference precision of the check.
  - Trotter steps on 4 modes against exact evolution to t = 6:
    - (0, 2), kinetic + ν̄ν̄: order 1 slope 0.98, order 2 slope 2.00. The error is 1.0×10⁻⁴ at δt = 0.1, order 2.
    - (1, 2), kinetic + ν̄ν̄ + νν̄: order 2 slope 2.00, error 3.6×10⁻³ at δt = 0.1.
    - Leak ≤ 7×10⁻¹⁴ everywhere (`anu2b_bb.json`).
- **Not done:** fewer than 12 groups (bound 7), and the FT count layer (done in part 3 below).

# ANU2b (part 3): the FT count layer for νν̄ pairs

`qnu/countpair_nb.py` (`mode='ft'`), `tests/test_countpair_nb.py` (FT tests), `anu2b.py` part `costft`.

## What it is

- **d term:** the temporary t = [x = x₀]·f is f − f(x − x₀)² over F₃. That is cubic with one product, so `ftmbu.shift2` writes it exactly.
- **A term (group m = 0 only):** [x = x₀]·f² has an f²x² term, which `shift2` does not take. So q = f² goes into one extra qutrit first (C′(X), 3 T), then t += [x = x₀]·q by `shift2` on (q, x).
- **Uncompute:** t by Fourier measurement with the correction ω^{−m g} (`ftmbu.phase2`), q by Fourier measurement with a Clifford correction.
- **Increments:** the C6h FT adders (`countpair._incr`, FT).
- **Wires:** one more than NT (the square qutrit q).

## Checks (one core, 11 s for the whole test file)

- Deferred-measurement form against the pairwise phase on every flag/flavor input, (Nν, Nν̄) = (1,1), (2,1), (1,2), groups m = 0 and 1: max difference below 1e-11, all ancillas clean.
- Executed branch (2+2): the census is the same for outcomes 1 and 2, and it has no fixed non-Clifford+T gate and no non-diagonal rotation. Only the count rotations remain.

## Cost (one point, `anu2b_costft.json`, `costft.out`)

11 modes, default FT W, one point, executed branch, after `merge_1q`, Nν = Nν̄ = N/2. N = 64 was a separate run (ANU2B_N=64), merged into the same file.

| N | pairwise T | pairwise rotations | count T | count rotations |
|---|---|---|---|---|
| 2 | 636 | 100 | 4 428 | 96 |
| 4 | 1 272 | 384 | 10 584 | 384 |
| 8 | 2 544 | 1 504 | 22 896 | 384 |
| 16 | 5 088 | 5 952 | 56 736 | 864 |
| 32 | 10 176 | 23 680 | 131 328 | 1 536 |
| 64 | 20 352 | 94 464 | 303 552 | 1 536 |

- **The count layer pays from N = 8 in rotations.** Pairwise rotations grow as the number of pairs. Count rotations grow with the counter width only: 1 536 at both N = 32 and 64.
- **Its exact T grows as N log N.** At N = 64 that is 15× the pairwise T.
- Run time: 25 s for N = 2…32 and 38 s for N = 64, one core.
- The q2c comparison with a qubit count layer is in `analysis/q2c/RESULTS.md` ("Scaling with N and modes").
