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
