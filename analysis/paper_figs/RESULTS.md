# Paper figures

Restyled figures for the paper (Computer Modern via mathtext, Okabe--Ito
palette, 9 pt, light grid, B/W-distinguishable markers; `paper_style.py`).
Full treatment is blue, near-shell vermillion, forward black/gray; grids are
marked o / s / D for 11 / 20 / 28 modes.  Each script only reads stored outputs
of the analysis directories named below, nothing is recomputed.

| output | script | data | notes |
|---|---|---|---|
| overview.pdf | fig_overview.py | l3cd/l3cd.json | Fig. 1; (c) `Teq_CD_meas_Kmax`, eps = 1e-3 |
| grids.pdf | fig_grids.py | none | 11 / 28 / 48 modes |
| validation.pdf | fig_validation.py | m1/ | as m1/plot.py without the superseded equal-cost curve |
| resources.pdf | fig_resources.py | l3/l3.json, l3cd/ | headline designs only (near-shell 11 = walk kinetic step); N = 4 per-step values equal the resource table |
| entanglement.pdf | fig_entanglement.py | l4/ | as l4/plot.py |
| qubits.pdf | fig_qubits.py | q2c/parts/batch.json, batch2.json, ntcount.json; l3i/parts/pg_*.json | break-even qutrit gate cost against N: (a) FT r* (band 41 to 83 T per qubit rotation), (b) NT CNOT per SUM, each side at its best; values printed to fig_qubits.out |

    python3 analysis/paper_figs/fig_<name>.py
