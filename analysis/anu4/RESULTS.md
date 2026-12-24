# ANU4: the nu-nubar flavor channel in a mixed gas (exact evolution)

Driver `anu4.py`, figure `plot_anu4.py` -> `anu4_survival.pdf/png`.  Parts in `parts/`.

## Setup

- 11-mode grid, 2 nu + 2 nubar, one total-momentum sector, two-species Fock basis built
  directly (dimension 1557 for the ELN start, 153 for the bipolar start).
- Hamiltonian: kinetic (nu and nubar), nu-nu, nubar-nubar, and the CSY nu-nubar term
  (`qnu.antinu`), three flavors.
- The particle numbers are fixed, so "annihilation" here means the flavor channel
  nu_a nubar_a -> nu_b nubar_b of the nu-nubar term.
- Control `--noann`: F_nunubar -> 1/2.  This makes the whole nu-nubar term flavor blind, so the
  control removes that channel and any other flavor structure of the nu-nubar term together.
- Initial states (both all electron flavor):
  - `eln`: nu_e in the modes with p_y > 0, nubar_e in their mirror modes (ELN crossing);
  - `bip`: nu_e and nubar_e in the same modes (bipolar control).
- mu = 0.3 and 0.05, t in [0, 60], 241 samples (dt = 0.25).  Norm drift <= 5e-14,
  Hermiticity error <= 7e-17.

## Check (`check.json`)

Fock-space H against first quantization on 4 modes: max eigenvalue difference 5.8e-15 for
(2,0) and (0,2), 4.4e-15 for (1,1), 2.1e-14 for (2,1).  PASS.

## Results (second-half means; flavor numbers out of 2, full mixing = 0.67 each)

| start | mu  | nu-nubar channel | nu (e, mu, tau)  | n(nu_x)+n(nubar_x), x = mu, tau |
|-------|-----|------------------|------------------|---------------------------------|
| eln   | 0.3 | on               | 0.76 0.61 0.63   | 2.49 |
| eln   | 0.3 | off              | 1.87 0.05 0.07   | 0.25 |
| eln   | 0.05| on               | 0.79 0.58 0.63   | 2.42 |
| eln   | 0.05| off              | 1.90 0.04 0.05   | 0.19 |
| bip   | 0.3 | on               | 0.70 0.58 0.73   | 2.61 |
| bip   | 0.3 | off              | 1.87 0.05 0.07   | 0.25 |
| bip   | 0.05| on               | 1.80 0.08 0.12   | 0.40 |
| bip   | 0.05| off              | 1.90 0.05 0.05   | 0.20 |

- With the channel on, the ELN-crossing start reaches near full mixing at both couplings.
  At mu = 0.05 n(nu_e)/N first drops below 0.45 at t = 3.75, while the bipolar start at mu = 0.05 barely moves.  The
  fast conversion thus needs the ELN crossing at weak coupling, as in the fast flavor
  instability.
- With the channel off, all four runs keep n(nu_e)/N >= 0.89 in the second half.
- In every "on" run the nu and nubar flavor numbers agree to 0.01 at all times while about
  half of each species converts, so the conversion goes through pairs
  nu_e nubar_e -> nu_x nubar_x.
- The eln mu = 0.3 "on" curve oscillates faster than the dt = 0.25 sampling resolves; its
  second-half mean is stable but the curve shape in the figure is undersampled.

## Not done

- Mean-field comparison of the same runs.
- Larger N (2 + 2 is the only size run) and other grids.
