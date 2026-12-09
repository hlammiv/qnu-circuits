# legacy/

Verbatim **copies** (not moves) of exploratory scripts and their outputs from the
parent project directory `neutrinos_qutrit/`, kept here for provenance. The
originals remain in place and are not modified. Copied 2026-12-09.

| file | origin | sha256 (at copy time) |
|---|---|---|
| `t6_dictionary.py` | `../t6_dictionary.py` | `77c1de150d6c5b4fbe06eb378f48138ce5f733bfbc2c397b462e3a30633f9e53` |
| `grid_study.py` | `../grid_study.py` | `14d522f71af563c67e2103a24e3b19d53f050a172286aecf72d129a25c709118` |
| `closure2.py` | `../closure2.py` | `86bd9a0dc7ff037c5fd04335bfc960dc34c111230bcba08ad250ea74a821b7f6` |
| `t6_gdict_11mode_shell.csv` | output of `t6_dictionary.py` | `788f18251120026a83c23315c10cc038887d51bf0f1b5ebf7ada93b95683cb7f` |
| `t6_gdict_11mode_window.csv` | output of `t6_dictionary.py` (dE<=0.3) | `0515e88aaa93a0704833f7712c95cf349d5e4c2c5eb18357ce7005b1b7346728` |

Notes

- `t6_dictionary.py` is the reference that `qnu.grid` / `qnu.weights` port:
  `cart_modes` -> `qnu.grid.modes` (same mode ordering), `ffun` -> `qnu.weights.f`,
  `gwt` -> `qnu.weights.g`, `blocks_byZ` -> `qnu.weights.blocks_by_Z`,
  `partner_stats` -> `qnu.weights.partner_stats`.
- **Do not run `t6_dictionary.py` from here**: it writes its CSVs to a hard-coded
  absolute path in the parent directory. The scratch checks import only its
  function definitions (via `ast`) to compare against the port.
