"""qnu: qutrit simulation of neutrino-neutrino dynamics on a finite-volume grid.

Units: momenta/energies in units of 2*pi/L (|p| -> |z| for integer z).
See README / module docstrings for the agreed conventions.
"""
from ._guard import MAX_DENSE_DIM, DenseTooLargeError, check_dense
from . import grid, weights, qutrit_sim, embedding
from . import hamiltonians, evolution, nbody, arith

__all__ = ["MAX_DENSE_DIM", "DenseTooLargeError", "check_dense", "grid", "weights", "qutrit_sim", "embedding", "hamiltonians", "evolution", "nbody", "arith"]
__version__ = "0.0.1"
