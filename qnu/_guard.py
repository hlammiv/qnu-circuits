"""Memory guard for dense linear algebra.

Any routine in ``qnu`` that would materialise a dense matrix of dimension
``dim x dim`` must call :func:`check_dense` first.  Above ``MAX_DENSE_DIM`` the
caller must use ``scipy.sparse`` + ``scipy.sparse.linalg.expm_multiply`` on
state vectors instead.  (3**7 = 2187 <= 4096 < 3**8 = 6561, so dense
register-space operators are allowed on at most 7 qutrits.)
"""
from __future__ import annotations

MAX_DENSE_DIM = 4096


class DenseTooLargeError(ValueError):
    """Raised when a dense matrix larger than MAX_DENSE_DIM would be formed
    (a ValueError so callers can catch it generically; acts like MemoryError)."""


def check_dense(dim: int, *, allow_large: bool = False, what: str = "matrix") -> int:
    """Validate that a dense ``dim x dim`` object may be formed.

    Returns ``dim`` (as int) on success; raises :class:`DenseTooLargeError` if
    ``dim > MAX_DENSE_DIM`` and ``allow_large`` is not set.
    """
    dim = int(dim)
    if dim < 0:
        raise ValueError(f"negative dimension {dim}")
    if dim > MAX_DENSE_DIM and not allow_large:
        mb = dim * dim * 16 / 2**20
        raise DenseTooLargeError(
            f"refusing to form dense {what} of dimension {dim} > MAX_DENSE_DIM="
            f"{MAX_DENSE_DIM} (~{mb:.0f} MiB complex128); use scipy.sparse + "
            f"expm_multiply on state vectors, or pass allow_large=True explicitly")
    return dim
