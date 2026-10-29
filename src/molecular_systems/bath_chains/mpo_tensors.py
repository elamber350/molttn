from collections.abc import Callable, Sequence
from functools import partial

import numpy as np

from .operators import bosonic_annihilation, bosonic_creation, bosonic_number, bosonic_position, identity


def chain_mpo_factories(*, ose_prof: np.ndarray, nnc_prof: np.ndarray, lrc_profs: Sequence[Sequence[float]] = ()) -> tuple[Callable[[int], np.ndarray], ...]:
    """Return a tuple of W tensor factories with Fock dimension as the parameter."""
    n = len(ose_prof)
    if len(nnc_prof) != n:
        raise ValueError("ose_prof and nnc_prof have unequal lengths.")
    if n == 0:
        raise ValueError("Chain coefficients are empty.")
    lrc_profs = tuple(np.asarray(lrc_prof) for lrc_prof in lrc_profs)
    if any(lrc_prof.shape != (n,) for lrc_prof in lrc_profs):
        raise ValueError("Each lrc prof must have one coeff per chain site")
    return tuple(
        partial(_build_chain_site_mpo_tensor, freq=ose_prof[idx], nnc=nnc_prof[idx + 1] if idx + 1 < n else None, is_root=idx == 0, lrcs=tuple(lrc_prof[idx] for lrc_prof in lrc_profs))
        for idx in range(n)
    )


def _build_chain_site_mpo_tensor(fock_dim: int, *, freq: float, nnc: float | None, is_root: bool, lrcs: tuple[float, ...]) -> np.ndarray:
    """Build root/interior/leaf W matrices for a bath-chain MPO.

    Rows face the parent, columns the child.
    Each entry is a (fock_dim, fock_dim) operator, with physical axes (output, input).
    d = fock_dim. parent_dim and child_dim are the virtual bond dimensions toward the parent and next bath site.
    Nonterminal tensors have shape (parent_dim, child_dim, d, d); leaves have shape (parent_dim, d, d).
    The system-facing bond of the first bath site has size 3 + m; internal bonds have size 4 + m, where m = len(lrcs).

        I for identity
        b for annihilation
        bdag for creation
        X = b + bdag,
        h = freq * (bdag @ b),
        
    For m lr channels,
        gX is the column of operators lrcs[j] * X
        I_m is the m x m diagonal block of local identities.

    Root (is_root=True, nnc supplied), shape (3+m, 4+m, d, d):

        [ I     0       0       0     0 ]
        [ X     0       0       0     0 ]
        [ gX    0       0      I_m    0 ]
        [ h   nnc*b  nnc*bdag   0     I ]

    Interior (is_root=False, nnc supplied), shape (4+m, 4+m, d, d):

        [ I      0       0       0     0 ]
        [ bdag   0       0       0     0 ]
        [ b      0       0       0     0 ]
        [ gX     0       0      I_m    0 ]
        [ h    nnc*b  nnc*bdag   0     I ]

    Leaf (is_root=False, nnc=None), shape (4+m, d, d):

        [ I    ]
        [ bdag ]
        [ b    ]
        [ gX   ]
        [ h    ]

    A one-site chain is both root and leaf (is_root=True, nnc=None), with shape (3+m, d, d):

        [ I  ]
        [ X  ]
        [ gX ]
        [ h  ]

    Leaves retain only the first column, with the child virtual axis removed; d = fock_dim.
    With no lr channels, omit the gX block row and I_m block column.
    The incoming system coupling is applied by the system tensor, so the root's X entry carries no coupling coefficient here.
    """
    is_leaf = nnc is None
    n_lrcs = len(lrcs)
    bond_dim = 4 + n_lrcs

    parent_dim = 3 + n_lrcs if is_root else bond_dim
    child_dim = 1 if is_leaf else bond_dim
    w = np.zeros((parent_dim, child_dim, fock_dim, fock_dim), dtype=np.complex128)

    ident, x, b, bdag = identity(fock_dim), bosonic_position(fock_dim), bosonic_annihilation(fock_dim), bosonic_creation(fock_dim)

    w[0, 0] = ident
    if is_root:
        w[1, 0] = x
    else:
        w[1, 0] = bdag
        w[2, 0] = b

    lrc_start = 2 if is_root else 3
    for lrc_idx, lrc in enumerate(lrcs):
        row = lrc_start + lrc_idx
        w[row, 0] = lrc * x
        if not is_leaf:
            w[row, 3 + lrc_idx] = ident

    w[-1, 0] = freq * bosonic_number(fock_dim)
    if not is_leaf:
        w[-1, 1] = nnc * b
        w[-1, 2] = nnc * bdag
        w[-1, -1] = ident
    return w[:, 0] if is_leaf else w
