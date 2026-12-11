"""TNO tensors of the bath chains and of the junctions (routers and the root) that join them.

Chain sites: every chain site tensor factors as W[p, q, O, I] = sum_r C[p, q, r] B_r[O, I] over the bosonic operator basis B = (1, b, b^dag, n).
The core C does not depend on the Fock dimension d, and B occupies only the diagonals I - O = -1, 0, 1,
so W is built directly as a BandedTensor at any d. OBB (obb.py) puts C and B on separate nodes instead.

Junctions: every bond into a junction carries slots: id, one per source coordinate, and ham (the subtree's Hamiltonian).
Routers sum like-labeled slots of their children; the root couples each source slot to its electronic operator.
"""

from collections.abc import Iterator, Mapping, Sequence

import numpy as np

from treetn.networks import BandedTensor

# Coefficient vectors over B = (1, b, b^dag, n).
_I, _B, _BDAG, _N = np.eye(4, dtype=np.complex128)
_X = _B + _BDAG


def bosonic_op_basis(fock_dim: int) -> BandedTensor:
    """B[r, O, I] for r = (1, b, b^dag, n), stored by its diagonals I - O = -1, 0, 1: b^dag[O, O - 1] = sqrt(O), 1 and n on the main diagonal, b[O, O + 1] = sqrt(O + 1)."""
    levels = np.arange(fock_dim, dtype=np.float64)
    diagonals = np.zeros((4, 3, fock_dim), dtype=np.complex128)
    diagonals[0, 1] = 1.0
    diagonals[1, 2, : fock_dim - 1] = np.sqrt(levels[1:])
    diagonals[2, 0, 1:] = np.sqrt(levels[1:])
    diagonals[3, 1] = levels
    return BandedTensor(diagonals, (-1, 0, 1))


def chain_site_tensor(core: np.ndarray, fock_dim: int) -> BandedTensor:
    """W[..., O, I] = sum_r core[..., r] B_r[O, I] at Fock dimension 'fock_dim'."""
    basis = bosonic_op_basis(fock_dim)
    return BandedTensor(np.tensordot(core, basis.diagonals, axes=(-1, 0)), basis.offsets)


def chain_site_cores(*, ose_prof: np.ndarray, nnc_prof: np.ndarray, lrc_profs: Sequence[Sequence[float]] = ()) -> tuple[np.ndarray, ...]:
    """Return each chain site's Fock-dimension-independent TNO core C[..., r]; chain_site_tensor(C, d) is its TNO tensor."""
    n = len(ose_prof)
    if len(nnc_prof) != n:
        raise ValueError("ose_prof and nnc_prof have unequal lengths.")
    if n == 0:
        raise ValueError("Chain coefficients are empty.")
    lrc_profs = tuple(np.asarray(lrc_prof) for lrc_prof in lrc_profs)
    if any(lrc_prof.shape != (n,) for lrc_prof in lrc_profs):
        raise ValueError("Each lrc prof must have one coeff per chain site")
    return tuple(
        _chain_site_core(freq=ose_prof[idx], nnc=nnc_prof[idx + 1] if idx + 1 < n else None, is_root=idx == 0, lrcs=tuple(lrc_prof[idx] for lrc_prof in lrc_profs))
        for idx in range(n)
    )


def _chain_site_core(*, freq: float, nnc: float | None, is_root: bool, lrcs: tuple[float, ...]) -> np.ndarray:
    """Build root/interior/leaf TNO cores for a bath chain over B = (1, b, b^dag, n).

    Rows face the parent, columns the child.
    Each entry is an operator, stored as its length-4 coefficient vector over B.
    parent_dim and child_dim are the virtual bond dimensions toward the parent and next bath site.
    Nonterminal cores have shape (parent_dim, child_dim, 4); leaves have shape (parent_dim, 4).
    The system-facing bond of the first bath site has size 3 + m; internal bonds have size 4 + m, where m = len(lrcs).

        I for identity
        b for annihilation
        bdag for creation
        X = b + bdag,
        h = freq * (bdag @ b),

    For m lr channels,
        gX is the column of operators lrcs[j] * X
        I_m is the m x m diagonal block of local identities.

    Root (is_root=True, nnc supplied), shape (3+m, 4+m, 4):

        [ I     0       0       0     0 ]
        [ X     0       0       0     0 ]
        [ gX    0       0      I_m    0 ]
        [ h   nnc*b  nnc*bdag   0     I ]

    Interior (is_root=False, nnc supplied), shape (4+m, 4+m, 4):

        [ I      0       0       0     0 ]
        [ bdag   0       0       0     0 ]
        [ b      0       0       0     0 ]
        [ gX     0       0      I_m    0 ]
        [ h    nnc*b  nnc*bdag   0     I ]

    Leaf (is_root=False, nnc=None), shape (4+m, 4):

        [ I    ]
        [ bdag ]
        [ b    ]
        [ gX   ]
        [ h    ]

    A one-site chain is both root and leaf (is_root=True, nnc=None), with shape (3+m, 4):

        [ I  ]
        [ X  ]
        [ gX ]
        [ h  ]

    Leaves retain only the first column, with the child virtual axis removed.
    With no lr channels, omit the gX block row and I_m block column.
    The incoming system coupling is applied by the system tensor, so the root's X entry carries no coupling coefficient here.
    """
    is_leaf = nnc is None
    n_lrcs = len(lrcs)
    bond_dim = 4 + n_lrcs

    parent_dim = 3 + n_lrcs if is_root else bond_dim
    child_dim = 1 if is_leaf else bond_dim
    c = np.zeros((parent_dim, child_dim, 4), dtype=np.complex128)

    c[0, 0] = _I
    if is_root:
        c[1, 0] = _X
    else:
        c[1, 0] = _BDAG
        c[2, 0] = _B

    lrc_start = 2 if is_root else 3
    for lrc_idx, lrc in enumerate(lrcs):
        row = lrc_start + lrc_idx
        c[row, 0] = lrc * _X
        if not is_leaf:
            c[row, 3 + lrc_idx] = _I

    c[-1, 0] = freq * _N
    if not is_leaf:
        c[-1, 1] = nnc * _B
        c[-1, 2] = nnc * _BDAG
        c[-1, -1] = _I
    return c[:, 0] if is_leaf else c


SlotMap = Mapping[str, tuple[int, float]]


def chain_entry_slots(anchor: str, lrc_coords: Sequence[str], kappa: float) -> dict[str, tuple[int, float]]:
    """Describe parent slots for an anchor and its additional long-range coordinates.

    The slot order matches the rows of the first chain site's parent bond in _chain_site_core: I, X, gX, h.
    """
    coords = (anchor, *lrc_coords)
    if len(set(coords)) != len(coords) or set(coords) & {"id", "ham"}:
        raise ValueError("Chain coordinate labels must be unique and cannot use the reserved labels id/ham.")
    return {"id": (0, 1.0), anchor: (1, kappa), **{s: (i + 2, 1.0) for i, s in enumerate(lrc_coords)}, "ham": (len(lrc_coords) + 2, 1.0)}


def _child_terms(child_slots: Sequence[SlotMap]) -> tuple[list[int], Iterator[tuple[str, float, tuple[int, ...]]]]:
    """Return the all-identity selection and (label, weight, selection) for every other slot.

    Each selection picks one child's slot and the identity slot of every other child.
    """
    identity = [slots["id"][0] for slots in child_slots]

    def terms():
        for child_idx, slots in enumerate(child_slots):
            for label, (slot, weight) in slots.items():
                if label != "id":
                    selection = identity.copy()
                    selection[child_idx] = slot
                    yield label, weight, tuple(selection)

    return identity, terms()


def build_additive_router(child_slots: Sequence[SlotMap], *, source_order: Sequence[str]) -> tuple[np.ndarray, dict[str, tuple[int, float]]]:
    """Sum each child's Hamiltonian and like-labeled sources without multiplying them.

    Child slot maps contain label -> (axis idx, scalar weight). Every child
    needs id and ham slots. Returned parent slots have order id, the children's
    source labels in 'source_order', then ham. Physical output/input dimensions are one.
    """
    identity, terms = _child_terms(child_slots)
    present = set().union(*(set(slots) for slots in child_slots)) - {"id", "ham"}
    if not present <= set(source_order):
        raise ValueError(f"Sources {sorted(present - set(source_order))} are missing from source_order.")
    sources = [label for label in source_order if label in present]
    parent = {label: (i, 1.0) for i, label in enumerate(("id", *sources, "ham"))}
    tensor = np.zeros((len(parent), *(len(slots) for slots in child_slots), 1, 1), dtype=np.complex128)
    tensor[(0, *identity, 0, 0)] = 1.0
    for label, weight, selection in terms:
        tensor[(parent[label][0], *selection, 0, 0)] = weight
    return tensor, parent


def build_additive_root(child_slots: Sequence[SlotMap], *, local_ham: np.ndarray, source_ops: Mapping[str, np.ndarray]) -> np.ndarray:
    """Root tensor: 'local_ham' plus each child's Hamiltonian and its sources coupled to 'source_ops'.

    Every non-identity child label must name a source operator, except 'ham', which couples to the
    local identity. The parent virtual axis has dimension one.
    """
    identity, terms = _child_terms(child_slots)
    dim = local_ham.shape[-1]
    operators = {"ham": np.eye(dim), **source_ops}
    tensor = np.zeros((1, *(len(slots) for slots in child_slots), dim, dim), dtype=np.complex128)
    tensor[(0, *identity)] = local_ham
    for label, weight, selection in terms:
        tensor[(0, *selection)] = weight * operators[label]
    return tensor


__all__ = ["bosonic_op_basis", "build_additive_root", "build_additive_router", "chain_entry_slots", "chain_site_cores", "chain_site_tensor"]
