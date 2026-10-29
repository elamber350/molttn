from collections.abc import Iterator, Mapping, Sequence

import numpy as np

SlotMap = Mapping[str, tuple[int, float]]


def chain_entry_slots(anchor: str, lrc_coords: Sequence[str], kappa: float) -> dict[str, tuple[int, float]]:
    """Describe parent slots for an anchor and its additional long-range coordinates."""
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


__all__ = ["build_additive_root", "build_additive_router", "chain_entry_slots"]
