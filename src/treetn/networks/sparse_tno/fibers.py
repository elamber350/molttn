"""Contractions at a branching root whose TNO terms each act on at most one child subtree.

Such a root W[p, q_1..q_n, O, I] is nonzero only on the fibers where at most one q_k != 0 (slot 0 is each subtree's identity),
so W = sum_k W_k prod_{j != k} delta(q_j, 0), and every term contracts child j != k through its identity slot E_j[:, 0, :].
The dense root einsum keeps TNO bonds (r ~ 10) open next to all child bonds, so its intermediates are ~r times the root tensor and its
cost carries a product of r's. Contracting one fiber W_k at a time, folded into child k's env, keeps every intermediate at the root tensor's size.
"""

from typing import TypeAlias

import numpy as np

from ...backend import Array, array_module, to_numpy
from .._einsum import _awa_sandwich_labels, _labeled_einsum
from ..tensor_product_trees import BandedTensor
from ..topology import Site

# Per-child fibers (start slot, W_k[p, q_k, O, I]); fiber 0 keeps slot 0 (terms acting on no child), fibers k > 0 start at slot 1.
FiberForm: TypeAlias = list[tuple[int, Array]]


def _fiber_form(w_tensor: Array | BandedTensor, *, n_children: int) -> FiberForm | None:
    """Per-child fibers of a root's TNO tensor if every nonzero W[p, q_1..q_n] block has at most one q_j != 0, else None."""
    if isinstance(w_tensor, BandedTensor):
        return None
    xp = array_module(w_tensor)
    child_slots = np.argwhere(to_numpy(xp.any(w_tensor != 0, axis=(-2, -1))))[:, 1:]
    if not np.all((child_slots != 0).sum(axis=1) <= 1):
        return None
    form = []
    for k in range(n_children):
        start = 0 if k == 0 else 1
        index: list[int | slice] = [slice(None), *[0] * n_children, slice(None), slice(None)]
        index[1 + k] = slice(start, None)
        form.append((start, xp.ascontiguousarray(w_tensor[tuple(index)])))
    return form


def _fiber_terms(fiber_form: FiberForm, neighbors: tuple[Site, ...], awa_env_by_neighbor: dict[Site, Array], target_neighbor: Site | None = None):
    """Yields (start slot, active child, operands) per fiber; the A/A.conj() operands are added by the caller.

    The active child's env is folded with its fiber W_k first; other children contribute their identity slot E_j[:, 0, :].
    The target's env is omitted, and when the target is the active child W_k stays unfolded so its slot remains open.
    """
    virtual_labels_by_neighbor, phys_out_label, phys_in_label = _awa_sandwich_labels(neighbors)
    parent, *children = neighbors
    parent_op_label = virtual_labels_by_neighbor[parent][1]
    for active_child, (start, fiber) in zip(children, fiber_form):
        operands = [] if target_neighbor == parent else [(awa_env_by_neighbor[parent], list(virtual_labels_by_neighbor[parent]))]
        for child in children:
            if child == target_neighbor:
                continue
            bra_label, _, ket_label = virtual_labels_by_neighbor[child]
            if child != active_child:
                operands.append((awa_env_by_neighbor[child][:, 0, :], [bra_label, ket_label]))
            else:
                folded = array_module(fiber).einsum("pqOI,xqa->pxaOI", fiber, awa_env_by_neighbor[child][:, start:, :])
                operands.append((folded, [parent_op_label, bra_label, ket_label, phys_out_label, phys_in_label]))
        if active_child == target_neighbor:
            operands.append((fiber, [parent_op_label, virtual_labels_by_neighbor[active_child][1], phys_out_label, phys_in_label]))
        yield start, active_child, operands


def _apply_fiber_site_effective_ham(fiber_form: FiberForm, neighbors: tuple[Site, ...], awa_env_by_neighbor: dict[Site, Array], a_tensor: Array) -> Array:
    """Returns H_eff[root] applied to 'a_tensor', one fiber at a time."""
    virtual_labels_by_neighbor, phys_out_label, phys_in_label = _awa_sandwich_labels(neighbors)
    a_operand = (a_tensor, [virtual_labels_by_neighbor[n][2] for n in neighbors] + [phys_in_label])
    output_labels = [virtual_labels_by_neighbor[n][0] for n in neighbors] + [phys_out_label]
    out = None
    for _, _, operands in _fiber_terms(fiber_form, neighbors, awa_env_by_neighbor):
        term = _labeled_einsum([*operands, a_operand], output_labels=output_labels)
        if out is None:
            out = term
        else:
            out += term
    return out


def _compute_fiber_awa_env_toward_neighbor(fiber_form: FiberForm, neighbors: tuple[Site, ...], awa_env_by_neighbor: dict[Site, Array], a_tensor: Array, target_neighbor: Site) -> Array:
    """Returns the AWA env of 'target_neighbor' from the root, one fiber at a time."""
    virtual_labels_by_neighbor, phys_out_label, phys_in_label = _awa_sandwich_labels(neighbors)
    target_labels = virtual_labels_by_neighbor[target_neighbor]
    target_axis = neighbors.index(target_neighbor)
    xp = array_module(a_tensor)
    # Fiber k holds W[p, start_k:, O, I] for child k, so W's bond to child k has dim start_k + fiber.shape[1].
    if target_axis == 0:
        op_dim = fiber_form[0][1].shape[0]
    else:
        start, fiber = fiber_form[target_axis - 1]
        op_dim = start + fiber.shape[1]
    out = xp.zeros((a_tensor.shape[target_axis], op_dim, a_tensor.shape[target_axis]), dtype=a_tensor.dtype)
    a_operands = [
        (a_tensor.conj(), [virtual_labels_by_neighbor[n][0] for n in neighbors] + [phys_out_label]),
        (a_tensor, [virtual_labels_by_neighbor[n][2] for n in neighbors] + [phys_in_label]),
    ]
    for start, active_child, operands in _fiber_terms(fiber_form, neighbors, awa_env_by_neighbor, target_neighbor):
        if target_axis == 0:
            out += _labeled_einsum([*operands, *a_operands], output_labels=list(target_labels))
        elif active_child == target_neighbor:
            out[:, start:, :] += _labeled_einsum([*operands, *a_operands], output_labels=list(target_labels))
        else:
            out[:, 0, :] += _labeled_einsum([*operands, *a_operands], output_labels=[target_labels[0], target_labels[2]])
    return out
