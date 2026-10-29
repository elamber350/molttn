"""Helpers for generating tensor-network einsums from integer index labels.

For explicit einsums the following index conventions are used:
    a, b, c, ...: ket/input state virtual bonds, ordered parent to children.
    A, B, C, ...: bra/output state virtual bonds, "".
    p, q, r, ...: site-local operator virtual bonds, "".
    I, O: physical input and output.
    Z, Y, X: flattened axes.
    i, j, k, ...: generic indices.

Example for <psi|H|psi> from a site with one child: parent_env[A, p, a], child_env[B, q, b], W[p, q, O, I], a_tensor[a, b, I].
The environment axes follow (bra, operator, ket); conjugation is explicit with .conj().
Generic helpers may use local mnemonics such as n/o for new/old axes.
The integer labels and generated symbols below are independent of this handwritten convention.
"""

from collections.abc import Sequence
from string import ascii_letters
from typing import cast

import numpy as np

from ..backend import Array, array_module
from .topology import Site


def _labeled_einsum(operands: Sequence[tuple[Array, Sequence[int]]], *, output_labels: Sequence[int] | None = None, optimize: bool = True) -> Array:
    """Specify einsum contractions using integers as labels for indices.
    For example, the following map to the same contraction:
    sum_{ijk} A_i B_{jk} C_{kl}
    np.einsum("i,jk,kl->l", A, B, C)
    _labeled_einsum([(A, [0]), (B, [1, 2]), (C, [2, 3])], output_labels=[3])

    Args:
        operands: The (tensor, index_labels) pair, e.g. [(A, [0]), (B, [1, 2]), (C, [2, 3])] in above.
        output_labels: Index labels to leave open in the output (in output order).
            If omitted, labels occurring once remain open and repeated labels are summed.
            If provided, all labels not listed explicitly are summed.
        optimize: Whether to optimize the contraction path. NumPy planning allows up to 2**20 intermediate elements to permit pairwise router contractions.

    Returns:
        The contracted tensor.
    """
    # Extract arrays and index labels
    arrays = [array for array, _ in operands]
    labels = [tuple(int(label) for label in operand_labels) for _, operand_labels in operands]

    # Gather all unique labels, sorted from least to greatest
    unique_labels = sorted({label for operand_labels in labels for label in operand_labels})
    if len(unique_labels) > len(ascii_letters):
        raise ValueError(f"einsum requires {len(unique_labels)} labels; only {len(ascii_letters)} are supported.")

    # Map the integer labels into einsum input terms e.g. "abc", "cd" etc.
    symbol_by_label = {label: ascii_letters[idx] for idx, label in enumerate(unique_labels)}
    input_terms = ["".join(symbol_by_label[label] for label in operand_labels) for operand_labels in labels]

    # Infer uncontracted indices (unless output_labels is specified)
    if output_labels is None:
        count_by_label = {label: sum(operand_labels.count(label) for operand_labels in labels) for label in unique_labels}
        resolved_output_labels = tuple(label for label in unique_labels if count_by_label[label] == 1)
    else:
        resolved_output_labels = tuple(int(label) for label in output_labels)

    # Build the einsum string e.g. "abc,cd->abd"
    output_term = "".join(symbol_by_label[label] for label in resolved_output_labels)
    subscripts = f"{','.join(input_terms)}->{output_term}"

    xp = array_module(*arrays)
    einsum_optimize = ("greedy", 1 << 20) if optimize and xp is np else optimize
    return xp.einsum(subscripts, *arrays, optimize=einsum_optimize)


def _sandwich_labels(neighbors: tuple[Site, ...], virtual_legs_per_interface: int) -> tuple[dict[Site, tuple[int, ...]], int, int]:
    """Allocate integer index labels for einsums at site-neighbor interfaces.

    Returned order of the index labels is treated as (A.conj(), W, A) for AWA and (A.conj(), A) for AA.
    Physical index labels phys_out_label, phys_in_label are allocated after all virtual index labels.

    Args:
        neighbors: Neighbor Sites in (parent, child0, child1, ...)-order.
        virtual_legs_per_interface: 2 for AA or 3 for AWA.

    Returns:
        Tuple containing:
        1. dict mapping each neighbor to its integer labels for virtual indices.
        2. The physical output index label.
        3. The physical input index label.

        Example:
            For neighbors ("p", "d", "e") and 3 virtual legs per interface (AWA):

                virtual_labels_by_neighbor, phys_out_label, phys_in_label = _sandwich_labels(("p", "d", "e"), 3)

                virtual_labels_by_neighbor == {"p": (0, 1, 2), "d": (3, 4, 5), "e": (6, 7, 8)}
                phys_out_label == 9
                phys_in_label == 10
    """
    virtual_labels_by_neighbor: dict[Site, tuple[int, ...]] = {}
    next_label = 0
    for neighbor in neighbors:
        virtual_labels_by_neighbor[neighbor] = tuple(range(next_label, next_label + virtual_legs_per_interface))
        next_label += virtual_legs_per_interface
    return virtual_labels_by_neighbor, next_label, next_label + 1


def _aa_sandwich_labels(neighbors: tuple[Site, ...]) -> tuple[dict[Site, tuple[int, int]], int, int]:
    """Allocate AA index labels for each neighbor interface."""
    return cast("tuple[dict[Site, tuple[int, int]], int, int]", _sandwich_labels(neighbors, 2))


def _awa_sandwich_labels(neighbors: tuple[Site, ...]) -> tuple[dict[Site, tuple[int, int, int]], int, int]:
    """Allocate AWA index labels for each neighbor interface."""
    return cast("tuple[dict[Site, tuple[int, int, int]], int, int]", _sandwich_labels(neighbors, 3))
