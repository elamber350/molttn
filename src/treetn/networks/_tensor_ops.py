from math import prod

from ..backend import Array, array_module


def zero_pad_tensor_axis(tensor: Array, *, axis: int, new_dim: int) -> Array:
    old_dim = tensor.shape[axis]
    if old_dim > new_dim:
        raise ValueError(f"{old_dim} on axis {axis} of tensor {tensor} is > {new_dim}; cannot pad.")
    pad_width = [(0, 0)] * tensor.ndim
    pad_width[axis] = (0, new_dim - old_dim)
    return array_module(tensor).pad(tensor, pad_width=pad_width)


def _qr_tensor(tensor: Array, bond_axis: int) -> tuple[Array, Array]:
    """QR-split 'tensor' along 'bond_axis'.

    Let 'Z' denote the flattened composite index consisting of all axes except the specified bond index 'o'.
    The function first forms the matrix M[Z, o] and computes Q and R such that

        M[Z, o] = sum_n Q[Z, n] R[n, o].

    The function then unflattens 'Z', with the new index 'n' replacing 'o'.
    The unflattened Q tensor and R matrix are returned.
    """
    xp = array_module(tensor)
    permuted = xp.moveaxis(tensor, bond_axis, -1)
    row_shape = permuted.shape[:-1]
    matrix = xp.reshape(permuted, (prod(row_shape), permuted.shape[-1]))
    q, r = xp.linalg.qr(matrix, mode="reduced")
    q_permuted = xp.reshape(q, row_shape + (q.shape[1],))
    q_tensor = xp.moveaxis(q_permuted, -1, bond_axis)
    return q_tensor, r


def _contract_matrix_into_axis(tensor: Array, matrix: Array, axis: int) -> Array:
    """Contract matrix[n, o] into tensor[o, ...] along 'axis'; n/o denote the new/old axis indices."""
    xp = array_module(tensor, matrix)
    axis_first = xp.moveaxis(tensor, axis, 0)
    contracted = xp.einsum("no,o...->n...", matrix, axis_first)
    return xp.moveaxis(contracted, 0, axis)
