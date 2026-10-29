from __future__ import annotations

import numpy as np

from treetn.networks._tensor_ops import _contract_matrix_into_axis, _qr_tensor


def test_qr_tensor_for_child_axis() -> None:
    rng = np.random.default_rng(7)
    tensor = rng.normal(size=(2, 3, 4, 5)) + 1j * rng.normal(size=(2, 3, 4, 5))
    q_tensor, c_tensor = _qr_tensor(tensor, bond_axis=2)
    assert q_tensor.shape == tensor.shape
    assert c_tensor.shape == (4, 4)


def test_qr_tensor_for_parent_axis() -> None:
    rng = np.random.default_rng(11)
    tensor = rng.normal(size=(4, 3, 2)) + 1j * rng.normal(size=(4, 3, 2))
    q_tensor, c_tensor = _qr_tensor(tensor, bond_axis=0)
    assert q_tensor.shape == tensor.shape
    assert c_tensor.shape == (4, 4)


def test_parent_to_child_transport_preserves_two_site_state() -> None:
    rng = np.random.default_rng(19)
    parent = rng.normal(size=(1, 2, 3)) + 1j * rng.normal(size=(1, 2, 3))
    child = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))

    q_parent, c_tensor = _qr_tensor(parent, bond_axis=2)
    child_center = _contract_matrix_into_axis(child, c_tensor, axis=0)

    original = np.einsum("abk,kc->abc", parent, child)
    transported = np.einsum("abk,kc->abc", q_parent, child_center)
    assert np.allclose(transported, original)


def test_child_to_parent_transport_preserves_two_site_state() -> None:
    rng = np.random.default_rng(29)
    parent = rng.normal(size=(1, 2, 3)) + 1j * rng.normal(size=(1, 2, 3))
    child = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))

    q_parent, c_forward = _qr_tensor(parent, bond_axis=2)
    child_center = _contract_matrix_into_axis(child, c_forward, axis=0)
    q_child, c_return = _qr_tensor(child_center, bond_axis=0)
    parent_center = _contract_matrix_into_axis(q_parent, c_return, axis=2)

    original = np.einsum("abk,kc->abc", parent, child)
    returned = np.einsum("abk,kc->abc", parent_center, q_child)
    assert np.allclose(returned, original)
