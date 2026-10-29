import numpy as np
import pytest

from treetn.networks import TreeTNS, TreeTopology


def test_tree_tns_apply_local_operator_updates_only_target_site_in_place() -> None:
    topology = TreeTopology.from_bonds(sites=("root", "leaf"), bonds=(("root", "leaf"),), root="root")
    tns = TreeTNS.from_product_state(
        topology,
        {
            "root": np.array([1.0, 0.0], dtype=np.complex128),
            "leaf": np.array([1.0, 2.0], dtype=np.complex128),
        },
    )
    root_before = tns.site_tensors["root"].copy()
    x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)

    result = tns.apply_local_operator("leaf", x)

    assert result is tns
    np.testing.assert_array_equal(tns.site_tensors["root"], root_before)
    np.testing.assert_array_equal(tns.site_tensors["leaf"], np.array([[2.0, 1.0]], dtype=np.complex128))


def test_tree_tns_apply_local_operator_validates_site_and_shape() -> None:
    topology = TreeTopology.from_bonds(sites=("root",), bonds=(), root="root")
    tns = TreeTNS.from_product_state(topology, {"root": np.ones(2, dtype=np.complex128)})

    with pytest.raises(ValueError, match="not in the TreeTNS"):
        tns.apply_local_operator("missing", np.eye(2))
    with pytest.raises(ValueError, match=r"must have shape \(2, 2\)"):
        tns.apply_local_operator("root", np.eye(3))
