import numpy as np
import pytest

from treetn.networks import TreeTNS, TreeTopology


def test_tree_tns_from_product_state_builds_branching_bond_dimension_one_state() -> None:
    topology = TreeTopology.from_bonds(
        sites=("root", "branch", "leaf"),
        bonds=(("root", "branch"), ("root", "leaf")),
        root="root",
    )
    state_by_site = {
        "root": np.array([1.0, 2.0], dtype=np.complex128),
        "branch": np.array([3.0, 4.0, 5.0], dtype=np.complex128),
        "leaf": np.array([6.0], dtype=np.complex128),
    }

    tns = TreeTNS.from_product_state(topology, state_by_site)

    assert tns.site_tensors["root"].shape == (1, 1, 1, 2)
    assert tns.site_tensors["branch"].shape == (1, 3)
    assert tns.site_tensors["leaf"].shape == (1, 1)
    assert set(tns.chi_by_bond.values()) == {1}
    np.testing.assert_array_equal(tns.site_tensors["branch"].reshape(-1), state_by_site["branch"])
    state_by_site["branch"][0] = -1.0
    assert tns.site_tensors["branch"][0, 0] == 3.0


@pytest.mark.parametrize(
    "state_by_site, message",
    [({}, "exactly the topology sites"), ({"root": np.ones((1, 2))}, "must be a vector")],
)
def test_tree_tns_from_product_state_rejects_invalid_states(
    state_by_site: dict[str, np.ndarray], message: str,
) -> None:
    topology = TreeTopology.from_bonds(sites=("root",), bonds=(), root="root")

    with pytest.raises(ValueError, match=message):
        TreeTNS.from_product_state(topology, state_by_site)
