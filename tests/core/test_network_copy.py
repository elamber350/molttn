import numpy as np

from treetn import TreeTNS, TreeTopology


def test_tree_tns_copy_is_independent_but_reuses_topology() -> None:
    topology = TreeTopology.from_bonds(sites=("root", "leaf"), bonds=(("root", "leaf"),), root="root")
    tns = TreeTNS(
        topology=topology,
        site_tensors={
            "root": np.arange(4, dtype=np.float64).reshape(1, 2, 2),
            "leaf": np.arange(4, dtype=np.float64).reshape(2, 2),
        },
    )

    copied = tns.copy()

    assert copied is not tns
    assert copied.topology is tns.topology
    for site in topology.sites:
        assert copied.site_tensors[site] is not tns.site_tensors[site]
        np.testing.assert_array_equal(copied.site_tensors[site], tns.site_tensors[site])

    copied.site_tensors["root"][0, 0, 0] = -1
    assert tns.site_tensors["root"][0, 0, 0] == 0
