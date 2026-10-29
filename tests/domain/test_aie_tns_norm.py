from __future__ import annotations

import numpy as np
import pytest

from treetn.networks import TreeTNS, TreeTopology


def test_tree_tns_normalize_returns_prior_norm_and_normalizes() -> None:
    topology = TreeTopology.from_bonds(sites=("root", "leaf"), bonds=(("root", "leaf"),), root="root")
    tns = TreeTNS(
        topology=topology,
        site_tensors={
            "root": np.array([[[2.0, 0.0]]], dtype=np.complex128),
            "leaf": np.array([[3.0, 4.0]], dtype=np.complex128),
        },
    )

    pre_normalization_norm = tns.normalize()

    assert pre_normalization_norm == 10.0
    np.testing.assert_allclose(tns.site_tensors["root"], np.array([[[0.2, 0.0]]], dtype=np.complex128))


def test_tree_tns_rejects_normalizing_zero_state() -> None:
    topology = TreeTopology.from_bonds(sites=("root",), bonds=(), root="root")
    tns = TreeTNS(topology=topology, site_tensors={"root": np.zeros((1, 2), dtype=np.complex128)})

    with pytest.raises(ValueError, match="zero-norm"):
        tns.normalize()
