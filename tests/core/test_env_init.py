from __future__ import annotations

import numpy as np

from treetn import TreeTNO, TreeTNS, TreeTopology
from treetn.networks._contractions import _compute_aa_child_envs
from treetn.networks.environments import _compute_awa_child_envs


def test_child_env_builders_include_the_full_tree_root_contraction() -> None:
    rng = np.random.default_rng(1234)
    topology = TreeTopology.from_bonds(
        sites=("root", "leaf"),
        bonds=(("root", "leaf"),),
        root="root",
    )

    tns = TreeTNS(
        topology=topology,
        site_tensors={
            "root": rng.normal(size=(1, 2, 2)) + 1j * rng.normal(size=(1, 2, 2)),
            "leaf": rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)),
        },
    )
    tno = TreeTNO(
        topology=topology,
        site_tensors={
            "root": rng.normal(size=(1, 3, 2, 2)) + 1j * rng.normal(size=(1, 3, 2, 2)),
            "leaf": rng.normal(size=(3, 2, 2)) + 1j * rng.normal(size=(3, 2, 2)),
        },
    )

    awa_child_env_by_site = _compute_awa_child_envs(tns, tno)
    assert set(awa_child_env_by_site) == {"root", "leaf"}
    assert awa_child_env_by_site["root"].shape == (1, 1, 1)
    assert not np.allclose(awa_child_env_by_site["root"], 1.0)
    assert awa_child_env_by_site["leaf"].shape == (2, 3, 2)

    aa_child_env_by_site = _compute_aa_child_envs(tns)
    dense_state = np.einsum("acp,cq->apq", tns.site_tensors["root"], tns.site_tensors["leaf"])
    assert set(aa_child_env_by_site) == {"root", "leaf"}
    assert np.allclose(aa_child_env_by_site["root"], np.vdot(dense_state, dense_state))
