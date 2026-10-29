from __future__ import annotations

import numpy as np

from treetn import TreeTNS, TreeTopology, embed_chi
from treetn.networks.embedding import _cap_chi


def test_embed_chi_expands_requested_bonds() -> None:
    topology = TreeTopology.from_bonds(
        sites=("r", "a", "b", "c"),
        bonds=(("r", "a"), ("r", "b"), ("a", "c")),
        root="r",
    )
    # Product-state-style initial TNS (all bond dimensions = 1).
    tns = TreeTNS(
        topology=topology,
        site_tensors={
            "r": np.ones((1, 1, 1, 2), dtype=np.complex128),
            "a": np.ones((1, 1, 2), dtype=np.complex128),
            "b": np.ones((1, 2), dtype=np.complex128),
            "c": np.ones((1, 2), dtype=np.complex128),
        },
    )

    assert tns.phys_dim_by_site == {"r": 2, "a": 2, "b": 2, "c": 2}
    assert tns.chi_by_bond == {("r", "a"): 1, ("r", "b"): 1, ("a", "c"): 1}

    requested_chi_by_bond = {("r", "a"): 8, ("r", "b"): 8, ("a", "c"): 8}
    chi = _cap_chi(tns, requested_chi_by_bond=requested_chi_by_bond)
    assert chi[("r", "a")] == 4  # min(8, 4, 4)
    assert chi[("r", "b")] == 2  # min(8, 2, 8)
    assert chi[("a", "c")] == 2  # min(8, 2, 8)

    embedded = embed_chi(tns, requested_chi_by_bond=requested_chi_by_bond)
    assert embedded.site_tensors["r"].shape == (1, 4, 2, 2)
    assert embedded.site_tensors["a"].shape == (4, 2, 2)
    assert embedded.site_tensors["b"].shape == (2, 2)
    assert embedded.site_tensors["c"].shape == (2, 2)
    assert embedded.chi_by_bond == chi


def test_embed_chi_respects_smaller_complement_side_of_cut() -> None:
    topology = TreeTopology.from_bonds(
        sites=("root", "heavy", "leaf", "heavy_l", "heavy_r"),
        bonds=(("root", "heavy"), ("root", "leaf"), ("heavy", "heavy_l"), ("heavy", "heavy_r")),
        root="root",
    )
    tns = TreeTNS(
        topology=topology,
        site_tensors={
            "root": np.ones((1, 1, 1, 2), dtype=np.complex128),
            "heavy": np.ones((1, 1, 1, 10), dtype=np.complex128),
            "leaf": np.ones((1, 2), dtype=np.complex128),
            "heavy_l": np.ones((1, 10), dtype=np.complex128),
            "heavy_r": np.ones((1, 10), dtype=np.complex128),
        },
    )

    requested_chi_by_bond = {
        ("root", "heavy"): 999,
        ("root", "leaf"): 999,
        ("heavy", "heavy_l"): 999,
        ("heavy", "heavy_r"): 999,
    }
    chi = _cap_chi(tns, requested_chi_by_bond=requested_chi_by_bond)
    assert chi[("root", "heavy")] == 4  # min(999, 1000, 4)
    assert chi[("root", "leaf")] == 2
    assert chi[("heavy", "heavy_l")] == 10
    assert chi[("heavy", "heavy_r")] == 10

    embedded = embed_chi(tns, requested_chi_by_bond=requested_chi_by_bond)
    assert embedded.site_tensors["root"].shape == (1, 4, 2, 2)
    assert embedded.site_tensors["heavy"].shape == (4, 10, 10, 10)
    assert embedded.site_tensors["leaf"].shape == (2, 2)
    assert embedded.site_tensors["heavy_l"].shape == (10, 10)
    assert embedded.site_tensors["heavy_r"].shape == (10, 10)
    assert embedded.chi_by_bond == chi


def test_embed_chi_preserves_existing_larger_bonds() -> None:
    topology = TreeTopology.from_bonds(
        sites=("r", "a"),
        bonds=(("r", "a"),),
        root="r",
    )
    root_tensor = np.arange(6, dtype=np.float64).reshape(1, 3, 2)
    child_tensor = np.arange(6, 12, dtype=np.float64).reshape(3, 2)
    tns = TreeTNS(
        topology=topology,
        site_tensors={
            "r": root_tensor,
            "a": child_tensor,
        },
    )

    expanded = embed_chi(tns, requested_chi_by_bond={("r", "a"): 1})

    assert expanded.site_tensors["r"].shape == (1, 3, 2)
    assert expanded.site_tensors["a"].shape == (3, 2)
    assert expanded.chi_by_bond == {("r", "a"): 3}
    np.testing.assert_allclose(expanded.site_tensors["r"], root_tensor)
    np.testing.assert_allclose(expanded.site_tensors["a"], child_tensor)


def test_embed_chi_applies_explicit_requested_chi() -> None:
    topology = TreeTopology.from_bonds(
        sites=("r", "a", "b", "c"),
        bonds=(("r", "a"), ("r", "b"), ("a", "c")),
        root="r",
    )
    tns = TreeTNS(
        topology=topology,
        site_tensors={
            "r": np.ones((1, 1, 1, 2), dtype=np.complex128),
            "a": np.ones((1, 1, 2), dtype=np.complex128),
            "b": np.ones((1, 2), dtype=np.complex128),
            "c": np.ones((1, 2), dtype=np.complex128),
        },
    )
    embedded_initial = embed_chi(
        tns,
        requested_chi_by_bond={("r", "a"): 2, ("r", "b"): 8, ("a", "c"): 8},
    )

    assert embedded_initial.site_tensors["r"].shape == (1, 2, 2, 2)
    assert embedded_initial.site_tensors["a"].shape == (2, 2, 2)
    assert embedded_initial.site_tensors["b"].shape == (2, 2)
    assert embedded_initial.site_tensors["c"].shape == (2, 2)
    assert embedded_initial.chi_by_bond == {("r", "a"): 2, ("r", "b"): 2, ("a", "c"): 2}


def _chain_product_state_tensors(local_dims: list[int]) -> list[np.ndarray]:
    """Vacuum product-state tensors for a linear chain of the given local dims."""
    tensors: list[np.ndarray] = []
    for idx, local_dim in enumerate(local_dims):
        shape = (1, local_dim) if idx == len(local_dims) - 1 else (1, 1, local_dim)
        tensor = np.zeros(shape, dtype=np.complex128)
        tensor[(0,) * (len(shape) - 1) + (0,)] = 1.0
        tensors.append(tensor)
    return tensors


def test_embedding_chi_are_limited_by_root_and_chain_cut_dimensions() -> None:
    """A star of unequal chains: every cut is capped by the smaller side's product dimension."""
    topology = TreeTopology.from_bonds(
        sites=("sys", "s1_0", "s1_1", "s1_2", "s2_0", "s2_1", "c_0", "c_1"),
        bonds=(
            ("sys", "s1_0"),
            ("s1_0", "s1_1"),
            ("s1_1", "s1_2"),
            ("sys", "s2_0"),
            ("s2_0", "s2_1"),
            ("sys", "c_0"),
            ("c_0", "c_1"),
        ),
        root="sys",
    )
    site_tensors = {"sys": np.zeros((1, 1, 1, 1, 3), dtype=np.complex128)}
    site_tensors["sys"][0, 0, 0, 0, 0] = 1.0
    for prefix, fock_dims in (("s1", [5, 2, 2]), ("s2", [4, 3]), ("c", [6, 2])):
        for idx, tensor in enumerate(_chain_product_state_tensors(fock_dims)):
            site_tensors[f"{prefix}_{idx}"] = tensor
    tns = TreeTNS(topology=topology, site_tensors=site_tensors)

    requested_chi_by_bond = dict.fromkeys(topology.bonds(), 999)
    chi = _cap_chi(tns, requested_chi_by_bond=requested_chi_by_bond)

    # Each branch cut is capped by the product of that branch's local dimensions.
    assert chi[("sys", "s1_0")] == 20  # 5 * 2 * 2
    assert chi[("sys", "s2_0")] == 12  # 4 * 3
    assert chi[("sys", "c_0")] == 12  # 6 * 2
    # Cuts further down a chain are capped by the shrinking leafward side.
    assert chi[("s1_0", "s1_1")] == 4  # 2 * 2
    assert chi[("s1_1", "s1_2")] == 2
    assert chi[("s2_0", "s2_1")] == 3
    assert chi[("c_0", "c_1")] == 2

    embedded = embed_chi(tns, requested_chi_by_bond=requested_chi_by_bond)
    assert embedded.site_tensors["sys"].shape == (1, 20, 12, 12, 3)
    assert embedded.site_tensors["s1_0"].shape == (20, 4, 5)
    assert embedded.site_tensors["s1_1"].shape == (4, 2, 2)
    assert embedded.site_tensors["s1_2"].shape == (2, 2)
    assert embedded.site_tensors["s2_0"].shape == (12, 3, 4)
    assert embedded.site_tensors["c_0"].shape == (12, 2, 6)
    assert embedded.chi_by_bond == chi
