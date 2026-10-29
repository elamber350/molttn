from __future__ import annotations

import numpy as np
import pytest

from molecular_systems.bath_chains.mpo_tensors import chain_mpo_factories


def test_tuning_chain_shapes_for_n3() -> None:
    tensors = [factory(3) for factory in chain_mpo_factories(
        ose_prof=np.array([1.0, 2.0, 3.0]),
        nnc_prof=np.array([0.9, 0.1, 0.2]),
        lrc_profs=(np.array([0.3, 0.4, 0.5]),),
    )]
    assert len(tensors) == 3
    assert tensors[0].shape == (4, 5, 3, 3)
    assert tensors[1].shape == (5, 5, 3, 3)
    assert tensors[2].shape == (5, 3, 3)
    assert tensors[0][3, 1, 0, 1] == 0.1
    assert tensors[1][4, 1, 0, 1] == 0.2


def test_coupling_chain_shapes_for_n3() -> None:
    tensors = [factory(3) for factory in chain_mpo_factories(ose_prof=np.array([1.0, 2.0, 3.0]), nnc_prof=np.array([0.9, 0.1, 0.2]))]
    assert len(tensors) == 3
    assert tensors[0].shape == (3, 4, 3, 3)
    assert tensors[1].shape == (4, 4, 3, 3)
    assert tensors[2].shape == (4, 3, 3)
    assert tensors[0][2, 1, 0, 1] == 0.1
    assert tensors[1][3, 1, 0, 1] == 0.2


def test_n1_chain_boundary_cases() -> None:
    tuning = [factory(3) for factory in chain_mpo_factories(
        ose_prof=np.array([1.0]), nnc_prof=np.array([0.9]), lrc_profs=(np.array([0.5]),)
    )]
    coupling = [factory(3) for factory in chain_mpo_factories(ose_prof=np.array([2.0]), nnc_prof=np.array([0.9]))]
    assert len(tuning) == 1
    assert len(coupling) == 1
    assert tuning[0].shape == (4, 3, 3)
    assert coupling[0].shape == (3, 3, 3)


@pytest.mark.parametrize("n", [1, 3])
def test_chain_builders_reject_missing_incoming_coupling(n: int) -> None:
    kwargs = dict(ose_prof=np.ones(n), nnc_prof=np.ones(n - 1))
    with pytest.raises(ValueError, match="unequal lengths"):
        chain_mpo_factories(**kwargs, lrc_profs=(np.zeros(n),))
    with pytest.raises(ValueError, match="unequal lengths"):
        chain_mpo_factories(**kwargs)


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("n_channels", [0, 1, 2])
def test_chain_mpo_matches_explicit_ham(n: int, n_channels: int) -> None:
    from functools import reduce

    dims = [2, 3, 2][:n]
    ose_prof = np.array([0.4, 0.7, 0.9])[:n]
    nnc_prof = np.array([0.3, 0.2, 0.1])[:n]
    channels = tuple(np.linspace(-0.2, 0.4, n) * (idx + 1) for idx in range(n_channels))
    factories = chain_mpo_factories(ose_prof=ose_prof, nnc_prof=nnc_prof, lrc_profs=channels)
    tensors = [factory(dim) for factory, dim in zip(factories, dims, strict=True)]
    block = tensors[-1]
    for tensor in reversed(tensors[:-1]):
        size = tensor.shape[2] * block.shape[1]
        block = np.einsum("abij,bkl->aikjl", tensor, block).reshape(tensor.shape[0], size, size)

    system_ops = [np.array([[1.0, 0.2], [0.2, -0.3]])]
    system_ops.extend(np.array([[0.1 * idx, 0.3], [0.3, idx + 0.5]]) for idx in range(n_channels))
    head = np.zeros((3 + n_channels, 2, 2))
    head[1] = nnc_prof[0] * system_ops[0]
    for channel_idx, op in enumerate(system_ops[1:]):
        head[2 + channel_idx] = op
    head[-1] = np.eye(2)
    full_size = 2 * int(np.prod(dims))
    actual = np.einsum("aij,akl->ikjl", head, block).reshape(full_size, full_size)

    def product(operators):
        return reduce(np.kron, [operators.get(idx, np.eye(dim)) for idx, dim in enumerate([2, *dims])])

    expected = np.zeros_like(actual)
    annihilation = [np.diag(np.sqrt(np.arange(1, dim)), 1) for dim in dims]
    for idx, b in enumerate(annihilation):
        site = idx + 1
        x = b + b.T
        expected += ose_prof[idx] * product({site: b.T @ b})
        if idx == 0:
            expected += nnc_prof[0] * product({0: system_ops[0], site: x})
        else:
            previous = annihilation[idx - 1]
            expected += nnc_prof[idx] * product({site - 1: previous.T, site: b})
            expected += nnc_prof[idx] * product({site - 1: previous, site: b.T})
        for channel_idx, lrc_prof in enumerate(channels):
            expected += lrc_prof[idx] * product({0: system_ops[channel_idx + 1], site: x})
    np.testing.assert_allclose(actual, expected, atol=1e-14)


@pytest.mark.parametrize("channels", [([0.1],), np.ones((2, 3, 1))])
def test_chain_builder_rejects_malformed_channels(channels) -> None:
    with pytest.raises(ValueError, match="one coeff per chain site"):
        chain_mpo_factories(ose_prof=np.ones(3), nnc_prof=np.ones(3), lrc_profs=channels)
