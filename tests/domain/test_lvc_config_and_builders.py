from __future__ import annotations

from dataclasses import replace
from functools import reduce

import numpy as np
import pytest
from _molecules import METHYLENE_BLUE, METHYLENE_BLUE_BLOCKS
from _system_helpers import CHAIN_GROWTH, D1, D2, C, methylene_blue_coeffs, methylene_blue_config

from chain_mapping import Bath, ChainCoeffs
from chain_mapping.shared.constants import HARTREE_TO_EV
from molecular_systems import ChiProfile, ElectronicSystem
from molecular_systems.bath_chains.adaptive import initial_chain_fock_dims
from molecular_systems.bath_chains.tno import bosonic_op_basis, chain_site_cores, chain_site_tensor
from molecular_systems.lvc.network import SYS_SITE, build_elec_ham, build_initial_tns, build_tno, resolve_network
from molecular_systems.lvc.plotting import compute_continuous_ft, compute_spectrum
from tests._dense_tree_helpers import dense_matrix_from_tno


def test_config_profiles_wildcards_copies_and_elec_ham() -> None:
    shared, special = [5, 4], [6, 3]
    overrides = {"*": shared, "D1": special}
    default_chi = ChiProfile(chi_max=4, chi_min=2, center=0.2, sharpness=5.0)
    special_chi = ChiProfile(chi_max=5, chi_min=3, center=0.1, sharpness=7.0)
    system, ttn_config = methylene_blue_config(
        chain_max_len_by_coord={"*": 3, "D1_D2": 2},
        fock_dim_prof_by_coord=overrides,
        chi_prof_by_coord={"*": default_chi, "D1_D2": special_chi},
        energies=(1.0, 3.0),
        couplings=(0.25,),
    )
    shared.clear()
    special.clear()
    overrides.clear()
    assert ttn_config.fock_dim_prof_by_coord == {"*": (5, 4), "D1": (6, 3)}
    assert system.frame_energy == 2.0
    np.testing.assert_array_equal(build_elec_ham(system), [[0, 0, 0], [0, -1, 0.25], [0, 0.25, 1]])

    branches = {b.anchor: b for b in resolve_network(system, methylene_blue_coeffs(chain_len=4), ttn_config=ttn_config).branches}
    assert {k: b.fock_dims for k, b in branches.items()} == {"D1": (6, 3, 3), "D2": (5, 4, 4), "D1_D2": (5, 4)}
    assert branches["D1_D2"].chi_dims == tuple(special_chi.dims(2))
    assert branches["D1"].chi_dims == tuple(default_chi.dims(3))

    four = ElectronicSystem(name="test", states=("A", "B", "C", "D"), energies=(0, 0, 0, 0), couplings=(1, 2, 3, 4, 5, 6), dipoles=(1, 1, 1, 1))
    assert four.coupling_pairs == ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    np.testing.assert_array_equal(build_elec_ham(four)[1:, 1:], [[0, 1, 2, 3], [1, 0, 4, 5], [2, 4, 0, 6], [3, 5, 6, 0]])


def test_config_validation_rejects_bad_profiles_and_coverage() -> None:
    with pytest.raises(ValueError, match="must be a non-empty list/tuple"):
        methylene_blue_config(fock_dim_prof_by_coord={"*": ()})
    with pytest.raises(ValueError, match="Bond profs must be ChiProfile"):
        methylene_blue_config(chi_prof_by_coord={"*": None})
    with pytest.raises(ValueError, match="router_layout must be a RouterLayout"):
        methylene_blue_config(router_layout="binary")
    with pytest.raises(ValueError, match="Unknown coordinates in fock_dim_prof_by_coord"):
        s, t = methylene_blue_config(fock_dim_prof_by_coord={"unknown": (2,)})
        resolve_network(s, methylene_blue_coeffs(), ttn_config=t)
    with pytest.raises(ValueError, match="must set '\\*' or cover"):
        s, t = methylene_blue_config(fock_dim_prof_by_coord={"D1": (2,)})
        resolve_network(s, methylene_blue_coeffs(), ttn_config=t)
    with pytest.raises(ValueError, match="has length 3 > chain_len=2"):
        s, t = methylene_blue_config(chain_len=2, fock_dim_prof_by_coord={"*": (5, 4, 3)})
        resolve_network(s, methylene_blue_coeffs(chain_len=2), ttn_config=t)
    with pytest.raises(ValueError):
        replace(CHAIN_GROWTH, lrc_tail_tol=1.1)


def test_builders_support_heterogeneous_and_initial_fock_dims() -> None:
    system, ttn_config = methylene_blue_config(chain_len=3, fock_dim_prof_by_coord={"D1": (3, 2), "D2": (4, 2), "D1_D2": (5, 3)})
    net = resolve_network(system, methylene_blue_coeffs(chain_len=3), ttn_config=ttn_config)
    tno, tns = build_tno(net), build_initial_tns(net)
    assert tno.site_tensors[f"{D1}_0"].shape == (4, 5, 3, 3) and tno.site_tensors[f"{D1}_2"].shape == (5, 2, 2)
    assert tno.site_tensors[f"{C}_0"].shape == (3, 4, 5, 5) and tns.site_tensors[f"{D2}_0"].shape == (1, 1, 4)

    dims = initial_chain_fock_dims(net.branches, {b.anchor: 1 for b in net.branches})
    init_tns = build_initial_tns(net, phys_dim_by_site=dims)
    init_tno = build_tno(net, phys_dim_by_site=init_tns.phys_dim_by_site)
    for branch in net.branches:
        for i, site in enumerate(branch.sites):
            expected = branch.fock_dims[i] if i == 0 else 1
            assert init_tns.site_tensors[site].shape[-1] == expected and init_tno.site_tensors[site].shape[-2:] == (expected, expected)


@pytest.mark.parametrize("n,n_channels", [(1, 0), (2, 1), (3, 2)])
def test_chain_tno_matches_explicit_ham(n: int, n_channels: int) -> None:
    dims = [2, 3, 2][:n]
    ose_prof = np.array([0.4, 0.7, 0.9])[:n]
    nnc_prof = np.array([0.3, 0.2, 0.1])[:n]
    channels = tuple(np.linspace(-0.2, 0.4, n) * (idx + 1) for idx in range(n_channels))
    cores = chain_site_cores(ose_prof=ose_prof, nnc_prof=nnc_prof, lrc_profs=channels)
    tensors = [chain_site_tensor(c, dim).todense() for c, dim in zip(cores, dims, strict=True)]

    block = tensors[-1]
    for tensor in reversed(tensors[:-1]):
        size = tensor.shape[2] * block.shape[1]
        block = np.einsum("abij,bkl->aikjl", tensor, block).reshape(tensor.shape[0], size, size)

    system_ops = [np.array([[1.0, 0.2], [0.2, -0.3]]), *(np.array([[0.1 * idx, 0.3], [0.3, idx + 0.5]]) for idx in range(n_channels))]
    head = np.zeros((3 + n_channels, 2, 2))
    head[1], head[-1] = nnc_prof[0] * system_ops[0], np.eye(2)
    for idx, op in enumerate(system_ops[1:]):
        head[2 + idx] = op
    full_size = 2 * int(np.prod(dims))
    actual = np.einsum("aij,akl->ikjl", head, block).reshape(full_size, full_size)

    def product(operators):
        return reduce(np.kron, [operators.get(idx, np.eye(dim)) for idx, dim in enumerate([2, *dims])])

    expected = np.zeros_like(actual)
    annihilation = [np.diag(np.sqrt(np.arange(1, dim)), 1) for dim in dims]
    for idx, b in enumerate(annihilation):
        site, x = idx + 1, b + b.T
        expected += ose_prof[idx] * product({site: b.T @ b})
        if idx == 0:
            expected += nnc_prof[0] * product({0: system_ops[0], site: x})
        else:
            prev = annihilation[idx - 1]
            expected += nnc_prof[idx] * (product({site - 1: prev.T, site: b}) + product({site - 1: prev, site: b.T}))
        for c_idx, lrc_prof in enumerate(channels):
            expected += lrc_prof[idx] * product({0: system_ops[c_idx + 1], site: x})
    np.testing.assert_allclose(actual, expected, atol=1e-14)


def test_bosonic_op_basis_and_zero_lrc_removal() -> None:
    for dim in (1, 2, 5):
        b = np.diag(np.sqrt(np.arange(1, dim, dtype=np.complex128)), 1)
        dense = np.stack([np.eye(dim, dtype=np.complex128), b, b.conj().T, np.diag(np.arange(dim, dtype=np.complex128))])
        np.testing.assert_array_equal(bosonic_op_basis(dim).todense(), dense)

    with pytest.raises(ValueError, match="unequal lengths"):
        chain_site_cores(ose_prof=np.ones(3), nnc_prof=np.ones(2))
    with pytest.raises(ValueError, match="one coeff per chain site"):
        chain_site_cores(ose_prof=np.ones(3), nnc_prof=np.ones(3), lrc_profs=([0.1],))

    system, ttn_config = methylene_blue_config(chain_len=3, fock_dim_prof_by_coord={"*": (2,), "D1_D2": (1,)})

    def _bath(with_zero: bool) -> Bath:
        return Bath(
            (
                ChainCoeffs("D1", np.linspace(0.1, 0.3, 3), np.full(3, 0.02), (np.full(3, 0.01),), lrc_coords=("D2",), temp_K=0.0),
                ChainCoeffs("D2", np.linspace(0.2, 0.4, 3), np.full(3, 0.03), (np.zeros(3),) if with_zero else (), lrc_coords=("D1",) if with_zero else (), temp_K=0.0),
                ChainCoeffs("D1_D2", np.full(3, 0.5), np.full(3, 0.04), temp_K=0.0),
            ),
            correlation_blocks=METHYLENE_BLUE_BLOCKS,
        )

    compact = build_tno(resolve_network(system, _bath(False), ttn_config=ttn_config))
    padded = build_tno(resolve_network(system, _bath(True), ttn_config=ttn_config))
    assert compact.site_tensors[SYS_SITE].shape == (1, 4, 3, 3, 3, 3)
    np.testing.assert_allclose(dense_matrix_from_tno(compact), dense_matrix_from_tno(padded), atol=1e-14, rtol=0)


def test_continuous_ft_and_compute_spectrum() -> None:
    rng = np.random.default_rng(972)
    energies = np.linspace(-2, 3, 2049)
    for n_times in (0, 1, 7, 129):
        times = np.cumsum(rng.uniform(0.1, 1.0, n_times))
        signal = rng.normal(size=n_times) + 1j * rng.normal(size=n_times)
        for t, s in ((times, signal), (times[::-1], signal[::-1])):
            expected = np.array([np.trapezoid(s * np.exp(1j * e * t), t) for e in energies])
            np.testing.assert_allclose(compute_continuous_ft(t, s, energies), expected, rtol=1e-12, atol=1e-13)
    assert compute_continuous_ft(np.array([0.0, 1.0]), np.array([1.0, 1.0]), np.empty(0)).shape == (0,)

    # Batched 2D signals match individual 1D transforms, and compute_spectrum returns total + state spectra.
    times = np.array([0.0, 0.3, 1.2, 2.0])
    states = {"D1": np.exp(-times + 0.2j * times), "D2": 2 * np.exp(-times - 0.1j * times)}
    batched = compute_continuous_ft(times, np.stack(list(states.values())), energies)
    for idx, sig in enumerate(states.values()):
        np.testing.assert_allclose(batched[idx], compute_continuous_ft(times, sig, energies), rtol=1e-13, atol=1e-13)

    e_grid, total, state_spectra = compute_spectrum(times, dcf=sum(states.values()), half_range=2.5 / HARTREE_TO_EV, state_resolved_dcfs=states, energy_ref=0.3)
    np.testing.assert_allclose(e_grid[[0, -1]], 0.3 + np.array([-2.5, 2.5]) / HARTREE_TO_EV)
    np.testing.assert_allclose(total, sum(state_spectra.values()), rtol=1e-12, atol=1e-13)
    for label, spec in state_spectra.items():
        np.testing.assert_allclose(spec, np.trapezoid(states[label] * np.exp(1j * e_grid[:, None] * times), times, axis=-1).real, rtol=1e-12, atol=1e-13)
    assert METHYLENE_BLUE.name == "methylene_blue"
