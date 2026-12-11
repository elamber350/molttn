from dataclasses import replace

import h5py
import numpy as np
import pytest
from _molecules import METHYLENE_BLUE, METHYLENE_BLUE_BLOCKS, METHYLENE_BLUE_LAYOUTS, PORPHIN, PORPHIN_BLOCKS, PORPHIN_LAYOUTS
from _system_helpers import NO_GROWTH, small_methylene_blue_coeffs, small_porphin_coeffs, system_config

from chain_mapping import Bath, BathConfig, SDMatrix, generate_bath, save_bath
from chain_mapping.chain_coeffs.correlated import build_correlated_chains, factor_sd_matrix
from chain_mapping.chain_coeffs.workflow import correlation_mask
from molecular_systems import ChiProfile, RouterLayout, build_initial_tns, build_tno, run_lvc_aie
from molecular_systems.lvc.network import build_requested_chi, resolve_network
from tests._dense_reference import hermitian_exponential
from tests._dense_tree_helpers import dense_matrix_from_tno, dense_state_from_tns

pytestmark = pytest.mark.integration
MODELS = {"methylene_blue": METHYLENE_BLUE, "porphin": PORPHIN}
BLOCKS = {"methylene_blue": METHYLENE_BLUE_BLOCKS, "porphin": PORPHIN_BLOCKS}
LAYOUTS = {"methylene_blue": METHYLENE_BLUE_LAYOUTS, "porphin": PORPHIN_LAYOUTS}
SMALL = {
    "methylene_blue": (small_methylene_blue_coeffs, dict(energies=(0.1, 0.12), couplings=(0.01,), dipoles=(0.3, 0.5))),
    "porphin": (small_porphin_coeffs, dict(energies=(0.1, 0.12, 0.2, 0.22), couplings=(0, 0.01, 0, 0, -0.02, 0), dipoles=(0.3, 0.5, 0.7, 0.9))),
}


def _sd_matrix(system, blocks):
    rng = np.random.default_rng(32)
    freqs = np.linspace(0.001, 0.006, 5)
    n = len(system.coords)
    factors = np.zeros((n, n, 5))
    for block in blocks:
        idx = np.array([system.coords.index(coord) for coord in block])
        base = np.tril(rng.normal(size=(len(block), len(block)))) * 0.006
        base[np.diag_indices(len(block))] = 0.01
        for k in range(5):
            factors[idx[:, None], idx, k] = base * (1 + k * np.arange(1, len(block) + 1)[:, None] / 20)
    return freqs, np.pi * np.einsum("ikf,jkf->ijf", factors, factors)


def _coeffs(system, blocks, *, n_coeffs=10, temp_K=0.0, gauge="cholesky"):
    freqs, sd_matrix = _sd_matrix(system, blocks)
    config = BathConfig(therm_freq_window_cm1_by_coord={}, n_coeffs=n_coeffs, temp_K=temp_K, gauge=gauge)
    return generate_bath(SDMatrix(freqs, sd_matrix, system.coords), config, correlation_blocks=blocks, output_dir=None)


def _source(system, coord):
    dim = len(system.states) + 1
    matrix = np.zeros((dim, dim))
    index = {state: i for i, state in enumerate(system.states, start=1)}
    states = coord.split("_")
    if len(states) == 1:
        matrix[index[states[0]], index[states[0]]] = 1
    else:
        i, j = index[states[0]], index[states[1]]
        matrix[i, j] = matrix[j, i] = 1
    return matrix


def _reference_ham(system, bath, tno, *, ttn_config):
    sites = tno.topology.parents_first_sites()
    dims = tno.phys_dim_by_site

    def term(local):
        result = np.ones((1, 1))
        for site in sites:
            result = np.kron(result, local.get(site, np.eye(dims[site])))
        return result

    hs = np.diag([0.0, *[energy - system.frame_energy for energy in system.energies]])
    for coord, coupling in zip(system.coords[len(system.states) :], system.couplings, strict=True):
        hs += coupling * _source(system, coord)
    h = term({"system": hs})
    branches = {branch.anchor: branch for branch in resolve_network(system, bath, ttn_config=ttn_config).branches}
    for record in bath.chains:
        branch = branches[record.anchor]
        annihilators = [np.diag(np.sqrt(np.arange(1, dim)), 1) for dim in branch.fock_dims]
        for n, (site, b) in enumerate(zip(branch.sites, annihilators, strict=True)):
            h += record.ose_prof[n] * term({site: b.T @ b})
            if n == 0:
                h += record.nnc_prof[0] * term({"system": _source(system, record.anchor), site: b + b.T})
            for coord, lrc_prof in zip(record.lrc_coords, record.lrc_profs, strict=True):
                h += lrc_prof[n] * term({"system": _source(system, coord), site: b + b.T})
            if n:
                previous, before = branch.sites[n - 1], annihilators[n - 1]
                h += record.nnc_prof[n] * (term({previous: before.T, site: b}) + term({previous: before, site: b.T}))
    return h


def test_factorization_gauges_zero_pivots_and_validation():
    source = np.array([[0.0, 2.0, -3.0], [1.0, -2.0, 0.0]])
    sd_matrix = np.pi * np.einsum("ki,kj->ijk", source, source)
    for gauge in ("cholesky", "symmetric"):
        factors = factor_sd_matrix(sd_matrix, gauge=gauge)
        np.testing.assert_allclose(np.pi * np.einsum("ikf,jkf->ijf", factors, factors), sd_matrix, atol=1e-13)
        assert np.all(np.einsum("iik->ik", factors) >= 0)
        assert not np.any(factors[0, :, 0]) and not np.any(factors[2, :, 1])
        if gauge == "cholesky":
            with pytest.raises(ValueError, match="has no chain"):
                build_correlated_chains([1.0, 2.0], factors, [1.0, 1.0], ("a", "b", "c"), n_coeffs=3, temp_K=0.0, gauge=gauge)
            chains = build_correlated_chains([1.0, 2.0], factors[:2, :2], [1.0, 1.0], coords=("a", "b"), n_coeffs=3, temp_K=0.0, gauge=gauge)
            assert [r.anchor for r in chains] == ["a", "b"] and factors[2, 1, 0] < 0
        else:
            assert build_correlated_chains([1.0, 2.0], factors, [1.0, 1.0], ("a", "b", "c"), n_coeffs=3, temp_K=0.0, gauge=gauge)

    # Closed-form symmetric two-source check (J. Chem. Phys. 155, 144112 (2021)).
    a, b, c = 2.0, 3.0, -1.5
    sym = factor_sd_matrix(np.array([[a, c], [c, b]])[:, :, None], gauge="symmetric")[:, :, 0] * np.sqrt(np.pi)
    r = np.sqrt(1 - c**2 / (a * b))
    np.testing.assert_allclose(np.diag(sym) ** 2, [a * (1 + r) / 2, b * (1 + r) / 2])
    np.testing.assert_allclose([sym[1, 0] * sym[0, 0], sym[0, 1] * sym[1, 1]], [c / 2, c / 2])

    bad_psd = np.full((3, 3, 1), -0.9)
    bad_psd[np.arange(3), np.arange(3), 0] = 1
    with pytest.raises(ValueError, match="positive semidefinite"):
        factor_sd_matrix(bad_psd)
    with pytest.raises(ValueError, match="symmetric"):
        factor_sd_matrix(np.array([[1.0, 0.3], [0.2, 1.0]])[:, :, None])
    with pytest.raises(ValueError, match="support"):
        build_correlated_chains([1.0], np.array([[0.0, 0.0], [1.0, 0.0]])[:, :, None], [1.0], ("a", "b"), n_coeffs=1, temp_K=0.0)


@pytest.mark.parametrize(
    "name,unrestricted,gauge,temp_K",
    [
        ("methylene_blue", False, "cholesky", 0.0),
        ("methylene_blue", True, "symmetric", 300.0),
        ("porphin", False, "cholesky", 300.0),
        ("porphin", True, "symmetric", 0.0),
    ],
)
def test_spectral_mapping_reconstructs_every_correlation(name, unrestricted, gauge, temp_K):
    system = MODELS[name]
    blocks = (system.coords,) if unrestricted else BLOCKS[name]
    freqs, spectra = _sd_matrix(system, blocks)
    bath = _coeffs(system, blocks, temp_K=temp_K, gauge=gauge)
    coords = system.coords
    pairs = sum(len(block) * (len(block) - 1) // 2 for block in blocks)
    assert len(bath.chains) == len(coords)
    assert sum(len(chain.lrc_coords) for chain in bath.chains) == pairs * (2 if gauge == "symmetric" else 1)

    gaps = np.diff(freqs)
    weights = (np.concatenate((gaps, [0])) + np.concatenate(([0], gaps))) / 2
    occupation = 1 / np.expm1(freqs / (3.1668115634555576e-6 * temp_K)) if temp_K else np.zeros_like(freqs)
    for time in (0.0, 80.0, 300.0):
        expected = np.einsum("abk,k->ab", spectra, weights * ((occupation + 1) * np.exp(-1j * freqs * time) + occupation * np.exp(1j * freqs * time)) / np.pi)
        actual = np.zeros((len(coords),) * 2, dtype=complex)
        for record in bath.chains:
            jacobi = np.diag(record.ose_prof) + np.diag(record.nnc_prof[1:], 1) + np.diag(record.nnc_prof[1:], -1)
            gamma = np.zeros((len(coords), len(record.ose_prof)))
            gamma[coords.index(record.anchor), 0] = record.nnc_prof[0]
            for source, lrc_prof in zip(record.lrc_coords, record.lrc_profs, strict=True):
                gamma[coords.index(source)] = lrc_prof
            actual += gamma @ hermitian_exponential(jacobi, -1j * time) @ gamma.T
        np.testing.assert_allclose(actual, expected, atol=2e-17, rtol=2e-9)


@pytest.mark.parametrize("name", SMALL)
def test_tree_tno_matches_independent_ham_in_every_layout(name):
    make, parameters = SMALL[name]
    bath = make()
    for layout in LAYOUTS[name].values():
        system, ttn_config = system_config(router_chi_by_router={"*": 8}, system=MODELS[name], fock_dim_prof_by_coord={"*": (2,)}, router_layout=layout, **parameters)
        tno = build_tno(resolve_network(system, bath, ttn_config=ttn_config))
        actual = dense_matrix_from_tno(tno)
        np.testing.assert_allclose(actual, _reference_ham(system, bath, tno, ttn_config=ttn_config), atol=1e-14)
        np.testing.assert_allclose(actual, actual.conj().T, atol=1e-14)
    if name == "methylene_blue":
        # Chain ordering and mixed nested router children must preserve the dense Hamiltonian.
        reordered = replace(bath, chains=bath.chains[::-1])
        system, ttn_config = system_config(system=METHYLENE_BLUE, fock_dim_prof_by_coord={"*": (2,)}, **parameters)
        tno_orig = build_tno(resolve_network(system, bath, ttn_config=ttn_config))
        tno_rev = build_tno(resolve_network(system, reordered, ttn_config=ttn_config))
        np.testing.assert_allclose(dense_matrix_from_tno(tno_rev), dense_matrix_from_tno(tno_orig))

        mixed = RouterLayout({"tuning": ("D2", {"d1": ("D1",)})})
        system, ttn_mixed = system_config(system=METHYLENE_BLUE, router_chi_by_router={"*": 3}, fock_dim_prof_by_coord={"*": (2,)}, router_layout=mixed, **parameters)
        tno_mixed = build_tno(resolve_network(system, bath, ttn_config=ttn_mixed))
        assert tno_mixed.topology.children_of("router_tuning") == ("bath_D2_0", "router_d1")
        np.testing.assert_allclose(dense_matrix_from_tno(tno_mixed), _reference_ham(system, bath, tno_mixed, ttn_config=ttn_mixed), atol=1e-14)


def test_binary_router_grouping_bonds_and_dense_ham():
    from treetn.networks import embed_chi

    bath = _coeffs(PORPHIN, PORPHIN_BLOCKS, n_coeffs=1)
    system, ttn_config = system_config(
        system=PORPHIN,
        energies=(0.1, 0.12, 0.2, 0.22),
        fock_dim_prof_by_coord={"*": (1,)} | {coord: (2,) for coord in ("Qx", "Qy", "Qx_Bx", "Qy_By")},
        router_chi_by_router={"*": 3, "qb_ag": 4},
    )
    net = resolve_network(system, bath, ttn_config=ttn_config)
    binary = build_tno(net)
    assert sum(site.startswith("router_") for site in binary.topology.sites) == 7
    assert all(len(binary.topology.children_of(site)) <= 2 for site in binary.topology.sites if site != "system")
    dims = build_requested_chi(net)
    assert set(dims) == set(binary.topology.bonds()) and dims[("router_qb", "router_qb_ag")] == 4 and dims[("router_q", "router_q_tuning")] == 3
    assert embed_chi(build_initial_tns(net), requested_chi_by_bond=dims).topology == binary.topology

    def ordered_matrix(tno):
        sites = [site for site in tno.topology.parents_first_sites() if tno.phys_dim_by_site[site] > 1]
        sizes = [tno.phys_dim_by_site[site] for site in sites]
        order = [sites.index(site) for site in sorted(sites)]
        tensor = dense_matrix_from_tno(tno).reshape(sizes * 2)
        return tensor.transpose(order + [axis + len(sites) for axis in order]).reshape(int(np.prod(sizes)), -1)

    grouped = build_tno(resolve_network(system, bath, ttn_config=replace(ttn_config, router_layout=PORPHIN_LAYOUTS["grouped"], router_chi_by_router={"*": 3})))
    np.testing.assert_allclose(ordered_matrix(binary), ordered_matrix(grouped), atol=1e-14)
    np.testing.assert_allclose(dense_matrix_from_tno(binary), _reference_ham(system, bath, binary, ttn_config=ttn_config), atol=1e-14)


def test_router_chi_inheritance_and_layout_validation():
    params = dict(system=PORPHIN, energies=(0.1, 0.2, 0.3, 0.4))
    with pytest.raises(ValueError, match="router_chi_by_router must set"):
        system, ttn = system_config(**params, router_chi_by_router={"q": 3})
        resolve_network(system, small_porphin_coeffs(), ttn_config=ttn)
    system, ttn = system_config(**params, router_chi_by_router={"*": 2, "q": 3, "b_tuning": 4})
    dims = build_requested_chi(resolve_network(system, _coeffs(PORPHIN, PORPHIN_BLOCKS, n_coeffs=1), ttn_config=ttn))
    assert (dims[("router_q", "router_q_tuning")], dims[("system", "router_b")], dims[("router_b", "router_b_tuning")]) == (3, 2, 4)

    for bad_tree in ({"a": ("D1", {"a": ("D2",)})}, {"a": ("D1", {"b": ("D1",)})}, {"a": "D1"}, {"a": ({"bad name": ()},)}):
        with pytest.raises(ValueError):
            RouterLayout(bad_tree)
    with pytest.raises(ValueError, match="must partition the coordinates"):
        correlation_mask(METHYLENE_BLUE.coords, (("D1",),))
    with pytest.raises(ValueError, match="Unknown coordinates in router_layout"):
        s, t = system_config(system=METHYLENE_BLUE, energies=(0.1, 0.2), router_chi_by_router={"*": 3}, router_layout=RouterLayout({"tuning": ("unknown",)}))
        resolve_network(s, small_methylene_blue_coeffs(), ttn_config=t)


@pytest.mark.parametrize("name", SMALL)
def test_aie_dynamics_outputs_and_resume_match_exact_small_model(name, tmp_path):
    make, parameters = SMALL[name]
    bath = make()
    path = save_bath(bath, tmp_path / "coeffs.h5")
    system, ttn_config = system_config(
        system=MODELS[name], router_chi_by_router={"*": 8}, fock_dim_prof_by_coord={"*": (2,)}, chi_prof_by_coord={"*": ChiProfile(8, 8, 0.5, 5)}, **parameters
    )
    times = np.linspace(0.0, 0.04, 3)
    net = resolve_network(system, bath, ttn_config=ttn_config)
    h = _reference_ham(system, bath, build_tno(net), ttn_config=ttn_config)
    initial = dense_state_from_tns(build_initial_tns(net))
    options = dict(bath_path=path, temp_K=0, backend="numpy", **NO_GROWTH)

    run = run_lvc_aie(system, ttn_config=ttn_config, **options, evolve_times_by_mode={"absorption": times}, output_dir=tmp_path / "run")["absorption"]
    exact = hermitian_exponential(h, -1j * times[-1]) @ initial
    np.testing.assert_allclose(dense_state_from_tns(run.evolution.latest_tns), exact, atol=3e-7)

    dim = len(system.states) + 1
    rho = exact.reshape(dim, -1) @ exact.reshape(dim, -1).conj().T
    dcf_labels = {"dcf", *(f"dcf_{state}" for state in system.states)}
    assert {label for label in run.evolution.measurements_by_label if label.startswith("dcf")} == dcf_labels
    with h5py.File(tmp_path / "run" / "absorption" / "absorption.h5") as saved:
        assert set(system.population_labels) <= set(saved["evolution/data"])
    for i, label in enumerate(system.population_labels):
        np.testing.assert_allclose(run.evolution.measurements_by_label[label][-1], rho[i, i], atol=3e-7)
        for j in range(i + 1, dim):
            np.testing.assert_allclose(run.evolution.measurements_by_label[f"{label}{system.population_labels[j]}"][-1], rho[j, i], atol=3e-7)
    for i, (state, dipole) in enumerate(zip(system.states, system.dipoles, strict=True), start=1):
        expected = dipole * rho[i, 0] * np.exp(-1j * system.frame_energy * times[-1])
        np.testing.assert_allclose(run.evolution.measurements_by_label[f"dcf_{state}"][-1], expected, atol=3e-7)

    resumed = run_lvc_aie(
        system, ttn_config=ttn_config, **options, evolve_times_by_mode={"absorption": np.linspace(0, 0.06, 4)}, resume_from=(tmp_path / "run" / "absorption" / "absorption.h5", "absorption")
    )["absorption"]
    np.testing.assert_allclose(dense_state_from_tns(resumed.evolution.latest_tns), hermitian_exponential(h, -1j * 0.06) @ initial, atol=5e-7)
    with pytest.raises(ValueError, match="Resume dipoles"):
        run_lvc_aie(
            replace(system, dipoles=tuple(2 * d for d in system.dipoles)),
            ttn_config=ttn_config,
            **options,
            evolve_times_by_mode={"absorption": [0, 0.08]},
            resume_from=(tmp_path / "run" / "absorption" / "absorption.h5", "absorption"),
        )


def test_empty_bath_runs_all_aie_phases(tmp_path):
    bath = Bath(())
    system, ttn_config = system_config(router_chi_by_router={"*": 8}, system=METHYLENE_BLUE, energies=(0.1, 0.2), couplings=(0.37,), energy_ref=0.0)
    ham = dense_matrix_from_tno(build_tno(resolve_network(system, bath, ttn_config=ttn_config)))
    np.testing.assert_allclose(ham, [[0.0, 0.0, 0.0], [0.0, 0.1, 0.37], [0.0, 0.37, 0.2]])
    path = save_bath(bath, tmp_path / "empty.h5")
    result = run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH, bath_path=path, temp_K=0, evolve_times_by_mode={mode: [0, 0.01] for mode in ("absorption", "imaginary", "emission")}, backend="numpy"
    )
    assert set(result) == {"absorption", "imaginary", "emission"}
