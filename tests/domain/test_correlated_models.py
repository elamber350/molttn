from dataclasses import replace

import h5py
import numpy as np
import pytest
from _system_helpers import NO_GROWTH, system_config

from chain_mapping import Bath, BathConfig, ChainCoeffs, SDMatrix, generate_bath, load_bath, save_bath
from chain_mapping.chain_coeffs.correlated import build_correlated_chains, factor_sd_matrix
from chain_mapping.chain_coeffs.workflow import correlation_mask
from molecular_systems import ChiProfile, RouterLayout, build_initial_tns, build_tno, run_lvc_aie
from _molecules import METHYLENE_BLUE, METHYLENE_BLUE_BLOCKS, METHYLENE_BLUE_LAYOUTS, PORPHIN, PORPHIN_BLOCKS, PORPHIN_LAYOUTS
from molecular_systems.lvc.network import build_requested_chi, resolve_network
from tests._dense_reference import hermitian_exponential
from tests._dense_tree_helpers import dense_matrix_from_tno, dense_state_from_tns

pytestmark = pytest.mark.integration
MODELS = {"methylene_blue": METHYLENE_BLUE, "porphin": PORPHIN}
BLOCKS = {"methylene_blue": METHYLENE_BLUE_BLOCKS, "porphin": PORPHIN_BLOCKS}
LAYOUTS = {"methylene_blue": METHYLENE_BLUE_LAYOUTS, "porphin": PORPHIN_LAYOUTS}
GAUGES = ("cholesky_lower", "cholesky_upper", "symmetric")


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
            # Vary the relative source amplitudes so non-anchor sources are genuinely long range.
            factors[idx[:, None], idx, k] = base * (1 + k * np.arange(1, len(block) + 1)[:, None] / 20)
    return freqs, np.pi * np.einsum("ikf,jkf->ijf", factors, factors)


def _coeffs(system, blocks, *, n_coeffs=10, temp_K=0.0, gauge="cholesky_lower"):
    freqs, sd_matrix = _sd_matrix(system, blocks)
    config = BathConfig(therm_freq_window_cm1_by_coord={}, n_coeffs=n_coeffs, temp_K=temp_K, gauge=gauge)
    return generate_bath(SDMatrix(freqs, sd_matrix, system.coords), config, correlation_blocks=blocks, output_dir=None)


@pytest.mark.parametrize("gauge", GAUGES)
def test_semidefinite_factor_zero_pivots_and_signed_shared_source(gauge):
    source = np.array([[0.0, 2.0, -3.0], [1.0, -2.0, 0.0]])
    sd_matrix = np.pi * np.einsum("ki,kj->ijk", source, source)
    factors = factor_sd_matrix(sd_matrix, gauge=gauge)
    np.testing.assert_allclose(np.pi * np.einsum("ikf,jkf->ijf", factors, factors), sd_matrix, atol=1e-13)
    assert np.all(np.einsum("iik->ik", factors) >= 0)
    # A source without diagonal weight keeps a zero row and column.
    assert not np.any(factors[0, :, 0]) and not np.any(factors[:, 0, 0]) and not np.any(factors[2, :, 1]) and not np.any(factors[:, 2, 1])
    if gauge.startswith("cholesky"):
        # Pointwise rank one: the last pivot coordinate is fully dependent on the others.
        with pytest.raises(ValueError, match="has no chain"):
            build_correlated_chains([1.0, 2.0], factors, [1.0, 1.0], ("a", "b", "c"), n_coeffs=3, temp_K=0.0, gauge=gauge)
    else:
        chains = build_correlated_chains([1.0, 2.0], factors, [1.0, 1.0], ("a", "b", "c"), n_coeffs=3, temp_K=0.0, gauge=gauge)
        assert chains and all(chain.gauge == gauge for chain in chains)
    if gauge == "cholesky_lower":
        # The leading lower Cholesky block factors the leading SD block.
        chains = build_correlated_chains([1.0, 2.0], factors[:2, :2], [1.0, 1.0], coords=("a", "b"), n_coeffs=3, temp_K=0.0, gauge=gauge)
        assert [r.anchor for r in chains] == ["a", "b"]  # Changing fixed anchors.
        assert all(len(r.ose_prof) == 1 for r in chains)
        assert factors[2, 1, 0] < 0  # Signed shared source c on anchor b.


def test_symmetric_gauge_matches_the_two_source_closed_form():
    a, b, c = 2.0, 3.0, -1.5
    factors = factor_sd_matrix(np.array([[a, c], [c, b]])[:, :, None], gauge="symmetric")[:, :, 0] * np.sqrt(np.pi)
    r = np.sqrt(1 - c**2 / (a * b))
    # J. Chem. Phys. 155, 144112 (2021): chain i carries J_ii (1 + r) / 2 and couples to the other source with J_12 / 2.
    np.testing.assert_allclose(np.diag(factors) ** 2, [a * (1 + r) / 2, b * (1 + r) / 2])
    np.testing.assert_allclose(factors[1, 0] * factors[0, 0], c / 2)
    np.testing.assert_allclose(factors[0, 1] * factors[1, 1], c / 2)


def test_factor_rejects_nonphysical_matrix_and_bad_anchor_support():
    # Every 2x2 principal block is PSD, but the complete matrix is not.
    bad = np.full((3, 3, 1), -0.9)
    bad[np.arange(3), np.arange(3), 0] = 1
    with pytest.raises(ValueError, match="positive semidefinite"):
        factor_sd_matrix(bad)
    with pytest.raises(ValueError, match="symmetric"):
        factor_sd_matrix(np.array([[1.0, 0.3], [0.2, 1.0]])[:, :, None])
    with pytest.raises(ValueError, match="support"):
        build_correlated_chains([1.0], np.array([[0.0, 0.0], [1.0, 0.0]])[:, :, None], [1.0], ("a", "b"), n_coeffs=1, temp_K=0.0)
    with pytest.raises(ValueError, match="real"):
        factor_sd_matrix(np.eye(2, dtype=complex)[:, :, None])
    with pytest.raises(ValueError, match="gauge"):
        factor_sd_matrix(np.eye(2)[:, :, None], gauge="diagonal")


def test_symmetry_projection_and_shapes_match_design():
    freqs, sd_matrix = _sd_matrix(PORPHIN, PORPHIN_BLOCKS)
    sd_matrix[0, 4] = sd_matrix[4, 0] = 1e-8
    bath = generate_bath(
        SDMatrix(freqs, sd_matrix, PORPHIN.coords), BathConfig(therm_freq_window_cm1_by_coord={}, n_coeffs=2, temp_K=0),
        correlation_blocks=PORPHIN_BLOCKS, output_dir=None,
    )
    assert bath.metadata["correlation_projection_max"] == 1e-8
    assert np.count_nonzero(np.triu(correlation_mask(PORPHIN.coords, PORPHIN_BLOCKS), 1)) == 21
    assert np.count_nonzero(np.triu(correlation_mask(METHYLENE_BLUE.coords, METHYLENE_BLUE_BLOCKS), 1)) == 1
    system, ttn_config = system_config(
        router_chi_by_router={"*": 8}, system=PORPHIN, energies=(1, 2, 3, 4), fock_dim_prof_by_coord={"*": (2,)}, router_layout=PORPHIN_LAYOUTS["grouped"]
    )
    tno = build_tno(resolve_network(system, bath, ttn_config=ttn_config))
    assert tno.site_tensors["system"].shape == (1, 12, 6, 9, 5, 5)
    assert tno.site_tensors["router_q"].shape == (12, 8, 7, 6, 1, 1)
    assert tno.site_tensors["router_b"].shape == (9, 6, 5, 5, 1, 1)
    assert tno.site_tensors["router_qb"].shape == (6, 4, 4, 3, 3, 1, 1)
    flat = build_tno(resolve_network(system, bath, ttn_config=replace(ttn_config, router_layout=RouterLayout())))
    assert not any(site.startswith("router_") for site in flat.topology.sites)
    assert flat.site_tensors["system"].shape == (1, 8, 7, 6, 5, 6, 4, 4, 3, 3, 5, 5, 5)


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
    for coord, coupling in zip(system.coords[len(system.states):], system.couplings, strict=True):
        hs += coupling * _source(system, coord)
    h = term({"system": hs})
    branches = {branch.anchor: branch for branch in resolve_network(system, bath, ttn_config=ttn_config).branches}
    for record in bath.chains:
        branch = branches[record.anchor]
        chain = record
        annihilators = [np.diag(np.sqrt(np.arange(1, dim)), 1) for dim in branch.fock_dims]
        for n, (site, b) in enumerate(zip(branch.sites, annihilators, strict=True)):
            h += chain.ose_prof[n] * term({site: b.T @ b})
            if n == 0:
                h += chain.nnc_prof[0] * term({"system": _source(system, record.anchor), site: b + b.T})
            for coord, lrc_prof in zip(record.lrc_coords, chain.lrc_profs, strict=True):
                h += lrc_prof[n] * term({"system": _source(system, coord), site: b + b.T})
            if n:
                previous = branch.sites[n - 1]
                before = annihilators[n - 1]
                h += chain.nnc_prof[n] * (term({previous: before.T, site: b}) + term({previous: before, site: b.T}))
    return h


def _small_coeffs():
    return Bath(
        (
            ChainCoeffs("Qx", [0.3, 0.5], [0.04, 0.07], ([0.02, -0.03], [0.0, 0.0]), lrc_coords=("By", "Qy_By"), temp_K=0.0),
            ChainCoeffs("Bx_By", [0.4], [0.06], ([-0.04],), lrc_coords=("Qx_Qy",), temp_K=0.0),
            ChainCoeffs("Qx_Bx", [0.2], [0.03], temp_K=0.0),
        ),
        correlation_blocks=PORPHIN_BLOCKS,
    )


def _small_methylene_blue_coeffs():
    return Bath(
        (
            ChainCoeffs("D1", [0.3, 0.5], [0.04, 0.07], ([0.02, -0.03],), lrc_coords=("D2",), temp_K=0.0),
            ChainCoeffs("D2", [0.35], [0.05], temp_K=0.0),
            ChainCoeffs("D1_D2", [0.4], [0.06], temp_K=0.0),
        ),
        correlation_blocks=METHYLENE_BLUE_BLOCKS,
    )


SMALL = {
    "methylene_blue": (_small_methylene_blue_coeffs, dict(energies=(0.1, 0.12), couplings=(0.01,), dipoles=(0.3, 0.5))),
    "porphin": (_small_coeffs, dict(energies=(0.1, 0.12, 0.2, 0.22), couplings=(0, 0.01, 0, 0, -0.02, 0), dipoles=(0.3, 0.5, 0.7, 0.9))),
}


@pytest.mark.parametrize("name", SMALL)
def test_tree_tno_matches_independent_ham_in_every_layout(name):
    make, parameters = SMALL[name]
    bath = make()
    for layout in LAYOUTS[name].values():
        system, ttn_config = system_config(
            router_chi_by_router={"*": 8}, system=MODELS[name], fock_dim_prof_by_coord={"*": (2,)}, router_layout=layout, **parameters
        )
        tno = build_tno(resolve_network(system, bath, ttn_config=ttn_config))
        actual = dense_matrix_from_tno(tno)
        np.testing.assert_allclose(actual, _reference_ham(system, bath, tno, ttn_config=ttn_config), atol=1e-14)
        np.testing.assert_allclose(actual, actual.conj().T, atol=1e-14)
    if name == "porphin":
        assert tno.site_tensors["bath_Qx_0"].shape[:2] == (5, 6)  # Keep the supplied zero channel.


def test_methylene_blue_layouts_place_tuning_chains():
    bath = _small_methylene_blue_coeffs()
    system, ttn_config = system_config(router_chi_by_router={"*": 8}, system=METHYLENE_BLUE, energies=(0.1, 0.2))
    flat = build_tno(resolve_network(system, bath, ttn_config=ttn_config))
    tuning = build_tno(resolve_network(system, bath, ttn_config=replace(ttn_config, router_layout=METHYLENE_BLUE_LAYOUTS["tuning"])))
    assert flat.topology.children_of("system") == ("bath_D1_0", "bath_D2_0", "bath_D1_D2_0")
    assert tuning.topology.children_of("system") == ("router_tuning", "bath_D1_D2_0")
    assert tuning.topology.children_of("router_tuning") == ("bath_D1_0", "bath_D2_0")


@pytest.mark.parametrize(("molecule", "layout", "routers"), [(PORPHIN, None, ("q", "qb", "b")), (METHYLENE_BLUE, "tuning", ("tuning",))])
def test_unrestricted_chain_routes_all_sources_in_custom_layouts(molecule, layout, routers):
    sources = molecule.coords[1:]
    channels = tuple([(-1) ** n * (n + 1) * 0.01] for n in range(len(sources)))
    bath = Bath((ChainCoeffs(molecule.coords[0], [0.2], [0.04], channels, lrc_coords=sources, temp_K=0.0),))
    energies = tuple(0.1 * (i + 1) for i in range(len(molecule.states)))
    for placement in routers:
        layout = RouterLayout({placement: (molecule.coords[0],)})
        system, ttn_config = system_config(router_chi_by_router={"*": 8}, system=molecule, energies=energies, fock_dim_prof_by_coord={"*": (3,)}, router_layout=layout)
        tno = build_tno(resolve_network(system, bath, ttn_config=ttn_config))
        np.testing.assert_allclose(dense_matrix_from_tno(tno), _reference_ham(system, bath, tno, ttn_config=ttn_config), atol=1e-14)
        assert tno.topology.children_of("system") == (f"router_{placement}",)


def test_binary_router_grouping_bonds_and_dense_ham():
    from treetn.networks import embed_chi

    bath = _coeffs(PORPHIN, PORPHIN_BLOCKS, n_coeffs=1)
    system, ttn_config = system_config(
        system=PORPHIN,
        energies=(0.1, 0.12, 0.2, 0.22),
        fock_dim_prof_by_coord={"*": (1,)} | {coord: (2,) for coord in ("Qx", "Qy", "Qx_Bx", "Qy_By")},
        router_chi_by_router={"*": 3, "qb_ag": 4},
    )
    binary = build_tno(resolve_network(system, bath, ttn_config=ttn_config))
    expected = {
        "router_q_tuning": ("bath_Qx_0", "bath_Qy_0"),
        "router_b_tuning": ("bath_Bx_0", "bath_By_0"),
        "router_qb_ag": ("bath_Qx_Bx_0", "bath_Qy_By_0"),
        "router_qb_b1g": ("bath_Qx_By_0", "bath_Qy_Bx_0"),
    }
    for site, children in expected.items():
        assert binary.topology.children_of(site) == children
    assert sum(site.startswith("router_") for site in binary.topology.sites) == 7
    assert all(len(binary.topology.children_of(site)) <= 2 for site in binary.topology.sites if site != "system")
    dims = build_requested_chi(resolve_network(system, bath, ttn_config=ttn_config))
    assert set(dims) == set(binary.topology.bonds())
    assert dims[("router_qb", "router_qb_ag")] == 4
    assert dims[("router_q", "router_q_tuning")] == 3
    embedded = embed_chi(build_initial_tns(resolve_network(system, bath, ttn_config=ttn_config)), requested_chi_by_bond=dims)
    assert embedded.topology == binary.topology
    def ordered_matrix(tno):
        sites = [site for site in tno.topology.parents_first_sites() if tno.phys_dim_by_site[site] > 1]
        sizes = [tno.phys_dim_by_site[site] for site in sites]
        order = [sites.index(site) for site in sorted(sites)]
        tensor = dense_matrix_from_tno(tno).reshape(sizes * 2)
        return tensor.transpose(order + [axis + len(sites) for axis in order]).reshape(int(np.prod(sizes)), -1)

    # Flat is skipped: its 10-leg system tensor makes the dense contraction take ~15 min.
    grouped = build_tno(resolve_network(system, bath, ttn_config=replace(ttn_config, router_layout=PORPHIN_LAYOUTS["grouped"], router_chi_by_router={"*": 3})))
    np.testing.assert_allclose(ordered_matrix(binary), ordered_matrix(grouped), atol=1e-14)
    np.testing.assert_allclose(dense_matrix_from_tno(binary), _reference_ham(system, bath, binary, ttn_config=ttn_config), atol=1e-14)


def test_custom_layout_preserves_all_declared_children():
    bath = _coeffs(PORPHIN, PORPHIN_BLOCKS, n_coeffs=1)
    system, ttn_config = system_config(router_chi_by_router={"*": 8}, system=PORPHIN, energies=(1, 2, 3, 4), router_layout=RouterLayout({"q": PORPHIN.coords}))
    tno = build_tno(resolve_network(system, bath, ttn_config=ttn_config))
    assert tno.topology.children_of("system") == ("router_q",)
    assert tno.topology.children_of("router_q") == tuple(f"bath_{coord}_0" for coord in PORPHIN.coords)
    assert set(build_requested_chi(resolve_network(system, bath, ttn_config=ttn_config))) == set(tno.topology.bonds())


def test_hdf5_stores_empty_channel_lists_and_rejects_anchor_sources(tmp_path):
    path = save_bath(_small_coeffs(), tmp_path / "coeffs.h5")
    with h5py.File(path) as handle:
        assert handle["chains/Qx_Bx/lrc_profs"].shape == (0, 1)
    with h5py.File(path, "a") as handle:
        handle["chains/Qx/lrc_coords"][0] = "Qx"
    with pytest.raises(ValueError, match="exclude the anchor"):
        load_bath(path)


@pytest.mark.parametrize("molecule", MODELS.values(), ids=MODELS)
def test_empty_baths_and_all_aie_phases(molecule, tmp_path):
    bath = Bath(())
    system, ttn_config = system_config(
        router_chi_by_router={"*": 8}, system=molecule, energies=tuple(0.1 * (i + 1) for i in range(len(molecule.states)))
    )
    dim = len(system.states) + 1
    assert build_tno(resolve_network(system, bath, ttn_config=ttn_config)).site_tensors["system"].shape == (1, dim, dim)
    path = save_bath(bath, tmp_path / "empty.h5")
    result = run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH, bath_path=path, temp_K=0, evolve_times_by_mode={mode: [0, 0.01] for mode in ("absorption", "imaginary", "emission")}, backend="numpy"
    )
    assert all(mode in result for mode in ("absorption", "imaginary", "emission"))


def test_invalid_sources_and_configuration_fail_early():
    with pytest.raises(ValueError, match="coupled coordinate"):
        ChainCoeffs("Qx", [1], [1], ([1],), temp_K=0.0)
    with pytest.raises(ValueError, match="correlation blocks"):
        Bath((ChainCoeffs("Qx", [1], [1], ([1],), lrc_coords=("Qx_Qy",), temp_K=0.0),), correlation_blocks=PORPHIN_BLOCKS)
    with pytest.raises(ValueError, match="only 2 coefficients"):
        system, ttn_config = system_config(
            router_chi_by_router={"*": 8}, system=PORPHIN, energies=(1, 2, 3, 4), chain_max_len_by_coord={"Qx": 3}
        )
        build_tno(resolve_network(system, _small_coeffs(), ttn_config=ttn_config))
    with pytest.raises(ValueError, match="are not methylene_blue coordinates"):
        system, ttn_config = system_config(router_chi_by_router={"*": 8}, system=METHYLENE_BLUE, energies=(1, 2))
        build_tno(resolve_network(system, _small_coeffs(), ttn_config=ttn_config))
    with pytest.raises(ValueError, match="must name routers"):
        system, ttn_config = system_config(
            system=PORPHIN, energies=(1, 2, 3, 4), router_chi_by_router={"*": 8, "unknown": 2}
        )
        build_tno(resolve_network(system, _small_coeffs(), ttn_config=ttn_config))
    with pytest.raises(ValueError, match="Unknown coordinates"):
        generate_bath(
            SDMatrix([0.001, 0.002], np.zeros((3, 3, 2)), METHYLENE_BLUE.coords),
            BathConfig(temp_K=0.0, therm_freq_window_cm1_by_coord={"Qx": (0, 1)}), correlation_blocks=METHYLENE_BLUE_BLOCKS, output_dir=None,
        )


def test_chain_order_does_not_change_hamiltonian():
    bath = _small_methylene_blue_coeffs()
    reordered = replace(bath, chains=bath.chains[::-1])
    system, ttn_config = system_config(system=METHYLENE_BLUE, energies=(0.1, 0.2), fock_dim_prof_by_coord={"*": (2,)})
    original = build_tno(resolve_network(system, bath, ttn_config=ttn_config))
    actual = build_tno(resolve_network(system, reordered, ttn_config=ttn_config))
    np.testing.assert_allclose(dense_matrix_from_tno(actual), dense_matrix_from_tno(original))


def test_router_dimensions_must_be_explicit_and_can_inherit():
    parameters = dict(system=PORPHIN, energies=(0.1, 0.2, 0.3, 0.4))
    with pytest.raises(ValueError, match="router_chi_by_router must set"):
        system, ttn_config = system_config(**parameters)
        build_tno(resolve_network(system, _small_coeffs(), ttn_config=ttn_config))
    with pytest.raises(ValueError, match="router_chi_by_router must set"):
        system, ttn_config = system_config(**parameters, router_chi_by_router={"q": 3})
        build_tno(resolve_network(system, _small_coeffs(), ttn_config=ttn_config))
    system, ttn_config = system_config(**parameters, router_chi_by_router={"q": 3, "qb": 4, "b": 5})
    dims = build_requested_chi(resolve_network(system, _coeffs(PORPHIN, PORPHIN_BLOCKS, n_coeffs=1), ttn_config=ttn_config))
    assert dims[("system", "router_q")] == 3
    assert dims[("router_q", "router_q_tuning")] == 3
    assert dims[("system", "router_qb")] == 4
    assert dims[("system", "router_b")] == 5
    system, ttn_config = system_config(**parameters, router_chi_by_router={"*": 2, "q": 3, "b_tuning": 4})
    dims = build_requested_chi(resolve_network(system, _coeffs(PORPHIN, PORPHIN_BLOCKS, n_coeffs=1), ttn_config=ttn_config))
    assert dims[("router_q", "router_q_tuning")] == 3
    assert dims[("system", "router_b")] == 2
    assert dims[("router_b", "router_b_tuning")] == 4
    _, flat_ttn = system_config(system=METHYLENE_BLUE, energies=(0.1, 0.2))
    assert flat_ttn.router_chi_by_router == {}


@pytest.mark.parametrize("value", [0, -1, 1.5])
def test_router_dimensions_still_require_positive_integers(value):
    with pytest.raises(ValueError):
        system_config(system=PORPHIN, energies=(0.1, 0.2, 0.3, 0.4), router_chi_by_router={"*": value})


def test_mixed_router_children_preserve_order_and_ham():
    layout = RouterLayout({
        "tuning": ("D2", {"d1": ("D1",)}),
    })
    bath = _small_methylene_blue_coeffs()
    system, ttn_config = system_config(system=METHYLENE_BLUE, energies=(0.1, 0.2), router_chi_by_router={"*": 3}, fock_dim_prof_by_coord={"*": (2,)}, router_layout=layout)
    tno = build_tno(resolve_network(system, bath, ttn_config=ttn_config))
    assert tno.topology.children_of("system") == ("router_tuning", "bath_D1_D2_0")
    assert tno.topology.children_of("router_tuning") == ("bath_D2_0", "router_d1")
    assert tno.topology.children_of("router_d1") == ("bath_D1_0",)
    assert layout.routers() == {"tuning": (), "d1": ("tuning",)}
    np.testing.assert_allclose(dense_matrix_from_tno(tno), _reference_ham(system, bath, tno, ttn_config=ttn_config), atol=1e-14)


@pytest.mark.parametrize(("tree", "message"), [
    ({"a": ("D1", {"a": ("D2",)})}, "appears more than once"),
    ({"a": ("D1", {"b": ("D1",)})}, "Coordinate.*more than one"),
    ({"a": "D1"}, "children must be a sequence"),
    ({"a": (7,)}, "children must be chain strings"),
    ({"a": ({"bad name": ()},)}, "Router names"),
])
def test_router_layout_rejects_ambiguous_or_invalid_children(tree, message):
    with pytest.raises(ValueError, match=message):
        RouterLayout(tree)


def test_mixed_layout_rejects_unknown_chain_anchors():
    layout = RouterLayout({"tuning": ({"d1": ("D1",)}, "unknown")})
    system, ttn_config = system_config(system=METHYLENE_BLUE, energies=(0.1, 0.2), router_chi_by_router={"*": 3}, router_layout=layout)
    with pytest.raises(ValueError, match="Unknown coordinates in router_layout"):
        resolve_network(system, _small_methylene_blue_coeffs(), ttn_config=ttn_config)


@pytest.mark.parametrize("blocks", [(("D1",),), (("D1", "D1", "D1_D2"),), (("D1", "D2", "unknown"),)])
def test_correlation_blocks_must_partition_coords(blocks):
    with pytest.raises(ValueError, match="must partition the coordinates"):
        correlation_mask(METHYLENE_BLUE.coords, blocks)


def test_correlation_blocks_allow_user_specified_mean_couplings():
    system, ttn_config = system_config(
        router_chi_by_router={"*": 8}, system=PORPHIN,
        energies=(1, 2, 3, 4), couplings=(0.37, 0, 0, 0, 0, 0), energy_ref=0.0,
    )
    bath = Bath((), correlation_blocks=PORPHIN_BLOCKS)
    ham = dense_matrix_from_tno(build_tno(resolve_network(system, bath, ttn_config=ttn_config)))
    expected = np.diag([0., 1., 2., 3., 4.])
    expected[1, 2] = expected[2, 1] = 0.37
    np.testing.assert_allclose(ham, expected)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("unrestricted", [False, True])
@pytest.mark.parametrize("gauge", GAUGES)
@pytest.mark.parametrize("temp_K", [0.0, 300.0])
def test_spectral_mapping_reconstructs_every_correlation(name, unrestricted, gauge, temp_K):
    system = MODELS[name]
    blocks = (system.coords,) if unrestricted else BLOCKS[name]
    freqs, spectra = _sd_matrix(system, blocks)
    bath = _coeffs(system, blocks, temp_K=temp_K, gauge=gauge)
    assert bath.temp_K == temp_K
    assert all(chain.temp_K == temp_K for chain in bath.chains)
    coords = system.coords
    pairs = sum(len(block) * (len(block) - 1) // 2 for block in blocks)
    assert len(bath.chains) == len(coords)
    assert sum(len(chain.lrc_coords) for chain in bath.chains) == pairs * (2 if gauge == "symmetric" else 1)
    gaps = np.diff(freqs)
    weights = (np.concatenate((gaps, [0])) + np.concatenate(([0], gaps))) / 2
    occupation = 1 / np.expm1(freqs / (3.1668115634555576e-6 * temp_K)) if temp_K else np.zeros_like(freqs)
    for time in (0.0, 80.0, 300.0):
        expected = np.einsum(
            "abk,k->ab",
            spectra,
            weights * ((occupation + 1) * np.exp(-1j * freqs * time) + occupation * np.exp(1j * freqs * time)) / np.pi,
        )
        actual = np.zeros((len(coords),) * 2, dtype=complex)
        for record in bath.chains:
            chain = record
            jacobi = np.diag(chain.ose_prof) + np.diag(chain.nnc_prof[1:], 1) + np.diag(chain.nnc_prof[1:], -1)
            gamma = np.zeros((len(coords), len(chain.ose_prof)))
            gamma[coords.index(record.anchor), 0] = chain.nnc_prof[0]
            for source, lrc_prof in zip(record.lrc_coords, chain.lrc_profs, strict=True):
                gamma[coords.index(source)] = lrc_prof
            actual += gamma @ hermitian_exponential(jacobi, -1j * time) @ gamma.T
        np.testing.assert_allclose(actual, expected, atol=2e-17, rtol=2e-9)


@pytest.mark.parametrize("name", SMALL)
def test_aie_dynamics_outputs_and_resume_match_exact_small_model(name, tmp_path):
    make, parameters = SMALL[name]
    bath = make()
    path = save_bath(bath, tmp_path / "coeffs.h5")
    system, ttn_config = system_config(
        system=MODELS[name], router_chi_by_router={"*": 8}, fock_dim_prof_by_coord={"*": (2,)}, chi_prof_by_coord={"*": ChiProfile(8, 8, 0.5, 5)}, **parameters,
    )
    times = np.linspace(0.0, 0.04, 3)
    tno = build_tno(resolve_network(system, bath, ttn_config=ttn_config))
    h = _reference_ham(system, bath, tno, ttn_config=ttn_config)
    initial = dense_state_from_tns(build_initial_tns(resolve_network(system, bath, ttn_config=ttn_config)))
    options = dict(bath_path=path, temp_K=0, backend="numpy", **NO_GROWTH)
    run = run_lvc_aie(system, ttn_config=ttn_config, **options, evolve_times_by_mode={"absorption": times}, output_dir=tmp_path / "run")["absorption"]
    exact = hermitian_exponential(h, -1j * times[-1]) @ initial
    np.testing.assert_allclose(dense_state_from_tns(run.evolution.latest_tns), exact, atol=3e-7)
    dim = len(system.states) + 1
    rho = exact.reshape(dim, -1) @ exact.reshape(dim, -1).conj().T
    dcf_labels = {"dcf", *(f"dcf_{state}" for state in system.states)}
    assert {label for label in run.evolution.measurements_by_label if label.startswith("dcf")} == dcf_labels
    with h5py.File(tmp_path / "run" / "absorption" / "absorption.h5") as saved:
        assert {label for label in saved["evolution/data"] if label.startswith("dcf")} == dcf_labels
        assert set(system.population_labels) <= set(saved["evolution/data"])
        assert not {"s0", "d1", "d2", "s1", "s2", "s3", "s4"} & set(saved["evolution/data"])
        if name == "methylene_blue":
            assert {"S0D1", "S0D2", "D1D2"} <= set(saved["evolution/data"])
            assert not {"s1", "s2", "s0s1", "s0s2", "s1s2"} & set(saved["evolution/data"])
    for i, label in enumerate(system.population_labels):
        np.testing.assert_allclose(run.evolution.measurements_by_label[label][-1], rho[i, i], atol=3e-7)
        for j in range(i + 1, dim):
            coherence = f"{label}{system.population_labels[j]}"
            np.testing.assert_allclose(run.evolution.measurements_by_label[coherence][-1], rho[j, i], atol=3e-7)
    for i, (state, dipole) in enumerate(zip(system.states, system.dipoles, strict=True), start=1):
        expected = dipole * rho[i, 0] * np.exp(-1j * system.frame_energy * times[-1])
        np.testing.assert_allclose(run.evolution.measurements_by_label[f"dcf_{state}"][-1], expected, atol=3e-7)
    resumed = run_lvc_aie(system, ttn_config=ttn_config, **options, evolve_times_by_mode={"absorption": np.linspace(0, 0.06, 4)}, resume_from=(tmp_path / "run" / "absorption" / "absorption.h5", "absorption"))["absorption"]
    np.testing.assert_allclose(dense_state_from_tns(resumed.evolution.latest_tns), hermitian_exponential(h, -1j * 0.06) @ initial, atol=5e-7)
    with pytest.raises(ValueError, match="Resume dipoles"):
        run_lvc_aie(
            replace(system, dipoles=tuple(2 * d for d in system.dipoles)),
            ttn_config=ttn_config,
            **options,
            evolve_times_by_mode={"absorption": [0, 0.08]},
            resume_from=(tmp_path / "run" / "absorption" / "absorption.h5", "absorption"),
        )
