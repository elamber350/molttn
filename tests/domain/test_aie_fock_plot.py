from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from molecular_systems.bath_chains.plotting import FOCK_EDGE_FLOOR, _build_fock_metric_figure, _collect_fock_inputs, plot_fock_metrics
from plot_style import literal_label, load_matplotlib, rainbow_cmap


def _three_chain_measurements() -> dict[str, np.ndarray]:
    measurements: dict[str, np.ndarray] = {}
    for anchor, scale in (("D1", 1.0), ("D2", 2.0), ("D1_D2", 3.0)):
        measurements[f"fock_occ_bath_{anchor}_0"] = scale * np.array([0.0, 1.0])
        measurements[f"fock_occ_sq_bath_{anchor}_0"] = scale**2 * np.array([0.0, 2.0])
        measurements[f"fock_occ_bath_{anchor}_1"] = scale * np.array([0.1, 2.0])
        measurements[f"fock_occ_sq_bath_{anchor}_1"] = scale**2 * np.array([0.11, 6.0])
        for site in (0, 1):
            measurements[f"fock_edge_0_bath_{anchor}_{site}"] = np.array([0.0, 0.1 * scale])
            measurements[f"phys_dim_bath_{anchor}_{site}"] = np.array([2.0, 3.0])
    return measurements


def test_collect_fock_inputs_records_edges_and_dimensions_with_missing_data() -> None:
    measurements = _three_chain_measurements()
    del measurements["fock_edge_0_bath_D2_1"]
    del measurements["phys_dim_bath_D2_1"]

    inputs = _collect_fock_inputs(measurements, ("D1", "D2", "missing"), fock_edge_offset=0)

    assert list(inputs) == ["D1", "D2"]
    t_d1_sites, t_d1_matrices = inputs["D1"]
    np.testing.assert_array_equal(t_d1_sites, [0, 1])
    np.testing.assert_allclose(t_d1_matrices[0], [[0.0, 0.1], [1.0, 2.0]])
    np.testing.assert_allclose(t_d1_matrices[1][:, 0], [FOCK_EDGE_FLOOR, 0.1], atol=0)
    np.testing.assert_array_equal(t_d1_matrices[2], [[2, 2], [3, 3]])

    t_d2_sites, t_d2_matrices = inputs["D2"]
    np.testing.assert_array_equal(t_d2_sites, [0, 1])
    assert all(matrix.shape == (2, 2) for matrix in t_d2_matrices)
    assert np.isnan(t_d2_matrices[1][:, 1]).all()
    assert np.isnan(t_d2_matrices[2][:, 1]).all()


def test_fock_metric_figure_has_one_panel_per_chain_and_timeslice_lines() -> None:
    chain_specs = (("D1", "Site index"), ("D2", "Site index"), ("D1_D2", "Site index"))
    inputs = _collect_fock_inputs(_three_chain_measurements(), ("D1", "D2", "D1_D2"), fock_edge_offset=0)
    fig = _build_fock_metric_figure(
        np.array([0.0, 1.0]), plot_inputs=inputs, metric_key="fock_edge", panel_specs=(chain_specs[:2], chain_specs[2:]), shared_colorbar=True, fock_edge_offset=0
    )

    try:
        assert len(fig.axes) == 5
        assert not fig.axes[3].get_visible()
        plot_axes = fig.axes[:3]
        assert [ax.get_title() for ax in plot_axes] == [literal_label(anchor) for anchor in ("D1", "D2", "D1_D2")]
        assert fig._supxlabel.get_text() == "Site index"
        assert fig._supylabel.get_text() == "Fock Edge Occupation (0 Below Top)"
        assert all(ax.get_xlabel() == ax.get_ylabel() == "" for ax in plot_axes)
        assert all(ax.get_shared_x_axes().joined(ax, plot_axes[0]) for ax in plot_axes)
        assert all(ax.get_shared_y_axes().joined(ax, plot_axes[0]) for ax in plot_axes)
        assert all(ax.get_yscale() == "log" for ax in plot_axes)
        assert all(len(ax.lines) == 2 for ax in plot_axes)
        np.testing.assert_array_equal(plot_axes[0].lines[0].get_xdata(), [0, 1])
    finally:
        _, plt, _ = load_matplotlib()
        plt.close(fig)


@pytest.mark.parametrize("dimensions", [(1, 1), (4, 4), (2, 3), (1, 40)])
def test_fock_dimension_ticks_are_integers_even_for_constant_dimensions(dimensions) -> None:
    inputs = _collect_fock_inputs({"fock_occ_bath_D1_0": np.array([0.0, 0.1]), "phys_dim_bath_D1_0": np.array(dimensions)}, ("D1",), fock_edge_offset=0)
    fig = _build_fock_metric_figure(np.array([0.0, 1.0]), plot_inputs=inputs, metric_key="fock_dim", panel_specs=((("D1", "Site index"),),), fock_edge_offset=0)
    try:
        ticks = fig.axes[0].get_yticks()
        assert ticks.size > 0
        np.testing.assert_array_equal(ticks, np.rint(ticks))
    finally:
        _, plt, _ = load_matplotlib()
        plt.close(fig)


def test_single_fock_occ_timeslice_uses_red() -> None:
    inputs = _collect_fock_inputs({"fock_occ_bath_D1_0": np.array([0.25]), "fock_edge_0_bath_D1_0": np.array([0.1]), "phys_dim_bath_D1_0": np.array([2])}, ("D1",), fock_edge_offset=0)
    fig = _build_fock_metric_figure(np.array([2.0]), plot_inputs=inputs, metric_key="fock_occ", panel_specs=((("D1", "Site index"),),), fock_edge_offset=0)

    try:
        _, _, mcolors = load_matplotlib()
        assert len(fig.axes[0].lines) == 1
        np.testing.assert_allclose(fig.axes[0].lines[0].get_color(), rainbow_cmap(mcolors)(1.0))
    finally:
        _, plt, _ = load_matplotlib()
        plt.close(fig)


def test_plot_fock_metrics_requires_occupation_data(tmp_path: Path) -> None:
    outputs = (("fock_occ_png", "fock_occ.png", "fock_occ"),)
    specs = ((("D1", "Site index"),),)
    assert plot_fock_metrics(np.array([0.0, 1.0]), {"fock_edge_0_bath_D1_0": np.array([0.0, 1.0])}, tmp_path, panel_specs=specs, output_specs=outputs) == {}
    assert not (tmp_path / "fock_occ.png").exists()

    paths = plot_fock_metrics(np.array([0.0, 1.0]), _three_chain_measurements(), tmp_path, panel_specs=specs, output_specs=outputs)
    assert paths["fock_occ_png"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
