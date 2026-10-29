from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")

from molecular_systems.lvc.molecules import METHYLENE_BLUE, PORPHIN
from molecular_systems.lvc.plotting import aie_run as plotting
from molecular_systems.lvc.plotting import density_matrix
from molecular_systems.lvc.plotting.density_matrix import _normalize_coh, _normalize_pop, plot_coherences, plot_populations
from plot_style import load_matplotlib


@pytest.fixture
def methylene_blue_coh_columns():
    return [
        [
            ("S0", "D1"),
            ("S0", "D2"),
            ("D1", "D2"),
        ]
    ]


def test_pop_normalization_leaves_zero_denominator_gaps() -> None:
    normalized = _normalize_pop(np.array([1.0, 2.0, 3.0]), np.array([0.0, 4.0, 1e-15]))

    assert np.isnan(normalized[0])
    assert normalized[1] == pytest.approx(0.5)
    assert np.isnan(normalized[2])


def test_pop_figure_uses_key_legend_and_requested_equation_and_style(tmp_path, monkeypatch) -> None:
    captured = []
    monkeypatch.setattr(density_matrix, "save_figure", lambda fig, path: captured.append(fig))
    assert plot_populations(
        np.array([0.0, 1.0]),
        {"D1": np.array([0.0, 1.0]), "D2": np.array([0.0, 3.0])},
        tmp_path / "populations.png",
        labels=("D2",),
        denominator_labels=("D1", "D2"),
        ylabel=r"$\rho_{22}/(\rho_{11}+\rho_{22})$",
    )
    fig = captured[0]

    try:
        assert tuple(fig.get_size_inches()) == pytest.approx((7.5, 5.0))
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        assert ax.get_xlabel() == "Time (a.u.)"
        assert ax.get_ylabel() == r"$\rho_{22}/(\rho_{11}+\rho_{22})$"
        assert ax.xaxis.label.get_fontsize() == pytest.approx(16.0)
        assert ax.yaxis.label.get_fontsize() == pytest.approx(16.0)
        assert ax.yaxis.get_major_formatter().get_useMathText() is True
        assert ax.yaxis.label.get_fontproperties().get_name() == "cmr10"
        assert ax.get_ylim() == pytest.approx((-0.02, 1.02))
        line = ax.get_lines()[0]
        assert line.get_color() == matplotlib.rcParams["axes.prop_cycle"].by_key()["color"][0]
        assert line.get_label() == "D2"
        assert [text.get_text() for text in ax.get_legend().get_texts()] == ["D2"]
        assert np.isnan(line.get_ydata()[0])
        assert line.get_ydata()[1] == pytest.approx(0.75)
    finally:
        _, plt, _ = load_matplotlib()
        plt.close(fig)


def test_coh_normalization_preserves_measured_imaginary_sign_and_gaps() -> None:
    normalized = _normalize_coh(np.array([1.0 + 2.0j, 3.0 + 4.0j]), np.array([1.0, 0.0]), np.array([4.0, 1.0]))

    assert normalized[0] == pytest.approx(0.5 + 1.0j)
    assert normalized[0].imag > 0.0
    assert np.isnan(normalized[1].real)
    assert np.isnan(normalized[1].imag)


def test_methylene_blue_coh_figure_has_three_rows_and_one_legend(methylene_blue_coh_columns, tmp_path, monkeypatch) -> None:
    captured = []
    monkeypatch.setattr(density_matrix, "save_figure", lambda fig, path: captured.append(fig))
    assert plot_coherences(
        np.array([0.0, 1.0]),
        {
            "S0": np.array([1.0, 0.0]),
            "D1": np.array([1.0, 1.0]),
            "D2": np.array([4.0, 1.0]),
            "S0D1": np.array([1.0 + 2.0j, 3.0 + 4.0j]),
            "S0D2": np.array([2.0 + 4.0j, 6.0 + 8.0j]),
            "D1D2": np.array([2.0 + 4.0j, 6.0 + 8.0j]),
        },
        tmp_path / "coherences.png",
        columns=methylene_blue_coh_columns,
    )
    fig = captured[0]

    try:
        assert tuple(fig.get_size_inches()) == pytest.approx((7.5, 15.0))
        assert len(fig.axes) == 3
        expected_ylabels = ["S0D1", "S0D2", "D1D2"]
        for idx, (ax, expected_ylabel) in enumerate(zip(fig.axes, expected_ylabels, strict=True)):
            assert ax.get_title() == expected_ylabel
            assert ax.get_ylabel() == ax.get_xlabel() == ""
            assert ax.get_shared_x_axes().joined(ax, fig.axes[0])
            assert ax.get_shared_y_axes().joined(ax, fig.axes[0])
            assert [line.get_color() for line in ax.get_lines()] == ["blue", "red", "black"]
            assert [line.get_label() for line in ax.get_lines()] == ["Re", "Im", "Abs"]
            assert ax.yaxis.label.get_fontsize() == pytest.approx(16.0)
            assert (ax.get_legend() is not None) is (idx == 0)
        assert fig._supxlabel.get_text() == "Time (a.u.)"
        assert fig._supylabel.get_text() == "Normalized coherence"
        assert fig._supxlabel.get_fontsize() == pytest.approx(16.0)
        assert fig.axes[0].get_lines()[1].get_ydata()[0] == pytest.approx(2.0)
        assert np.isnan(fig.axes[0].get_lines()[0].get_ydata()[1])
    finally:
        _, plt, _ = load_matplotlib()
        plt.close(fig)


@pytest.mark.parametrize("system, column_lengths", [(METHYLENE_BLUE, [1, 1, 1]), (PORPHIN, [4, 3, 3])])
def test_run_coherence_panels_wrap_after_three_columns(system, column_lengths, tmp_path, monkeypatch) -> None:
    captured = []
    monkeypatch.setattr(plotting, "load_aie_measurements", lambda path: (np.array([0.0]), {}, {}))
    monkeypatch.setattr(plotting, "plot_coherences", lambda *args, **kwargs: captured.append(kwargs["columns"]))
    monkeypatch.setattr(plotting, "_plot_schmidt", lambda *args: {})
    monkeypatch.setattr(plotting, "_plot_s0_leak", lambda *args: {})

    plotting.plot_aie_run(tmp_path / "run.h5", system)

    columns = captured[0]
    assert [len(column) for column in columns] == column_lengths
    labels = system.population_labels
    assert [pair for row in range(max(map(len, columns))) for column in columns if row < len(column) for pair in [column[row]]] == [
        (left, right) for i, left in enumerate(labels) for right in labels[i + 1 :]
    ]


def test_pop_and_coh_writers_skip_missing_data_and_write_pngs(tmp_path: Path, methylene_blue_coh_columns) -> None:
    missing_pop_path = tmp_path / "missing_populations.png"
    missing_coh_path = tmp_path / "missing_coherences.png"
    pop_specs = dict(labels=("D1", "D2"), denominator_labels=("D1", "D2"), ylabel="fraction")
    assert plot_populations(np.array([0.0]), {"D1": np.array([1.0])}, missing_pop_path, **pop_specs) is False
    assert plot_coherences(np.array([0.0]), {"S0": np.array([1.0])}, missing_coh_path, columns=methylene_blue_coh_columns) is False
    assert not missing_pop_path.exists()
    assert not missing_coh_path.exists()

    pops_path = tmp_path / "populations.png"
    cohs_path = tmp_path / "coherences.png"
    measurements = {
        "S0": np.array([1.0, 1.0]),
        "D1": np.array([1.0, 1.0]),
        "D2": np.array([4.0, 1.0]),
        "S0D1": np.array([1.0 + 2.0j, 3.0 + 4.0j]),
        "S0D2": np.array([2.0 + 4.0j, 6.0 + 8.0j]),
        "D1D2": np.array([2.0 + 4.0j, 6.0 + 8.0j]),
    }
    assert plot_coherences(np.array([0.0, 1.0]), {key: vals for key, vals in measurements.items() if key != "D1D2"}, missing_coh_path, columns=methylene_blue_coh_columns) is False
    assert not missing_coh_path.exists()
    assert plot_populations(np.array([0.0, 1.0]), measurements, pops_path, **pop_specs)
    assert plot_coherences(np.array([0.0, 1.0]), measurements, cohs_path, columns=methylene_blue_coh_columns)
    assert pops_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert cohs_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_wrapped_coherences_hide_unused_panels(monkeypatch, tmp_path):
    figures = []
    monkeypatch.setattr(density_matrix, "save_figure", lambda fig, path: figures.append(fig))
    specs = [("pop", f"state{i}") for i in range(10)]
    measurements = {key: np.ones(2) for left, right in specs for key in (left, right, left + right)}
    assert plot_coherences(
        np.arange(2), measurements, tmp_path / "coherences.png",
        columns=[specs[column::3] for column in range(3)],
    )
    fig = figures[0]
    try:
        assert fig.axes[0].get_subplotspec().get_gridspec().get_geometry() == (4, 3)
        assert [ax.get_title() for ax in fig.axes if ax.get_visible()] == [f"popstate{i}" for i in range(10)]
        assert sum(not ax.get_visible() for ax in fig.axes) == 2
    finally:
        _, plt, _ = load_matplotlib()
        plt.close(fig)
