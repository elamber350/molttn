from itertools import combinations
from pathlib import Path

import numpy as np

from chain_mapping.shared.constants import HARTREE_TO_EV
from plot_style import literal_label, load_matplotlib, make_colorbar_mapping, panel_figsize, plot_colored_series, save_figure, set_bilinear_site_axis, time_colorbar

from ...bath_chains.layout import bath_site, is_router_site, parse_bath_site
from ...bath_chains.observables import parse_fock_occ_label
from ...bath_chains.plotting import plot_fock_metrics
from ..results import load_aie_measurements, load_aie_schmidt
from ..system import ElectronicSystem
from .density_matrix import plot_coherences, plot_populations
from .pulses import plot_driving_pulse
from .spectrum import plot_spectrum_and_dcf

SCHMIDT_COEFFS_SQ_FLOOR = 1e-13
SPECTRUM_HALF_RANGE_EV = 2.5
FOCK_OUTPUTS = (("fock_occ_png", "fock_occ.png", "fock_occ"), ("fock_edge_png", "fock_edge.png", "fock_edge"), ("fock_dim_png", "fock_dim.png", "fock_dim"))


def _scaled_smallest_schmidt_coeffs_sq(series: np.ndarray) -> np.ndarray:
    """Bond dimension times the smallest retained squared Schmidt coefficient at each time."""
    series = np.asarray(series, dtype=float)
    return series.shape[1] * series[:, -1] ** 2


def _rows(labels: tuple[str, ...]) -> list[tuple[str, ...]]:
    return [labels[i : i + 3] for i in range(0, len(labels), 3)]


def _plot_schmidt(h5_path: Path, run_dir: Path, anchors: tuple[str, ...]) -> dict[str, Path]:
    times, spectra, parent_by_site = load_aie_schmidt(h5_path)
    if not times.size or not spectra:
        return {}

    _, plt, _ = load_matplotlib()
    paths = {}
    bath_sites = {site: parsed for site in spectra if (parsed := parse_bath_site(site)) is not None}
    if bath_sites:
        max_site = max(idx for _, idx in bath_sites.values())
        rows = _rows(anchors)
        fig, axes = plt.subplots(len(rows), len(rows[0]), figsize=panel_figsize(len(rows), len(rows[0])), sharex=True, sharey=True, squeeze=False, layout="constrained")
        fig.supxlabel("Site index")
        fig.supylabel(r"$\chi\sigma_{\min}^2$")
        mappable = make_colorbar_mapping(times)
        for ax in axes.flat[len(anchors) :]:
            ax.set_visible(False)
        for ax, anchor in zip(axes.flat, anchors):
            ax.set(title=literal_label(anchor), yscale="log", ylim=(SCHMIDT_COEFFS_SQ_FLOOR, 1.1))
            idxs = sorted(idx for site_anchor, idx in bath_sites.values() if site_anchor == anchor)
            if idxs:
                schmidt_coeffs_sq = np.column_stack([_scaled_smallest_schmidt_coeffs_sq(spectra[bath_site(anchor, idx)]) for idx in idxs])
                schmidt_coeffs_sq = np.where(np.isfinite(schmidt_coeffs_sq) & (schmidt_coeffs_sq > SCHMIDT_COEFFS_SQ_FLOOR), schmidt_coeffs_sq, SCHMIDT_COEFFS_SQ_FLOOR)
                plot_colored_series(ax, np.asarray(idxs), schmidt_coeffs_sq, mappable=mappable)
            set_bilinear_site_axis(ax, max_site, split_site=9, split_fraction=0.4, early_ticks=(0, 5), tail_tick_count=4)
            ax.grid(True)
        time_colorbar(fig, mappable, ax=axes.ravel().tolist(), label="Time (a.u.)")
        paths["schmidt_png"] = run_dir / "schmidt.png"
        save_figure(fig, paths["schmidt_png"])

    routers = sorted(site for site in spectra if is_router_site(site))
    if routers:
        fig, axes = plt.subplots(
            (len(routers) + 2) // 3, min(3, len(routers)), figsize=panel_figsize((len(routers) + 2) // 3, min(3, len(routers))),
            sharex=True, sharey=True, squeeze=False, layout="constrained",
        )
        fig.supxlabel("Time (a.u.)")
        fig.supylabel(r"$\chi\sigma_{\min}^2$")
        for ax, site in zip(axes.flat, routers):
            schmidt_coeffs_sq = _scaled_smallest_schmidt_coeffs_sq(spectra[site])
            schmidt_coeffs_sq = np.where(np.isfinite(schmidt_coeffs_sq) & (schmidt_coeffs_sq > 1e-12), schmidt_coeffs_sq, 1e-12)
            ax.plot(times, schmidt_coeffs_sq, color="black")
            bond_label = f"({parent_by_site[site]}, {site})" if site in parent_by_site else site
            ax.set(title=literal_label(bond_label), yscale="log", ylim=(1e-12, 1.1))
            ax.grid(True)
        for ax in tuple(axes.flat)[len(routers) :]:
            ax.set_visible(False)
        paths["router_schmidt_png"] = run_dir / "router_schmidt.png"
        save_figure(fig, paths["router_schmidt_png"])
    return paths


def _plot_s0_leak(run_dir: Path, times: np.ndarray, measurements: dict[str, np.ndarray], anchors: tuple[str, ...]) -> dict[str, Path]:
    """One panel per chain-site depth: p(n > 0 | S0) vs time for each chain (exact value 0)."""
    depths = sorted({parsed[1] for label in measurements if label.startswith("s0_leak_") and (parsed := parse_bath_site(label.removeprefix("s0_leak_"))) is not None})
    s0 = np.real(np.asarray(measurements.get("S0", np.zeros(1))))
    if not depths or np.nanmax(s0) < 1e-8:
        return {}
    _, plt, _ = load_matplotlib()
    fig, axes = plt.subplots(
        (len(depths) + 2) // 3, min(3, len(depths)), figsize=panel_figsize((len(depths) + 2) // 3, min(3, len(depths))), sharex=True, sharey=True, squeeze=False, layout="constrained"
    )
    fig.supxlabel("Time (a.u.)")
    fig.supylabel(r"$p(n > 0\,|\,S_0)$")
    for ax, depth in zip(axes.flat, depths):
        for anchor in anchors:
            if (label := f"s0_leak_{bath_site(anchor, depth)}") in measurements:
                ax.plot(times, np.maximum(np.real(measurements[label]) / s0, SCHMIDT_COEFFS_SQ_FLOOR), label=anchor.replace("_", " "))
        ax.set(title=f"Site {depth}", yscale="log")
        ax.grid(True)
    for ax in axes.flat[len(depths) :]:
        ax.set_visible(False)
    axes[0, 0].legend()
    path = run_dir / "s0_leak.png"
    save_figure(fig, path)
    return {"s0_leak_png": path}


def plot_aie_run(h5_path: str | Path, system: ElectronicSystem, *, output_dir: str | Path | None = None) -> dict[str, Path]:
    """Plot energy and norm, the spectrum, electronic populations and coherences, bath occupations, Fock diagnostics, and Schmidt data."""
    h5_path = Path(h5_path).expanduser().resolve()
    run_dir = h5_path.parent if output_dir is None else Path(output_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    times, measurements, metadata = load_aie_measurements(h5_path)
    paths: dict[str, Path] = {}

    if {"energy", "norm"} <= measurements.keys():
        _, plt, _ = load_matplotlib()
        for label, ylabel in (("energy", "Energy (eV)"), ("norm", "Norm")):
            fig, ax = plt.subplots(figsize=panel_figsize(), layout="constrained")
            vals = np.real(measurements[label])
            if label == "energy":
                excited_pop = sum(np.real(measurements[state]) for state in system.states)
                vals = vals + float(metadata["energy_ref"]) * excited_pop
            ax.plot(times, vals * HARTREE_TO_EV if label == "energy" else vals)
            ax.set(xlabel="Time (a.u.)", ylabel=ylabel)
            paths[f"{label}_png"] = run_dir / f"{label}.png"
            save_figure(fig, paths[f"{label}_png"])

    if "dcf" in measurements and not metadata.get("driving_enabled", False):
        spectrum_path = run_dir / "spectrum.png"
        state_dcfs = {state: measurements[f"dcf_{state}"] for state in system.states if f"dcf_{state}" in measurements}
        plot_spectrum_and_dcf(
            times, measurements["dcf"], spectrum_path, half_range=SPECTRUM_HALF_RANGE_EV / HARTREE_TO_EV, state_resolved_dcfs=state_dcfs,
            energy_ref=float(metadata["energy_ref"]), energy_conversion_factor=HARTREE_TO_EV, energy_unit="eV",
        )
        paths["spectrum_png"] = spectrum_path

    if {"pulse", "pulse_envelope"} <= measurements.keys():
        pulse_path = run_dir / "driving_pulse.png"
        plot_driving_pulse(times, measurements["pulse"], measurements["pulse_envelope"], pulse_path)
        paths["driving_pulse_png"] = pulse_path

    labels = system.population_labels[1:]
    pop_path = run_dir / "populations.png"
    if plot_populations(times, measurements, pop_path, labels=labels, denominator_labels=labels, ylabel="State pop. (norm.)"):
        paths["populations_png"] = pop_path
    labels = system.population_labels
    coh_specs = list(combinations(labels, 2))
    coh_columns = [coh_specs[column::3] for column in range(min(3, len(coh_specs)))]
    coh_path = run_dir / "coherences.png"
    if plot_coherences(times, measurements, coh_path, columns=coh_columns):
        paths["coherences_png"] = coh_path

    found = {parsed[0] for label in measurements if (site := parse_fock_occ_label(label)) is not None and (parsed := parse_bath_site(site)) is not None}
    anchors = tuple(sorted(found, key=lambda anchor: (system.coords.index(anchor) if anchor in system.coords else len(system.coords), anchor)))
    if anchors:
        paths.update(
            plot_fock_metrics(
                times,
                measurements,
                run_dir,
                panel_specs=[tuple((anchor, "Site index") for anchor in row) for row in _rows(anchors)],
                output_specs=FOCK_OUTPUTS,
                shared_colorbar=True,
                bilinear_site_axis=True,
                grid=True,
            )
        )
    paths.update(_plot_schmidt(h5_path, run_dir, anchors))
    paths.update(_plot_s0_leak(run_dir, times, measurements, anchors))
    return paths
