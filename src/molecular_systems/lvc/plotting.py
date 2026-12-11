from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

import numpy as np

from chain_mapping.shared.constants import HARTREE_TO_EV
from plot_style import literal_label, load_matplotlib, make_colorbar_mapping, panel_figsize, plot_colored_series, plot_complex, save_figure, set_bilinear_site_axis, time_colorbar

from ..bath_chains.branch import bath_site, parse_bath_site
from ..bath_chains.obb import backbone_site
from ..bath_chains.operators import parse_fock_occ_label
from ..bath_chains.plotting import plot_fock_metrics
from .network import is_router_site
from .results import load_aie_measurements, load_aie_schmidt
from .system import ElectronicSystem

N_SPECTRUM_POINTS = 5000
NORMALIZATION_FLOOR = 1e-14
SCHMIDT_COEFFS_SQ_FLOOR = 1e-13
SPECTRUM_HALF_RANGE_EV = 2.5
FOCK_OUTPUTS = (("fock_occ_png", "fock_occ.png", "fock_occ"), ("fock_edge_png", "fock_edge.png", "fock_edge"), ("fock_dim_png", "fock_dim.png", "fock_dim"))


def compute_continuous_ft(times: np.ndarray, signal: np.ndarray, energies: np.ndarray) -> np.ndarray:
    """Compute continuous FT via trapezoidal rule. Supports uneven timesteps. O(N^2) complexity.

    Args:
        times: Times at which signal is sampled.
        signal: Complex signal(s) at sampled times. Expected shape: (n_signals, len(times)).
        energies: Energy grid over which FT is desired.

    Returns:
        Complex transform(s). Shape: (n_signals, len(energies))
    """
    times = np.asarray(times, dtype=float)
    signal = np.asarray(signal, dtype=np.complex128)
    energies = np.asarray(energies, dtype=float)
    spectrum = np.zeros((*signal.shape[:-1], energies.size), dtype=np.complex128)

    half_gaps = np.diff(times) / 2
    quadrature_weights = np.zeros_like(times)
    quadrature_weights[:-1] += half_gaps
    quadrature_weights[1:] += half_gaps

    # Batch energies while limiting the phase/kernel arrays to a few MiB.
    batch_size = max(1, 262_144 // max(times.size, 1))
    for start in range(0, energies.size, batch_size):
        stop = start + batch_size
        spectrum[..., start:stop] = np.einsum("ij,...j->...i", np.exp(1j * energies[start:stop, None] * times), signal * quadrature_weights)
    return spectrum


def compute_spectrum(
    times: np.ndarray, dcf: np.ndarray, *, half_range: float, state_resolved_dcfs: dict[str, np.ndarray] | None = None, energy_ref: float = 0.0
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Compute a centered DCF spectrum and optional state-resolved spectra.

    Args:
        times: Time grid in atomic units.
        dcf: Complex DCF.
        half_range: Half-width of the energy grid around 'energy_ref' in atomic units.
        state_resolved_dcfs: Optional correlation functions keyed by model state name.
        energy_ref: Reference energy in atomic units used to center the spectrum.

    Returns:
        Energy grid in atomic units, real FT, and dict mapping state labels to Re FTs (empty if no states supplied).
    """
    energies = np.linspace(energy_ref - half_range, energy_ref + half_range, N_SPECTRUM_POINTS)
    state_resolved_dcfs = state_resolved_dcfs or {}
    dcfs = np.stack((np.asarray(dcf, dtype=np.complex128), *state_resolved_dcfs.values()))
    re_fts = compute_continuous_ft(times, dcfs, energies).real
    return energies, re_fts[0], {str(label): vals for label, vals in zip(state_resolved_dcfs, re_fts[1:], strict=True)}


def plot_spectrum_and_dcf(
    times: np.ndarray,
    dcf: np.ndarray,
    output_path: Path,
    *,
    half_range: float,
    state_resolved_dcfs: dict[str, np.ndarray] | None = None,
    energy_ref: float = 0.0,
    energy_conversion_factor: float | None = None,
    energy_unit: str | None = None,
    energy_lims: tuple[float | None, float | None] | None = None,
) -> None:
    """Compute and write a spectrum and correlation-function diagnostic figure.

    Args:
        times: Time grid in au.
        dcf: Complex DCF.
        output_path: Destination image path.
        half_range: Half-width of the energy grid around 'energy_ref' in au.
        state_resolved_dcfs: Optional dict mapping state name to DCF component.
        energy_ref: Reference energy in au (centers spectrum).
        energy_conversion_factor: Optional multiplier for displayed energies; None leaves them unchanged.
        energy_unit: Unit label for the energy axis.
        energy_lims: Optional lower and upper limits in 'energy_unit'.
    """
    energies, re_ft_dcf, state_resolved_re_ft_dcfs = compute_spectrum(times, dcf, half_range=half_range, state_resolved_dcfs=state_resolved_dcfs, energy_ref=energy_ref)
    _, plt, _ = load_matplotlib()
    abs_dcf = np.abs(dcf)
    factor = 1.0 if energy_conversion_factor is None else energy_conversion_factor
    display_energies = np.asarray(energies, dtype=float) * factor

    fig, (ax_spectrum, ax_dcf, ax_decay) = plt.subplots(1, 3, figsize=panel_figsize(1, 3), layout="constrained")

    ax_spectrum.plot(display_energies, re_ft_dcf, label="Total")
    if state_resolved_re_ft_dcfs:
        for label, vals in state_resolved_re_ft_dcfs.items():
            ax_spectrum.plot(display_energies, vals, label=label)
        ax_spectrum.legend(loc="best")
    ax_spectrum.set(xlabel="Energy" if energy_unit is None else f"Energy ({energy_unit})", ylabel="Re FT DCF")
    ax_spectrum.grid(True)
    ax_spectrum.set_xlim(display_energies[[0, -1]] if energy_lims is None else energy_lims)

    times = np.asarray(times, dtype=float)

    plot_complex(ax_dcf, times, dcf)
    ax_dcf.set(xlabel="Time (a.u.)", ylabel="DCF")
    ax_dcf.grid(True)
    ax_dcf.legend(loc="best")

    ax_decay.plot(times, abs_dcf / abs_dcf[0])
    ax_decay.set_yscale("log")
    ax_decay.set(xlabel="Time (a.u.)", ylabel="Abs DCF / Abs DCF(0)")
    ax_decay.grid(True)

    save_figure(fig, output_path)


def plot_driving_pulse(times: np.ndarray, pulse: np.ndarray, envelope: np.ndarray, output_path: Path) -> None:
    _, plt, _ = load_matplotlib()
    fig, ax = plt.subplots(figsize=panel_figsize(), layout="constrained")
    ax.plot(times, pulse, label="Field")
    ax.plot(times, envelope, label="Envelope")
    ax.set_xlabel("Time (a.u.)")
    ax.set_ylabel("Field (a.u.)")
    ax.legend()
    save_figure(fig, output_path)


def _masked_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide where the denominator exceeds the floor; NaN elsewhere."""
    fill = complex(np.nan, np.nan) if np.iscomplexobj(numerator) else np.nan
    normalized = np.full(numerator.shape, fill, dtype=numerator.dtype)
    np.divide(numerator, denominator, out=normalized, where=denominator > NORMALIZATION_FLOOR)
    return normalized


def _normalize_pop(pop_i: np.ndarray, total_pop: np.ndarray) -> np.ndarray:
    return _masked_divide(np.real(np.asarray(pop_i, dtype=np.complex128)), np.real(np.asarray(total_pop, dtype=np.complex128)))


def _normalize_coh(coh_ij: np.ndarray, pop_i: np.ndarray, pop_j: np.ndarray) -> np.ndarray:
    return _masked_divide(
        np.asarray(coh_ij, dtype=np.complex128), np.sqrt(np.maximum(np.real(np.asarray(pop_i, dtype=np.complex128)) * np.real(np.asarray(pop_j, dtype=np.complex128)), 0.0))
    )


def plot_populations(
    times: np.ndarray,
    measurements: dict[str, np.ndarray],
    output_path: str | Path,
    *,
    labels: Sequence[str],
    denominator_labels: Sequence[str],
    ylabel: str,
    title: str | None = None,
) -> bool:
    """Write normalized electronic populations when the required measurements exist."""
    required_labels = {*denominator_labels, *labels}
    if not all(label in measurements for label in required_labels):
        return False

    image_path = Path(output_path)
    _, plt, _ = load_matplotlib()
    times = np.asarray(times, dtype=np.float64)

    fig, ax = plt.subplots(figsize=panel_figsize(), layout="constrained")
    total_pop = sum(np.real(np.asarray(measurements[label], dtype=np.complex128)) for label in denominator_labels)
    for label in labels:
        vals = _normalize_pop(measurements[label], total_pop)
        ax.plot(times, vals, label=label)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    ax.legend(loc="upper right")

    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Time (a.u.)")
    ax.grid(True)
    save_figure(fig, image_path)
    return True


def plot_coherences(
    times: np.ndarray, measurements: dict[str, np.ndarray], output_path: str | Path, *, columns: Sequence[Sequence[tuple[str, str]]], column_titles: Sequence[str] = ()
) -> bool:
    """Write normalized coherences from population-key pairs, joining each pair for its measurement key."""
    if not all(label in measurements for pairs in columns for left, right in pairs for label in (left, right, left + right)):
        return False

    image_path = Path(output_path)
    _, plt, _ = load_matplotlib()
    times = np.asarray(times, dtype=np.float64)
    if not columns or not columns[0]:
        raise ValueError("coherence plot columns must be non-empty")

    n_rows = max(map(len, columns))
    fig, axes = plt.subplots(n_rows, len(columns), figsize=panel_figsize(n_rows, len(columns)), sharex=True, sharey=True, squeeze=False, layout="constrained")
    fig.supxlabel("Time (a.u.)")
    fig.supylabel("Normalized coherence")
    for column_idx, specs in enumerate(columns):
        for row_idx, (pop_i_label, pop_j_label) in enumerate(specs):
            coh_label = pop_i_label + pop_j_label
            coh = _normalize_coh(measurements[coh_label], measurements[pop_i_label], measurements[pop_j_label])
            ax = axes[row_idx, column_idx]
            plot_complex(ax, times, coh)
            ax.set_title(coh_label)
            ax.grid(True)
        if column_idx < len(column_titles):
            axes[0, column_idx].set_title(f"{column_titles[column_idx]}\n{axes[0, column_idx].get_title()}")
        for ax in axes[len(specs) :, column_idx]:
            ax.set_visible(False)
    axes[0, 0].legend(loc="upper right")
    save_figure(fig, image_path)
    return True


def _scaled_smallest_schmidt_coeffs_sq(series: np.ndarray) -> np.ndarray:
    """Bond dimension times the smallest retained squared Schmidt coefficient at each time."""
    series = np.asarray(series, dtype=float)
    return series.shape[1] * series[:, -1] ** 2


def _rows(labels: tuple[str, ...]) -> list[tuple[str, ...]]:
    return [labels[i : i + 3] for i in range(0, len(labels), 3)]


def _plot_chain_schmidt(plt, times: np.ndarray, spectrum_by_site: dict[str, np.ndarray], anchors: tuple[str, ...], path: Path, ylabel: str) -> None:
    """One panel per chain: bond dimension times the smallest squared Schmidt coefficient at each site, colored by time."""
    spectrum_by_index = {parse_bath_site(site): spectrum for site, spectrum in spectrum_by_site.items()}
    max_site = max(idx for _, idx in spectrum_by_index)
    rows = _rows(anchors)
    fig, axes = plt.subplots(len(rows), len(rows[0]), figsize=panel_figsize(len(rows), len(rows[0])), sharex=True, sharey=True, squeeze=False, layout="constrained")
    fig.supxlabel("Site index")
    fig.supylabel(ylabel)
    mappable = make_colorbar_mapping(times)
    for ax in axes.flat[len(anchors) :]:
        ax.set_visible(False)
    for ax, anchor in zip(axes.flat, anchors):
        ax.set(title=literal_label(anchor), yscale="log", ylim=(SCHMIDT_COEFFS_SQ_FLOOR, 1.1))
        idxs = sorted(idx for site_anchor, idx in spectrum_by_index if site_anchor == anchor)
        if idxs:
            schmidt_coeffs_sq = np.column_stack([_scaled_smallest_schmidt_coeffs_sq(spectrum_by_index[anchor, idx]) for idx in idxs])
            schmidt_coeffs_sq = np.where(np.isfinite(schmidt_coeffs_sq) & (schmidt_coeffs_sq > SCHMIDT_COEFFS_SQ_FLOOR), schmidt_coeffs_sq, SCHMIDT_COEFFS_SQ_FLOOR)
            plot_colored_series(ax, np.asarray(idxs), schmidt_coeffs_sq, mappable=mappable)
        set_bilinear_site_axis(ax, max_site, split_site=9, split_fraction=0.4, early_ticks=(0, 5), tail_tick_count=4)
        ax.grid(True)
    time_colorbar(fig, mappable, ax=axes.ravel().tolist(), label="Time (a.u.)")
    save_figure(fig, path)


def _plot_schmidt(h5_path: Path, run_dir: Path, anchors: tuple[str, ...]) -> dict[str, Path]:
    times, spectra, parent_by_site = load_aie_schmidt(h5_path)
    if not times.size or not spectra:
        return {}

    _, plt, _ = load_matplotlib()
    paths = {}
    # spectra[site] is the bond from site to its parent. An OBB-split site's parent is its backbone, whose own parent bond is the chain bond.
    bath_sites = [site for site in spectra if parse_bath_site(site) is not None]
    chain_spectra = {site: spectra.get(backbone_site(site), spectra[site]) for site in bath_sites}
    obb_spectra = {site: spectra[site] for site in bath_sites if backbone_site(site) in spectra}
    for key, name, spectrum_by_site, ylabel in (
        ("schmidt_png", "schmidt.png", chain_spectra, r"$\chi\sigma_{\min}^2$"),
        ("schmidt_obb_png", "schmidt_obb.png", obb_spectra, r"$\chi_{\mathrm{OBB}}\sigma_{\min}^2$"),
    ):
        if spectrum_by_site:
            paths[key] = run_dir / name
            _plot_chain_schmidt(plt, times, spectrum_by_site, anchors, paths[key], ylabel)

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
        paths["schmidt_router_png"] = run_dir / "schmidt_router.png"
        save_figure(fig, paths["schmidt_router_png"])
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


__all__ = [
    "compute_continuous_ft",
    "compute_spectrum",
    "plot_aie_run",
    "plot_coherences",
    "plot_driving_pulse",
    "plot_populations",
    "plot_spectrum_and_dcf",
]
