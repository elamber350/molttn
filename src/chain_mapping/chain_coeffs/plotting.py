import numpy as np

from plot_style import load_matplotlib, panel_figsize, save_figure

from ..shared.constants import HARTREE_TO_CM1
from ..spectral_densities.core import SD
from .coefficients import Bath


def _plot_signed_abs_markers(ax, x_vals, y_vals, color, label) -> None:
    """Plot abs(y) but indicate sign on the plot with +/- markers"""
    x = np.asarray(x_vals)
    y = np.asarray(y_vals)
    abs_y = np.abs(y)
    gezero = y >= 0
    ltzero = y < 0
    if np.any(gezero):
        ax.plot(x[gezero], abs_y[gezero], marker="+", linestyle="none", color=color, label=f"{label} $> 0$")
    if np.any(ltzero):
        ax.plot(x[ltzero], abs_y[ltzero], marker="_", linestyle="none", color=color, label="_nolegend_")


def _node_axis_positions(node_idxs: np.ndarray, max_node_idx: int) -> np.ndarray:
    """Linearly interpolate node indices onto [0,1]. Up to 20 nodes, the positions are evenly spaced. Beyond 20 nodes, the first 20 nodes take up the first 60% of the x axis."""
    if max_node_idx <= 20:
        return node_idxs / max_node_idx if max_node_idx else np.zeros_like(node_idxs, dtype=float)
    return np.interp(node_idxs, [0, 20, max_node_idx], [0.0, 0.6, 1.0])


def plot_chain_params(bath: Bath, *, coords, freqs, therm_sds, output_path="chain_params.png") -> None:
    """Writes plots of site energies, nearest-neighbor and long-range coupling profs of every chain in 'bath'.

    Energies and couplings are shifted by the band center Omega and quarter bandwidth K of each anchor's active thermal frequencies, the asymptotes of a flat band.
    Supply the coordinates, thermal frequencies and windowed SD matrix used for mapping.
    """
    chains = bath.chains
    if not chains:
        return
    matplotlib, plt, _ = load_matplotlib()
    cmap = plt.get_cmap("tab20")
    colors = {coord: cmap(i % cmap.N) for i, coord in enumerate(coords)}
    max_node_idx = max(len(chain.ose_prof) for chain in chains) - 1

    shifts = {}
    for chain in chains:
        i = coords.index(chain.anchor)
        sd = SD(freqs, therm_sds[i, i], temp_K=chain.temp_K)
        shifts[chain.anchor] = (sd.band_center_cm1(), sd.quarter_bandwidth_cm1())

    def normalized_node_idxs(vals):
        return _node_axis_positions(np.arange(len(vals)), max_node_idx)

    fig, axes = plt.subplots(3, 1, figsize=panel_figsize(3, 1), layout="constrained")
    panels = (
        (axes[0], "$\\vert$On-site Energies (e $-$ $\\Omega$)$\\vert$", "$\\vert$Energy $-$ $\\Omega\\vert$ (cm$^{-1}$)", 0),
        (axes[1], "$\\vert$Root/Nearest Neighbor Couplings (t $-$ K)$\\vert$", "$\\vert$Coupling $-$ K$\\vert$ (cm$^{-1}$)", 1),
    )
    for ax, title, ylabel, which in panels:
        for chain in chains:
            vals = np.asarray(chain.ose_prof if which == 0 else chain.nnc_prof) * HARTREE_TO_CM1 - shifts[chain.anchor][which]
            _plot_signed_abs_markers(ax, normalized_node_idxs(vals), vals, colors[chain.anchor], chain.anchor)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
    lrc_plot_bundle = [(chain, lrc_coord, np.asarray(lrc_prof) * HARTREE_TO_CM1) for chain in chains for lrc_coord, lrc_prof in zip(chain.lrc_coords, chain.lrc_profs, strict=True)]
    styles = ("+", "x", "1", "2", "3", "4", ".", "o", "s", "^")
    for chain, lrc_coord, lrc_prof_cm1 in lrc_plot_bundle:
        marker = styles[coords.index(lrc_coord) % len(styles)]
        axes[2].plot(
            normalized_node_idxs(lrc_prof_cm1), np.abs(lrc_prof_cm1), marker=marker, linestyle="none", color=colors[chain.anchor], label=f"{chain.anchor} $\\to$ {lrc_coord}"
        )
    axes[2].set_title("$\\vert$Long Range Couplings$\\vert$")
    axes[2].set_ylabel("$\\vert$Coupling$\\vert$ (cm$^{-1}$)")

    tick_idxs = np.linspace(0, max_node_idx, min(8, max_node_idx + 1), dtype=int)
    if max_node_idx > 20:
        tick_idxs = np.unique(np.append(tick_idxs, 20))
    for ax in axes:
        ax.set_xlabel("Node index")
        ax.grid(True)
        ax.set_yscale("log")
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks(_node_axis_positions(tick_idxs, max_node_idx))
        ax.set_xticklabels([str(idx) for idx in tick_idxs])
    axes[0].legend(ncols=2)
    if lrc_plot_bundle:
        axes[2].legend(ncols=2)
    save_figure(fig, output_path)
