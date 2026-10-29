from pathlib import Path
from typing import Sequence

from .topology import Site, TreeTopology


def _normalized_labels(topology: TreeTopology, labels: dict[Site, str] | None) -> dict[Site, str]:
    """Use site identifiers for missing labels."""
    result = {site: site for site in topology.sites}
    if labels is not None:
        unknown = set(labels) - set(topology.sites)
        if unknown:
            raise ValueError(f"labels contains unknown sites: {sorted(unknown, key=str)!r}.")
        result.update({site: str(label) for site, label in labels.items()})
    return result


def compute_tree_layout(topology: TreeTopology) -> dict[Site, tuple[float, float]]:
    """Place leaves in child order and center each parent over its children."""
    depths: dict[Site, int] = {}
    x_positions: dict[Site, float] = {}
    leaf_order: list[Site] = []

    stack = [(topology.root, 0)]
    while stack:
        site, depth = stack.pop()
        depths[site] = depth
        children = topology.children_of(site)
        if children:
            stack.extend((child, depth + 1) for child in reversed(children))
        else:
            x_positions[site] = float(len(leaf_order))
            leaf_order.append(site)

    for site in reversed(depths):
        children = topology.children_of(site)
        if children:
            x_positions[site] = sum(x_positions[child] for child in children) / len(children)

    return {site: (x_positions[site], float(depth)) for site, depth in depths.items()}


def _resolve_figsize(topology: TreeTopology, positions: dict[Site, tuple[float, float]], figsize: Sequence[float] | None) -> tuple[float, float]:
    """Choose a figure size from tree depth and leaf count when unspecified."""
    if figsize is None:
        max_depth = max(depth for _, depth in positions.values())
        leaf_count = sum(not topology.children_of(site) for site in topology.sites)
        return (max(4.0, 1.8 * (max_depth + 1)), max(3.0, 1.5 * leaf_count))
    if len(figsize) != 2:
        raise ValueError("figsize must be a 2-item sequence of positive floats.")
    width, height = map(float, figsize)
    if width <= 0.0 or height <= 0.0:
        raise ValueError("figsize entries must be positive.")
    return (width, height)


def plot_tree(
    topology: TreeTopology, output_path: str | Path, *, labels: dict[Site, str] | None = None, title: str | None = None, dpi: int = 200, figsize: Sequence[float] | None = None
) -> Path:
    """Render a rooted tree to a left-to-right PNG."""
    if int(dpi) < 1:
        raise ValueError("dpi must be >= 1.")
    output_path = Path(output_path)
    if output_path.suffix.lower() != ".png":
        raise ValueError("Output path must end in '.png'.")

    positions = compute_tree_layout(topology)
    labels = _normalized_labels(topology, labels)
    figsize = _resolve_figsize(topology, positions, figsize)
    positions = {site: (y, x) for site, (x, y) in positions.items()}
    from matplotlib import rc_context, rcParamsDefault
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    # Diagram styling must not inherit data-plot defaults set earlier in the session.
    with rc_context(rc=rcParamsDefault):
        figure = Figure(figsize=figsize, facecolor="white")
        FigureCanvasAgg(figure)
        axis = figure.add_subplot(1, 1, 1)
        axis.set_axis_off()
        if title is not None:
            axis.set_title(str(title), fontsize=13, pad=18)

        for parent, child in topology.bonds():
            parent_x, parent_y = positions[parent]
            child_x, child_y = positions[child]
            axis.plot((parent_x, child_x), (parent_y, child_y), color="gray", linewidth=2.0, solid_capstyle="round", zorder=1)

        groups = (
            ([topology.root], "red"),
            ([site for site in topology.sites if site != topology.root and topology.children_of(site)], "blue"),
            ([site for site in topology.sites if site != topology.root and not topology.children_of(site)], "green"),
        )
        for sites, color in groups:
            if sites:
                axis.scatter([positions[site][0] for site in sites], [positions[site][1] for site in sites], s=900, c=color, edgecolors="white", linewidths=1.6, zorder=3)

        for site, (x, y) in positions.items():
            axis.text(
                x,
                y + 0.26,
                labels[site],
                ha="center",
                va="top",
                fontsize=9.5,
                color="black",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "none", "alpha": 0.96},
                zorder=4,
            )

        xs, ys = zip(*positions.values())
        axis.set_xlim(min(xs) - 0.45, max(xs) + 0.95)
        axis.set_ylim(max(ys) + 0.75, min(ys) - 0.75)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, format="png", dpi=int(dpi), bbox_inches="tight", pad_inches=0.2, facecolor=figure.get_facecolor(), transparent=False)
    return output_path
