import sys

import pytest

from treetn.networks import TreeTopology, compute_tree_layout


def test_layout_preserves_child_order_and_parent_centers_beyond_recursion_limit() -> None:
    chain = tuple(str(i) for i in range(sys.getrecursionlimit() + 10))
    sites = ("root", "leaf", "fork", "a", "b", *chain)
    topology = TreeTopology.from_bonds(
        sites=reversed(sites),
        bonds=(("root", chain[0]), ("root", "fork"), ("root", "leaf"), ("fork", "b"), ("fork", "a"), *zip(chain, chain[1:])),
        root="root",
        child_order_by_site={"root": ("leaf", "fork", chain[0]), "fork": ("a", "b")},
    )

    positions = compute_tree_layout(topology)

    assert tuple(positions) == sites
    assert positions["root"] == (1.5, 0.0)
    assert positions["fork"] == (1.5, 1.0)
    assert positions["leaf"] == (0.0, 1.0)
    assert positions["a"] == (1.0, 2.0)
    assert positions["b"] == (2.0, 2.0)
    assert all(positions[site] == (3.0, float(i + 1)) for i, site in enumerate(chain))


def test_tree_png_uses_own_defaults_and_restores_session_style(tmp_path, monkeypatch) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    from treetn.networks import plot_tree

    topology = TreeTopology.from_bonds(sites=("root", "bath_D1_0"), bonds=(("root", "bath_D1_0"),), root="root")
    captured = []
    original_savefig = Figure.savefig

    def capture(figure, *args, **kwargs):
        captured.append(figure)
        return original_savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    session_style = {"font.family": ["cmr10"], "font.size": 35, "mathtext.fontset": "cm", "figure.constrained_layout.use": True}
    with matplotlib.rc_context(session_style):
        output = plot_tree(topology, tmp_path / "tree.png", title="Tree_topology")
        assert all(matplotlib.rcParams[key] == value for key, value in session_style.items())

    assert output.is_file()
    figure = captured[0]
    axis = figure.axes[0]
    assert axis.title.get_text() == "Tree_topology"
    assert axis.title.get_fontsize() == 13
    assert [text.get_text() for text in axis.texts] == ["root", "bath_D1_0"]
    assert all(text.get_fontfamily() == matplotlib.rcParamsDefault["font.family"] for text in (axis.title, *axis.texts))
    assert all(text.get_fontsize() == 9.5 for text in axis.texts)
    assert figure.get_layout_engine() is None
