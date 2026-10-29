import numpy as np
import pytest

from treetn.networks._einsum import _aa_sandwich_labels, _awa_sandwich_labels, _labeled_einsum


def test_aa_sandwich_labels_allocate_two_virtual_labels_per_interface() -> None:
    virtual_labels_by_neighbor, phys_out_label, phys_in_label = _aa_sandwich_labels(("parent", "left", "right"))

    assert virtual_labels_by_neighbor == {"parent": (0, 1), "left": (2, 3), "right": (4, 5)}
    assert phys_out_label == 6
    assert phys_in_label == 7


def test_awa_sandwich_labels_allocate_three_virtual_labels_per_interface() -> None:
    virtual_labels_by_neighbor, phys_out_label, phys_in_label = _awa_sandwich_labels(("parent", "left", "right"))

    assert virtual_labels_by_neighbor == {"parent": (0, 1, 2), "left": (3, 4, 5), "right": (6, 7, 8)}
    assert phys_out_label == 9
    assert phys_in_label == 10


@pytest.mark.parametrize("optimize", [False, True])
def test_labeled_einsum_matches_numpy_explicit_label_form(optimize: bool) -> None:
    rng = np.random.default_rng(12)
    left = rng.normal(size=(2, 3, 4))
    right = rng.normal(size=(4, 3, 5))

    expected = np.einsum(left, [0, 1, 2], right, [2, 1, 3], [0, 3], optimize=True)
    actual = _labeled_einsum(((left, (0, 1, 2)), (right, (2, 1, 3))), output_labels=(0, 3), optimize=optimize)

    np.testing.assert_allclose(actual, expected)


def test_labeled_einsum_matches_numpy_implicit_output_form() -> None:
    rng = np.random.default_rng(13)
    tensor = rng.normal(size=(2, 3, 2))

    expected = np.einsum(tensor, [0, 1, 0], optimize=True)
    actual = _labeled_einsum(((tensor, (0, 1, 0)),))

    np.testing.assert_allclose(actual, expected)


def test_router_contraction_allows_pairwise_intermediates(monkeypatch) -> None:
    rng = np.random.default_rng(88)
    a = rng.normal(size=(2, 2, 2, 2, 2, 1))
    w = rng.normal(size=(2, 2, 2, 2, 2, 1, 1))
    envs = [rng.normal(size=(2, 2, 2)) for _ in range(4)]
    terms = ("adgjmp", "behknpq", "cfiloq", "def", "ghi", "jkl", "mno")
    arrays = (a, w, a, *envs)
    expected = np.einsum(",".join(terms) + "->abc", *arrays, optimize=False)
    original = np.einsum
    observed = []

    def capture(*args, **kwargs):
        observed.append(kwargs["optimize"])
        return original(*args, **kwargs)

    monkeypatch.setattr(np, "einsum", capture)
    operands = [(array, [ord(char) - ord("a") for char in term]) for array, term in zip(arrays, terms, strict=True)]
    actual = _labeled_einsum(operands, output_labels=(0, 1, 2))
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert len(observed) == 1
    path, _ = np.einsum_path(",".join(terms) + "->abc", *arrays, optimize=observed[0])
    assert len(path) == len(arrays)
    assert all(len(step) == 2 for step in path[1:])
