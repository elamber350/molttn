from __future__ import annotations

import inspect

from treetn.networks.effective_hams import _apply_bond_effective_ham, _apply_site_effective_ham


def test_production_effective_actions_do_not_materialize_local_operators() -> None:
    site_source = inspect.getsource(_apply_site_effective_ham)
    bond_source = inspect.getsource(_apply_bond_effective_ham)

    assert "heff_tensor" not in site_source
    assert "np.tensordot" not in site_source
    assert "superop" not in bond_source
    assert "np.tensordot" not in bond_source
