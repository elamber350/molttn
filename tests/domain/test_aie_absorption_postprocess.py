from __future__ import annotations

from dataclasses import replace

import numpy as np
from _system_helpers import methylene_blue_config

from molecular_systems.lvc.workflow import _apply_lab_frame_phase_to_dcfs


def test_config_defaults_to_mean_reference_energy() -> None:
    system, ttn_config = methylene_blue_config(energies=(1.25, 2.75))

    assert np.isclose(system.frame_energy, 2.0)
    assert np.isclose(replace(system, energies=(2.25, 2.75)).frame_energy, 2.5)
    assert methylene_blue_config(energies=(1.25, 2.75), energy_ref=0.0)[0].frame_energy == 0.0


def test_apply_lab_frame_phase_to_dcfs_only_updates_dcf_labels() -> None:
    times = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    dcf = np.array([1.0 + 0.0j, 1.0 + 0.0j, 1.0 + 0.0j], dtype=np.complex128)
    dcf_D1 = np.array([2.0 + 0.0j, 2.0 + 0.0j, 2.0 + 0.0j], dtype=np.complex128)
    d1 = np.array([0.25, 0.5, 0.75], dtype=np.float64)

    corrected_dcfs = _apply_lab_frame_phase_to_dcfs({"dcf": dcf, "dcf_D1": dcf_D1, "D1": d1}, times=times, energy_ref=0.5, labels=("dcf", "dcf_D1"))

    expected_phase = np.exp(-1j * 0.5 * times)
    assert np.allclose(corrected_dcfs["dcf"], expected_phase)
    assert np.allclose(corrected_dcfs["dcf_D1"], 2.0 * expected_phase)
    assert np.allclose(corrected_dcfs["D1"], d1)
