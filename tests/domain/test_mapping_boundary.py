import subprocess
import sys
from textwrap import dedent

import numpy as np
import pytest

from chain_mapping import BathConfig, SDMatrix, generate_bath, load_bath, save_bath


@pytest.mark.parametrize("blocks", [None, (), (("right",), ("left",))])
def test_generic_channels_map_and_roundtrip_in_input_order(tmp_path, blocks):
    freqs = np.array([0.001, 0.002, 0.004])
    sd_matrix = np.broadcast_to(np.array([[0.002, -0.0004], [-0.0004, 0.001]])[:, :, None], (2, 2, 3)).copy()
    sd_mat = SDMatrix(freqs, sd_matrix, ("right", "left"))
    bath = generate_bath(sd_mat, BathConfig(therm_freq_window_cm1_by_coord={}, n_coeffs=3, temp_K=0, gauge="symmetric"), correlation_blocks=blocks, output_dir=None)
    assert not hasattr(bath, "coords")
    assert bath.correlation_blocks == (blocks or (("right", "left"),))
    # At time zero the mapped couplings must reproduce the integrated covariance.
    actual = np.zeros((2, 2))
    for chain in bath.chains:
        coupling = np.zeros((2, len(chain.ose_prof)))
        coupling[sd_mat.coords.index(chain.anchor), 0] = chain.nnc_prof[0]
        for coord, lrc_prof in zip(chain.lrc_coords, chain.lrc_profs, strict=True):
            coupling[sd_mat.coords.index(coord)] = lrc_prof
        actual += coupling @ coupling.T
    expected = sd_matrix[:, :, 0] * (freqs[-1] - freqs[0]) / np.pi
    if blocks:
        expected[0, 1] = expected[1, 0] = 0
    np.testing.assert_allclose(actual, expected, atol=1e-20, rtol=1e-12)
    loaded = load_bath(save_bath(bath, tmp_path / "bath.h5"), temp_K=0)
    assert loaded.correlation_blocks == bath.correlation_blocks
    assert tuple(chain.sources for chain in loaded.chains) == tuple(chain.sources for chain in bath.chains)


@pytest.mark.parametrize("blocks", [(("left",),), (("left", "left"),), (("left", "unknown"),), ((), ("left", "right"))])
def test_mapping_rejects_invalid_partitions(blocks):
    sd_mat = SDMatrix([0.001, 0.002], np.broadcast_to(np.eye(2)[:, :, None], (2, 2, 2)), ("left", "right"))
    with pytest.raises(ValueError, match="must partition the coordinates"):
        generate_bath(sd_mat, BathConfig(therm_freq_window_cm1_by_coord={}, n_coeffs=1, temp_K=0), correlation_blocks=blocks, output_dir=None)


def test_mapping_runs_without_simulation_packages():
    subprocess.run([sys.executable, "-c", dedent("""
        import sys
        import tempfile
        from pathlib import Path
        import numpy as np
        from chain_mapping import BathConfig, SDMatrix, generate_bath, load_bath, save_bath

        sd_mat = SDMatrix([0.001, 0.002], np.broadcast_to(np.eye(2)[:, :, None], (2, 2, 2)), ("left", "right"))
        bath = generate_bath(sd_mat, BathConfig(therm_freq_window_cm1_by_coord={}, n_coeffs=2, temp_K=0), output_dir=None)
        with tempfile.TemporaryDirectory() as directory:
            loaded = load_bath(save_bath(bath, Path(directory) / "bath.h5"))
            assert tuple(chain.anchor for chain in loaded.chains) == ("left", "right")
        assert not {"molecular_systems", "treetn"} & set(sys.modules)
    """)], check=True)
