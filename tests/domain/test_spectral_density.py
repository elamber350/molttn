import numpy as np
import pytest

from chain_mapping import SD, SDMatrix, load_sd_mat, save_sd_mat
from chain_mapping.shared.constants import HARTREE_TO_CM1


@pytest.mark.parametrize(
    "freqs, vals, temp_K, center, quarter_width",
    [
        ([0, 100, 300, 500], [0, 1, 2, 0], 0.0, 200, 50),
        ([-500, -100, 0, 300, 700], [0, 1, 0, 2, 0], 300.0, 100, 100),
        ([0, 100, 300], [0, 0, 2], 0.0, 300, 0),
        ([0, 100], [0, 0], 0.0, 0, 0),
        ([], [], 0.0, 0, 0),
    ],
)
def test_sd_band_parameters_use_nonzero_support(freqs, vals, temp_K, center, quarter_width):
    sd = SD(np.asarray(freqs) / HARTREE_TO_CM1, vals, temp_K=temp_K)
    assert sd.band_center_cm1() == pytest.approx(center)
    assert sd.quarter_bandwidth_cm1() == pytest.approx(quarter_width)


def test_sd_matrix_constructs_from_arrays():
    matrix = SDMatrix(freqs=[0.001], vals=[[[1.0]]], coords=["a"])
    assert matrix.coords == ("a",)
    assert matrix.metadata == {}
    np.testing.assert_array_equal(matrix.freqs, [0.001])
    np.testing.assert_array_equal(matrix.vals, [[[1.0]]])
    with pytest.raises(TypeError, match="untherm_sds"):
        SDMatrix(untherm_sds={("a", "a"): SD([0.001], [1.0])})


@pytest.mark.parametrize("shape", ["debye", "ohmic", "gaussian"])
def test_added_sd_parameter_history_round_trip(shape, tmp_path):
    freqs = np.linspace(0.0, 0.003, 10)
    spec = dict(shape=shape, cutoff_cm1=100.0, huang_rhys=0.2)
    if shape == "gaussian":
        spec["sigma_cm1"] = 30.0
    sd = SD.from_spec(freqs, **spec).window(upper_cm1=500)
    source = SDMatrix(sd.freqs, np.zeros((1, 1, len(sd.freqs))), ("a",))
    modded = source.add("a", sd)
    expected = [dict(coord="a", **spec)]
    assert modded.metadata["added_sds"] == expected
    restored = load_sd_mat(save_sd_mat(modded, tmp_path / "sd_mat.h5"))
    assert restored.metadata["added_sds"] == expected
    np.testing.assert_array_equal(restored.vals, modded.vals)
    with pytest.raises(ValueError, match="read-only"):
        sd.vals[:] = 0.0


@pytest.mark.parametrize("shape, expected", [("debye", [0.01, 0.008]), ("ohmic", [np.pi * 0.01 / np.e, np.pi * 0.02 / np.e**2])])
def test_added_sd_shapes(shape, expected):
    cutoff = 500.0
    freqs = np.array([0.0, 1.0, 2.0]) * cutoff / HARTREE_TO_CM1
    vals = SD.from_spec(freqs, cutoff_cm1=cutoff, huang_rhys=0.01, shape=shape).vals
    np.testing.assert_array_equal(vals[:1], 0.0)
    np.testing.assert_allclose(vals[1:], np.array(expected) * cutoff / HARTREE_TO_CM1)
    np.testing.assert_array_equal(SD.from_spec(freqs, cutoff_cm1=cutoff, huang_rhys=0.0, shape=shape).vals, 0.0)


@pytest.mark.parametrize("cutoff_cm1", [50.0, 500.0])
@pytest.mark.parametrize("width_ratio", [0.1, 1.0, 3.0])
def test_gaussian_reorganization_energy(cutoff_cm1, width_ratio):
    sigma_cm1 = width_ratio * cutoff_cm1
    freqs = np.linspace(1e-9, cutoff_cm1 + 10 * sigma_cm1, 100001) / HARTREE_TO_CM1
    sd = SD.from_spec(freqs, shape="gaussian", cutoff_cm1=cutoff_cm1, sigma_cm1=sigma_cm1, huang_rhys=0.2)
    assert sd.temp_K == 0.0
    assert sd.reorg_energy_cm1() == pytest.approx(0.2 * cutoff_cm1, rel=1e-8)


def test_gaussian_shape_and_zero_coupling():
    cutoff_cm1 = 100.0
    cutoff = cutoff_cm1 / HARTREE_TO_CM1
    freqs = np.array([0.0, 1.0, 2.0]) * cutoff
    sd = SD.from_spec(freqs, shape="gaussian", cutoff_cm1=cutoff_cm1, sigma_cm1=cutoff_cm1, huang_rhys=0.2)
    assert sd.vals[0] == 0.0
    # erf(1/sqrt(2)) = 0.6826894921370859; sigma equals cutoff here.
    expected_center = np.pi * 0.2 * cutoff / (np.sqrt(np.pi / 2) * (1 + 0.6826894921370859))
    np.testing.assert_allclose(sd.vals[1:], [expected_center, 2 * expected_center * np.exp(-0.5)])
    zero = SD.from_spec(freqs, shape="gaussian", cutoff_cm1=cutoff_cm1, sigma_cm1=cutoff_cm1, huang_rhys=0.0)
    np.testing.assert_array_equal(zero.vals, 0.0)


@pytest.mark.parametrize("sigma_cm1", [None, 0.0, -1.0, float("nan"), float("inf"), True])
def test_gaussian_requires_positive_finite_width(sigma_cm1):
    with pytest.raises(TypeError if sigma_cm1 is None or isinstance(sigma_cm1, bool) else ValueError, match="sigma_cm1"):
        SD.from_spec([0.001], shape="gaussian", cutoff_cm1=100, huang_rhys=0.2, sigma_cm1=sigma_cm1)


@pytest.mark.parametrize("shape", ["debye", "ohmic"])
def test_other_shapes_reject_gaussian_width(shape):
    with pytest.raises(ValueError, match="sigma_cm1"):
        SD.from_spec([0.001], shape=shape, cutoff_cm1=100, huang_rhys=0.2, sigma_cm1=30)


@pytest.mark.parametrize("shape, factor", [("debye", 1.0), ("ohmic", np.pi / np.e)])
@pytest.mark.parametrize("cutoff_cm1", [50.0, 500.0])
def test_sd_matrix_add_huang_rhys_sets_reorganization_energy(shape, factor, cutoff_cm1):
    cutoff = cutoff_cm1 / HARTREE_TO_CM1
    source = SDMatrix([0.0, cutoff], [[[0.0, 0.0]]], ("a",))
    result = source.add("a", SD.from_spec(source.freqs, shape=shape, cutoff_cm1=cutoff_cm1, huang_rhys=0.2))
    # At the cutoff J equals lambda for Debye and pi * lambda / e for Ohmic.
    assert result.vals[0, 0, 1] == pytest.approx(factor * 0.2 * cutoff)


@pytest.mark.parametrize("shape", ["debye", "ohmic"])
@pytest.mark.parametrize("cutoff, huang_rhys, message", [
    (0.0, 0.01, "cutoff"), (-1.0, 0.01, "cutoff"), (float("inf"), 0.01, "cutoff"),
    (500.0, -0.01, "huang_rhys"), (500.0, float("nan"), "huang_rhys"), (500.0, float("inf"), "huang_rhys"),
])
def test_added_sd_rejects_invalid_parameters(shape, cutoff, huang_rhys, message):
    with pytest.raises(ValueError, match=message):
        SD.from_spec([0.001], cutoff_cm1=cutoff, huang_rhys=huang_rhys, shape=shape)


@pytest.mark.parametrize("shape", ["unknown", "Debye", "OHMIC", " debye", "ohmic ", "", None])
def test_added_sd_rejects_unknown_shape(shape):
    with pytest.raises(ValueError, match="unsupported added SD shape"):
        SD.from_spec([0.001], cutoff_cm1=500.0, huang_rhys=0.01, shape=shape)


@pytest.mark.parametrize("freqs", [[-0.001, 0.001], [0.002, 0.001], [float("nan")], [[0.001]]])
def test_from_spec_requires_valid_raw_grid(freqs):
    with pytest.raises(ValueError):
        SD.from_spec(freqs, shape="ohmic", cutoff_cm1=100, huang_rhys=0.2)


@pytest.mark.parametrize("sd, error, message", [
    ([0.0, 1.0], TypeError, "must be an SD"),
    (SD([0.0, 0.002], [0.0, 1.0]), ValueError, "same frequency grid"),
    (SD([0.0, 0.001], [0.0, -1.0]), ValueError, "nonnegative"),
    (SD([0.0, 0.001], [0.0, 1.0], temp_K=300.0), ValueError, "temp_K=0"),
])
def test_sd_matrix_add_rejects_incompatible_sd(sd, error, message):
    source = SDMatrix([0.0, 0.001], [[[0.0, 1.0]]], ("a",))
    with pytest.raises(error, match=message):
        source.add("a", sd)


def test_sd_matrix_add_accepts_zero_temperature_sd():
    source = SDMatrix([0.0, 0.001], [[[0.0, 1.0]]], ("a",))
    extra = SD(source.freqs, [0.0, 2.0], temp_K=0.0)
    result = source.add("a", extra)
    np.testing.assert_array_equal(result.vals, [[[0.0, 3.0]]])


def test_sd_wrapping_preserves_signed_matrix_views_after_reordering():
    freqs = np.array([0.001, 0.002])
    matrix = SDMatrix(freqs, [
        [[1.0, 1.0], [-0.5, -0.5]],
        [[-0.5, -0.5], [2.0, 2.0]],
    ], ("a", "b"))
    assert matrix.coords == ("a", "b")
    assert not np.shares_memory(matrix.freqs, freqs)
    cross = SD(matrix.freqs, matrix.vals[0, 1])
    assert isinstance(cross, SD)
    np.testing.assert_array_equal(cross.vals, [-0.5, -0.5])
    np.testing.assert_array_equal(matrix.vals[1, 1], [2.0, 2.0])
    reordered_matrix = matrix.in_order(("b", "a"))
    reordered = SD(reordered_matrix.freqs, reordered_matrix.vals[1, 0])
    np.testing.assert_array_equal(reordered.freqs, cross.freqs)
    np.testing.assert_array_equal(reordered.vals, cross.vals)
    assert not np.shares_memory(reordered.vals, cross.vals)
    assert not np.shares_memory(reordered.freqs, cross.freqs)
    np.testing.assert_array_equal(matrix.vals[1, 0], cross.vals)


def test_matrix_add_can_leave_cross_sds_unchanged(tmp_path):
    source = SDMatrix([0.001], [[[1.0], [-1.0]], [[-1.0], [4.0]]], ("a", "b"))
    extra = SD([0.001], [3.0])
    scaled = source.add("a", extra)
    unscaled = source.add("a", extra, renormalize_cross_sds=False)
    np.testing.assert_array_equal(scaled.vals, [[[4.0], [-2.0]], [[-2.0], [4.0]]])
    np.testing.assert_array_equal(unscaled.vals, [[[4.0], [-1.0]], [[-1.0], [4.0]]])
    np.testing.assert_array_equal(source.vals, [[[1.0], [-1.0]], [[-1.0], [4.0]]])
    assert "added_sds" not in source.metadata
    restored = load_sd_mat(save_sd_mat(unscaled, tmp_path / "unscaled.h5"))
    assert restored.metadata["added_sds"] == [dict(coord="a", shape="sampled", renormalize_cross_sds=False)]


@pytest.mark.parametrize("flag", [None, 0, 1, "false"])
def test_matrix_add_requires_boolean_rescaling_flag(flag):
    source = SDMatrix([0.001], [[[1.0]]], ("a",))
    with pytest.raises(ValueError, match="renormalize_cross_sds must be a boolean"):
        source.add("a", SD([0.001], [1.0]), renormalize_cross_sds=flag)


def test_matrix_and_extracted_sds_are_read_only_and_isolated_from_inputs():
    freqs, vals = np.array([0.001]), np.array([1.0])
    source = SDMatrix(freqs, vals.reshape(1, 1, -1), ("a",))
    freqs[0], vals[0] = 0.002, 10.0
    np.testing.assert_array_equal(source.freqs, [0.001])
    np.testing.assert_array_equal(source.vals[0, 0], [1.0])
    sd = SD(source.freqs, source.vals[0, 0])
    assert not np.shares_memory(sd.freqs, source.freqs)
    assert not np.shares_memory(sd.vals, source.vals)
    for array in (source.vals, source.freqs, sd.vals, sd.freqs):
        with pytest.raises(ValueError, match="read-only"):
            array[...] = 0.0
    copied = sd.vals.copy()
    assert not np.shares_memory(copied, source.vals)
    assert copied.flags.writeable
    copied[0] = 10.0
    updated = source.add("a", SD([0.001], [2.0]))
    np.testing.assert_array_equal(updated.vals[0, 0], [3.0])
    np.testing.assert_array_equal(source.vals[0, 0], [1.0])


@pytest.mark.parametrize("n_freq", [2, 3])
@pytest.mark.parametrize("layout", ["C", "F", "strided"])
def test_dense_matrix_frequency_last_spectra_and_reordering(n_freq, layout):
    freqs = np.linspace(0.001, 0.003, n_freq)
    vals = np.array([[2.0, -0.5], [-0.5, 1.0]])[:, :, None] * freqs
    if layout == "F":
        vals = np.asfortranarray(vals)
    elif layout == "strided":
        vals = vals[:, :, ::-1]
    matrix = SDMatrix(freqs, vals, ("a", "b"))
    assert matrix.vals.shape == (2, 2, n_freq)
    np.testing.assert_array_equal(matrix.vals[0, 1], vals[0, 1])
    reordered = matrix.in_order(("b", "a"))
    np.testing.assert_array_equal(reordered.vals, vals[::-1, ::-1])
    with pytest.raises(ValueError, match="shape"):
        SDMatrix([0.001, 0.002, 0.003], np.zeros((3, 2, 2)), ("a", "b"))


def test_sd_matrix_preserves_explicit_axis_order():
    matrix = SDMatrix([0.001, 0.002], [
        [[2.0, 2.0], [0.0, 0.0]],
        [[0.0, 0.0], [1.0, 1.0]],
    ], ("b", "a"), metadata={"source": "example"})
    assert matrix.coords == ("b", "a")
    assert matrix.metadata == {"source": "example"}
    np.testing.assert_array_equal(matrix.vals[0, 0], [2.0, 2.0])
    np.testing.assert_array_equal(matrix.vals[1, 0], [0.0, 0.0])


@pytest.mark.parametrize("change, message, error", [
    ({"freqs": []}, "nonempty", ValueError),
    ({"freqs": [[0.001, 0.002]]}, "1-dimensional", ValueError),
    ({"freqs": [0.001, np.nan]}, "finite", ValueError),
    ({"freqs": [0.002, 0.001]}, "strictly increasing", ValueError),
    ({"freqs": [0.001, 0.001]}, "strictly increasing", ValueError),
    ({"freqs": [-0.001, 0.001]}, "nonnegative", ValueError),
    ({"freqs": [0.0, 0.001]}, "zero|omega=0", ValueError),
    ({"coords": ()}, "nonempty", ValueError),
    ({"coords": ("a", "a")}, "unique", ValueError),
    ({"coords": ("a", "")}, "labels of letters", ValueError),
    ({"coords": ("a", "b/c")}, "labels of letters", ValueError),
    ({"coords": ("a", "S1-S2")}, "labels of letters", ValueError),
    ({"coords": ("a", "1b")}, "starting with a letter", ValueError),
    ({"coords": ("a", 1)}, "labels of letters", ValueError),
    ({"vals": np.zeros((2, 2))}, "3-dimensional", ValueError),
    ({"vals": np.zeros((2, 2, 3))}, "shape", ValueError),
    ({"vals": np.full((2, 2, 2), np.nan)}, "finite", ValueError),
    ({"vals": np.ones((2, 2, 2), dtype=complex)}, "real", ValueError),
    ({"vals": [[[1.0, 1.0], [0.5, 0.5]], [[0.0, 0.0], [1.0, 1.0]]]}, "symmetric", ValueError),
    ({"vals": [[[1.0, 1.0], [2.0, 2.0]], [[2.0, 2.0], [1.0, 1.0]]]}, "positive semidefinite", ValueError),
    ({"metadata": []}, "JSON object", ValueError),
    ({"metadata": {"source": np.nan}}, "JSON", ValueError),
])
def test_sd_matrix_rejects_invalid_arrays_and_metadata(change, message, error):
    inputs = dict(freqs=[0.001, 0.002], coords=("a", "b"), vals=np.repeat(np.eye(2)[:, :, None], 2, axis=-1))
    with pytest.raises(error, match=message):
        SDMatrix(**(inputs | change))


def test_sd_matrix_symmetry_error_identifies_mismatched_entries():
    vals = np.ones((2, 2, 2))
    vals[0, 1, 1] = 0.5
    vals[1, 0, 1] = -0.5
    with pytest.raises(ValueError) as exc:
        SDMatrix([0.001, 0.002], vals, ("a", "b"))
    assert str(exc.value) == (
        "sd matrix must be symmetric: coords 'a' and 'b' "
        "at freq idx 1 (0.002) have mismatch"
    )


def test_sd_matrix_psd_error_identifies_frequency_and_eigval():
    vals = np.ones((2, 2, 2))
    vals[0, 1, 1] = vals[1, 0, 1] = 2.0
    with pytest.raises(ValueError) as exc:
        SDMatrix([0.001, 0.002], vals, ("a", "b"))
    assert str(exc.value) == (
        "sd matrix must be positive semidefinite: "
        "freq idx 1 (0.002), "
        "smallest eigval -1 below the allowed min -2e-12"
    )


@pytest.mark.parametrize(
    "freqs, vals, message",
    [
        ([0.001, 0.002], [1.0], "matching one-dimensional"),
        ([[0.001]], [[1.0]], "must be 1-dimensional"),
        ([0.001], [1j], "real"),
        ([float("nan")], [1.0], "finite"),
        ([0.001], [float("inf")], "finite"),
    ],
)
def test_sd_rejects_invalid_arrays(freqs, vals, message):
    with pytest.raises(ValueError, match=message):
        SD(freqs, vals)


def test_empty_sd_is_an_empty_diagnostic_window():
    for temp_K in (0.0, 300.0):
        sd = SD([], [], temp_K=temp_K)
        assert np.isnan(sd.reorg_energy_cm1())


@pytest.mark.parametrize(
    "temp_K, lower, upper, expected",
    [(0.0, None, None, 600.0), (0.0, 150.0, 350.0, 200.0),
     (300.0, -350.0, -150.0, 200.0), (300.0, -350.0, 350.0, 1200.0)],
)
def test_reorg_uses_hartree_data_and_cm1_bounds(temp_K, lower, upper, expected):
    freqs = np.arange(-400.0, 401.0, 100.0) / HARTREE_TO_CM1
    # J / (pi * abs(omega)) = 2, so the integral is twice the selected span.
    if temp_K == 0:
        freqs = freqs[freqs >= 0]
    sd = SD(freqs, 2 * np.pi * np.abs(freqs), temp_K=temp_K)
    result = sd.reorg_energy_cm1(lower_cm1=lower, upper_cm1=upper)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("temp_K", [0.0, 300.0])
@pytest.mark.parametrize("lower, upper", [(0, 50), (150, 250), (0, 0), (300, 100), (np.nan, None)])
def test_reorg_returns_nan_for_windows_with_fewer_than_two_nonzero_samples(temp_K, lower, upper):
    freqs = np.arange(-300.0 if temp_K > 0 else 0.0, 301.0, 100.0) / HARTREE_TO_CM1
    sd = SD(freqs, 2 * np.pi * np.abs(freqs), temp_K=temp_K)
    assert np.isnan(sd.reorg_energy_cm1(lower_cm1=lower, upper_cm1=upper))


def test_reorg_keeps_tiny_positive_frequencies_with_zero_lower_bound():
    freqs = np.array([0.0, 1e-15, 1.0]) / HARTREE_TO_CM1
    sd = SD(freqs, 2 * np.pi * freqs)
    assert sd.reorg_energy_cm1(lower_cm1=0) == pytest.approx(2.0)


@pytest.mark.parametrize("temp_K", [0.0, 300.0])
@pytest.mark.parametrize("freqs", [[0.002, 0.001], [0.001, 0.001]])
def test_sd_requires_strictly_increasing_grid(freqs, temp_K):
    with pytest.raises(ValueError, match="strictly increasing"):
        SD(freqs, [1.0, 1.0], temp_K=temp_K)


@pytest.mark.parametrize("freqs, vals", [([-0.001, 0.001], [-1.0, 1.0]), ([0.0, 0.001], [1.0, 1.0])])
@pytest.mark.parametrize("kwargs", [{}, {"temp_K": 0.0}])
def test_zero_temperature_sd_rejects_therm_endpoints(freqs, vals, kwargs):
    with pytest.raises(ValueError):
        SD(freqs, vals, **kwargs)
    assert SD(freqs, vals, temp_K=300.0).temp_K == 300.0


@pytest.mark.parametrize("temp_K", [0.0])
@pytest.mark.parametrize("negative_freq", [-0.001, -1e-15])
@pytest.mark.parametrize("negative_val", [0.0, -1.0])
def test_negative_frequencies_require_positive_temperature(temp_K, negative_freq, negative_val):
    with pytest.raises(ValueError, match="Negative frequencies require temp_K > 0"):
        SD([negative_freq, 0.001], [negative_val, 1.0], temp_K=temp_K)


@pytest.mark.parametrize("temp_K", [0.0, 300.0])
def test_nonnegative_frequencies_allow_raw_zero_and_positive_temperatures(temp_K):
    sd = SD([0.0, 0.001], [0.0, -1.0], temp_K=temp_K)
    assert sd.temp_K == temp_K


def test_positive_temperature_allows_negative_frequencies():
    sd = SD([-0.001, 0.001], [-1.0, 1.0], temp_K=300.0)
    assert sd.temp_K == 300.0


@pytest.mark.parametrize("temp_K", [None, -1, float("nan"), float("inf"), float("-inf"), True, False, "300", [300]])
def test_sd_rejects_invalid_temperature(temp_K):
    with pytest.raises((TypeError, ValueError), match="temp_K"):
        SD([0.001], [1.0], temp_K=temp_K)


@pytest.mark.parametrize("bounds", [(2, 1), (1, 1), (float("nan"), None)])
def test_sd_window_rejects_invalid_bounds(bounds):
    with pytest.raises(ValueError, match="bounds"):
        SD([0.001], [1.0]).window(lower_cm1=bounds[0], upper_cm1=bounds[1])


def test_sd_window_can_be_empty():
    sd = SD([-0.001, 0.001], [1.0, 2.0], temp_K=300.0)
    empty = sd.window(lower_cm1=0, upper_cm1=1)
    assert empty.temp_K == 300.0
    assert not len(empty.freqs)
    assert not len(empty.vals)


@pytest.mark.parametrize("temp_K", [0.0, 300.0])
def test_sd_window_preserves_state_and_inclusive_endpoints(temp_K):
    freqs = np.array([100.0, 200.0, 300.0]) / HARTREE_TO_CM1
    sd = SD(freqs, [-1.0, -2.0, -3.0], temp_K=temp_K)
    result = sd.window(lower_cm1=100, upper_cm1=200)
    assert result.temp_K == temp_K
    np.testing.assert_array_equal(result.freqs, freqs[:2])
    np.testing.assert_array_equal(result.vals, [-1.0, -2.0])
    np.testing.assert_array_equal(sd.vals, [-1.0, -2.0, -3.0])
    np.testing.assert_array_equal(sd.window().vals, sd.vals)
