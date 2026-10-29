"""Shared numeric validation contract, with no runtime-package imports."""

import numpy as np
import pytest


class NumericValidationContract:
    @pytest.mark.parametrize("value", [2, 2.0, np.int64(2), np.float32(2), np.array(2.0)])
    def test_scalar_returns_normalized_python_type(self, value):
        assert type(self.validate(value)) is float
        assert type(self.validate(value, dtype=int)) is int
        assert self.validate(value, dtype=int) == 2

    def test_large_python_integer_is_preserved(self):
        value = 10**100
        assert self.validate(value, dtype=int, ge=value) == value
        with pytest.raises(ValueError):
            self.validate(10**400)

    @pytest.mark.parametrize("value", [True, np.bool_(False), "2", b"2", None, [True], [1, True], [1, "2"], np.array([False])])
    def test_non_numeric_inputs_are_type_errors(self, value):
        ndim = 1 if isinstance(value, (list, np.ndarray)) else 0
        with pytest.raises(TypeError, match="samples"):
            self.validate(value, ndim=ndim, name="samples")

    @pytest.mark.parametrize("value", [1j, 1 + 0j, [1j]])
    def test_complex_data_is_never_silently_discarded(self, value):
        with pytest.raises(ValueError, match="real"):
            self.validate(value, ndim=1 if isinstance(value, list) else 0)

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), [float("nan")], [float("inf")]])
    def test_finite_by_default(self, value):
        with pytest.raises(ValueError, match="finite"):
            self.validate(value, ndim=1 if isinstance(value, list) else 0)

    def test_infinity_requires_explicit_opt_out_and_nan_stays_invalid(self):
        assert self.validate(float("inf"), finite=False) == float("inf")
        np.testing.assert_array_equal(self.validate([-float("inf"), float("inf")], ndim=1, finite=False), [-float("inf"), float("inf")])
        with pytest.raises(ValueError):
            self.validate(float("nan"), finite=False)

    @pytest.mark.parametrize("value", [2.5, [2.0, 2.5]])
    def test_integer_conversion_rejects_fractional_vals(self, value):
        with pytest.raises(ValueError, match="integer"):
            self.validate(value, dtype=int, ndim=1 if isinstance(value, list) else 0)

    def test_integer_array_range_and_precision(self):
        limits = np.iinfo(int)
        vals = np.array([limits.min, limits.max], dtype=int)
        np.testing.assert_array_equal(self.validate(vals, dtype=int, ndim=1), vals)
        for value in (np.array([2**63], dtype=np.uint64), np.array([float(2**63)]), np.array([2**64 - 1], dtype=np.uint64)):
            with pytest.raises(ValueError, match="range"):
                self.validate(value, dtype=int, ndim=1)

    def test_copy_and_view_contracts(self):
        original = np.arange(8.0)[::2]
        original.flags.writeable = False
        copied = self.validate(original, ndim=1)
        viewed = self.validate(original, ndim=1, copy=False)
        assert not np.shares_memory(copied, original)
        assert np.shares_memory(viewed, original)
        assert not viewed.flags.writeable
        converted = self.validate(np.array([1, 2]), ndim=1, copy=False)
        assert converted.dtype == np.float64
        assert self.validate([], ndim=1).shape == (0,)

    def test_dimensions_and_shape_are_explicit(self):
        with pytest.raises(ValueError, match="dimensional"):
            self.validate([1, 2])
        with pytest.raises(ValueError, match="shape"):
            self.validate([[1, 2]], ndim=2, shape=(2, 1))
        result = self.validate([[1, 2], [3, 4]], ndim=2, shape=(None, 2))
        assert result.shape == (2, 2)

    @pytest.mark.parametrize("bounds, good, bad", [({"ge": 0}, 0, -1), ({"gt": 0}, 1, 0), ({"le": 1}, 1, 2), ({"lt": 1}, 0, 1), ({"ge": 0, "le": 1}, 0.5, 2)])
    def test_bounds_apply_to_every_element(self, bounds, good, bad):
        assert self.validate(good, **bounds) == good
        np.testing.assert_array_equal(self.validate([good], ndim=1, **bounds), [good])
        with pytest.raises(ValueError, match="sample"):
            self.validate(bad, name="sample", **bounds)
        with pytest.raises(ValueError, match="sample"):
            self.validate([good, bad], ndim=1, name="sample", **bounds)

    @pytest.mark.parametrize("spec", [{"gt": 0, "ge": 0}, {"lt": 1, "le": 1}, {"ge": 2, "le": 1}, {"gt": 1, "le": 1}, {"ge": float("nan")}, {"ndim": -1}, {"shape": (1,)}])
    def test_invalid_specifications_are_rejected(self, spec):
        with pytest.raises(ValueError):
            self.validate(1, **spec)

    def test_equal_inclusive_bounds_are_valid(self):
        assert self.validate(1, ge=1, le=1) == 1

    def test_failure_leaves_inputs_untouched(self):
        vals = np.array([1.0, -1.0])
        with pytest.raises(ValueError):
            self.validate(vals, ndim=1, copy=False, ge=0)
        np.testing.assert_array_equal(vals, [1.0, -1.0])
