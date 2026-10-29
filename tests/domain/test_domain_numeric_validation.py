import pytest

from chain_mapping import BathConfig
from chain_mapping.shared.validation import validate as chain_validate
from tests._validation_contract import NumericValidationContract


class TestChainValidation(NumericValidationContract):
    validate = staticmethod(chain_validate)


def test_chain_configuration_stores_normalized_scalars():
    config = BathConfig(n_coeffs=2.0, temp_K=0, therm_freq_window_cm1_by_coord={})
    assert type(config.n_coeffs) is int
    assert type(config.temp_K) is float
    assert type(config.rtol) is float
    config = BathConfig(n_coeffs={"bath": 2.0}, temp_K=0, therm_freq_window_cm1_by_coord={})
    assert type(config.n_coeffs["bath"]) is int


@pytest.mark.parametrize("bound", [True, "0"])
def test_frequency_window_endpoints_reject_non_numeric_types(bound):
    with pytest.raises(TypeError, match="Frequency window"):
        BathConfig(temp_K=0, therm_freq_window_cm1_by_coord={"bath": (bound, None)})


def test_frequency_windows_allow_explicit_infinity():
    bounds = (-float("inf"), float("inf"))
    config = BathConfig(temp_K=0, therm_freq_window_cm1_by_coord={"bath": bounds})
    assert config.window_cm1("bath") == bounds
