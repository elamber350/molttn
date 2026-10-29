from tests._validation_contract import NumericValidationContract
from treetn._validation import validate


class TestCoreValidation(NumericValidationContract):
    validate = staticmethod(validate)
