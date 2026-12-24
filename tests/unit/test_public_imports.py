"""Public package and error imports remain stable."""

import cxplain
from cxplain import errors
from cxplain.errors import (
    InconsistentNamingError,
    MetricNotImplementedError,
    NonExistingRelevanceError,
    NonExistingXkmFlavourError,
    NonExsitingXkmFlavourError,
    NotFittedError,
    XkmError,
)


def test_package_initializer_exports_existing_metadata():
    assert cxplain.__title__ == "cxplain"
    assert cxplain.__copyright__ == "© 2022 University of Augsburg"


def test_error_module_exports_public_exception_hierarchy():
    assert errors is not None
    assert issubclass(NotFittedError, XkmError)
    assert issubclass(NonExistingRelevanceError, XkmError)
    assert issubclass(InconsistentNamingError, XkmError)
    assert issubclass(MetricNotImplementedError, errors.MetricError)
    assert NonExsitingXkmFlavourError is NonExistingXkmFlavourError
