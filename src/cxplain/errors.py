class XkmError(Exception):
    """Generic error for the cxplain package, please don't raise this error directly as
    it is too generic"""


class NotFittedError(XkmError):
    """Raised if fit() has not completed before an operation requires it."""


class NonExistingRelevanceError(XkmError):
    """Raise if a requested relevance level is not available."""


class NonExistingXkmFlavourError(XkmError):
    """Raise if the requested XKM flavour does not exist."""


NonExsitingXkmFlavourError = NonExistingXkmFlavourError


class InconsistentNamingError(XkmError):
    """Raise if feature names do not match the number of features."""


class MetricError(XkmError):
    """Generic error for everything that has to do with metrics."""


class MetricNotImplementedError(MetricError):
    """Raise if a requested metric is not implemented."""
