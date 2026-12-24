from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("clusterxplain")
except PackageNotFoundError:
    __version__ = "development"
