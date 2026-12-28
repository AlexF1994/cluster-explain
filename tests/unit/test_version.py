"""Package metadata contracts for installed and source-tree imports."""

from importlib.metadata import version


def test_package_version_matches_distribution_metadata() -> None:
    from cxplain.version import __version__

    assert __version__ == version("clusterxplain")
