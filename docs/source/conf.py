import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

project = "clusterxplain"
globals()["copyright"] = "2023-2026, Alexander Fottner, Jonathan Pfahler"
author = "Alexander Fottner, Jonathan Pfahler"

try:
    release = package_version("clusterxplain")
except PackageNotFoundError:
    release = "development"
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
]

intersphinx_mapping = {
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "python": ("https://docs.python.org/3/", None),
    "scikit-learn": ("https://scikit-learn.org/stable/", None),
}

templates_path = ["_templates"]
exclude_patterns = []

napoleon_google_docstring = True
napoleon_numpy_docstring = True
autodoc_member_order = "bysource"
suppress_warnings = ["ref.python"]

html_theme = "furo"
html_title = f"{project} {release}"
