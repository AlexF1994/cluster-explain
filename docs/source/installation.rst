Installation
============

Install ``clusterxplain`` from PyPI:

.. code-block:: console

   pip install clusterxplain

The package requires Python 3.12. Its runtime dependencies include the numerical,
plotting, and model libraries used by the explainers.

For repository development, Poetry's default development install includes testing,
linting, typing, packaging, and release tools. Install the separate notebook group
when working with the research notebooks:

.. code-block:: console

   poetry install --with notebooks

Notebook-only tools such as JupyterLab, ipykernel, and Yellowbrick are not package
runtime dependencies.
