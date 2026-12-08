Installation
------------

pySonde requires Python 3.11 or newer and can be installed from PyPI::

    pip install pysonde

This installs the command line tools ``sounding_converter`` to convert
soundings to netCDF (level 1) and interpolate them to a common grid (level 2),
and ``sounding_visualize`` to create quicklooks of level 1 files.

The scripts in the ``scripts`` folder of the repository need additional
dependencies, which can be installed with::

    pip install "pysonde[scripts]"

Development installation
~~~~~~~~~~~~~~~~~~~~~~~~

Clone the repository and install it in editable mode together with the
development tools, either with `PDM <https://pdm-project.org>`_, which uses
the lock file ``pdm.lock`` and also installs the pre-commit hooks::

    git clone https://github.com/observingClouds/pysonde.git
    cd pysonde
    pdm install

or with pip (>= 25.1)::

    python -m pip install --group dev -e .
    pre-commit install

The test suite is run with ``pytest`` from the root of the repository.
