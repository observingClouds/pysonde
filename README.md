# pySonde: converting radiosonde files to netcdf

pySonde converts Vaisala's radiosonde files (mwx) and Meteomodem soundings (cor) to netCDF4 and interpolates them if needed to a common height grid for easier processing.

## Setup
pySonde requires Python 3.11 or newer.
```sh
pip install pysonde
```

For development, clone the repository and install it in editable mode together with the development tools (see also [CONTRIBUTING.rst](CONTRIBUTING.rst))
```sh
git clone https://github.com/observingClouds/pysonde.git
cd pysonde
# with uv (installs the locked versions from uv.lock into .venv)
uv sync
uv run pre-commit install
# or with pip >= 25.1
python -m pip install --group dev -e .
pre-commit install
```

Run the tests with
```sh
uv run pytest
```

The lock file `uv.lock` is updated by dependabot; after changing the
dependencies in `pyproject.toml` run `uv lock` and commit the updated `uv.lock`.

## Usage

Example files and configurations are part of the repository (`examples` and `config` folders; they are not included in the package installed from PyPI) and can be used to test if the installation was successful. From the root of the repository run

Unix:
```sh
sounding_converter -i examples/level0/BCO_20200126_224454.mwx -o "test_{direction}.nc" -c config/main.yaml
```

Windows:
```sh
sounding_converter.exe -i examples/level0/BCO_20200126_224454.mwx -o "test_{direction}.nc" -c config/main.yaml
```

Quicklooks of a level 1 file can be created with
```sh
sounding_visualize -i test_ascent.nc -o quicklooks/
```

The configuration of attributes, variable names and units of the input and output is done via yaml files in the `config` folder.

To post-process radiosoundings with pysonde and track the processing steps, a new repository should be created that only contains the `config` folder and its scripts. An additional bash script with the `sounding_converter` calls tracks the processing steps. The version used of pysonde is automatically inserted into the output files.

The [repository containing the processing setup for the circBrazil campaign](https://github.com/observingClouds/soundings_circbrazil) can serve as a template.
