=========
CHANGELOG
=========


0.0.9 (2026-12-09)
------------------

* Added Wagner&Pruss option for the calculation of the saturation vapour pressure. (:pr:`57`) `Marius Winkler`_, `Hauke Schulz`_.

0.0.8 (2026-12-08)
------------------

* Improved version of export function which sanitizes the platform name and ensures more robust output. (:pr:`44`) `Marius Winkler`_.
* Corrected date information function which extracts info from filename for cor-files. (:pr:`45`) `Marius Winkler`_.
* Added dynamic placeholder replacement in global attributes. (:pr:`46`) `Marius Winkler`_.
* Added function to get sonde serial number (:pr:`47`) `Marius Winkler`_.
* Fix ``import pysonde`` failing outside of a git checkout by reading the version from the package metadata (falling back to ``git describe`` when running from a source checkout that is not installed); use relative imports instead of ``sys.path`` manipulation; do not ship the ``test`` folder in the wheel; correct the license metadata to GPL-3.0 (:pr:`48`) `Hauke Schulz`_.
* Fix state leaking between soundings processed in the same session: share one unit registry across level0 readers, avoid a mutable default for ``Sounding.meta_data``; fix error handling of missing internal variable names and unknown ascent flags; replace deprecated ``Dataset.dims[...]``; write log files to the working directory instead of the package directory (:pr:`49`) `Hauke Schulz`_.
* Fix ``sounding_visualize``: replace the deprecated basemap with cartopy, use argparse (fixes the unusable ``-p`` option), plot profiles against altitude and temperature in °C as labelled, support level 1 files without a ``location`` attribute and avoid colons in the figure filenames (:pr:`50`) `Hauke Schulz`_.
* Require Python >= 3.11 (3.9 and 3.10 are end-of-life) and support up to 3.14; remove unused runtime dependencies (``coverage``, ``dask``, ``regex``, ``PyYAML``, ``geopy``), declare directly used ones (``matplotlib``, ``pyproj``), move ``geopy`` to the ``scripts`` extra and development tools to PEP 735 dependency groups; regenerate ``pdm.lock`` (:pr:`51`) `Hauke Schulz`_.
* Modernize GitHub Actions: test on Python 3.11–3.14 with a single ``pytest`` run incl. coverage, least-privilege permissions, concurrency, pip caching; publish to PyPI via trusted publishing (OIDC) and fix the publish workflow targeting ``main`` instead of ``master``; add dependabot for actions and Python dependencies (:pr:`52`) `Hauke Schulz`_.
* Update pre-commit hooks (ruff, mypy), replace isort by ruff's import sorting, enable flake8-bugbear and pyupgrade rules and add basic file checks; apply the resulting fixes (:pr:`53`) `Hauke Schulz`_.
* Make tests independent of execution order and working directory by converting the example files in session fixtures into temporary directories; add tests for the filename date parsing of cor files, reader selection and helper doctests (:pr:`54`) `Hauke Schulz`_.
* Update installation and contribution instructions (pip/PDM instead of pipenv, ``master`` branch, Python requirement, example files are not part of the PyPI package) (:pr:`55`) `Hauke Schulz`_.
* Switch the development workflow from PDM to uv: replace ``pdm.lock`` by ``uv.lock``, install the locked dependencies in CI with ``uv sync --locked``, build the distributions with ``uv build`` and let dependabot update ``uv.lock`` (:pr:`58`) `Hauke Schulz`_.

0.0.7 (2024-09-24)
------------------

* Clean-release with GitHub and pypi release (:pr:`39`) `Hauke Schulz`_.

0.0.6 (2024-09-24)
------------------

* Add zenodo release information (:pr:`24`) `Hauke Schulz`_.
* Fix warning about seeting copy of a slice of a DataFrame (:pr:`28`) `Marius Rixen`_.
* Update infrastructure to use pyproject.toml with pdm and ruff (:pr:`29`, :pr:`34`) `Hauke Schulz`_.
* Added a function computing the distance tarvelled on the ascending branch and adding it to the trajectory plot. (:pr:`33`) `Marius Winkler`_.
* Add reader for METEOMODEM radiosonde data from `.cor` files (:pr:`26`) `Hauke Schulz` and `Marius Rixen`_.
* Minor fixes of bugs introduced by aboves changes (pysonde version; sounding id; sonde type) (:pr:`38`) `Hauke Schulz`_.

0.0.5 (2023-10-19)
------------------

* Add scripts to plot radiosonde data incl. trajectory, skewT and profiles of measured quantities (:pr:`21`) `Laura Köhler`_.
* Update pre-commit linters with slight code adjustments `Hauke Schulz`_.
* bump up python to 3.11 for CI tests

0.0.4 (2022-11-02)
------------------

* Add pip install dependencies (:issue:`16`, :pr:`19`) `Hauke Schulz`_.
* Fix Pint version uncomptabilities (:issue:`17`, :pr:`18`) `Hauke Schulz`_.
* Fix missing altitude unit (`6be9b10`) `Hauke Schulz`_.
