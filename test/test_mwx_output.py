"""
Test conversion of Vaisala MW41 (mwx) files to level 1 and level 2
"""

import warnings
from pathlib import Path

import numpy as np
import xarray as xr

from .conftest import REFERENCE_LEVEL1


def test_mwx_conversion_to_level1(mwx_level1):
    for direction in ["ascent", "descent"]:
        assert Path(mwx_level1["output"].format(direction=direction)).is_file()


def test_mwx_conversion_to_level2(mwx_level2):
    ds = xr.open_dataset(mwx_level2["output"].format(direction="ascent"))
    assert ds.sizes["sounding"] == 1
    assert "alt" in ds.dims


def test_mwx_file_consistency(mwx_level1):
    """Test whether the old file (created with eurec4a_snd) agrees well with the new file"""
    ds_old = xr.open_dataset(REFERENCE_LEVEL1)
    ds_new = xr.open_dataset(mwx_level1["output"].format(direction="ascent"))
    assert "ta" in ds_old.data_vars.keys(), "ta is missing"
    for var in ds_old.data_vars.keys():
        max_diff = (
            np.abs(
                ds_new.isel(sounding=0).reset_coords().squeeze()[var].pint.quantify()
                - ds_old.isel(sounding=0).reset_coords().squeeze()[var].pint.quantify()
            )
            .max()
            .pint.dequantify()
        )
        assert max_diff <= 0.0001, (
            f"difference between old and new dataset is too large for {var}"
        )


def test_mwx_sounding_id(mwx_level1):
    ds_old = xr.open_dataset(REFERENCE_LEVEL1)
    ds_new = xr.open_dataset(mwx_level1["output"].format(direction="ascent"))
    sounding_id_old_values = ds_old.sounding.values[0].split("__")
    sounding_id_new_values = ds_new.sounding.values[0].split("__")

    for v, (ov, nv) in enumerate(
        zip(sounding_id_old_values, sounding_id_new_values, strict=False)
    ):
        if v == 0 and not (ov == nv):
            warnings.warn(f"Platforms have changes from {ov} to {nv}", stacklevel=2)
        else:
            assert ov == nv, (
                f"Parts of sounding IDs do not match "
                f"(old: {ds_old.sounding}; new: {ds_new.sounding})"
            )
