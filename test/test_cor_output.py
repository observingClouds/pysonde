"""
Test conversion of Meteomodem (cor) files to level 1 and level 2
"""

from pathlib import Path

import xarray as xr


def test_cor_conversion_to_level1(cor_level1):
    path = Path(cor_level1["output"].format(direction="ascent"))
    assert path.is_file()
    ds = xr.open_dataset(path)
    # launch on 2024-08-15 although the filename refers to 2024-08-16 00 UTC
    assert str(ds.launch_time.values[0]).startswith("2024-08-15")


def test_cor_conversion_to_level2(cor_level2):
    ds = xr.open_dataset(cor_level2["output"].format(direction="ascent"))
    assert ds.sizes["sounding"] == 1
    assert "alt" in ds.dims
