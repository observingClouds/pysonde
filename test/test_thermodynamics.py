import numpy as np
import pytest
import xarray as xr
from metpy.units import units

from pysonde import thermodynamics as td

TEMPERATURES_K = np.array([273.15, 293.15, 253.15])


@pytest.mark.parametrize(
    "method, expected",
    [
        ("hardy1998", [611.2129107, 2339.26239586, 125.58350529]),
        ("wagner_pruss", [611.21284594, 2339.19373662, 125.60398697]),
    ],
)
def test_calc_saturation_pressure(method, expected):
    e_s = td.calc_saturation_pressure(TEMPERATURES_K, method=method)
    np.testing.assert_allclose(e_s, expected, rtol=1e-8)


def test_calc_saturation_pressure_methods_agree():
    hardy = td.calc_saturation_pressure(TEMPERATURES_K, method="hardy1998")
    wagner_pruss = td.calc_saturation_pressure(TEMPERATURES_K, method="wagner_pruss")
    np.testing.assert_allclose(wagner_pruss, hardy, rtol=1e-3)


def test_calc_saturation_pressure_wagner_pruss_keeps_units():
    temperature = xr.DataArray(TEMPERATURES_K - 273.15, dims="level") * units("degC")
    e_s = td.calc_saturation_pressure(temperature, method="wagner_pruss")
    assert isinstance(e_s, xr.DataArray)
    np.testing.assert_allclose(
        e_s.pint.to("Pa").pint.magnitude,
        td.calc_saturation_pressure(TEMPERATURES_K, method="wagner_pruss"),
    )
