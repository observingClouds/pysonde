import datetime as dt
import doctest
from pathlib import Path

import pandas as pd
import pytest

import pysonde._helpers as h
from pysonde.pysonde import load_reader
from pysonde.readers import readers

COR_FILENAME_FMT = {"file": "??%Y%m%d%H_?", "datetime_fmt": "%Y%m%d%H"}


def test_find_files():
    assert h.find_files(["x.mwx", "a.mwx"]) == ["a.mwx", "x.mwx"]


def test_find_files_glob():
    examples = Path(__file__).resolve().parents[1] / "examples" / "level0"
    files = h.find_files([str(examples / "*.mwx")])
    assert [f.name for f in files] == ["BCO_20200126_224454.mwx"]


def test_helpers_doctests():
    result = doctest.testmod(h)
    assert result.failed == 0


@pytest.mark.parametrize(
    "filename, expected_reader",
    [
        ("a.mwx", readers.MW41),
        ("a.cor", readers.METEOMODEM),
        ("a.nc", readers.pysondeL1),
    ],
)
def test_load_reader(filename, expected_reader):
    assert load_reader(Path(filename)) is expected_reader


def test_load_reader_unknown_type():
    with pytest.raises(h.ReaderNotImplemented):
        load_reader(Path("a.txt"))


@pytest.mark.parametrize(
    "filename, first_time, expected",
    [
        # regular launch, data of the same day
        ("SA2024090618_1.cor", 18 * 3600 + 5 * 60, dt.date(2024, 9, 6)),
        # file labelled 00 UTC but launched late on the previous day
        ("SA2024090700_1.cor", 22 * 3600 + 36 * 60, dt.date(2024, 9, 6)),
        # file labelled 00 UTC and launched after midnight
        ("SA2024090700_1.cor", 10 * 60, dt.date(2024, 9, 7)),
        # path components are ignored
        ("/some/dir/SA2024090612_2.cor", 11 * 3600, dt.date(2024, 9, 6)),
    ],
)
def test_get_date_information_from_filename(filename, first_time, expected):
    pd_snd = pd.DataFrame({"Time": [first_time, first_time + 1]})
    date = readers._get_date_information_from_filename(
        filename, COR_FILENAME_FMT, pd_snd
    )
    assert date == expected


def test_get_date_information_from_filename_invalid():
    pd_snd = pd.DataFrame({"Time": [0]})
    with pytest.raises(ValueError, match="Error parsing date"):
        readers._get_date_information_from_filename(
            "SA20241399xx_1.cor", COR_FILENAME_FMT, pd_snd
        )
