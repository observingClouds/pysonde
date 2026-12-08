"""Shared fixtures: convert the example files once per test session.

All output is written to temporary directories, so the tests neither
depend on the order in which they run nor leave files in the repository.
"""

import contextlib
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from pysonde.pysonde import main

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples"
CONFIG = REPO_ROOT / "config"

MWX_LEVEL0 = EXAMPLES / "level0" / "BCO_20200126_224454.mwx"
COR_LEVEL0 = EXAMPLES / "level0" / "SA2024081600_1.cor"
REFERENCE_LEVEL1 = (
    EXAMPLES / "level1" / "EUREC4A_BCO_Vaisala-RS_L1-ascent_20200126T2244_v3.0.0.nc"
)


def write_main_config(directory, level0_config):
    """Write a main config with absolute paths to the configs of this repository"""
    cfg = OmegaConf.load(CONFIG / "main.yaml")
    cfg.configs.main = str(CONFIG / "main.yaml")
    cfg.configs.level0 = str(CONFIG / level0_config)
    cfg.configs.level1 = str(CONFIG / "level1.yaml")
    cfg.configs.level2 = str(CONFIG / "level2.yaml")
    path = Path(directory) / "main.yaml"
    OmegaConf.save(cfg, path)
    return path


def convert(directory, inputfile, config, output_name, **kwargs):
    """Run the converter inside `directory` and return the output format"""
    output = str(Path(directory) / output_name)
    with contextlib.chdir(directory):
        main(
            args={
                "inputfile": [inputfile],
                "config": config,
                "output": output,
                "verbose": "INFO",
                **kwargs,
            }
        )
    return output


def _level1(tmp_path_factory, name, level0_file, level0_config):
    directory = tmp_path_factory.mktemp(name)
    config = write_main_config(directory, level0_config)
    output = convert(directory, level0_file, config, name + "_l1_{direction}.nc")
    return {"directory": directory, "config": config, "output": output}


def _level2(level1):
    level1_ascent = level1["output"].format(direction="ascent")
    output = convert(
        level1["directory"],
        level1_ascent,
        level1["config"],
        Path(level1["output"]).name.replace("_l1_", "_l2_"),
        method="bin",
    )
    return {**level1, "output": output}


@pytest.fixture(scope="session")
def mwx_level1(tmp_path_factory):
    return _level1(tmp_path_factory, "mwx", MWX_LEVEL0, "level0_mwx.yml")


@pytest.fixture(scope="session")
def mwx_level2(mwx_level1):
    return _level2(mwx_level1)


@pytest.fixture(scope="session")
def cor_level1(tmp_path_factory):
    return _level1(tmp_path_factory, "cor", COR_LEVEL0, "level0_cor.yml")


@pytest.fixture(scope="session")
def cor_level2(cor_level1):
    return _level2(cor_level1)
