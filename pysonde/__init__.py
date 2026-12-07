from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("pysonde")
except PackageNotFoundError:  # pragma: no cover - package is not installed
    __version__ = "unknown"
