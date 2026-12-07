from importlib.metadata import PackageNotFoundError, version


def _version_from_git():
    """Version from the git repository the package is located in, if any"""
    import subprocess
    from pathlib import Path

    try:
        return subprocess.run(
            ["git", "describe", "--tags", "--always", "--dirty"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


try:
    __version__ = version("pysonde")
except PackageNotFoundError:  # package is not installed, e.g. run from source
    __version__ = _version_from_git() or "unknown"
