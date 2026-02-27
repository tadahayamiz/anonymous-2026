from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("otkl")
except PackageNotFoundError:  # pragma: no cover - dev / editable install etc.
    # Fallback for editable installs or non-standard environments.
    __version__ = "0.0.0"


__all__ = [
    "losses",
    "schedule",
    "config",
    "utils",
    "log",
]
