"""Path resolvers supporting both local development and frozen PyInstaller builds."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def get_project_root() -> Path:
    """Return the root path for bundled read-only assets (handles sys._MEIPASS)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent


def resource_path(relative_path: str | Path) -> Path:
    """Resolve a path to a bundled read-only resource (data, dictionaries, fonts)."""
    return get_project_root() / Path(relative_path)


def get_user_data_dir() -> Path:
    """Return a writable directory for user-specific state (wallet, exports)."""
    if getattr(sys, "frozen", False):
        base = Path(os.environ.get("APPDATA", Path.home())) / "MaslahaFinder"
    else:
        base = get_project_root() / "user_data"
    base.mkdir(parents=True, exist_ok=True)
    return base


def user_data_path(filename: str | Path) -> Path:
    """Resolve a writable file path inside the user data directory."""
    return get_user_data_dir() / Path(filename)