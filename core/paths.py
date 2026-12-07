"""Path resolvers supporting both local development and frozen PyInstaller builds.

Two strictly separate locations exist:

* **Bundled, read-only assets** (``data/corpus``, ``data/dictionaries``, fonts)
  -> :func:`get_resource_path`.  Inside a ``PyInstaller --onefile`` executable
  these live in the temporary ``sys._MEIPASS`` folder; in development they live
  in the project root.
* **User-writable files** (``wallet_state.json``, ``index_cache.json``,
  ``exports/``) -> :func:`get_user_data_dir` / :func:`user_data_path`.  Never
  write into ``sys._MEIPASS`` (it is deleted when the program exits).

This module is pure standard library (no ``PySide6``).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath

APP_NAME = "MaslahaFinder"
PORTABLE_ENV_VAR = "MASLAHAFINDER_PORTABLE"
USER_DATA_OVERRIDE_ENV_VAR = "MASLAHAFINDER_USER_DATA_DIR"

__all__ = [
    "APP_NAME",
    "PORTABLE_ENV_VAR",
    "USER_DATA_OVERRIDE_ENV_VAR",
    "get_project_root",
    "get_resource_path",
    "resource_path",
    "get_user_data_dir",
    "user_data_path",
]


def _safe_relative(relative_path: str | os.PathLike[str]) -> PurePath:
    """Validate that ``relative_path`` is relative and cannot escape its base."""
    text = os.fspath(relative_path)
    # Parse with Windows rules too (they understand both "/" and "\\" plus drive
    # letters), so the checks behave identically on every OS.
    win = PureWindowsPath(text)
    if PurePosixPath(text).anchor or win.anchor:
        raise ValueError(f"Expected a relative path, got absolute path: {relative_path!r}")
    if ".." in win.parts:
        raise ValueError(f"Path must not contain '..': {relative_path!r}")
    return PurePath(*win.parts)


def get_project_root() -> Path:
    """Return the root of the bundled read-only assets.

    ``sys._MEIPASS`` (set by PyInstaller) wins when present; otherwise the
    repository root (the parent of ``core/``) is used.
    """
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    return Path(__file__).resolve().parent.parent


def get_resource_path(relative_path: str | os.PathLike[str]) -> Path:
    """Resolve a bundled read-only asset, e.g. ``"data/corpus/procedures.json"``.

    Raises ``ValueError`` for absolute paths or paths containing ``..``.
    """
    return get_project_root() / Path(_safe_relative(relative_path))


def resource_path(relative_path: str | os.PathLike[str]) -> Path:
    """Backward-compatible alias of :func:`get_resource_path`."""
    return get_resource_path(relative_path)


def _app_dir() -> Path:
    """Folder next to the executable (frozen) or the project root (source)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _is_truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _candidate_user_dirs() -> list[Path]:
    """Ordered preference list of writable user-data folders."""
    override = os.environ.get(USER_DATA_OVERRIDE_ENV_VAR)
    if override:
        return [Path(override)]

    candidates: list[Path] = []
    if _is_truthy(os.environ.get(PORTABLE_ENV_VAR)):
        candidates.append(_app_dir() / "user_data")
    elif sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
        candidates.append(base / APP_NAME)
    else:  # development on Linux / macOS
        candidates.append(_app_dir() / "user_data")
    return candidates


def _ensure_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    return path.is_dir() and os.access(path, os.W_OK)


def get_user_data_dir() -> Path:
    """Return a writable folder for runtime state, creating it if needed.

    Resolution order:

    1. ``MASLAHAFINDER_USER_DATA_DIR`` (explicit override).
    2. ``<app dir>/user_data`` when ``MASLAHAFINDER_PORTABLE`` is truthy.
    3. ``%APPDATA%/MaslahaFinder`` on Windows.
    4. ``<project root>/user_data`` when developing on other platforms.

    If the chosen folder cannot be created or written to, falls back to
    ``<system temp>/MaslahaFinder`` so the app never crashes on permissions.
    """
    for candidate in _candidate_user_dirs():
        if _ensure_writable_dir(candidate):
            return candidate
    fallback = Path(tempfile.gettempdir()) / APP_NAME
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def user_data_path(filename: str | os.PathLike[str]) -> Path:
    """Resolve a writable file path inside :func:`get_user_data_dir`.

    Sub-folders (e.g. ``"exports/report.md"``) are allowed and created.
    Raises ``ValueError`` for absolute paths or paths containing ``..``.
    """
    rel = _safe_relative(filename)
    target = get_user_data_dir() / Path(rel)
    if len(rel.parts) > 1:
        target.parent.mkdir(parents=True, exist_ok=True)
    return target