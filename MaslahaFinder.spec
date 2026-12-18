# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for MaslahaFinder (--onefile --windowed).

Builds a standalone Windows executable at ``dist/MaslahaFinder.exe`` with all
bundled read-only corpus, dictionary, and Cairo font assets mapped to match
``core.paths.get_resource_path(...)`` inside ``sys._MEIPASS``.

Usage:
    pyinstaller --noconfirm --clean MaslahaFinder.spec
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(globals().get("SPECPATH", ".")).resolve()
ENTRY_SCRIPT = ROOT / "main.py"
ICON_PATH = ROOT / "assets" / "MaslahaFinder.ico"

# Bundle read-only runtime assets under their exact repository-relative paths
# so core.paths.get_resource_path("data/...") resolves identically in dev and
# frozen (--onefile) execution.
DATAS: list[tuple[str, str]] = []
for _rel_dir in ("data/corpus", "data/dictionaries", "assets"):
    _src_dir = ROOT / _rel_dir
    if _src_dir.exists():
        DATAS.append((str(_src_dir), _rel_dir))

# Explicitly declare dynamically imported modules so frozen builds never fail
# with ModuleNotFoundError at runtime.
HIDDEN_IMPORTS: list[str] = [
    # PySide6 (including QtPrintSupport for QTextDocument + QPrinter PDF export)
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "PySide6.QtPrintSupport",
    "PySide6.QtSvg",
    "PySide6.QtSvgWidgets",
    "shiboken6",
    # pyqtgraph dynamic plugin/exporter modules
    "pyqtgraph",
    "pyqtgraph.graphicsItems",
    "pyqtgraph.graphicsItems.AxisItem",
    "pyqtgraph.graphicsItems.BarGraphItem",
    "pyqtgraph.graphicsItems.PlotDataItem",
    "pyqtgraph.graphicsItems.ViewBox",
    "pyqtgraph.exporters",
    "pyqtgraph.exporters.ImageExporter",
    "pyqtgraph.exporters.SVGExporter",
    # Document parsers (PyMuPDF & python-docx + lxml)
    "fitz",
    "pymupdf",
    "docx",
    "docx.oxml",
    "docx.oxml.ns",
    "docx.shared",
    "lxml",
    "lxml.etree",
    "lxml._elementpath",
    # Numerics
    "numpy",
    "numpy.core._methods",
    "numpy.lib.format",
    # MaslahaFinder core, retrieval, and UI layers
    "core",
    "core.models",
    "core.paths",
    "core.ingestion",
    "core.preprocessing",
    "core.indexer",
    "retrieval",
    "retrieval.engine",
    "retrieval.boolean_search",
    "retrieval.ranked_search",
    "retrieval.wallet_ranker",
    "retrieval.prerequisite_resolver",
    "retrieval.rocchio",
    "retrieval.evaluator",
    "ui",
    "ui.main_window",
    "ui.search_view",
    "ui.wallet_panel",
    "ui.prerequisite_view",
    "ui.exporters",
]

# Exclude heavy unused Qt subsystems and dev/scientific toolkits to minimize
# executable size and accelerate --onefile cold extraction (Decision D14).
EXCLUDES: list[str] = [
    "QtWebEngineCore",
    "Qt3DRender",
    "QtMultimedia",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DAnimation",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQml",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "tkinter",
    "_tkinter",
    "matplotlib",
    "scipy",
    "pandas",
    "IPython",
    "jupyter",
    "pytest",
    "PyInstaller",
]

a = Analysis(
    [str(ENTRY_SCRIPT)],
    pathex=[str(ROOT)],
    binaries=[],
    datas=DATAS,
    hiddenimports=HIDDEN_IMPORTS,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    getattr(a, "zipfiles", []),
    a.datas,
    [],
    name="MaslahaFinder",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ICON_PATH) if ICON_PATH.exists() else None,
)