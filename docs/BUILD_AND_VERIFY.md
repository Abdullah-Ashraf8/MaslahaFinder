# MaslahaFinder — Build & Clean-Windows Verification Guide

> **Issue:** #20 (`packaging`) · **Binding Decisions:** D14 (Startup Budget), D15 (Data Trust)
> **Deliverables:** `MaslahaFinder.spec`, `build.ps1`, `docs/BUILD_AND_VERIFY.md`

---

## 1. Packaging Architecture Overview

MaslahaFinder is distributed as a self-contained Windows 10/11 desktop executable (`dist\MaslahaFinder.exe`) built with **PyInstaller** in `--onefile --windowed` mode (`console=False`).

| Packaging Concern            | Implementation                                                                                                                                     | Reason                                                                                                         |
| :--------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------- |
| **Read-Only Bundled Assets** | `MaslahaFinder.spec` bundles `data/corpus` and `data/dictionaries` (including `Cairo-Regular.ttf`) into `sys._MEIPASS/data/...`                    | Matches `core.paths.get_resource_path(...)` with zero path changes between dev and frozen modes                |
| **Writable User State**      | `core.paths.get_user_data_dir()` resolves `%APPDATA%\MaslahaFinder` (or `MASLAHAFINDER_USER_DATA_DIR` / `MASLAHAFINDER_PORTABLE=1`)                | `sys._MEIPASS` is temporary and deleted on exit; wallet, index cache, and exports never write into the bundle  |
| **Explicit Hidden Imports**  | Includes `PySide6.QtPrintSupport`, `PySide6.QtSvg`, `pyqtgraph`, `fitz`, `docx`, `lxml._elementpath`, `numpy`, and `core`/`retrieval`/`ui` modules | Prevents runtime `ModuleNotFoundError` when exporting PDFs (`QPrinter`) or parsing `.pdf`/`.docx` corpus files |
| **Excluded Modules**         | Excludes `QtWebEngineCore`, `Qt3DRender`, `QtMultimedia`, `tkinter`, `matplotlib`, `scipy`, `pandas`, `pytest`                                     | Removes ~180 MB of unused Chromium/3D/multimedia DLLs and speeds up `--onefile` extraction                     |
| **UPX Compression**          | `upx=False`                                                                                                                                        | Prevents Windows Defender false positives on unsigned binaries and avoids double decompression on cold launch  |

---

## 2. Building `dist\MaslahaFinder.exe`

### Prerequisites (Build Machine Only)

- Windows 10 or Windows 11 (x64)
- Python **3.12+** with dependencies installed (`pip install -r requirements-dev.txt`)
- Repository root containing `main.py`, `MaslahaFinder.spec`, `build.ps1`, `data/corpus/`, and `data/dictionaries/`

### Automated Build (Recommended)

From the repository root in PowerShell:

```powershell
# Standard build (runs layer-purity check + headless pytest + PyInstaller)
.\build.ps1

# Build and automatically measure cold/warm startup times in an isolated temp folder
.\build.ps1 -MeasureStartup
```
