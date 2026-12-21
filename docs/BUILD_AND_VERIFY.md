# MaslahaFinder — Build & Clean-Windows Verification Guide

> **Issue:** #20 (`packaging`) · **Binding Decisions:** D14 (Startup Budget), D15 (Data Trust)
> **Deliverables:** `MaslahaFinder.spec`, `build.ps1`, `generate_icon.py`, `assets/MaslahaFinder.{ico,png}`, `docs/BUILD_AND_VERIFY.md`

---

## 1. Packaging Architecture Overview

MaslahaFinder is distributed as a self-contained Windows 10/11 desktop executable (`dist\MaslahaFinder.exe`) built with **PyInstaller** in `--onefile --windowed` mode (`console=False`).

| Packaging Concern            | Implementation                                                                                                                                                                                                                                                        | Reason                                                                                                         |
| :--------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------- |
| **Read-Only Bundled Assets** | `MaslahaFinder.spec` bundles `data/corpus`, `data/dictionaries` (including `Cairo-Regular.ttf`), and `assets` (`MaslahaFinder.ico`, `MaslahaFinder.png`) into `sys._MEIPASS/...`                                                                                      | Matches `core.paths.get_resource_path(...)` with zero path changes between dev and frozen modes                |
| **Application Icon**         | `generate_icon.py` renders `assets/MaslahaFinder.ico` (16/32/48/64/256) and `assets/MaslahaFinder.png` via PySide6 + `struct`; `MaslahaFinder.spec` passes `assets/MaslahaFinder.ico` to `EXE(..., icon=...)`, and `ui/main_window.py` loads it via `load_app_icon()` | Displays the custom Nile Navy & Emerald Teal icon in both Windows Explorer and the running window title bar    |
| **Writable User State**      | `core.paths.get_user_data_dir()` resolves `%APPDATA%\MaslahaFinder` (or `MASLAHAFINDER_USER_DATA_DIR` / `MASLAHAFINDER_PORTABLE=1`)                                                                                                                                   | `sys._MEIPASS` is temporary and deleted on exit; wallet, index cache, and exports never write into the bundle  |
| **Explicit Hidden Imports**  | Includes `PySide6.QtPrintSupport`, `PySide6.QtSvg`, `pyqtgraph`, `fitz`, `docx`, `lxml._elementpath`, `numpy`, and `core`/`retrieval`/`ui` modules                                                                                                                    | Prevents runtime `ModuleNotFoundError` when exporting PDFs (`QPrinter`) or parsing `.pdf`/`.docx` corpus files |
| **Excluded Modules**         | Excludes `QtWebEngineCore`, `Qt3DRender`, `QtMultimedia`, `tkinter`, `matplotlib`, `scipy`, `pandas`, `pytest`                                                                                                                                                        | Removes ~180 MB of unused Chromium/3D/multimedia DLLs and speeds up `--onefile` extraction                     |
| **UPX Compression**          | `upx=False`                                                                                                                                                                                                                                                           | Prevents Windows Defender false positives on unsigned binaries and avoids double decompression on cold launch  |
| **Code Signing**             | `codesign_identity=None` (unsigned executable)                                                                                                                                                                                                                        | Release notes must instruct users to click **More info** → **Run anyway** if Windows SmartScreen prompts       |

---

## 2. Building `dist\MaslahaFinder.exe`

### Prerequisites (Build Machine Only)

- Windows 10 or Windows 11 (x64)
- Python **3.12+** with dependencies installed (`pip install -r requirements-dev.txt`)
- Repository root containing `main.py`, `MaslahaFinder.spec`, `build.ps1`, `generate_icon.py`, `assets/MaslahaFinder.ico`, `assets/MaslahaFinder.png`, `data/corpus/`, and `data/dictionaries/`

### Step 2.1 — Pre-Build Checks & Icon Generation

Close any running instance of the old executable so Windows does not lock `dist\MaslahaFinder.exe`, and ensure the icon files exist before running PyInstaller:

```powershell
Set-Location "E:\Final Projects\MaslahaFinder"
Get-Process MaslahaFinder -ErrorAction SilentlyContinue | Stop-Process -Force

# Run only if assets/MaslahaFinder.ico or assets/MaslahaFinder.png is missing or updated
python generate_icon.py

Test-Path "assets\MaslahaFinder.ico"
Test-Path "assets\MaslahaFinder.png"
```

Both `Test-Path` checks must return `True`. If `assets/MaslahaFinder.ico` is missing, `MaslahaFinder.spec` falls back to `icon=None` and the bundled executable ships without an icon.

### Step 2.2 — Direct PyInstaller Build (Recommended)

Use the spec file directly without extra `--onefile` or `--windowed` CLI flags (both are already set in `MaslahaFinder.spec`):

```powershell
# Confirm PyInstaller is installed in your active environment (or replace python with your .venv path)
python -m PyInstaller --version

# Build dist\MaslahaFinder.exe cleanly
python -m PyInstaller --noconfirm --clean MaslahaFinder.spec
```

_(If running from a separate virtual environment, invoke `& "<path-to-.venv>\Scripts\python.exe" -m PyInstaller --noconfirm --clean MaslahaFinder.spec`.)_

### Step 2.3 — Automated Build (`build.ps1`)

From the repository root in PowerShell:

```powershell
# Standard build (runs layer-purity check + headless pytest + PyInstaller)
.\build.ps1

# Build and automatically measure cold/warm startup times in an isolated temp folder
.\build.ps1 -MeasureStartup
```

### Troubleshooting Missing-Module Errors

If the frozen executable shows a `ModuleNotFoundError` dialog on launch (for example, `core.autocomplete` imported from `ui/search_view.py` if PyInstaller ever misses it during static analysis), add the missing module name to `HIDDEN_IMPORTS` in `MaslahaFinder.spec` and rerun Step 2.2.

---

## 3. Clean-Windows Verification Checklist

Run `.\dist\MaslahaFinder.exe` (ideally on a clean Windows machine or fresh user profile without Python installed) and verify:

- [ ] **Clean Startup:** Launches with no `ModuleNotFoundError` or unhandled exception dialog.
- [ ] **Application Icon:** The Nile Navy & Emerald Teal icon appears in the window title bar (Windows Explorer may briefly cache an older thumbnail after overwriting in place; moving or renaming the file refreshes it).
- [ ] **Single-Language Titles:** Search `فيش وتشبيه` and open its Details view. Confirm Arabic-only titles in Arabic mode and English-only titles in English mode across Search cards, Wallet rows, and Prerequisites & Details.
- [ ] **Script-Aware Typo Suggestions:** Confirm `فيش وتشبيه` displays results with **no** false `"هل تقصد: فيش تشبيه ؟"` banner, while a real typo such as `فيشش وتشبيه` still triggers a suggestion.
- [ ] **Persistent Storage & Portable Mode:** Confirm `index_cache.json`, `wallet_state.json`, and `crash.log` are written to `%APPDATA%\MaslahaFinder` by default (or locally when `$env:MASLAHAFINDER_PORTABLE = "1"`).
- [ ] **Startup Budget (D14):** Index cache load `< 1 s`; warm window launch `< 5 s`.
- [ ] **Data Trust Notice (D15):** Informational disclaimer remains visible (`معلومات إرشادية — تحقق من الجهة الرسمية قبل التقديم / Informational only — verify with the issuing authority.`).

---

## 4. Publishing a GitHub Release (`v1.0.0` Workflow)

Do **not** commit `build/` or `dist/` to Git. Publish `dist\MaslahaFinder.exe` as a GitHub Release asset using GitHub CLI (`gh`):

### Step 4.1 — Push Commits & Check Existing Releases

```powershell
Set-Location "E:\Final Projects\MaslahaFinder"
Test-Path "dist\MaslahaFinder.exe"
git status
git push
gh release list
```

### Step 4.2 — Create Release & Upload `MaslahaFinder.exe`

Write release notes to a UTF-8 temp file (`--notes-file`) rather than passing a multi-line `--notes` string directly, which avoids Windows PowerShell 5.1 quoting quirks that can drop markdown sections:

```powershell
@'
Standalone Windows executable (no Python installation required).

### Changes
- Removed opposite-language subtitles across Search, Wallet, and Prerequisites & Details so each view displays only the active UI language.
- Fixed false "Did you mean" typo suggestions for valid prefixed/inflected Arabic terms (e.g., "فيش وتشبيه") and stopwords.
- Added and bundled the MaslahaFinder application icon (`assets/MaslahaFinder.ico`, `assets/MaslahaFinder.png`).

### Usage
Download `MaslahaFinder.exe` and double-click to launch.
Note: Because the executable is unsigned, Windows SmartScreen may show a warning on first launch (click **More info** -> **Run anyway**).
'@ | Set-Content -Path "$env:TEMP\mf_notes.md" -Encoding utf8

# Replace v1.0.0 with the next tag (e.g., v1.0.1) for future releases
gh release create v1.0.0 "dist\MaslahaFinder.exe" `
    --title "MaslahaFinder v1.0.0" `
    --notes-file "$env:TEMP\mf_notes.md"

Remove-Item "$env:TEMP\mf_notes.md"
```

> **Windows PowerShell tip:** While uploading a ~125 MB binary, `gh` displays a loading spinner with no percentage bar. Do not click inside the PowerShell window—entering QuickEdit **Select** mode (`Select Windows PowerShell` in the title bar) pauses terminal redraws. If it happens, press **`Esc`** or **`Enter`** once to unfreeze it.

### Step 4.3 — Verify or Replace Assets

- Open the release in your browser (`gh release view v1.0.0 --web`) and confirm `MaslahaFinder.exe` (~125 MB on `v1.0.0`, commit `be0a42f`), its SHA-256 checksum, and source archives appear under **Assets**.
- To replace an existing release binary without creating a new tag:

  ```powershell
  gh release upload v1.0.0 "dist\MaslahaFinder.exe" --clobber
  ```
