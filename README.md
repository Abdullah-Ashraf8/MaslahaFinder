# MaslahaFinder

**Offline-First Bilingual Arabic, English & Franco-Arabic Egyptian Administrative & University Procedures Search Engine**

[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-2EA44F?logo=github&logoColor=white)](https://github.com/Abdullah-Ashraf8/MaslahaFinder/releases/tag/v1.0.0)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![PySide6](https://img.shields.io/badge/UI-PySide6%206.7%2B-41CD52?logo=qt&logoColor=white)
![PyInstaller](https://img.shields.io/badge/Packaging-PyInstaller%206.6%2B-orange)
![pytest](https://img.shields.io/badge/Tests-pytest%208.0%2B-0A9EDC?logo=pytest&logoColor=white)
![Course CS301](https://img.shields.io/badge/Course-CS301%20Information%20Retrieval-8A2BE2)

---

## Download (Pre-Built Windows `.exe`)

If you just want to run **MaslahaFinder** without installing Python:

- **Latest Release:** [`MaslahaFinder v1.0.0`](https://github.com/Abdullah-Ashraf8/MaslahaFinder/releases/tag/v1.0.0)
- **Binary:** `MaslahaFinder.exe` (125 MB standalone Windows 10/11 executable — no Python installation required)
- **First-Launch SmartScreen Note:** Because the executable is unsigned (`codesign_identity=None`), Windows SmartScreen may show a warning on first launch. Click **More info** → **Run anyway** to start the app.
- **Optional Checksum Verification (PowerShell):** Compare the output below against the full SHA-256 digest shown alongside `MaslahaFinder.exe` on the GitHub Releases page:

  ```powershell
  Get-FileHash .\MaslahaFinder.exe -Algorithm SHA256
  ```

---

## Overview & Key Features

Navigating Egyptian government and university procedures—such as military service postponement, criminal record certificates (_Fish w Tashbeeh_ / صحيفة الحالة الجنائية), passport issuance, national IDs, and university enrollment certificates—requires tracking fragmented required papers, fees, processing durations, and multi-hop prerequisite chains across formal Arabic, English, Egyptian dialect, and Franco-Arabic (Arabizi).

**MaslahaFinder** is a 100% offline-first desktop Information Retrieval (IR) application built with Python 3.12+ and PySide6. It indexes curated Egyptian administrative and university procedures locally with zero external web or LLM API dependencies at runtime.

### Key Capabilities

- **Bilingual & Franco-Arabic (Arabizi) Preprocessing, Autocomplete & Script-Aware Typo Correction:**
  - Unicode `NFKC` normalization, Arabic diacritics (`\u064B-\u065F\u0670`) and tatweel (`\u0640`) stripping, character unification (`أ/إ/آ → ا`, `ى → ي`, `ة → ه`), Arabic-Indic digit (`٠-٩`) conversion to ASCII (`0-9`), Arabic/English stopword filtering (including Egyptian dialect fillers such as `عايز`, `ازاي`, `فين`, `محتاج`, `ممكن`), and exception-guarded light stemming (`data/dictionaries/stem_exceptions.txt`, minimum stem length `>= 3` characters).
  - Query-scoped (`is_query=True`) Franco-Arabic transliteration (`data/dictionaries/franco_map.json`, converting digit-letter hybrids like `7ala` and `3ayez` while leaving pure numbers like `143` or `1994` untouched) and weighted synonym expansion (`1.0` original query term, `0.5` expanded synonym via `data/dictionaries/synonyms.json`).
  - Real-time `PrefixTrie` autocomplete (`< 5 ms` across indexed vocabulary, procedure titles, canonical document names, and bilingual aliases).
  - Script-aware Levenshtein _"Did you mean...?"_ query spelling suggestions (`retrieval/engine.py`, `suggest_query_correction()`): Arabic tokens are matched only against Arabic vocabulary terms and Latin tokens only against Latin terms; Boolean operators (`AND`, `OR`, `NOT`), numeric tokens, and tokens shorter than 4 characters are skipped; edit distance is capped dynamically (`min(max_distance, max(1, len(probe) // 3))`, up to `2`); and stopwords or tokens whose preprocessed/stemmed form exists in the index vocabulary are left untouched (avoiding false suggestions such as `"فيش وتشبيه"` → `"فيش تشبيه"`).
- **Positional, Field-Weighted Inverted Index:**
  - Multi-format ingestion (`.json`, `.pdf` via PyMuPDF, `.docx` via `python-docx`) into a positional inverted index cached as UTF-8 JSON (`index_cache.json`) with corpus fingerprinting for sub-second warm startup (`< 1 s`).
  - Field-boosted indexing across six structured procedure fields: `title` (`3.0`), `required_docs` (`2.5`), `authority` (`2.0`), `steps` (`1.0`), `fees_and_time` (`1.0`), and `legal_basis` (`1.0`), maintaining exact 0-based token positions (`tf == sum(field_tfs.values()) == len(positions)`).
- **Three Classic IR Retrieval Models:**
  - **Shunting-Yard Boolean Retrieval:** Evaluates standalone English (`AND`, `OR`, `NOT`, case-insensitive) and Arabic (`و`, `أو`/`او`, `ليس`) operators with precedence `NOT > AND > OR`, parenthesized grouping, implicit `AND` for adjacent terms, and deterministic ascending `doc_id` ordering (`ir_score = 1.0`).
  - **Slides-Exact TF-IDF Cosine Similarity:** Computes field-weighted term frequency $tf_w(t, d) = \sum_f W_f \cdot tf(t, d, f)$, base-10 logarithmic term weights $w(t, d) = 1 + \log_{10}(tf_w)$, base-10 inverse document frequency $\text{idf}(t) = \log_{10}(N / df)$, and L2-normalized cosine similarity.
  - **Field-Weighted Okapi BM25:** Scores documents with $k_1 = 1.2$ and $b = 0.75$ over weighted term frequencies $tf_w(t, d)$ and weighted document lengths $dl_w(d) = \sum_f W_f \cdot len_f(d)$, using strictly positive $\text{idf}_{\text{BM25}} = \ln\!\left(\frac{N - df + 0.5}{df + 0.5} + 1\right)$.
- **My Documents Wallet & Readiness Re-Ranking:**
  - Persistent document ownership checklist (`wallet_state.json`) that computes per-procedure readiness $R(d) = \frac{\vert{}D_{\text{req}} \cap D_{\text{wallet}}\vert{}}{\vert{}D_{\text{req}}\vert{}}$ ($1.0$ when no documents are required) and blends normalized IR scores with readiness:
    $$\text{Score}(d) = \alpha \cdot \widehat{S}_{\text{IR}}(d) + \beta \cdot R(d)$$
    with zero-division-safe min-max normalization and live cross-tab synchronization (`wallet_changed`).
- **Recursive Prerequisite Chain Resolver:**
  - Traverses `produced_by_proc_id` links recursively to produce a topological acquisition plan (prerequisites first, target procedure last), pruning subtrees already satisfied by documents in the user's wallet.
  - Calculates cumulative missing fees in EGP (`total_estimated_fee_egp`), **critical-path duration** across parallel branches (`total_estimated_days`), **sequential duration** (`total_sequential_days`), and missing document counts, with visited-set cycle protection (`cycle_detected` + warnings).
- **Rocchio Relevance Feedback & Offline IR Evaluation Suite:**
  - Interactive `👍` (relevant) and `👎` (non-relevant) feedback refines the TF-IDF query vector via Rocchio's formula ($\mathbf{q}_m = \alpha \mathbf{q}_0 + \frac{\beta}{\vert{}D_r\vert{}}\sum_{d \in D_r}\mathbf{d} - \frac{\gamma}{\vert{}D_{nr}\vert{}}\sum_{d \in D_{nr}}\mathbf{d}$, negative weights clamped to `0.0`).
  - Pure-IR offline evaluation suite (`retrieval/evaluator.py`) computes `P@K`, `Recall`, `F1`, `MAP`, graded/binary `NDCG@K`, Precision-Recall curves, and automated `FailureCase` diagnostics against `data/corpus/eval/queries.json` and `qrels.csv`.
- **Single-Language Bilingual RTL/LTR Desktop UI, Custom Icon & Multi-Format Exporters:**
  - Native PySide6 interface styled with the bundled `Cairo` font (`Cairo-Regular.ttf`) and custom Nile Navy & Emerald Teal application icon (`assets/MaslahaFinder.ico`, `assets/MaslahaFinder.png` loaded via `load_app_icon()`).
  - Instant Arabic (RTL) / English (LTR) switching with strictly single-language titles across Search cards (`ProcedureCard`), Wallet rows (`_WalletRowWidget`), and Prerequisite/Details (`PrerequisiteView`) — no opposite-language subtitles.
  - Metadata filters (authority, channel, max days), normalization-aware snippet highlighting, and exports to **Markdown (`.md`)**, **PDF (`.pdf`)** via `QTextDocument` + `QPrinter`, and **UTF-8 BOM CSV (`.csv`)**.

---

## Screenshots

|                                                                 1. Bilingual Search & Ranked Cards                                                                 |                                                           2. My Documents Wallet                                                           |                                                              3. Prerequisite Chain & Cost Breakdown                                                               |
| :----------------------------------------------------------------------------------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------------------------------------: | :---------------------------------------------------------------------------------------------------------------------------------------------------------------: |
|                                             ![Bilingual Search and Ranked Cards](docs/screenshots/search_view_rtl.png)                                             |                                         ![My Documents Wallet](docs/screenshots/wallet_panel.png)                                          |                                         ![Prerequisite Chain and Cost Breakdown](docs/screenshots/prerequisite_chain.png)                                         |
| _RTL/LTR bilingual search with `PrefixTrie` autocomplete, model selector, metadata filters, readiness bars, highlighted snippets, and `👍`/`👎` Rocchio feedback._ | _Persistent document ownership checklist grouped from `doc_taxonomy.json` with live search filtering and instant cross-tab score updates._ | _Topological prerequisite dependency tree showing owned vs. missing documents, critical-path vs. sequential days, total EGP fees, and step-by-step instructions._ |

---

## System Architecture & Repository Structure

### 3-Layer Acyclic Architecture

MaslahaFinder enforces a strict unidirectional dependency hierarchy (`ui/` $\rightarrow$ `retrieval/` $\rightarrow$ `core/`):

1. **`core/` (Data Models, Ingestion, Preprocessing, Indexing & Paths):** Depends only on the Python standard library, `numpy`, `PyMuPDF` (`fitz`), and `python-docx` (`docx`). Contains zero GUI imports.
2. **`retrieval/` (IR Models, Re-Ranking, Chains, Rocchio, Evaluation & Engine Facade):** Depends only on the Python standard library, `numpy`, and `core.*` via `InvertedIndexProtocol`. Contains zero GUI imports.
3. **`ui/` (PySide6 Desktop Views & Exporters):** Contains zero IR math, stemming, scoring, or filtering logic—communicating exclusively with pure functions exposed by `retrieval/engine.py`, `retrieval/wallet_ranker.py`, `retrieval/prerequisite_resolver.py`, `retrieval/evaluator.py`, and `core/preprocessing.py`. Long-running tasks execute asynchronously on `QThreadPool` (`QRunnable`).

### Read-Only Bundle vs. Persistent User Data Paths

- **Read-Only Bundled Assets (`core.paths.get_resource_path`):** Resolves `data/corpus/`, `data/dictionaries/`, and `assets/` (`MaslahaFinder.ico`, `MaslahaFinder.png`) relative to the repository root in source mode and relative to `sys._MEIPASS` inside a frozen PyInstaller executable.
- **Persistent User Data (`core.paths.get_user_data_dir` / `user_data_path`):** Writes `index_cache.json`, `wallet_state.json`, and `crash.log` to `%APPDATA%\MaslahaFinder` on Windows (configurable via `MASLAHAFINDER_USER_DATA_DIR` or `MASLAHAFINDER_PORTABLE=1`).

### Repository Directory Tree

```text
MaslahaFinder/
├── .github/
│   └── workflows/
│       └── ci.yml                              # GitHub Actions CI (Windows & Ubuntu, layer-purity & UTF-8 gates, pytest)
├── .vscode/
│   └── settings.json                           # Workspace editor settings
├── assets/
│   ├── MaslahaFinder.ico                       # Multi-size Windows application icon (16/32/48/64/256)
│   └── MaslahaFinder.png                       # 256×256 PNG application icon fallback
├── core/
│   ├── __init__.py
│   ├── autocomplete.py                         # Autocomplete query suggestion module
│   ├── indexer.py                              # Positional, field-weighted InvertedIndex & UTF-8 JSON persistence
│   ├── ingestion.py                            # Multi-format corpus loader (JSON, PDF, DOCX) & taxonomy loader
│   ├── models.py                               # Frozen dataclasses & InvertedIndexProtocol
│   ├── paths.py                                # PyInstaller-safe resource & user-data path resolution
│   └── preprocessing.py                        # Arabic/English/Franco normalization, stemmer & Levenshtein
├── data/
│   ├── corpus/
│   │   ├── eval/
│   │   │   ├── labeling_notes.md               # Inter-annotator agreement (Cohen's κ) & resolution notes
│   │   │   ├── qrels.csv                       # Double-labeled graded relevance judgments (0/1/2)
│   │   │   └── queries.json                    # Benchmark evaluation queries (AR, EN, Slang, Franco, Boolean)
│   │   ├── .gitkeep
│   │   ├── doc_taxonomy.json                   # Canonical document definitions, aliases & producer links
│   │   ├── procedures.json                     # Egyptian government & university procedures dataset
│   │   ├── sample_supplementary_procedure.docx # Sample supplementary DOCX procedure document
│   │   └── sample_supplementary_procedure.pdf  # Sample supplementary PDF procedure document
│   └── dictionaries/
│       ├── fonts/
│       │   └── Cairo-Regular.ttf               # Bundled bilingual Arabic/Latin UI font
│       ├── .gitkeep
│       ├── franco_map.json                     # Franco-Arabic (Arabizi) character & phrase mappings
│       ├── stem_exceptions.txt                 # Protected Arabic words excluded from light stemming
│       ├── stopwords_ar.txt                    # Formal & Egyptian dialect Arabic stopwords
│       ├── stopwords_en.txt                    # English stopwords
│       └── synonyms.json                       # Bilingual administrative synonym groups
├── docs/
│   ├── screenshots/
│   │   ├── prerequisite_chain.png              # Prerequisite tree & cost/day breakdown screenshot
│   │   ├── search_view_rtl.png                 # Bilingual RTL search & ranked cards screenshot
│   │   └── wallet_panel.png                    # My Documents Wallet panel screenshot
│   └── BUILD_AND_VERIFY.md                     # Packaging instructions, .exe verification & release guide
├── retrieval/
│   ├── __init__.py
│   ├── boolean_search.py                       # Shunting-Yard Boolean parser & evaluator (AND/OR/NOT, و/أو/ليس)
│   ├── engine.py                               # Pure search orchestration facade, script-aware typo recovery & snippet highlighter
│   ├── evaluator.py                            # Offline IR metrics (P@K, Recall, F1, MAP, NDCG@K) & failure analysis
│   ├── prerequisite_resolver.py                # Recursive dependency graph resolver with cycle detection
│   ├── ranked_search.py                        # Slides-exact TF-IDF (log10) & field-weighted BM25 retrieval
│   ├── rocchio.py                              # Rocchio relevance feedback query vector refinement
│   └── wallet_ranker.py                        # Wallet JSON persistence & readiness blending re-ranker
├── tests/
│   ├── fixtures/
│   │   ├── README.md                           # Hand-calculated golden values for TF-IDF & BM25
│   │   └── toy_corpus.json                     # Hand-calculable 5-procedure / 6-document test corpus
│   ├── __init__.py
│   ├── conftest.py                             # Shared pytest fixtures (toy_docs, toy_taxonomy, toy_index, tmp_user_dir)
│   ├── fakes.py                                # FakeInvertedIndex implementing InvertedIndexProtocol
│   ├── test_audit_regressions.py               # Regression test suite
│   ├── test_autocomplete.py                    # Autocomplete tests
│   ├── test_boolean_search.py                  # Shunting-Yard Boolean operator & edge-case tests
│   ├── test_data_integrity.py                  # Corpus & taxonomy schema, cycle & referential integrity tests
│   ├── test_dictionaries.py                    # Stopwords, synonyms, Franco map & stem exceptions tests
│   ├── test_e2e_workflow.py                    # Full end-to-end headless user journey test
│   ├── test_engine.py                          # Engine facade, filters & Arabic/English snippet highlight tests
│   ├── test_eval_data.py                       # Benchmark queries & qrels referential integrity tests
│   ├── test_indexer.py                         # InvertedIndex invariants, golden math & persistence tests
│   ├── test_ingestion.py                       # JSON, PDF, DOCX ingestion & NFKC normalization tests
│   ├── test_paths_and_models.py                # Path resolution & dataclass serialization tests
│   ├── test_preprocessing.py                   # Bilingual preprocessing, stemmer & Levenshtein tests
│   ├── test_ranked_search.py                   # TF-IDF & BM25 golden score & zero-division guard tests
│   ├── test_rocchio_and_eval.py                # Rocchio vector arithmetic, IR metrics & failure analysis tests
│   ├── test_smoke_ui.py                        # Baseline headless UI smoke tests
│   ├── test_ui_exporters.py                    # Markdown, PDF & UTF-8 BOM CSV export tests
│   ├── test_ui_main_window.py                  # MainWindow RTL/LTR & async runner tests
│   ├── test_ui_search_view.py                  # SearchView query, filter & card rendering tests
│   ├── test_ui_wallet_panel.py                 # WalletPanel persistence & signal tests
│   └── test_wallet_and_chains.py               # Wallet readiness re-ranking & prerequisite chain cycle/day tests
├── ui/
│   ├── __init__.py
│   ├── exporters.py                            # Markdown, PDF (QTextDocument/QPrinter), UTF-8 BOM CSV & portal opener
│   ├── main_window.py                          # Main window shell, Cairo font & icon loader (load_app_icon), RTL/LTR toggle, QThreadPool runner
│   ├── prerequisite_view.py                    # Prerequisite dependency tree, cost/day summary & procedure details
│   ├── search_view.py                          # Bilingual search bar, autocomplete, ranked cards, filters & feedback
│   └── wallet_panel.py                         # Persistent "My Documents Wallet" checklist
├── .gitattributes                              # Git text/line-ending attributes
├── .gitignore                                  # Ignored build/dist, cache & local environment files
├── MaslahaFinder.spec                          # PyInstaller single-file Windows executable specification
├── README.md                                   # Project overview, setup, testing, packaging & team docs
├── build.ps1                                   # Windows PowerShell build automation script
├── main.py                                     # Application entry point, index cache loader & cross-tab signal wiring
├── pytest.ini                                  # pytest configuration
├── requirements-dev.txt                        # Development, testing & PyInstaller dependencies
└── requirements.txt                            # Runtime dependencies
```

---

## Installation & Local Setup (Windows PowerShell)

1. **Clone the repository and enter the project root:**

   ```powershell
   git clone [https://github.com/Abdullah-Ashraf8/MaslahaFinder.git](https://github.com/Abdullah-Ashraf8/MaslahaFinder.git)
   cd MaslahaFinder
   ```

2. **Create and activate a Python 3.12+ virtual environment:**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   ```

3. **Install dependencies:**
   - **Runtime dependencies only** (`PySide6`, `pyqtgraph`, `numpy`, `PyMuPDF`, `python-docx`):

     ```powershell
     pip install -r requirements.txt
     ```

   - **Full development, testing, and packaging dependencies** (includes `requirements.txt` plus `pytest` and `pyinstaller`):

     ```powershell
     pip install -r requirements-dev.txt
     ```

---

## Running the Application

Launch the desktop application from the activated virtual environment:

```powershell
python main.py
```

- **First-Run Index Caching & Warm Startup:** On the first run, `main.py` (`load_or_build_index()`) ingests `data/corpus/` (`procedures.json`, `doc_taxonomy.json`, and any supplementary `.pdf`/`.docx` files), builds the positional inverted index, and saves it alongside a corpus fingerprint to `index_cache.json` inside the user data directory (`%APPDATA%\MaslahaFinder`). On subsequent runs with an unchanged corpus, the index restores from `index_cache.json` in **`< 1 s`** (warm window launch target **`< 5 s`**).
- **Portable Mode:** To store `index_cache.json`, `wallet_state.json`, and `crash.log` locally rather than in `%APPDATA%\MaslahaFinder`, enable portable mode before launching:

  ```powershell
  $env:MASLAHAFINDER_PORTABLE = "1"
  python main.py
  ```

---

## Running Tests & Quality Checks

### Running the `pytest` Suite

- **Windows PowerShell (headless Qt offscreen mode):**

  ```powershell
  $env:QT_QPA_PLATFORM = "offscreen"
  pytest -v
  ```

- **Linux / macOS (matching `.github/workflows/ci.yml`):**

  ```bash
  QT_QPA_PLATFORM=offscreen pytest -v
  ```

  _(On headless Ubuntu/Linux environments, ensure `libegl1`, `libgl1`, `libxkbcommon0`, and `libdbus-1-3` are installed as configured in `.github/workflows/ci.yml`.)_

### Automated CI Quality Gates

Every push and pull request runs `.github/workflows/ci.yml` across `windows-latest` and `ubuntu-latest` on Python `3.12` and enforces two static AST gates before executing `pytest -v`:

1. **Layer-Purity Gate:** Fails the build if any `.py` file under `core/` or `retrieval/` imports `PySide6` or `pyqtgraph` (statically or dynamically).
2. **UTF-8 Encoding Gate:** Fails the build if any non-binary `open()`, `Path.read_text()`, or `Path.write_text()` call inside `core/` or `retrieval/` omits `encoding="utf-8"`.

---

## Building the Standalone Windows `.exe`

Ensure `requirements-dev.txt` (including `pyinstaller>=6.6.0`) is installed.

1. **Close any running instance and regenerate icons (only if missing or changed):**

   ```powershell
   Get-Process MaslahaFinder -ErrorAction SilentlyContinue | Stop-Process -Force
   python generate_icon.py
   Test-Path "assets\MaslahaFinder.ico"
   ```

2. **Build using PyInstaller with the repository spec file (recommended):**

   ```powershell
   pyinstaller --noconfirm --clean MaslahaFinder.spec
   ```

   _(Alternatively, run `.\build.ps1` if using the PowerShell automation wrapper.)_

### Build Output & Runtime Storage

- **Output Executable:** `dist\MaslahaFinder.exe` (~125 MB in `v1.0.0`, unsigned with `codesign_identity=None` — Windows SmartScreen may prompt **More info** → **Run anyway** on first launch).
- **Bundled Assets:** Bundles `data/corpus/`, `data/dictionaries/` (including `Cairo-Regular.ttf`), `assets/` (`MaslahaFinder.ico`, `MaslahaFinder.png`), and `PySide6.QtPrintSupport` while excluding unused modules such as `QtWebEngineCore`, `Qt3DRender`, and `QtMultimedia`.
- **User Data Persistence:** When launched on any Windows machine without Python installed, read-only corpus, dictionary, and icon assets load from PyInstaller's `sys._MEIPASS` extraction directory, while `wallet_state.json`, `index_cache.json`, and `crash.log` persist across sessions in `%APPDATA%\MaslahaFinder`.
- **Verification & Release Guide:** Target startup budgets (`< 1 s` index cache load, `< 5 s` warm window launch), clean-Windows verification steps, and GitHub release instructions are documented in `docs/BUILD_AND_VERIFY.md`.

---

## Team & Contributions

**Course:** CS301 Information Retrieval

| Team Member                 | Student ID |    GitHub Handle    | Role                                        | Module & File Ownership                                                                                                                                                                                                        |
| :-------------------------- | :--------: | :-----------------: | :------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Abdullah Ashraf Taha**    | `2403013`  | `@Abdullah-Ashraf8` | Lead Architect, Corpus & Integration        | `core/models.py`, `core/paths.py`, `data/corpus/procedures.json`, `data/corpus/doc_taxonomy.json`, `main.py`, `generate_icon.py`, `assets/`, `.github/workflows/ci.yml`, `MaslahaFinder.spec`, `build.ps1`, `docs/`            |
| **Abdelrahman Fathy Fathy** | `2403049`  |       `@3br7`       | Bilingual NLP & Indexing Engineer           | `data/dictionaries/*`, `core/ingestion.py`, `core/preprocessing.py`, `core/indexer.py`                                                                                                                                         |
| **Ziad Wael Qasim**         | `2403148`  |          —          | Information Retrieval & Evaluation Engineer | `retrieval/boolean_search.py`, `retrieval/ranked_search.py`, `retrieval/wallet_ranker.py`, `retrieval/prerequisite_resolver.py`, `retrieval/rocchio.py`, `retrieval/evaluator.py`, `retrieval/engine.py`, `data/corpus/eval/*` |
| **Salem Mahgoub Salem**     | `2403010`  |          —          | PySide6 Desktop UI & Export Engineer        | `ui/main_window.py`, `ui/search_view.py`, `ui/wallet_panel.py`, `ui/prerequisite_view.py`, `ui/exporters.py`                                                                                                                   |

---

## Disclaimer

> **معلومات إرشادية — تحقق من الجهة الرسمية قبل التقديم / Informational only — verify with the issuing authority.**
