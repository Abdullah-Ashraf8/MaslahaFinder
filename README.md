# MaslahaFinder — دليل الإجراءات والمصالح الحكومية

Offline-first bilingual (**Arabic**, **English**, and **Egyptian Franco-Arabic**) Information Retrieval desktop application built from scratch for **CS301 — Information Retrieval**. MaslahaFinder helps citizens and students search Egyptian administrative and university procedures by the documents they already own, compute readiness scores, resolve prerequisite paperwork chains, and inspect every IR ranking calculation step by step.

---

## Team Members & Module Ownership

| Role          | Name                                       | Student ID | Owned Layer / Responsibilities                                                                                      |
| :------------ | :----------------------------------------- | :--------- | :------------------------------------------------------------------------------------------------------------------ |
| **M1 (Lead)** | Abdullah Ashraf Taha (`@Abdullah-Ashraf8`) | `2403013`  | Architecture, `core/models.py`, `core/paths.py`, `main.py`, CI/Testing, & `.exe` Packaging                          |
| **M2**        | Abdelrahman Fathy Fathy (`3br7`)           | `2403049`  | `core/` — Multi-format ingestion, Arabic/English/Franco preprocessing, synonyms, & inverted index                   |
| **M3**        | Ziad Wael Qasim                            | `2403148`  | `retrieval/` — Boolean parser, Slides-Exact TF-IDF, BM25, Wallet Ranker, Prerequisite Chains, Rocchio, & Evaluation |
| **M4**        | Salem Mahgoub Salem                        | `2403010`  | `ui/` — PySide6 RTL/LTR interface, My Documents Wallet, Chain Visualizer, `pyqtgraph` X-Ray Analytics, & Exports    |

---

## Core IR Features

- **Bilingual & Franco-Arabic Pipeline:** Unicode `NFKC` normalization, Arabic letter unification (`أ/إ/آ → ا`, `ى → ي`, `ة → ه`), diacritics/tatweel stripping, switchable light stemmer, Franco-Arabic transliteration (`tagneed → تجنيد`, `fish w tashbeeh → فيش وتشبيه`), and administrative synonym expansion.
- **Field-Weighted Inverted Index:** Positional and field-boosted postings across `title`, `authority`, `required_docs`, `steps`, `fees_and_time`, and `legal_basis`.
- **Multiple Retrieval Models:**
  - **Boolean Search:** Shunting-yard parser supporting `AND`, `OR`, `NOT`, Arabic operators (`و`, `أو`, `ليس`), and parentheses.
  - **Slides-Exact TF-IDF + Cosine Similarity:** $w_{t,d} = 1 + \log_{10}(\text{tf}_{t,d})$ and $\text{idf}_t = \log_{10}(N / \text{df}_t)$.
  - **BM25 Ranking:** Tunable $k_1, b$ parameters with field boosts.
- **My Documents Wallet & Readiness Ranking:** Persist owned documents locally and rank procedures by combining IR relevance with document completion ratio.
- **Prerequisite Document Chains:** Recursively resolves missing documents that require other procedures first, summing total days and fees.
- **Rocchio Relevance Feedback & IR X-Ray Inspector:** Interactive `👍/👎` query vector refinement and step-by-step `pyqtgraph` math/evaluation charts (`P@K`, `Recall`, `F1`, `MAP`, `NDCG`).

---

## Project Structure

```text
MaslahaFinder/
├── main.py                     # Desktop app entry point
├── requirements.txt            # Runtime dependencies
├── requirements-dev.txt        # Testing & PyInstaller dependencies
├── MaslahaFinder.spec          # PyInstaller packaging specification
├── data/
│   ├── corpus/                 # Egyptian administrative procedures (JSON, PDF, DOCX)
│   └── dictionaries/           # Stopwords, Franco-Arabic map, synonyms, doc taxonomy
├── core/                       # Data models, paths, ingestion, preprocessing, inverted index
├── retrieval/                  # Boolean, TF-IDF, BM25, wallet ranker, chains, Rocchio, metrics
├── ui/                         # PySide6 windows, panels, pyqtgraph charts, exporters
└── tests/                      # Automated pytest suite
```
