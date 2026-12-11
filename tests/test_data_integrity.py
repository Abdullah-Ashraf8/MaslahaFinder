"""Data integrity, schema, DAG topology, and trust tests for Issue #2A."""

from __future__ import annotations

import json
import unicodedata
from datetime import date
from pathlib import Path

import docx
import pymupdf
import pytest

from core.models import DocTaxonomyItem, ProcedureDoc
from core.paths import get_resource_path

CORPUS_DIR = get_resource_path("data/corpus")
TAXONOMY_PATH = CORPUS_DIR / "doc_taxonomy.json"
PROCEDURES_PATH = CORPUS_DIR / "procedures.json"
FONT_PATH = get_resource_path("data/dictionaries/fonts/Cairo-Regular.ttf")


def _load_taxonomy_items() -> list[DocTaxonomyItem]:
    assert TAXONOMY_PATH.exists(), f"Missing taxonomy file: {TAXONOMY_PATH}"
    raw = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, list), "doc_taxonomy.json must contain a JSON array"
    return [DocTaxonomyItem.from_dict(item) for item in raw]


def _load_procedure_docs() -> list[ProcedureDoc]:
    assert PROCEDURES_PATH.exists(), f"Missing procedures file: {PROCEDURES_PATH}"
    raw = json.loads(PROCEDURES_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, list), "procedures.json must contain a JSON array"
    return [ProcedureDoc.from_dict(item) for item in raw]


class TestTaxonomyAndCorpusSchemas:
    def test_taxonomy_count_and_uniqueness(self) -> None:
        items = _load_taxonomy_items()
        assert len(items) >= 35, f"Expected >= 35 canonical documents, found {len(items)}"

        seen_ids: set[str] = set()
        for item in items:
            assert item.doc_id.startswith("doc_"), f"Invalid taxonomy ID prefix: {item.doc_id}"
            assert item.doc_id not in seen_ids, f"Duplicate taxonomy doc_id: {item.doc_id}"
            seen_ids.add(item.doc_id)

            assert item.name_ar.strip(), f"Empty name_ar for {item.doc_id}"
            assert item.name_en.strip(), f"Empty name_en for {item.doc_id}"
            assert isinstance(item.aliases, list)
            assert all(isinstance(a, str) and a.strip() for a in item.aliases)

    def test_procedures_schema_and_uniqueness(self) -> None:
        procs = _load_procedure_docs()
        assert len(procs) >= 15, f"Expected >= 15 procedures in Part 1, found {len(procs)}"

        seen_ids: set[str] = set()
        for proc in procs:
            assert proc.doc_id.startswith("proc_"), f"Invalid procedure ID prefix: {proc.doc_id}"
            assert proc.doc_id not in seen_ids, f"Duplicate procedure doc_id: {proc.doc_id}"
            seen_ids.add(proc.doc_id)

            assert proc.title_ar.strip(), f"Empty title_ar for {proc.doc_id}"
            assert proc.title_en.strip(), f"Empty title_en for {proc.doc_id}"
            assert proc.authority.strip(), f"Empty authority for {proc.doc_id}"
            assert proc.channel.strip(), f"Empty channel for {proc.doc_id}"
            assert proc.processing_days >= 0, f"Negative processing_days in {proc.doc_id}"
            assert proc.fee_egp >= 0.0, f"Negative fee_egp in {proc.doc_id}"
            assert len(proc.steps) >= 1, f"Missing steps in {proc.doc_id}"
            assert all(step.strip() for step in proc.steps), f"Blank step in {proc.doc_id}"
            assert proc.fees_and_time.strip(), f"Empty fees_and_time in {proc.doc_id}"
            assert proc.legal_basis.strip(), f"Empty legal_basis in {proc.doc_id}"

    def test_d15_source_urls_and_last_verified_dates(self) -> None:
        today = date.today()
        procs = _load_procedure_docs()
        for proc in procs:
            assert proc.source_url.startswith("https://"), (
                f"{proc.doc_id} must have an https:// source_url, got {proc.source_url!r}"
            )
            assert proc.last_verified, f"{proc.doc_id} is missing last_verified"
            verified_date = date.fromisoformat(proc.last_verified)
            assert verified_date <= today, (
                f"{proc.doc_id} has future last_verified date: {verified_date} > {today}"
            )


class TestReferentialIntegrityAndPrerequisiteDAG:
    def test_zero_dangling_references(self) -> None:
        taxonomy_by_id = {item.doc_id: item for item in _load_taxonomy_items()}
        procs_by_id = {proc.doc_id: proc for proc in _load_procedure_docs()}

        # Every required_doc_id in procedures.json must exist in doc_taxonomy.json
        for proc in procs_by_id.values():
            for req_doc_id in proc.required_doc_ids:
                assert req_doc_id in taxonomy_by_id, (
                    f"Dangling required_doc_id {req_doc_id!r} in procedure {proc.doc_id!r}"
                )

        # Every non-null produced_by_proc_id in doc_taxonomy.json must exist in procedures.json
        for item in taxonomy_by_id.values():
            if item.produced_by_proc_id is not None:
                assert item.produced_by_proc_id in procs_by_id, (
                    f"Dangling produced_by_proc_id {item.produced_by_proc_id!r} "
                    f"in taxonomy item {item.doc_id!r}"
                )

    def test_no_cycles_and_at_least_three_depth_ge_3_chains(self) -> None:
        taxonomy_by_id = {item.doc_id: item for item in _load_taxonomy_items()}
        procs_by_id = {proc.doc_id: proc for proc in _load_procedure_docs()}

        memo_depth: dict[str, int] = {}

        def _proc_chain_depth(proc_id: str, active_path: set[str]) -> int:
            if proc_id in active_path:
                pytest.fail(f"Cycle detected in prerequisite graph involving {proc_id!r}")
            if proc_id in memo_depth:
                return memo_depth[proc_id]

            proc = procs_by_id[proc_id]
            if not proc.required_doc_ids:
                memo_depth[proc_id] = 1
                return 1

            next_path = active_path | {proc_id}
            max_child_depth = 0
            for req_doc_id in proc.required_doc_ids:
                producer_proc_id = taxonomy_by_id[req_doc_id].produced_by_proc_id
                if producer_proc_id is None:
                    # Leaf document (obtained manually): contributes depth 1
                    child_depth = 1
                else:
                    child_depth = _proc_chain_depth(producer_proc_id, next_path)
                if child_depth > max_child_depth:
                    max_child_depth = child_depth

            total_depth = 1 + max_child_depth
            memo_depth[proc_id] = total_depth
            return total_depth

        deep_chains: list[str] = []
        for proc_id in sorted(procs_by_id.keys()):
            depth = _proc_chain_depth(proc_id, set())
            if depth >= 3:
                deep_chains.append(proc_id)

        assert len(deep_chains) >= 3, (
            f"Expected at least 3 multi-hop chains of depth >= 3, found {len(deep_chains)}: {deep_chains}"
        )


class TestBundledFontAndSupplementaryDocuments:
    def test_cairo_font_file_present(self) -> None:
        assert FONT_PATH.exists(), f"Missing bundled font: {FONT_PATH}"

    def test_supplementary_pdf_and_docx_files(self) -> None:
        pdf_files = sorted(CORPUS_DIR.glob("*.pdf"))
        docx_files = sorted(CORPUS_DIR.glob("*.docx"))

        assert len(pdf_files) >= 1, (
            "Expected at least 1 sample .pdf in data/corpus/ (run the generator script from #2A)"
        )
        assert len(docx_files) >= 1, (
            "Expected at least 1 sample .docx in data/corpus/ (run the generator script from #2A)"
        )

        for pdf_file in pdf_files:
            with pymupdf.open(str(pdf_file)) as pdf_doc:
                extracted = unicodedata.normalize(
                    "NFKC", "\n".join(page.get_text("text") for page in pdf_doc)
                )
            assert extracted.strip(), f"Empty text extracted from {pdf_file.name}"
            assert "proc_" in extracted, f"Missing procedure identifier in {pdf_file.name}"
            assert any("\u0600" <= ch <= "\u06FF" for ch in extracted), (
                f"Expected Arabic UTF-8 characters in {pdf_file.name}"
            )

        for docx_file in docx_files:
            word_doc = docx.Document(str(docx_file))
            extracted = unicodedata.normalize(
                "NFKC", "\n".join(p.text for p in word_doc.paragraphs)
            )
            assert extracted.strip(), f"Empty text extracted from {docx_file.name}"
            assert "proc_" in extracted, f"Missing procedure identifier in {docx_file.name}"
            assert any("\u0600" <= ch <= "\u06FF" for ch in extracted), (
                f"Expected Arabic UTF-8 characters in {docx_file.name}"
            )

    def test_programmatic_pdf_and_docx_roundtrip_utf8(self, tmp_path: Path) -> None:
        sample_ar = "استخراج اشتراك مترو الأنفاق للطلاب"
        sample_en = "University Student Metro Subscription Card"

        pdf_out = tmp_path / "sample.pdf"
        with pymupdf.open() as pdf_doc:
            page = pdf_doc.new_page()
            page.insert_htmlbox(
                pymupdf.Rect(40, 40, 500, 300),
                f"<p dir='rtl'>{sample_ar}</p><p dir='ltr'>{sample_en}</p>",
            )
            pdf_doc.save(str(pdf_out))

        with pymupdf.open(str(pdf_out)) as pdf_in:
            pdf_text = unicodedata.normalize("NFKC", pdf_in[0].get_text("text"))
        assert "مترو" in pdf_text
        assert sample_en in pdf_text

        docx_out = tmp_path / "sample.docx"
        wdoc = docx.Document()
        wdoc.add_paragraph(sample_ar)
        wdoc.add_paragraph(sample_en)
        wdoc.save(str(docx_out))

        wdoc_in = docx.Document(str(docx_out))
        docx_text = unicodedata.normalize(
            "NFKC", "\n".join(p.text for p in wdoc_in.paragraphs)
        )
        assert sample_ar in docx_text
        assert sample_en in docx_text