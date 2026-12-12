"""Headless offscreen tests for ui/exporters.py (Issue #18)."""

from __future__ import annotations

import csv
import dataclasses
from pathlib import Path

import pytest
from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication

from core.models import (
    EvaluationReport,
    PrerequisiteChain,
    PrerequisiteNode,
    ProcedureDoc,
    QueryMetrics,
)
from retrieval.prerequisite_resolver import resolve_prerequisite_chain
from ui import exporters as exporters_module
from ui.exporters import (
    DEFAULT_PORTAL_URL,
    export_checklist_markdown,
    export_checklist_pdf,
    export_evaluation_csv,
    open_official_portal,
    sanitize_portal_url,
)
from ui.main_window import DISCLAIMER_TEXT as D15_DISCLAIMER_TEXT


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        app = QApplication([])
    return app


def _sample_military_chain(toy_docs, toy_taxonomy):
    docs_by_id = {d.doc_id: d for d in toy_docs}
    target = docs_by_id["proc_military_postpone"]
    # Own doc_personal_photo so the checklist contains BOTH owned and missing markers
    chain = resolve_prerequisite_chain(
        target,
        {"doc_personal_photo"},
        toy_taxonomy,
        docs_by_id,
    )
    return target, chain


class TestMarkdownExporter:
    def test_export_markdown_contains_arabic_icons_dual_days_fee_and_disclaimer(
        self, tmp_path: Path, toy_docs, toy_taxonomy
    ) -> None:
        proc, chain = _sample_military_chain(toy_docs, toy_taxonomy)
        out = export_checklist_markdown(
            proc, chain, toy_taxonomy, tmp_path / "exports" / "checklist.md"
        )
        assert out.is_file()
        content = out.read_text(encoding="utf-8")

        assert proc.title_ar in content
        assert proc.title_en in content
        assert "[OWNED]" in content and "[MISSING]" in content
        assert str(chain.total_estimated_days) in content
        assert str(chain.total_sequential_days) in content
        assert f"{chain.total_estimated_fee_egp:.2f}" in content
        assert proc.legal_basis in content
        assert proc.last_verified in content
        assert D15_DISCLAIMER_TEXT in content
        for step in proc.steps:
            assert step in content

    def test_export_markdown_renders_cycle_warning(
        self, tmp_path: Path, toy_docs, toy_taxonomy
    ) -> None:
        proc = toy_docs[0]
        cyclic_node = PrerequisiteNode(
            doc_id="doc_birth_cert",
            name_ar="شهادة ميلاد",
            name_en="Birth Cert",
            owned=False,
            produced_by_proc_id="proc_birth_cert",
            cycle_detected=True,
        )
        chain = PrerequisiteChain(
            target_doc_id=proc.doc_id,
            tree=[cyclic_node],
            ordered_proc_ids=[proc.doc_id],
            missing_doc_ids=["doc_birth_cert"],
            total_missing_docs=1,
            total_estimated_days=2,
            total_sequential_days=2,
            total_estimated_fee_egp=50.0,
            cycle_detected=True,
            warnings=["Cycle detected at proc_birth_cert"],
        )
        out = export_checklist_markdown(proc, chain, toy_taxonomy, tmp_path / "cyclic.md")
        text = out.read_text(encoding="utf-8")
        assert "CYCLE DETECTED" in text
        assert "Cycle detected at proc_birth_cert" in text


class TestPdfExporter:
    def test_export_pdf_writes_valid_non_empty_pdf_offscreen(
        self, qapp: QApplication, tmp_path: Path, toy_docs, toy_taxonomy
    ) -> None:
        proc, chain = _sample_military_chain(toy_docs, toy_taxonomy)
        out = export_checklist_pdf(proc, chain, toy_taxonomy, tmp_path / "checklist.pdf")
        assert out.is_file()
        raw = out.read_bytes()
        assert len(raw) > 500
        assert raw.startswith(b"%PDF")
        assert b"%%EOF" in raw

    def test_export_pdf_supports_multipage_long_procedures(
        self, qapp: QApplication, tmp_path: Path, toy_docs, toy_taxonomy
    ) -> None:
        proc, chain = _sample_military_chain(toy_docs, toy_taxonomy)
        long_steps = [
            f"الخطوة رقم {i}: مراجعة الشباك المختص واستيفاء الدمغات والتوقيعات المطلوبة — Step {i}"
            for i in range(1, 75)
        ]
        long_proc = dataclasses.replace(proc, steps=long_steps)
        out = export_checklist_pdf(long_proc, chain, toy_taxonomy, tmp_path / "multipage.pdf")
        raw = out.read_bytes()
        assert raw.startswith(b"%PDF")
        assert raw.count(b"/Type /Page") >= 2


class TestCsvExporter:
    def test_export_evaluation_csv_has_utf8_bom_and_arabic_rows(
        self, tmp_path: Path
    ) -> None:
        report = EvaluationReport(
            k=5,
            per_query={
                "bm25": {
                    "q01": QueryMetrics(
                        k=5,
                        precision_at_k=0.8,
                        recall=1.0,
                        f1=0.888889,
                        average_precision=0.95,
                        ndcg_at_k=0.97,
                    )
                },
                "tfidf": {
                    "q01": QueryMetrics(
                        k=5,
                        precision_at_k=0.6,
                        recall=0.75,
                        f1=0.666667,
                        average_precision=0.7,
                        ndcg_at_k=0.72,
                    )
                },
            },
            summary={
                "bm25": {"P@K": 0.8, "Recall": 1.0, "F1": 0.888889, "MAP": 0.95, "NDCG@K": 0.97},
                "tfidf": {"P@K": 0.6, "Recall": 0.75, "F1": 0.666667, "MAP": 0.7, "NDCG@K": 0.72},
            },
            pr_curves={"bm25": [(0.0, 1.0)], "tfidf": [(0.0, 0.7)]},
            query_texts={"q01": "تأجيل التجنيد للطلاب"},
        )

        out = export_evaluation_csv(report, tmp_path / "eval_report.csv")
        assert out.is_file()
        raw_bytes = out.read_bytes()
        # UTF-8 BOM required for Excel Arabic rendering
        assert raw_bytes.startswith(b"\xef\xbb\xbf")

        with open(out, "r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))

        assert len(rows) == 4  # 2 summary rows + 2 per-query rows
        summary_rows = [r for r in rows if r["Section"] == "SUMMARY"]
        query_rows = [r for r in rows if r["Section"] == "PER_QUERY"]
        assert {r["Model"] for r in summary_rows} == {"bm25", "tfidf"}
        assert any(r["Query Text"] == "تأجيل التجنيد للطلاب" for r in query_rows)

    def test_export_evaluation_csv_handles_empty_report(self, tmp_path: Path) -> None:
        empty_report = EvaluationReport(k=5)
        out = export_evaluation_csv(empty_report, tmp_path / "empty.csv")
        raw = out.read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf")
        assert len(raw) > 10


class TestSafePortalLinks:
    @pytest.mark.parametrize(
        "bad_url",
        [
            "",
            "   ",
            "javascript:alert(1)",
            "file:///etc/passwd",
            "ftp://example.com/file",
            "not a url",
            "https://digital.gov.eg/bad space",
        ],
    )
    def test_invalid_or_empty_urls_fallback_to_digital_gov_eg(
        self, monkeypatch: pytest.MonkeyPatch, bad_url: str
    ) -> None:
        opened: list[str] = []

        def _fake_open(qurl: QUrl) -> bool:
            opened.append(qurl.toString())
            return True

        monkeypatch.setattr(QDesktopServices, "openUrl", staticmethod(_fake_open))
        assert sanitize_portal_url(bad_url) == DEFAULT_PORTAL_URL
        assert open_official_portal(bad_url) is True
        assert opened == [DEFAULT_PORTAL_URL]

    def test_valid_https_url_is_preserved(self, monkeypatch: pytest.MonkeyPatch) -> None:
        opened: list[str] = []
        monkeypatch.setattr(
            QDesktopServices,
            "openUrl",
            staticmethod(lambda qurl: (opened.append(qurl.toString()) or True)),
        )
        target = "https://digital.gov.eg/categories/5ce6953967c103242acc1228"
        assert open_official_portal(target) is True
        assert opened == [target]


def test_exporters_module_has_no_ir_math_imports() -> None:
    source = Path(exporters_module.__file__).read_text(encoding="utf-8")
    imports = [
        line.strip()
        for line in source.splitlines()
        if line.lstrip().startswith(("import ", "from "))
    ]
    forbidden = (
        "retrieval.ranked_search",
        "retrieval.boolean_search",
        "retrieval.rocchio",
        "core.indexer",
        "core.preprocessing",
    )
    assert not [line for line in imports if any(f in line for f in forbidden)]