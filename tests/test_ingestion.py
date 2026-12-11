"""Comprehensive unit and integration tests for core/ingestion.py (Issue #3)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import docx
import pymupdf
import pytest

from core.ingestion import (
    load_corpus,
    load_taxonomy,
    parse_docx_procedure,
    parse_pdf_procedure,
)
from core.models import DocTaxonomyItem, ProcedureDoc
from core.paths import get_resource_path


def _sample_proc_dict(
    doc_id: str = "proc_test_01",
    title_ar: str = "استخراج بطاقة الرقم القومي",
    title_en: str = "National ID Card Issuance",
    authority: str = "قطاع الأحوال المدنية - وزارة الداخلية",
) -> dict:
    return {
        "doc_id": doc_id,
        "title_ar": title_ar,
        "title_en": title_en,
        "authority": authority,
        "channel": "In-Person / Digital Egypt",
        "processing_days": 7,
        "fee_egp": 50.0,
        "required_doc_ids": ["doc_birth_cert_computerized", "doc_national_id_form"],
        "steps": [
            "شراء استمارة بطاقة الرقم القومي من السجل المدني.",
            "تقديم المستندات والتصوير بالسجل المدني.",
        ],
        "fees_and_time": "50 جنيه مصري؛ الاستلام خلال 7 أيام.",
        "legal_basis": "قانون الأحوال المدنية رقم 143 لسنة 1994",
        "source_url": "https://cso.moi.gov.eg/",
        "last_verified": "2026-11-25",
    }


class TestLoadCorpusJSONAndDeduplication:
    def test_empty_and_missing_corpus_dir_return_empty_list(self, tmp_path: Path) -> None:
        empty_dir = tmp_path / "empty_corpus"
        empty_dir.mkdir()
        assert load_corpus(empty_dir) == []

        missing_dir = tmp_path / "does_not_exist"
        assert load_corpus(missing_dir) == []

    def test_skips_doc_taxonomy_json_explicitly(self, tmp_path: Path) -> None:
        taxonomy_payload = [
            {
                "doc_id": "doc_national_id",
                "name_ar": "بطاقة الرقم القومي",
                "name_en": "National ID",
                "aliases": ["بطاقة"],
                "produced_by_proc_id": "proc_test_01",
            }
        ]
        (tmp_path / "doc_taxonomy.json").write_text(
            json.dumps(taxonomy_payload, ensure_ascii=False), encoding="utf-8"
        )
        (tmp_path / "procedures.json").write_text(
            json.dumps([_sample_proc_dict("proc_test_01")], ensure_ascii=False),
            encoding="utf-8",
        )

        docs = load_corpus(tmp_path)
        assert [d.doc_id for d in docs] == ["proc_test_01"]

    def test_duplicate_doc_id_logs_warning_and_first_wins(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        records = [
            _sample_proc_dict("proc_dup", title_ar="النسخة الأولى المعتمدة", title_en="First Version"),
            _sample_proc_dict("proc_dup", title_ar="النسخة الثانية المكررة", title_en="Second Version"),
            _sample_proc_dict("proc_unique", title_ar="إجراء فريد", title_en="Unique Proc"),
        ]
        (tmp_path / "procedures.json").write_text(
            json.dumps(records, ensure_ascii=False), encoding="utf-8"
        )

        with caplog.at_level(logging.WARNING):
            docs = load_corpus(tmp_path)

        assert [d.doc_id for d in docs] == ["proc_dup", "proc_unique"]
        assert docs[0].title_ar == "النسخة الأولى المعتمدة"
        assert docs[0].title_en == "First Version"
        assert any("Duplicate doc_id" in rec.message and "proc_dup" in rec.message for rec in caplog.records)

    def test_malformed_records_and_broken_json_skipped_without_crash(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        mixed_records = [
            _sample_proc_dict("proc_valid_1"),
            {"doc_id": "proc_missing_auth", "title_ar": "بدون جهة", "title_en": "No Authority"},
            {"doc_id": None, "title_ar": "معرف فارغ", "title_en": "Null ID", "authority": "جهة"},
            {
                **_sample_proc_dict("proc_negative_days"),
                "processing_days": -3,
            },
            {
                **_sample_proc_dict("proc_bad_steps"),
                "steps": "not-a-list",
            },
            _sample_proc_dict("proc_valid_2"),
        ]
        (tmp_path / "procedures.json").write_text(
            json.dumps(mixed_records, ensure_ascii=False), encoding="utf-8"
        )
        (tmp_path / "corrupted.json").write_text("{invalid json [", encoding="utf-8")

        with caplog.at_level(logging.WARNING):
            docs = load_corpus(tmp_path)

        assert [d.doc_id for d in docs] == ["proc_valid_1", "proc_valid_2"]
        assert len(caplog.records) >= 5


class TestPDFAndDOCXIngestion:
    def test_parse_pdf_procedure_with_nfkc_arabic_normalization(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "metro_card.pdf"
        font_dir = get_resource_path("data/dictionaries/fonts")
        # Include Arabic presentation forms (\ufefb = ﻻ, \ufe8d = ﺍ) to verify NFKC repair
        presentation_title = "\ufe8dستخراج اشتراك مترو ا\ufefbنفاق للطلاب"
        css = """
        @font-face {
            font-family: "Cairo";
            src: url("Cairo-Regular.ttf");
        }
        body {
            font-family: "Cairo";
            font-size: 11pt;
            line-height: 1.5;
        }
        """
        content = f"""
        <div>
          <p dir="ltr">doc_id: proc_pdf_metro</p>
          <p dir="rtl">title_ar: {presentation_title}</p>
          <p dir="ltr">title_en: Student Metro Subscription Card</p>
          <p dir="rtl">authority: الهيئة القومية للأنفاق - وزارة النقل</p>
          <p dir="ltr">channel: In-Person</p>
          <p dir="ltr">processing_days: 1</p>
          <p dir="ltr">fee_egp: 150.0</p>
          <p dir="ltr">required_doc_ids: doc_national_id, doc_enrollment_cert</p>
          <p dir="rtl">steps:<br/>- شراء استمارة الاشتراك من المحطة.<br/>- اعتماد الاستمارة من شؤون الطلاب.</p>
          <p dir="rtl">fees_and_time: 150 جنيه مصري؛ الاستلام فوري.</p>
          <p dir="rtl">legal_basis: لائحة اشتراكات المترو</p>
          <p dir="ltr">source_url: https://cairometro.gov.eg/</p>
          <p dir="ltr">last_verified: 2026-11-28</p>
        </div>
        """
        with pymupdf.open() as pdf_doc:
            page = pdf_doc.new_page(width=595, height=842)
            page.insert_htmlbox(
                pymupdf.Rect(40, 40, 555, 800),
                content,
                css=css,
                archive=pymupdf.Archive(str(font_dir)),
            )
            pdf_doc.save(str(pdf_path))

        proc = parse_pdf_procedure(pdf_path)
        assert isinstance(proc, ProcedureDoc)
        assert proc.doc_id == "proc_pdf_metro"
        assert proc.title_ar == "استخراج اشتراك مترو الانفاق للطلاب"
        assert "\ufefb" not in proc.title_ar
        assert "\ufe8d" not in proc.title_ar
        assert proc.title_en == "Student Metro Subscription Card"
        assert proc.processing_days == 1
        assert proc.fee_egp == pytest.approx(150.0)
        assert proc.required_doc_ids == ["doc_national_id", "doc_enrollment_cert"]
        assert len(proc.steps) == 2
        assert proc.source_url == "https://cairometro.gov.eg/"
        assert proc.last_verified == "2026-11-28"
        
    def test_parse_docx_procedure_paragraphs_and_nfkc(self, tmp_path: Path) -> None:
        docx_path = tmp_path / "syndicate_reg.docx"
        wdoc = docx.Document()
        # Use presentation form \ufe91 (ﺑ) to verify NFKC normalization on DOCX
        lines = [
            "doc_id: proc_docx_syndicate",
            "title_ar: القيد \ufe91النقابات المهنية المصرية",
            "title_en: Professional Syndicate Registration",
            "authority: النقابة المهنية المختصة",
            "channel: In-Person",
            "processing_days: 7",
            "fee_egp: 500",
            "required_doc_ids: doc_national_id, doc_graduation_cert, doc_criminal_record",
            "steps:",
            "- سحب استمارة القيد من مقر النقابة.",
            "- تقديم أصل شهادة التخرج والفيش الجنائي.",
            "fees_and_time: 500 جنيه مصري؛ الاستلام خلال 7 أيام عمل.",
            "legal_basis: قانون النقابات المهنية",
            "source_url: https://digital.gov.eg/",
            "last_verified: 2026-11-22",
        ]
        for line in lines:
            wdoc.add_paragraph(line)
        wdoc.save(str(docx_path))

        proc = parse_docx_procedure(docx_path)
        assert isinstance(proc, ProcedureDoc)
        assert proc.doc_id == "proc_docx_syndicate"
        assert proc.title_ar == "القيد بالنقابات المهنية المصرية"
        assert "\ufe91" not in proc.title_ar
        assert proc.processing_days == 7
        assert proc.fee_egp == pytest.approx(500.0)
        assert proc.required_doc_ids == [
            "doc_national_id",
            "doc_graduation_cert",
            "doc_criminal_record",
        ]
        assert len(proc.steps) == 2

    def test_parse_docx_table_layout(self, tmp_path: Path) -> None:
        docx_path = tmp_path / "table_proc.docx"
        wdoc = docx.Document()
        table = wdoc.add_table(rows=5, cols=2)
        rows_data = [
            ("doc_id", "proc_docx_table"),
            ("title_ar", "استخراج برنت تأميني"),
            ("title_en", "Social Insurance Printout"),
            ("authority", "الهيئة القومية للتأمين الاجتماعي"),
            ("steps", "تقديم بطاقة الرقم القومي | طباعة البرنت التأميني"),
        ]
        for row, (k, v) in zip(table.rows, rows_data):
            row.cells[0].text = k
            row.cells[1].text = v
        wdoc.save(str(docx_path))

        proc = parse_docx_procedure(docx_path)
        assert proc.doc_id == "proc_docx_table"
        assert proc.title_ar == "استخراج برنت تأميني"
        assert proc.steps == ["تقديم بطاقة الرقم القومي", "طباعة البرنت التأميني"]

    def test_corrupted_pdf_and_docx_raise_on_direct_parse_and_skip_in_load_corpus(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        bad_pdf = tmp_path / "broken.pdf"
        bad_pdf.write_bytes(b"%PDF-1.4 corrupted binary payload")

        bad_docx = tmp_path / "broken.docx"
        bad_docx.write_bytes(b"PK\x03\x04 corrupted zip bytes")

        (tmp_path / "procedures.json").write_text(
            json.dumps([_sample_proc_dict("proc_surviving")], ensure_ascii=False),
            encoding="utf-8",
        )

        with pytest.raises(ValueError):
            parse_pdf_procedure(bad_pdf)

        with pytest.raises(ValueError):
            parse_docx_procedure(bad_docx)

        with caplog.at_level(logging.WARNING):
            docs = load_corpus(tmp_path)

        assert [d.doc_id for d in docs] == ["proc_surviving"]
        assert any("broken.pdf" in rec.message for rec in caplog.records)
        assert any("broken.docx" in rec.message for rec in caplog.records)


class TestLoadTaxonomyAndRealCorpus:
    def test_load_taxonomy_valid_and_error_paths(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        tax_path = tmp_path / "doc_taxonomy.json"
        payload = [
            {
                "doc_id": "doc_id_card",
                "name_ar": "بطاقة الرقم القومي",
                "name_en": "National ID Card",
                "aliases": ["بطاقة"],
                "produced_by_proc_id": "proc_id",
            },
            {
                "doc_id": "doc_id_card",
                "name_ar": "مكرر",
                "name_en": "Duplicate",
                "aliases": [],
                "produced_by_proc_id": None,
            },
            {"doc_id": "doc_bad_missing_names"},
        ]
        tax_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        with caplog.at_level(logging.WARNING):
            taxonomy = load_taxonomy(tax_path)

        assert list(taxonomy.keys()) == ["doc_id_card"]
        assert isinstance(taxonomy["doc_id_card"], DocTaxonomyItem)
        assert taxonomy["doc_id_card"].name_ar == "بطاقة الرقم القومي"

        with pytest.raises(FileNotFoundError):
            load_taxonomy(tmp_path / "nonexistent_taxonomy.json")

        bad_json = tmp_path / "bad_taxonomy.json"
        bad_json.write_text("{corrupt", encoding="utf-8")
        with pytest.raises(ValueError):
            load_taxonomy(bad_json)

    def test_real_project_corpus_and_taxonomy_load_cleanly(self) -> None:
        corpus_dir = get_resource_path("data/corpus")
        taxonomy = load_taxonomy(corpus_dir / "doc_taxonomy.json")
        docs = load_corpus(corpus_dir)

        assert len(taxonomy) >= 35
        # 60 master procedures in procedures.json + 1 supplementary procedure (deduplicated across .docx/.pdf)
        assert len(docs) == 61
        doc_ids = {d.doc_id for d in docs}
        assert "proc_military_postpone_study" in doc_ids
        assert "proc_supp_student_metro_card" in doc_ids