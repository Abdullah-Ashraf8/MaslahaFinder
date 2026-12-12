"""Issue #1 tests: dataclass contracts in ``core.models`` and ``core.paths``."""

from __future__ import annotations

import ast
import dataclasses
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest 

from core import models, paths
from core.models import (
    DocTaxonomyItem,
    IndexStats,
    Posting,
    ProcedureDoc,
    SearchResult,
    TermScoreDetail,
    TraceStep,
    WalletItem,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_VARS = (paths.PORTABLE_ENV_VAR, paths.USER_DATA_OVERRIDE_ENV_VAR, "APPDATA")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def make_proc(**overrides: object) -> ProcedureDoc:
    base: dict[str, object] = dict(
        doc_id="proc_national_id_renew",
        title_ar="تجديد بطاقة الرقم القومي",
        title_en="National ID Card Renewal",
        authority="قطاع الأحوال المدنية - وزارة الداخلية",
        channel="In-Person / Digital Egypt",
        processing_days=7,
        fee_egp=50,
        required_doc_ids=["doc_old_national_id", "doc_renewal_form"],
        steps=["شراء استمارة التجديد", "تقديم البطاقة السابقة"],
        fees_and_time="50 جنيه (7 أيام)",
        legal_basis="قانون الأحوال المدنية رقم 143 لسنة 1994",
        source_url="https://digital.gov.eg/",
        last_verified="2026-11-20",
    )
    base.update(overrides)
    return ProcedureDoc(**base)  # type: ignore[arg-type]


# =========================================================================== #
# models: construction, typing, immutability
# =========================================================================== #
def test_all_eight_models_exist_and_are_dataclasses() -> None:
    names = [
        "ProcedureDoc", "DocTaxonomyItem", "Posting", "IndexStats",
        "WalletItem", "TermScoreDetail", "SearchResult", "TraceStep",
    ]  # fmt: skip
    for name in names:
        cls = getattr(models, name)
        assert dataclasses.is_dataclass(cls), name
        assert callable(getattr(cls, "from_dict")) and callable(getattr(cls, "to_dict"))


def test_exact_field_names_match_project_overview() -> None:
    def names(cls: type) -> list[str]:
        return [f.name for f in dataclasses.fields(cls)]

    assert names(ProcedureDoc) == [
        "doc_id", "title_ar", "title_en", "authority", "channel", "processing_days",
        "fee_egp", "required_doc_ids", "steps", "fees_and_time", "legal_basis",
        "source_url", "last_verified", "authority_en", "steps_en", "fees_and_time_en",
        "legal_basis_en",
    ]  # fmt: skip
    assert names(DocTaxonomyItem) == [
        "doc_id", "name_ar", "name_en", "aliases", "produced_by_proc_id",
    ]  # fmt: skip
    assert names(Posting) == ["doc_id", "tf", "field_tfs", "positions"]
    assert names(IndexStats) == [
        "num_docs", "vocab_size", "avg_doc_length", "field_avg_lengths",
        "df_table", "idf_table",
    ]  # fmt: skip
    assert names(WalletItem) == ["doc_id", "name_ar", "name_en", "owned"]
    assert names(TermScoreDetail) == [
        "term", "is_synonym", "expansion_weight", "tf", "df", "idf",
        "field_contributions", "term_score",
    ]  # fmt: skip
    assert names(SearchResult) == [
        "doc", "ir_score", "readiness_score", "final_score", "matched_terms",
        "owned_doc_ids", "missing_doc_ids", "term_details", "snippet",
    ]  # fmt: skip
    assert names(TraceStep) == ["step_index", "stage", "description", "payload"]


def test_every_field_is_type_annotated() -> None:
    for cls in (ProcedureDoc, DocTaxonomyItem, Posting, IndexStats, WalletItem,
                TermScoreDetail, SearchResult, TraceStep):  # fmt: skip
        for f in dataclasses.fields(cls):
            assert f.type not in (None, dataclasses.MISSING), f"{cls.__name__}.{f.name}"


@pytest.mark.parametrize(
    "instance",
    [
        make_proc(),
        DocTaxonomyItem("doc_x", "ا", "x"),
        Posting("p", 1),
        TermScoreDetail("tagneed"),
        TraceStep(0, "stage", "desc"),
    ],
)
def test_frozen_models_reject_mutation(instance: object) -> None:
    first_field = dataclasses.fields(instance)[0].name  # type: ignore[arg-type]
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(instance, first_field, "changed")


def test_mutable_models_allow_pipeline_updates() -> None:
    res = SearchResult(doc=make_proc(), ir_score=0.5)
    res.final_score = 0.9
    assert res.final_score == 0.9
    item = WalletItem("doc_a", "أ", "A")
    item.owned = True
    assert item.owned is True
    stats = IndexStats()
    stats.num_docs = 55
    assert stats.num_docs == 55


def test_defaults_and_no_shared_mutable_defaults() -> None:
    a = ProcedureDoc("a", "ا", "A", "auth")
    b = ProcedureDoc("b", "ب", "B", "auth")
    assert a.required_doc_ids == [] and a.required_doc_ids is not b.required_doc_ids
    s1, s2 = IndexStats(), IndexStats()
    assert s1.df_table is not s2.df_table and s1.num_docs == 0
    assert DocTaxonomyItem("d", "ا", "A").produced_by_proc_id is None
    assert SearchResult(doc=a).term_details == []


# =========================================================================== #
# models: serialisation
# =========================================================================== #
def _full_search_result() -> SearchResult:
    return SearchResult(
        doc=make_proc(),
        ir_score=1.2345,
        readiness_score=0.5,
        final_score=0.8641,
        matched_terms=["تجنيد", "tagneed"],
        owned_doc_ids=["doc_old_national_id"],
        missing_doc_ids=["doc_renewal_form"],
        term_details=[
            TermScoreDetail(
                term="تجنيد", is_synonym=True, expansion_weight=0.5, tf=5, df=4,
                idf=1.138303, field_contributions={"title": 3.0, "steps": 2.0},
                term_score=1.1383,
            )
        ],  # fmt: skip
        snippet="…تجنيد…",
    )


@pytest.mark.parametrize(
    "instance",
    [
        make_proc(),
        DocTaxonomyItem("doc_a", "بطاقة", "ID", ["كارنيه", "id card"], "proc_x"),
        Posting("proc_a", 5, {"title": 1, "steps": 2}, [1, 4, 19]),
        IndexStats(55, 642, 48.6, {"title": 3.0}, {"تجنيد": 4}, {"تجنيد": 1.138303}),
        WalletItem("doc_a", "صورة شخصية", "Personal photo", True),
        TermScoreDetail("t", False, 1.0, 2, 3, 0.5, {"title": 1.5}, 0.75),
        _full_search_result(),
        TraceStep(3, "tokenize", "Normalized", {"tokens": ["تجنيد"], "n": 1}),
    ],
)
def test_round_trip_through_real_json_with_arabic(instance: object) -> None:
    as_dict = instance.to_dict()  # type: ignore[attr-defined]
    text = json.dumps(as_dict, ensure_ascii=False)  # must be JSON serialisable
    restored = type(instance).from_dict(json.loads(text))  # type: ignore[attr-defined]
    assert restored == instance


def test_to_dict_is_plain_deep_copy() -> None:
    proc = make_proc()
    d = proc.to_dict()
    assert type(d) is dict and d["required_doc_ids"] == proc.required_doc_ids
    d["required_doc_ids"].append("hacked")
    d["title_ar"] = "x"
    assert "hacked" not in proc.required_doc_ids and proc.title_ar != "x"
    res = _full_search_result().to_dict()
    assert type(res["doc"]) is dict and type(res["term_details"][0]) is dict


def test_from_dict_does_not_alias_input_and_coerces_numbers() -> None:
    raw = {
        "doc_id": "p", "title_ar": "ا", "title_en": "A", "authority": "x",
        "processing_days": "7", "fee_egp": 50, "required_doc_ids": ["d1"],
    }  # fmt: skip
    proc = ProcedureDoc.from_dict(raw)
    raw["required_doc_ids"].append("d2")
    assert proc.required_doc_ids == ["d1"]
    assert proc.processing_days == 7 and isinstance(proc.fee_egp, float)


def test_from_dict_ignores_unknown_keys_and_uses_defaults_for_null() -> None:
    proc = ProcedureDoc.from_dict(
        {"doc_id": "p", "title_ar": "ا", "title_en": "A", "authority": "x",
         "channel": None, "extra_field": 1}  # fmt: skip
    )
    assert proc.channel == "In-Person" and not hasattr(proc, "extra_field")


def test_from_dict_missing_required_lists_all_names() -> None:
    with pytest.raises(ValueError) as exc:
        ProcedureDoc.from_dict({"doc_id": "p"})
    msg = str(exc.value)
    assert "title_ar" in msg and "title_en" in msg and "authority" in msg
    with pytest.raises(ValueError):
        Posting.from_dict({"doc_id": "p"})  # tf missing


def test_from_dict_rejects_non_mapping() -> None:
    with pytest.raises(TypeError):
        ProcedureDoc.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]


def test_search_result_from_dict_accepts_already_built_objects() -> None:
    res = SearchResult.from_dict({"doc": make_proc(), "term_details": [TermScoreDetail("t")]})
    assert res.doc.doc_id == "proc_national_id_renew" and res.term_details[0].term == "t"


def test_optional_taxonomy_link_round_trips_none() -> None:
    item = DocTaxonomyItem.from_dict({"doc_id": "d", "name_ar": "ا", "name_en": "A"})
    assert item.produced_by_proc_id is None
    assert item.to_dict()["produced_by_proc_id"] is None


# =========================================================================== #
# layer purity: no Qt / pyqtgraph in core/ or retrieval/
# =========================================================================== #
def test_models_and_paths_import_without_qt_in_clean_interpreter() -> None:
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import core.models, core.paths;"
        "bad=[m for m in sys.modules if m.split('.')[0] in ('PySide6','pyqtgraph','PyQt5','PyQt6')];"
        "assert not bad, bad"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(PROJECT_ROOT)],
        capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr


def test_no_gui_imports_anywhere_in_core_or_retrieval() -> None:
    forbidden = {"PySide6", "pyqtgraph", "PyQt5", "PyQt6"}
    offenders: list[str] = []
    for folder in ("core", "retrieval"):
        for py in (PROJECT_ROOT / folder).rglob("*.py"):
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                mods: list[str] = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods = [node.module]
                if any(m.split(".")[0] in forbidden for m in mods):
                    offenders.append(f"{py.name}: {mods}")
    assert not offenders, offenders


# =========================================================================== #
# paths: resource resolution (source vs frozen)
# =========================================================================== #
def test_source_mode_root_and_resource_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert paths.get_project_root() == PROJECT_ROOT
    assert paths.get_resource_path("data/corpus") == PROJECT_ROOT / "data" / "corpus"
    font = paths.get_resource_path("data/dictionaries/fonts/Cairo-Regular.ttf")
    assert font.is_file()


def test_frozen_mode_uses_mocked_meipass(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    bundle = tmp_path / "_MEI12345"
    (bundle / "data" / "corpus").mkdir(parents=True)
    (bundle / "data" / "corpus" / "procedures.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)

    assert paths.get_project_root() == bundle
    resolved = paths.get_resource_path("data/corpus/procedures.json")
    assert resolved == bundle / "data" / "corpus" / "procedures.json"
    assert resolved.read_text(encoding="utf-8") == "[]"


def test_resource_path_accepts_path_objects_and_legacy_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    assert paths.get_resource_path(Path("data") / "dictionaries") == PROJECT_ROOT / "data" / "dictionaries"
    assert paths.resource_path("data/corpus") == paths.get_resource_path("data/corpus")


@pytest.mark.parametrize(
    "bad", ["/etc/passwd", "C:\\Windows\\x", "\\\\server\\share", "../secret", "data/../../x", "..\\x"]
)
def test_resource_path_rejects_absolute_and_escaping_paths(bad: str) -> None:
    with pytest.raises(ValueError):
        paths.get_resource_path(bad)
    with pytest.raises(ValueError):
        paths.user_data_path(bad)


# =========================================================================== #
# paths: user data directory
# =========================================================================== #
def test_user_data_dir_windows_uses_appdata(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    target = paths.get_user_data_dir()
    assert target == tmp_path / "Roaming" / "MaslahaFinder"
    assert target.is_dir()
    probe = target / "wallet_state.json"
    probe.write_text(json.dumps({"owned_doc_ids": ["صورة"]}, ensure_ascii=False), encoding="utf-8")
    assert "صورة" in probe.read_text(encoding="utf-8")


def test_user_data_dir_windows_without_appdata_falls_back_to_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert paths.get_user_data_dir() == tmp_path / "AppData" / "Roaming" / "MaslahaFinder"


def test_user_data_dir_is_idempotent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", str(tmp_path))
    assert paths.get_user_data_dir() == paths.get_user_data_dir()


def test_user_data_dir_portable_mode_frozen(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    exe_dir = tmp_path / "dist"
    exe_dir.mkdir()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_dir / "MaslahaFinder.exe"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "ignored"))
    monkeypatch.setenv(paths.PORTABLE_ENV_VAR, "1")
    assert paths.get_user_data_dir() == exe_dir / "user_data"
    assert (exe_dir / "user_data").is_dir()
    assert not (tmp_path / "ignored").exists()


def test_user_data_dir_dev_mode_non_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert paths.get_user_data_dir() == PROJECT_ROOT / "user_data"


def test_user_data_dir_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(paths.USER_DATA_OVERRIDE_ENV_VAR, str(tmp_path / "custom" / "deep"))
    assert paths.get_user_data_dir() == tmp_path / "custom" / "deep"
    assert (tmp_path / "custom" / "deep").is_dir()


def test_user_data_dir_falls_back_to_temp_when_unwritable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a folder", encoding="utf-8")
    fake_tmp = tmp_path / "tmp"
    fake_tmp.mkdir()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", str(blocker))  # APPDATA/MaslahaFinder cannot be created
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(fake_tmp))
    result = paths.get_user_data_dir()
    assert result == fake_tmp / "MaslahaFinder" and result.is_dir()


def test_user_data_path_creates_subfolders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(paths.USER_DATA_OVERRIDE_ENV_VAR, str(tmp_path))
    flat = paths.user_data_path("wallet_state.json")
    assert flat == tmp_path / "wallet_state.json" and flat.parent.is_dir()
    nested = paths.user_data_path("exports/تقرير.md")
    assert nested.parent == tmp_path / "exports" and nested.parent.is_dir()
    nested.write_text("# تقرير", encoding="utf-8")
    assert nested.read_text(encoding="utf-8") == "# تقرير"

# =========================================================================== #
# Issue #21: Extended contracts, FakeInvertedIndex & toy fixtures
# =========================================================================== #
def test_issue_21_models_round_trip_with_arabic_and_nested_trees() -> None:
    from core.models import (
        EvaluationReport,
        FailureCase,
        InvertedIndexProtocol,
        PrerequisiteChain,
        PrerequisiteNode,
        QueryMetrics,
    )
    from tests.fakes import FakeInvertedIndex

    leaf = PrerequisiteNode("doc_birth_cert", "شهادة ميلاد", "Birth Cert", False, "proc_birth_cert")
    mid = PrerequisiteNode("doc_national_id", "بطاقة الرقم القومي", "National ID", False, "proc_national_id", [leaf])
    root = PrerequisiteNode("doc_enrollment_cert", "إثبات قيد", "Enrollment", False, "proc_enrollment", [mid])
    chain = PrerequisiteChain(
        target_doc_id="proc_military_postpone",
        tree=[root],
        ordered_proc_ids=["proc_birth_cert", "proc_national_id", "proc_enrollment", "proc_military_postpone"],
        missing_doc_ids=["doc_birth_cert", "doc_national_id", "doc_enrollment_cert"],
        total_missing_docs=3,
        total_estimated_days=17,
        total_sequential_days=17,
        total_estimated_fee_egp=145.0,
    )
    restored_chain = PrerequisiteChain.from_dict(json.loads(json.dumps(chain.to_dict(), ensure_ascii=False)))
    assert restored_chain == chain
    assert restored_chain.tree[0].children[0].children[0].doc_id == "doc_birth_cert"

    qm = QueryMetrics(k=5, precision_at_k=0.8, recall=1.0, f1=0.888889, average_precision=0.9, ndcg_at_k=0.92)
    report = EvaluationReport(
        k=5,
        per_query={"bm25": {"q1": qm}},
        summary={"bm25": {"P@K": 0.8, "Recall": 1.0, "F1": 0.888889, "MAP": 0.9, "NDCG@K": 0.92}},
        pr_curves={"bm25": [(0.5, 1.0), (1.0, 0.8)]},
    )
    restored_report = EvaluationReport.from_dict(json.loads(json.dumps(report.to_dict(), ensure_ascii=False)))
    assert restored_report == report

    report_with_diag = EvaluationReport(
        k=5,
        per_query={"bm25": {"q1": qm}},
        summary={"bm25": {"P@K": 0.8, "Recall": 1.0, "F1": 0.888889, "MAP": 0.9, "NDCG@K": 0.92}},
        pr_curves={"bm25": [(0.5, 1.0), (1.0, 0.8)]},
        query_texts={"q1": "تأجيل التجنيد للطلاب"},
        retrieved={"bm25": {"q1": ["proc_military_postpone", "proc_enrollment"]}},
        relevant={"q1": ["proc_military_postpone"]},
    )
    restored_diag = EvaluationReport.from_dict(
        json.loads(json.dumps(report_with_diag.to_dict(), ensure_ascii=False))
    )
    assert restored_diag == report_with_diag
    assert restored_diag.query_texts["q1"] == "تأجيل التجنيد للطلاب"

    fc = FailureCase("q2", "tfidf", "تأجيل التجنيد", 0.2, 0.4, ["proc_military_postpone"], "unmapped synonym")
    assert FailureCase.from_dict(json.loads(json.dumps(fc.to_dict(), ensure_ascii=False))) == fc

    fake = FakeInvertedIndex.from_tokens({"d1": {"title": ["تجنيد"]}})
    assert isinstance(fake, InvertedIndexProtocol)


def test_fake_inverted_index_golden_math(toy_index: object, toy_docs: list[ProcedureDoc], toy_taxonomy: dict[str, DocTaxonomyItem]) -> None:
    import math
    from core.models import InvertedIndexProtocol

    assert isinstance(toy_index, InvertedIndexProtocol)
    assert toy_index.stats.num_docs == 5
    assert len(toy_docs) == 5
    assert len(toy_taxonomy) == 6
    assert toy_index.idf("تجنيد") == pytest.approx(math.log10(5 / 1), abs=1e-9)
    assert toy_index.idf("استخراج") == pytest.approx(math.log10(5 / 4), abs=1e-9)
    assert toy_index.weighted_tf("تجنيد", "proc_military_postpone") == pytest.approx(5.0, abs=1e-9)


# =========================================================================== #
# Issue #21 (fix pass): every number in tests/fixtures/README.md is asserted.
# Literals below come from an independent calculator, NOT from FakeInvertedIndex.
# =========================================================================== #
GOLDEN_DOC_LENGTH = {
    "proc_birth_cert": 44.5,
    "proc_criminal_record": 47.0,
    "proc_enrollment": 48.0,
    "proc_military_postpone": 48.5,
    "proc_national_id": 53.0,
}
GOLDEN_DOC_NORM = {
    "proc_birth_cert": 5.7982682219,
    "proc_criminal_record": 6.1836992485,
    "proc_enrollment": 6.1983887904,
    "proc_military_postpone": 6.2630574950,
    "proc_national_id": 6.4478020007,
}
GOLDEN_QUERY = ["تجنيد", "بطاقة"]
GOLDEN_QUERY_NORM = 0.8043104609
GOLDEN_COSINE = {
    "proc_military_postpone": 0.2357404642,
    "proc_national_id": 0.1229308742,
    "proc_criminal_record": 0.0800102319,
    "proc_birth_cert": 0.0,
    "proc_enrollment": 0.0,
}
GOLDEN_BM25 = {
    "proc_military_postpone": 2.4573343261,
    "proc_national_id": 1.4564591294,
    "proc_criminal_record": 0.8844769904,
    "proc_birth_cert": 0.0,
    "proc_enrollment": 0.0,
}


def _cosine(index, doc_id: str, query_terms: list[str]) -> float:  # type: ignore[no-untyped-def]
    import math

    wq = {t: index.idf(t) for t in query_terms}
    qn = math.sqrt(sum(v * v for v in wq.values()))
    dn = index.doc_norm(doc_id)
    if qn == 0.0 or dn == 0.0:
        return 0.0
    num = 0.0
    for t, w in wq.items():
        tf = index.weighted_tf(t, doc_id)
        if tf > 0.0:
            num += w * (1.0 + math.log10(tf))
    return num / (qn * dn)


def _bm25(index, doc_id: str, query_terms: list[str], k1: float = 1.2, b: float = 0.75) -> float:  # type: ignore[no-untyped-def]
    import math

    n = index.stats.num_docs
    avgdl = index.stats.avg_doc_length
    score = 0.0
    for t in query_terms:
        tf = index.weighted_tf(t, doc_id)
        df = index.df(t)
        if tf <= 0.0 or df == 0 or avgdl == 0.0:
            continue
        idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
        score += idf * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * index.doc_length(doc_id) / avgdl))
    return score


def test_toy_fixture_golden_document_statistics(toy_index) -> None:  # type: ignore[no-untyped-def]
    assert toy_index.stats.num_docs == 5
    assert toy_index.stats.avg_doc_length == pytest.approx(48.2, abs=1e-9)
    assert toy_index.all_doc_ids() == sorted(GOLDEN_DOC_LENGTH)
    for doc_id, expected in GOLDEN_DOC_LENGTH.items():
        assert toy_index.doc_length(doc_id) == pytest.approx(expected, abs=1e-9), doc_id
    for doc_id, expected in GOLDEN_DOC_NORM.items():
        assert toy_index.doc_norm(doc_id) == pytest.approx(expected, abs=1e-9), doc_id


def test_toy_fixture_golden_idf_and_weighted_tf(toy_index) -> None:  # type: ignore[no-untyped-def]
    import math

    assert toy_index.df("تجنيد") == 1 and toy_index.df("بطاقة") == 2
    assert toy_index.idf("تجنيد") == pytest.approx(0.6989700043360189, abs=1e-12)
    assert toy_index.idf("بطاقة") == pytest.approx(0.3979400086720376, abs=1e-12)
    assert toy_index.idf("استخراج") == pytest.approx(math.log10(5 / 4), abs=1e-12)
    assert toy_index.idf("غير_موجود") == 0.0 and toy_index.df("غير_موجود") == 0
    assert toy_index.weighted_tf("تجنيد", "proc_military_postpone") == pytest.approx(5.0)
    assert toy_index.weighted_tf("بطاقة", "proc_national_id") == pytest.approx(4.0)
    assert toy_index.weighted_tf("بطاقة", "proc_criminal_record") == pytest.approx(1.0)
    assert toy_index.weighted_tf("بطاقة", "proc_birth_cert") == 0.0
    # df == N -> TF-IDF idf is exactly 0.0 (D5); BM25 idf stays positive.
    assert toy_index.df("استخراج") == 4  # sanity: not in every doc
    assert math.log((5 - 5 + 0.5) / (5 + 0.5) + 1) == pytest.approx(0.0870113769896297, abs=1e-12)


def test_toy_fixture_golden_tfidf_cosine_and_ranking(toy_index) -> None:  # type: ignore[no-untyped-def]
    import math

    qn = math.sqrt(sum(toy_index.idf(t) ** 2 for t in GOLDEN_QUERY))
    assert qn == pytest.approx(GOLDEN_QUERY_NORM, abs=1e-9)
    scores = {d: _cosine(toy_index, d, GOLDEN_QUERY) for d in toy_index.all_doc_ids()}
    for doc_id, expected in GOLDEN_COSINE.items():
        assert scores[doc_id] == pytest.approx(expected, abs=1e-9), doc_id
    ranked = [d for d, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
    assert ranked == [
        "proc_military_postpone", "proc_national_id", "proc_criminal_record",
        "proc_birth_cert", "proc_enrollment",
    ]  # fmt: skip


def test_toy_fixture_golden_bm25_and_ranking(toy_index) -> None:  # type: ignore[no-untyped-def]
    scores = {d: _bm25(toy_index, d, GOLDEN_QUERY) for d in toy_index.all_doc_ids()}
    for doc_id, expected in GOLDEN_BM25.items():
        assert scores[doc_id] == pytest.approx(expected, abs=1e-9), doc_id
    ranked = [d for d, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
    assert ranked[:3] == ["proc_military_postpone", "proc_national_id", "proc_criminal_record"]
    assert ranked[3:] == ["proc_birth_cert", "proc_enrollment"]  # 0.0 ties -> doc_id order


def test_toy_fixture_doc_vector_with_and_without_idf(toy_index) -> None:  # type: ignore[no-untyped-def]
    import math

    plain = toy_index.doc_vector("proc_military_postpone")
    boosted = toy_index.doc_vector("proc_military_postpone", with_idf=True)
    assert plain["تجنيد"] == pytest.approx(1.0 + math.log10(5.0), abs=1e-12)
    assert boosted["تجنيد"] == pytest.approx((1.0 + math.log10(5.0)) * math.log10(5.0), abs=1e-12)
    assert set(plain) == set(boosted)
    assert toy_index.doc_vector("no_such_doc") == {}
    # vector norm equals the stored doc_norm
    assert math.sqrt(sum(w * w for w in plain.values())) == pytest.approx(
        toy_index.doc_norm("proc_military_postpone"), abs=1e-12
    )


def test_toy_fixture_postings_invariants(toy_index) -> None:  # type: ignore[no-untyped-def]
    for term in toy_index.vocabulary():
        plist = toy_index.postings(term)
        assert [p.doc_id for p in plist] == sorted(p.doc_id for p in plist), term
        assert len({p.doc_id for p in plist}) == len(plist) == toy_index.df(term), term
        for p in plist:
            assert p.tf == sum(p.field_tfs.values()) == len(p.positions), (term, p.doc_id)
    assert toy_index.postings("غير_موجود") == []


def _fixture_chain(target: str, docs, taxonomy, owned=frozenset()):  # type: ignore[no-untyped-def]
    """Independent reference for D10 (NOT the future resolver): returns
    (longest_path_days, sequential_days, fee, missing_doc_ids)."""
    by_id = {d.doc_id: d for d in docs}
    procs: set[str] = set()
    missing: set[str] = set()

    def longest(pid: str, path: frozenset[str]) -> int:
        best = 0
        for did in by_id[pid].required_doc_ids:
            if did in owned:
                continue
            missing.add(did)
            producer = taxonomy[did].produced_by_proc_id
            if producer and producer not in path:
                procs.add(producer)
                best = max(best, longest(producer, path | {producer}))
        return by_id[pid].processing_days + best

    critical = longest(target, frozenset({target}))
    sequential = by_id[target].processing_days + sum(by_id[p].processing_days for p in procs)
    fee = by_id[target].fee_egp + sum(by_id[p].fee_egp for p in procs)
    return critical, sequential, fee, missing


def test_toy_fixture_chain_distinguishes_critical_path_from_sequential_sum(toy_docs, toy_taxonomy) -> None:  # type: ignore[no-untyped-def]
    critical, sequential, fee, missing = _fixture_chain("proc_military_postpone", toy_docs, toy_taxonomy)
    assert critical == 17 and sequential == 18 and critical != sequential  # D10
    assert fee == pytest.approx(215.0)
    assert missing == {
        "doc_enrollment_cert", "doc_national_id", "doc_criminal_record",
        "doc_birth_cert", "doc_personal_photo", "doc_fee_receipt",
    }  # fmt: skip
    assert len(missing) == 6


def test_toy_fixture_chain_owned_documents_prune_subtrees(toy_docs, toy_taxonomy) -> None:  # type: ignore[no-untyped-def]
    owned = frozenset({"doc_national_id"})
    critical, sequential, fee, missing = _fixture_chain("proc_military_postpone", toy_docs, toy_taxonomy, owned)
    # national_id owned -> no birth_cert / national_id work; enrollment (3d) is longest: 5 + 3
    assert (critical, sequential) == (8, 9)
    assert fee == pytest.approx(40.0 + 30.0 + 70.0)
    assert "doc_national_id" not in missing and "doc_birth_cert" not in missing


def test_toy_fixture_has_no_dangling_references(toy_docs, toy_taxonomy) -> None:  # type: ignore[no-untyped-def]
    proc_ids = {d.doc_id for d in toy_docs}
    for doc in toy_docs:
        for did in doc.required_doc_ids:
            assert did in toy_taxonomy, (doc.doc_id, did)
    for item in toy_taxonomy.values():
        if item.produced_by_proc_id is not None:
            assert item.produced_by_proc_id in proc_ids, item.doc_id