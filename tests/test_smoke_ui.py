"""Baseline smoke tests verifying environment, paths, and core data models."""

from core.models import ProcedureDoc, SearchResult, WalletItem
from core.paths import get_project_root, resource_path, user_data_path


def test_paths_resolve_cleanly() -> None:
    root = get_project_root()
    assert root.exists()
    assert resource_path("data/corpus") == root / "data" / "corpus"
    wallet_file = user_data_path("wallet_state.json")
    assert wallet_file.parent.exists()


def test_core_models_instantiation() -> None:
    proc = ProcedureDoc(
        doc_id="proc_001",
        title_ar="تجديد بطاقة الرقم القومي",
        title_en="National ID Renewal",
        authority="الأحوال المدنية",
        processing_days=3,
        fee_egp=50.0,
        required_docs=["doc_old_id", "doc_photo"],
    )
    wallet = WalletItem(
        doc_type_id="doc_old_id",
        name_ar="البطاقة القديمة",
        name_en="Old National ID",
        owned=True,
    )
    res = SearchResult(
        procedure=proc,
        ir_score=0.85,
        readiness_score=0.5,
        final_score=0.745,
        owned_required_docs=[wallet.doc_type_id],
        missing_required_docs=["doc_photo"],
    )
    assert res.procedure.doc_id == "proc_001"
    assert len(res.missing_required_docs) == 1