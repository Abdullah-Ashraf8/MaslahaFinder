"""Headless offscreen tests for ui/prerequisite_view.py (GitHub Issue #16)."""

from __future__ import annotations

import sys
import types

import pytest
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QTreeWidgetItem

from core.models import (
    DocTaxonomyItem,
    PrerequisiteChain,
    PrerequisiteNode,
    ProcedureDoc,
)

# Parallel-work safeguard: if retrieval.prerequisite_resolver (#10) is not yet merged
# on an isolated branch, provide a spec-identical resolver before importing PrerequisiteView.
try:
    import retrieval.prerequisite_resolver as _prereq_resolver  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - active only before #10 merges
    _stub = types.ModuleType("retrieval.prerequisite_resolver")

    def _fallback_resolve_prerequisite_chain(
        target_proc: ProcedureDoc,
        owned_doc_ids: set[str],
        taxonomy: dict[str, DocTaxonomyItem],
        docs_by_id: dict[str, ProcedureDoc],
    ) -> PrerequisiteChain:
        cycle_detected = False
        warnings: list[str] = []
        missing_docs_seen: list[str] = []
        missing_docs_set: set[str] = set()
        missing_procs_seen: list[str] = []
        missing_procs_set: set[str] = set()

        def _visit_doc(
            doc_id: str,
            ancestors: frozenset[str],
        ) -> tuple[PrerequisiteNode, int]:
            nonlocal cycle_detected
            tax = taxonomy.get(doc_id)
            name_ar = tax.name_ar if tax else doc_id
            name_en = tax.name_en if tax else doc_id
            prod_id = tax.produced_by_proc_id if tax else None
            owned = doc_id in owned_doc_ids

            if owned:
                return (
                    PrerequisiteNode(
                        doc_id=doc_id,
                        name_ar=name_ar,
                        name_en=name_en,
                        owned=True,
                        produced_by_proc_id=prod_id,
                        children=[],
                        cycle_detected=False,
                    ),
                    0,
                )

            if doc_id not in missing_docs_set:
                missing_docs_set.add(doc_id)
                missing_docs_seen.append(doc_id)

            if doc_id in ancestors:
                cycle_detected = True
                warnings.append(f"Cycle detected involving {doc_id}")
                return (
                    PrerequisiteNode(
                        doc_id=doc_id,
                        name_ar=name_ar,
                        name_en=name_en,
                        owned=False,
                        produced_by_proc_id=prod_id,
                        children=[],
                        cycle_detected=True,
                    ),
                    0,
                )

            if not prod_id or prod_id not in docs_by_id:
                return (
                    PrerequisiteNode(
                        doc_id=doc_id,
                        name_ar=name_ar,
                        name_en=name_en,
                        owned=False,
                        produced_by_proc_id=prod_id,
                        children=[],
                        cycle_detected=False,
                    ),
                    0,
                )

            prod_proc = docs_by_id[prod_id]
            next_ancestors = ancestors | {doc_id}
            children: list[PrerequisiteNode] = []
            max_child_days = 0
            for req_id in prod_proc.required_doc_ids:
                child_node, child_days = _visit_doc(req_id, next_ancestors)
                children.append(child_node)
                if child_days > max_child_days:
                    max_child_days = child_days

            if prod_id not in missing_procs_set:
                missing_procs_set.add(prod_id)
                missing_procs_seen.append(prod_id)

            return (
                PrerequisiteNode(
                    doc_id=doc_id,
                    name_ar=name_ar,
                    name_en=name_en,
                    owned=False,
                    produced_by_proc_id=prod_id,
                    children=children,
                    cycle_detected=False,
                ),
                prod_proc.processing_days + max_child_days,
            )

        tree: list[PrerequisiteNode] = []
        max_branch_days = 0
        for req_doc_id in target_proc.required_doc_ids:
            root_node, branch_days = _visit_doc(req_doc_id, frozenset())
            tree.append(root_node)
            if branch_days > max_branch_days:
                max_branch_days = branch_days

        ordered_proc_ids = [*missing_procs_seen, target_proc.doc_id]
        seq_days = target_proc.processing_days + sum(
            docs_by_id[pid].processing_days for pid in missing_procs_seen
        )
        crit_days = target_proc.processing_days + max_branch_days
        total_fee = target_proc.fee_egp + sum(
            docs_by_id[pid].fee_egp for pid in missing_procs_seen
        )

        return PrerequisiteChain(
            target_doc_id=target_proc.doc_id,
            tree=tree,
            ordered_proc_ids=ordered_proc_ids,
            missing_doc_ids=missing_docs_seen,
            total_missing_docs=len(missing_docs_seen),
            total_estimated_days=crit_days,
            total_sequential_days=seq_days,
            total_estimated_fee_egp=float(total_fee),
            cycle_detected=cycle_detected,
            warnings=warnings,
        )

    _stub.resolve_prerequisite_chain = _fallback_resolve_prerequisite_chain  # type: ignore[attr-defined]
    sys.modules["retrieval.prerequisite_resolver"] = _stub

from ui.prerequisite_view import DEFAULT_PORTAL_URL, PrerequisiteView


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _count_tree_items(item: QTreeWidgetItem) -> int:
    total = 1
    for i in range(item.childCount()):
        total += _count_tree_items(item.child(i))
    return total


def _collect_all_tree_items(view: PrerequisiteView) -> list[QTreeWidgetItem]:
    items: list[QTreeWidgetItem] = []

    def _walk(node: QTreeWidgetItem) -> None:
        items.append(node)
        for i in range(node.childCount()):
            _walk(node.child(i))

    for top_idx in range(view.tree_widget.topLevelItemCount()):
        top = view.tree_widget.topLevelItem(top_idx)
        if top is not None:
            _walk(top)
    return items


def _count_chain_nodes(nodes: list[PrerequisiteNode]) -> int:
    return sum(1 + _count_chain_nodes(n.children) for n in nodes)


@pytest.fixture
def branching_fixture() -> tuple[ProcedureDoc, dict[str, DocTaxonomyItem], dict[str, ProcedureDoc]]:
    """Multi-hop branching procedure where critical-path days != sequential days."""
    taxonomy = {
        "doc_birth_cert": DocTaxonomyItem(
            doc_id="doc_birth_cert",
            name_ar="شهادة ميلاد مميكنة",
            name_en="Computerized Birth Certificate",
            aliases=["شهادة ميلاد"],
            produced_by_proc_id="proc_birth_cert",
        ),
        "doc_enrollment": DocTaxonomyItem(
            doc_id="doc_enrollment",
            name_ar="إثبات قيد جامعي",
            name_en="University Enrollment Certificate",
            aliases=["إثبات قيد"],
            produced_by_proc_id="proc_enrollment",
        ),
        "doc_national_id": DocTaxonomyItem(
            doc_id="doc_national_id",
            name_ar="بطاقة الرقم القومي",
            name_en="National ID Card",
            aliases=["البطاقة الشخصية"],
            produced_by_proc_id=None,
        ),
    }

    proc_birth = ProcedureDoc(
        doc_id="proc_birth_cert",
        title_ar="استخراج شهادة ميلاد مميكنة",
        title_en="Issue Computerized Birth Certificate",
        authority="الأحوال المدنية / Civil Status Authority",
        channel="In-Person / Online",
        processing_days=2,
        fee_egp=50.0,
        required_doc_ids=["doc_national_id"],
        steps=["التوجه للسجل المدني", "سداد الرسوم واستلام الشهادة"],
        fees_and_time="50 جنيه - يومان",
        legal_basis="قانون الأحوال المدنية رقم 143 لسنة 1994",
        source_url="https://digital.gov.eg/",
        last_verified="2026-11-15",
    )

    proc_enrollment = ProcedureDoc(
        doc_id="proc_enrollment",
        title_ar="استخراج إثبات قيد جامعي",
        title_en="Issue University Enrollment Certificate",
        authority="شؤون الطلاب بالجامعة / University Student Affairs",
        channel="In-Person",
        processing_days=5,
        fee_egp=65.0,
        required_doc_ids=["doc_national_id"],
        steps=["تقديم طلب لشؤون الطلاب", "اعتماد الشهادة من الكلية"],
        fees_and_time="65 جنيه - 5 أيام",
        legal_basis="قانون تنظيم الجامعات رقم 49 لسنة 1972",
        source_url="https://digital.gov.eg/",
        last_verified="2026-11-20",
    )

    target_proc = ProcedureDoc(
        doc_id="proc_military_postpone",
        title_ar="تأجيل التجنيد للطلاب",
        title_en="Student Military Service Postponement",
        authority="إدارة التجنيد والتعبئة / Recruitment & Mobilization Dept",
        channel="In-Person",
        processing_days=10,
        fee_egp=100.0,
        required_doc_ids=["doc_birth_cert", "doc_enrollment"],
        steps=[
            "تجهيز نموذج 2 جند وإثبات القيد",
            "تقديم الملف لمنطقة التجنيد التابع لها",
            "استلام شهادة تأجيل التجنيد",
        ],
        fees_and_time="100 جنيه - 10 أيام عمل",
        legal_basis="قانون الخدمة العسكرية والوطنية رقم 127 لسنة 1980",
        source_url="https://tagneed.mod.gov.eg/",
        last_verified="2026-12-01",
    )

    docs_by_id = {
        proc_birth.doc_id: proc_birth,
        proc_enrollment.doc_id: proc_enrollment,
        target_proc.doc_id: target_proc,
    }
    return target_proc, taxonomy, docs_by_id


def test_multi_step_procedure_loads_tree_nodes_and_d10_totals(
    qapp: QApplication,
    branching_fixture: tuple[ProcedureDoc, dict[str, DocTaxonomyItem], dict[str, ProcedureDoc]],
) -> None:
    target_proc, taxonomy, docs_by_id = branching_fixture
    view = PrerequisiteView(taxonomy, docs_by_id, owned_doc_ids=set())

    try:
        chain = view.set_procedure(target_proc)
        assert chain is not None

        # Verify chain & rendered tree node counts match exactly
        rendered_items = _collect_all_tree_items(view)
        assert len(rendered_items) == _count_chain_nodes(chain.tree)
        assert view.tree_widget.topLevelItemCount() == len(chain.tree)
        assert len(rendered_items) >= 4  # 2 branches + leaf national IDs

        # All docs unowned -> every tree item shows ❌
        for item in rendered_items:
            assert item.text(0).startswith("❌")
            assert "❌" in item.text(1)

        # Verify D10 totals in banner:
        # Critical-path = 10 + max(2, 5) = 15 days; Sequential = 10 + 2 + 5 = 17 days
        # Total fee = 100 + 50 + 65 = 215.0 EGP; Missing docs = 3 distinct docs
        assert chain.total_missing_docs == 3
        assert chain.total_estimated_days == 15
        assert chain.total_sequential_days == 17
        assert chain.total_estimated_fee_egp == pytest.approx(215.0)

        assert "3" in view.missing_docs_label.text()
        assert "15" in view.critical_days_label.text()
        assert "17" in view.sequential_days_label.text()
        assert "215.00" in view.total_fee_label.text()
        assert not view.cycle_warning_label.isVisible()
    finally:
        view.close()


def test_wallet_changed_refreshes_owned_icons_prunes_subtrees_and_updates_totals(
    qapp: QApplication,
    branching_fixture: tuple[ProcedureDoc, dict[str, DocTaxonomyItem], dict[str, ProcedureDoc]],
) -> None:
    target_proc, taxonomy, docs_by_id = branching_fixture
    view = PrerequisiteView(taxonomy, docs_by_id, owned_doc_ids=set())

    try:
        view.set_procedure(target_proc)
        initial_chain = view.current_chain
        assert initial_chain is not None
        assert initial_chain.total_missing_docs == 3

        # User marks doc_enrollment as owned -> prunes proc_enrollment branch
        view.on_wallet_changed({"doc_enrollment"})
        updated_chain = view.current_chain
        assert updated_chain is not None
        assert updated_chain.total_missing_docs == 2
        assert updated_chain.total_estimated_days == 12  # 10 + 2
        assert updated_chain.total_sequential_days == 12  # 10 + 2
        assert updated_chain.total_estimated_fee_egp == pytest.approx(150.0)  # 100 + 50

        rendered_items = _collect_all_tree_items(view)
        assert len(rendered_items) == _count_chain_nodes(updated_chain.tree)

        by_doc_id = {
            item.data(0, Qt.ItemDataRole.UserRole): item for item in rendered_items
        }
        assert by_doc_id["doc_enrollment"].text(0).startswith("✅")
        assert "✅" in by_doc_id["doc_enrollment"].text(1)
        assert by_doc_id["doc_birth_cert"].text(0).startswith("❌")
        assert "❌" in by_doc_id["doc_birth_cert"].text(1)

        assert "2" in view.missing_docs_label.text()
        assert "12" in view.critical_days_label.text()
        assert "150.00" in view.total_fee_label.text()
    finally:
        view.close()


def test_procedure_details_steps_fees_legal_basis_badge_and_clickable_url(
    qapp: QApplication,
    branching_fixture: tuple[ProcedureDoc, dict[str, DocTaxonomyItem], dict[str, ProcedureDoc]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_proc, taxonomy, docs_by_id = branching_fixture
    view = PrerequisiteView(taxonomy, docs_by_id)

    opened_urls: list[str] = []
    monkeypatch.setattr(
        QDesktopServices,
        "openUrl",
        lambda qurl: opened_urls.append(qurl.toString()) or True,
    )

    try:
        view.set_procedure(target_proc)

        assert target_proc.title_ar in view.proc_title_label.text()
        assert target_proc.title_en in view.proc_title_label.text()
        assert target_proc.authority in view.authority_label.text()
        assert target_proc.last_verified in view.last_verified_badge.text()
        assert target_proc.legal_basis in view.legal_basis_label.text()
        assert "100.00" in view.fees_label.text()
        assert target_proc.fees_and_time in view.fees_label.text()
        assert target_proc.source_url in view.source_url_label.text()

        # Verify steps list
        assert view.steps_list.count() == len(target_proc.steps)
        for idx, step_text in enumerate(target_proc.steps):
            row = view.steps_list.item(idx)
            assert row is not None
            assert step_text in row.text()

        # Verify clicking the source_url triggers QDesktopServices.openUrl
        view.source_url_label.linkActivated.emit(target_proc.source_url)
        assert opened_urls == [target_proc.source_url]

        # Invalid/empty URL safely falls back to Egypt Digital Portal
        view.source_url_label.linkActivated.emit("javascript:alert(1)")
        assert opened_urls[-1] == DEFAULT_PORTAL_URL
    finally:
        view.close()


def test_cycle_detected_displays_warning_banner_and_rtl_layout(
    qapp: QApplication,
) -> None:
    cyclic_taxonomy = {
        "doc_a": DocTaxonomyItem(
            doc_id="doc_a",
            name_ar="مستند أ",
            name_en="Document A",
            produced_by_proc_id="proc_b",
        ),
        "doc_b": DocTaxonomyItem(
            doc_id="doc_b",
            name_ar="مستند ب",
            name_en="Document B",
            produced_by_proc_id="proc_a",
        ),
    }
    proc_a = ProcedureDoc(
        doc_id="proc_a",
        title_ar="إجراء أ",
        title_en="Procedure A",
        authority="جهة أ",
        processing_days=3,
        fee_egp=20.0,
        required_doc_ids=["doc_a"],
        steps=["خطوة 1"],
    )
    proc_b = ProcedureDoc(
        doc_id="proc_b",
        title_ar="إجراء ب",
        title_en="Procedure B",
        authority="جهة ب",
        processing_days=4,
        fee_egp=30.0,
        required_doc_ids=["doc_b"],
        steps=["خطوة 1"],
    )

    view = PrerequisiteView(
        cyclic_taxonomy,
        {"proc_a": proc_a, "proc_b": proc_b},
        owned_doc_ids=set(),
    )
    try:
        chain = view.set_procedure(proc_a)
        assert chain is not None
        assert chain.cycle_detected is True
        assert not view.cycle_warning_label.isHidden()
        assert "⚠️" in view.cycle_warning_label.text()

        # RTL / LTR switching works without error
        view.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        assert view.layoutDirection() == Qt.LayoutDirection.RightToLeft
        view.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        assert view.layoutDirection() == Qt.LayoutDirection.LeftToRight
    finally:
        view.close()


def test_toy_fixture_golden_military_postponement_chain(
    qapp: QApplication,
    toy_docs: list[ProcedureDoc],
    toy_taxonomy: dict[str, DocTaxonomyItem],
) -> None:
    """Verify PrerequisiteView renders the shared toy-corpus military postponement fixture."""
    docs_by_id = {d.doc_id: d for d in toy_docs}
    target = next(
        (d for d in toy_docs if "military" in d.doc_id or "تجنيد" in d.title_ar),
        toy_docs[0],
    )
    view = PrerequisiteView(toy_taxonomy, docs_by_id, owned_doc_ids=set())
    try:
        chain = view.set_procedure(target)
        assert chain is not None
        assert len(_collect_all_tree_items(view)) == _count_chain_nodes(chain.tree)
        assert str(chain.total_missing_docs) in view.missing_docs_label.text()
        assert str(chain.total_estimated_days) in view.critical_days_label.text()
        assert str(chain.total_sequential_days) in view.sequential_days_label.text()
        assert f"{chain.total_estimated_fee_egp:.2f}" in view.total_fee_label.text()
    finally:
        view.close()