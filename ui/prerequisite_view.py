"""Prerequisite chain visualizer and procedure detail workspace.

Strictly UI-only: zero graph traversal or scoring logic. All dependency resolution
is delegated to ``retrieval.prerequisite_resolver.resolve_prerequisite_chain`` and
exports are delegated to ``ui.exporters``.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.models import DocTaxonomyItem, PrerequisiteChain, PrerequisiteNode, ProcedureDoc
from retrieval.prerequisite_resolver import resolve_prerequisite_chain
from ui.exporters import (
    export_checklist_markdown,
    export_checklist_pdf,
    open_official_portal,
)

__all__ = ["PrerequisiteView"]

_PREREQ_STRINGS: dict[str, dict[str, str]] = {
    "ar": {
        "empty_title": "اختر إجراءً من نتائج البحث لعرض شجرة المتطلبات والتفاصيل",
        "empty_subtitle": "انقر على أي بطاقة إجراء في تبويب «البحث الذكي» لتحليل المستندات الناقصة والخطوات والتكلفة.",
        "kpi_missing": "المستندات الناقصة",
        "kpi_parallel": "أيام المسار الحرج (متوازٍ)",
        "kpi_sequential": "إجمالي الأيام المتتابعة",
        "kpi_cost": "التكلفة التقديرية (ج.م)",
        "cycle_warning": "تنبيه: تم اكتشاف تبعية دائرية في شجرة المستندات، وتم إيقاف التكرار تلقائياً.",
        "tree_section": "شجرة المتطلبات والمستندات المسبقة",
        "col_doc": "المستند المطلوب",
        "col_status": "الحالة في المحفظة",
        "col_issuer": "الجهة المُصدِرة / الإجراء",
        "status_owned": "[متوفر] في المحفظة",
        "status_missing": "[ناقص] مطلوب استخراجه",
        "status_cycle": "[تنبيه] تبعية دائرية",
        "issuer_manual": "يُستخرج مباشرة من الجهة المختصة",
        "order_prefix": "الترتيب المقترح للتنفيذ: ",
        "order_none": "جميع المستندات متوفرة — يمكنك البدء في الإجراء الأساسي مباشرة.",
        "steps_section": "خطوات تنفيذ الإجراء",
        "no_steps": "لا توجد خطوات تفصيلية مسجلة لهذا الإجراء.",
        "meta_section": "الرسوم، المدة، والسند القانوني",
        "fees_time_label": "الرسوم والمدة:",
        "legal_label": "السند القانوني:",
        "verified_label": "آخر تحقق: {date}",
        "portal_btn": "فتح البوابة الرسمية",
        "export_pdf_btn": "تصدير قائمة التحقق (PDF)",
        "export_md_btn": "تصدير Markdown (.md)",
        "save_pdf_title": "حفظ قائمة متطلبات الإجراء بصيغة PDF",
        "save_md_title": "حفظ قائمة متطلبات الإجراء بصيغة Markdown",
    },
    "en": {
        "empty_title": "Select a procedure from Search Results to inspect its prerequisite chain",
        "empty_subtitle": "Click any procedure card in Smart Search to analyze missing documents, execution steps, and estimated costs.",
        "kpi_missing": "Missing Documents",
        "kpi_parallel": "Critical-Path Days (Parallel)",
        "kpi_sequential": "Sequential Days",
        "kpi_cost": "Total Estimated Cost (EGP)",
        "cycle_warning": "Warning: A cyclic document dependency was detected and safely broken.",
        "tree_section": "Prerequisite Document Dependency Tree",
        "col_doc": "Required Document",
        "col_status": "Wallet Status",
        "col_issuer": "Issuing Authority / Procedure",
        "status_owned": "[Owned] in Wallet",
        "status_missing": "[Missing] Must obtain",
        "status_cycle": "[Warning] Cycle Detected",
        "issuer_manual": "Obtain directly from issuing authority",
        "order_prefix": "Recommended Execution Order: ",
        "order_none": "All prerequisite documents are owned — proceed directly to the target procedure.",
        "steps_section": "Procedure Execution Steps",
        "no_steps": "No detailed steps recorded for this procedure.",
        "meta_section": "Fees, Processing Time & Legal Basis",
        "fees_time_label": "Fees & Time:",
        "legal_label": "Legal Basis:",
        "verified_label": "Last Verified: {date}",
        "portal_btn": "Open Official Portal",
        "export_pdf_btn": "Export PDF Checklist",
        "export_md_btn": "Export Markdown (.md)",
        "save_pdf_title": "Save Procedure Checklist as PDF",
        "save_md_title": "Save Procedure Checklist as Markdown",
    },
}


class _KpiCard(QFrame):
    """Elevated metric card with a bold numeric value and single-language caption."""

    def __init__(self, obj_name: str, accent_hex: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("kpi_card")
        self.setProperty("kpi_id", obj_name)
        self.setStyleSheet(
            f"QFrame#kpi_card {{"
            f"  background-color: #FFFFFF;"
            f"  border: 1px solid #CBD5E1;"
            f"  border-top: 4px solid {accent_hex};"
            f"  border-radius: 10px;"
            f"}}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        self.value_label = QLabel("0", self)
        self.value_label.setObjectName(f"{obj_name}_value")
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.value_label.setStyleSheet(
            f"font-size: 24px; font-weight: 800; color: {accent_hex}; background: transparent;"
        )
        layout.addWidget(self.value_label)

        self.caption_label = QLabel(self)
        self.caption_label.setObjectName(f"{obj_name}_caption")
        self.caption_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.caption_label.setWordWrap(True)
        self.caption_label.setStyleSheet(
            "font-size: 12px; font-weight: 700; color: #475569; background: transparent;"
        )
        layout.addWidget(self.caption_label)


class PrerequisiteView(QWidget):
    """Displays the 4-card KPI grid, topological prerequisite tree, steps, and exports."""

    def __init__(
        self,
        docs_by_id: dict[str, ProcedureDoc] | list[ProcedureDoc] | None = None,
        taxonomy: dict[str, DocTaxonomyItem] | list[DocTaxonomyItem] | None = None,
        owned_doc_ids: set[str] | list[str] | None = None,
        *,
        docs: dict[str, ProcedureDoc] | list[ProcedureDoc] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("PrerequisiteView")

        source_docs = docs_by_id if docs_by_id is not None else docs
        if isinstance(source_docs, dict):
            self.docs_by_id: dict[str, ProcedureDoc] = dict(source_docs)
        elif isinstance(source_docs, list):
            self.docs_by_id = {d.doc_id: d for d in source_docs}
        else:
            self.docs_by_id = {}

        if isinstance(taxonomy, dict):
            self.taxonomy: dict[str, DocTaxonomyItem] = dict(taxonomy)
        elif isinstance(taxonomy, list):
            self.taxonomy = {t.doc_id: t for t in taxonomy}
        else:
            self.taxonomy = {}

        self.owned_doc_ids: set[str] = set(owned_doc_ids or ())
        self._lang: str = "ar"
        self.current_procedure: ProcedureDoc | None = None
        self.current_chain: PrerequisiteChain | None = None

        self._build_ui()
        self.retranslate_ui("ar")

    # ------------------------------------------------------------------ #
    # UI Construction
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(10)

        scroll = QScrollArea(self)
        scroll.setObjectName("prereq_scroll_area")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget(scroll)
        content.setObjectName("prereq_content")
        root = QVBoxLayout(content)
        root.setContentsMargins(2, 2, 2, 12)
        root.setSpacing(12)

        # 1. Header Card with Procedure Title, Verified Badge, Portal & Export Actions
        header_card = QFrame(content)
        header_card.setObjectName("detail_card")
        header_layout = QHBoxLayout(header_card)
        header_layout.setContentsMargins(18, 14, 18, 14)
        header_layout.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(4)

        self.proc_title_label = QLabel(header_card)
        self.proc_title_label.setObjectName("prereq_proc_title")
        self.proc_title_label.setWordWrap(True)
        self.proc_title_label.setStyleSheet(
            "font-size: 18px; font-weight: 700; color: #0B1F3A; background: transparent;"
        )
        title_col.addWidget(self.proc_title_label)

        self.proc_subtitle_label = QLabel(header_card)
        self.proc_subtitle_label.setObjectName("prereq_proc_subtitle")
        self.proc_subtitle_label.setWordWrap(True)
        self.proc_subtitle_label.setStyleSheet(
            "font-size: 13px; color: #475569; background: transparent;"
        )
        title_col.addWidget(self.proc_subtitle_label)

        meta_pills = QHBoxLayout()
        meta_pills.setSpacing(8)

        self.authority_pill = QLabel(header_card)
        self.authority_pill.setStyleSheet(
            "background-color: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; "
            "border-radius: 6px; padding: 3px 9px; font-size: 12px; font-weight: 600;"
        )
        meta_pills.addWidget(self.authority_pill)

        self.verified_pill = QLabel(header_card)
        self.verified_pill.setStyleSheet(
            "background-color: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; "
            "border-radius: 6px; padding: 3px 9px; font-size: 12px; font-weight: 700;"
        )
        meta_pills.addWidget(self.verified_pill)
        meta_pills.addStretch(1)
        title_col.addLayout(meta_pills)

        header_layout.addLayout(title_col, stretch=1)

        # Action Buttons Column
        actions_col = QVBoxLayout()
        actions_col.setSpacing(8)

        self.source_url_button = QPushButton(header_card)
        self.source_url_button.setObjectName("link_btn")
        self.source_url_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.source_url_button.setEnabled(False)
        self.source_url_button.clicked.connect(self._on_open_portal)
        actions_col.addWidget(self.source_url_button)

        export_row = QHBoxLayout()
        export_row.setSpacing(8)

        self.export_pdf_button = QPushButton(header_card)
        self.export_pdf_button.setObjectName("primary_btn")
        self.export_pdf_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_pdf_button.setEnabled(False)
        self.export_pdf_button.clicked.connect(self._on_export_pdf_clicked)
        export_row.addWidget(self.export_pdf_button)

        self.export_md_button = QPushButton(header_card)
        self.export_md_button.setObjectName("secondary_btn")
        self.export_md_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_md_button.setEnabled(False)
        self.export_md_button.clicked.connect(self._on_export_md_clicked)
        export_row.addWidget(self.export_md_button)

        actions_col.addLayout(export_row)
        header_layout.addLayout(actions_col)
        root.addWidget(header_card)

        # 2. 4-Card KPI Grid (Replaces cramped horizontal summary banner)
        self.summary_banner = QWidget(content)
        self.summary_banner.setObjectName("kpi_grid_container")
        kpi_grid = QGridLayout(self.summary_banner)
        kpi_grid.setContentsMargins(0, 0, 0, 0)
        kpi_grid.setSpacing(10)

        self.missing_kpi = _KpiCard("kpi_missing", "#B45309", self.summary_banner)
        self.parallel_days_kpi = _KpiCard("kpi_parallel_days", "#0F766E", self.summary_banner)
        self.sequential_days_kpi = _KpiCard(
            "kpi_sequential_days", "#1D4ED8", self.summary_banner
        )
        self.cost_kpi = _KpiCard("kpi_cost", "#0B1F3A", self.summary_banner)

        kpi_grid.addWidget(self.missing_kpi, 0, 0)
        kpi_grid.addWidget(self.parallel_days_kpi, 0, 1)
        kpi_grid.addWidget(self.sequential_days_kpi, 0, 2)
        kpi_grid.addWidget(self.cost_kpi, 0, 3)
        for col in range(4):
            kpi_grid.setColumnStretch(col, 1)

        root.addWidget(self.summary_banner)

        # 3. Cycle Warning Banner
        self.cycle_warning_banner = QFrame(content)
        self.cycle_warning_banner.setObjectName("cycle_warning_banner")
        warn_layout = QHBoxLayout(self.cycle_warning_banner)
        warn_layout.setContentsMargins(14, 9, 14, 9)
        self.cycle_warning_label = QLabel(self.cycle_warning_banner)
        self.cycle_warning_label.setWordWrap(True)
        self.cycle_warning_label.setStyleSheet(
            "color: #991B1B; font-size: 13px; font-weight: 700; background: transparent;"
        )
        warn_layout.addWidget(self.cycle_warning_label)
        self.cycle_warning_banner.hide()
        root.addWidget(self.cycle_warning_banner)

        # 4. Prerequisite Dependency Tree Card
        tree_card = QFrame(content)
        tree_card.setObjectName("detail_card")
        tree_layout = QVBoxLayout(tree_card)
        tree_layout.setContentsMargins(16, 14, 16, 14)
        tree_layout.setSpacing(8)

        self.tree_section_label = QLabel(tree_card)
        self.tree_section_label.setStyleSheet(
            "font-size: 15px; font-weight: 700; color: #0B1F3A; background: transparent;"
        )
        tree_layout.addWidget(self.tree_section_label)

        self.execution_order_label = QLabel(tree_card)
        self.execution_order_label.setObjectName("execution_order_label")
        self.execution_order_label.setWordWrap(True)
        self.execution_order_label.setStyleSheet(
            "background-color: #F0FDFA; color: #0F766E; border: 1px solid #99F6E4; "
            "border-radius: 6px; padding: 6px 10px; font-size: 12px; font-weight: 700;"
        )
        tree_layout.addWidget(self.execution_order_label)

        self.prereq_tree = QTreeWidget(tree_card)
        self.prereq_tree.setObjectName("prereq_tree")
        self.prereq_tree.setColumnCount(3)
        self.prereq_tree.setAlternatingRowColors(True)
        self.prereq_tree.setMinimumHeight(210)
        self.prereq_tree.setRootIsDecorated(True)

        header = self.prereq_tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)

        tree_layout.addWidget(self.prereq_tree)
        root.addWidget(tree_card)

        # 5. Procedure Steps & Legal/Fees Metadata Card
        details_card = QFrame(content)
        details_card.setObjectName("detail_card")
        details_layout = QVBoxLayout(details_card)
        details_layout.setContentsMargins(16, 14, 16, 14)
        details_layout.setSpacing(8)

        self.steps_section_label = QLabel(details_card)
        self.steps_section_label.setStyleSheet(
            "font-size: 15px; font-weight: 700; color: #0B1F3A; background: transparent;"
        )
        details_layout.addWidget(self.steps_section_label)

        self.steps_body_label = QLabel(details_card)
        self.steps_body_label.setObjectName("steps_body_label")
        self.steps_body_label.setWordWrap(True)
        self.steps_body_label.setStyleSheet(
            "font-size: 13px; color: #1E293B; line-height: 1.5; background: transparent;"
        )
        details_layout.addWidget(self.steps_body_label)

        divider = QFrame(details_card)
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setStyleSheet("color: #E2E8F0;")
        details_layout.addWidget(divider)

        self.meta_section_label = QLabel(details_card)
        self.meta_section_label.setStyleSheet(
            "font-size: 15px; font-weight: 700; color: #0B1F3A; background: transparent;"
        )
        details_layout.addWidget(self.meta_section_label)

        self.fees_time_detail_label = QLabel(details_card)
        self.fees_time_detail_label.setWordWrap(True)
        self.fees_time_detail_label.setStyleSheet(
            "font-size: 13px; color: #334155; background: transparent;"
        )
        details_layout.addWidget(self.fees_time_detail_label)

        self.legal_basis_detail_label = QLabel(details_card)
        self.legal_basis_detail_label.setWordWrap(True)
        self.legal_basis_detail_label.setStyleSheet(
            "font-size: 13px; color: #334155; background: transparent;"
        )
        details_layout.addWidget(self.legal_basis_detail_label)

        root.addWidget(details_card)
        root.addStretch(1)

        scroll.setWidget(content)
        outer.addWidget(scroll)

    # ------------------------------------------------------------------ #
    # Bilingual Retranslation
    # ------------------------------------------------------------------ #
    def retranslate_ui(self, lang: str) -> None:
        """Update all KPI captions, tree headers, labels, and buttons in ``lang``."""
        self._lang = "en" if str(lang).lower().startswith("en") else "ar"
        strings = _PREREQ_STRINGS[self._lang]

        self.missing_kpi.caption_label.setText(strings["kpi_missing"])
        self.parallel_days_kpi.caption_label.setText(strings["kpi_parallel"])
        self.sequential_days_kpi.caption_label.setText(strings["kpi_sequential"])
        self.cost_kpi.caption_label.setText(strings["kpi_cost"])

        self.tree_section_label.setText(strings["tree_section"])
        self.prereq_tree.setHeaderLabels(
            [strings["col_doc"], strings["col_status"], strings["col_issuer"]]
        )
        self.steps_section_label.setText(strings["steps_section"])
        self.meta_section_label.setText(strings["meta_section"])
        self.source_url_button.setText(strings["portal_btn"])
        self.export_pdf_button.setText(strings["export_pdf_btn"])
        self.export_md_button.setText(strings["export_md_btn"])

        self._render_current()

    # ------------------------------------------------------------------ #
    # Data Binding & Chain Resolution
    # ------------------------------------------------------------------ #
    def set_owned_doc_ids(self, owned_doc_ids: set[str] | list[str]) -> None:
        """Update wallet document IDs and refresh the active prerequisite chain."""
        self.owned_doc_ids = set(owned_doc_ids)
        self.refresh()

    def set_procedure(self, procedure: ProcedureDoc | str) -> PrerequisiteChain | None:
        """Load ``procedure`` (or resolve by ``doc_id``) and compute its chain."""
        if isinstance(procedure, ProcedureDoc):
            self.current_procedure = procedure
            self.docs_by_id.setdefault(procedure.doc_id, procedure)
        else:
            self.current_procedure = self.docs_by_id.get(str(procedure))
        self.refresh()
        return self.current_chain

    def refresh(self) -> None:
        """Re-resolve prerequisite chain via ``retrieval.prerequisite_resolver``."""
        if self.current_procedure is None:
            self.current_chain = None
        else:
            self.current_chain = resolve_prerequisite_chain(
                self.current_procedure,
                self.owned_doc_ids,
                self.taxonomy,
                self.docs_by_id,
            )
        self._render_current()

    def _render_current(self) -> None:
        strings = _PREREQ_STRINGS[self._lang]
        proc = self.current_procedure
        chain = self.current_chain

        if proc is None or chain is None:
            self.proc_title_label.setText(strings["empty_title"])
            self.proc_subtitle_label.setText(strings["empty_subtitle"])
            self.authority_pill.hide()
            self.verified_pill.hide()
            self.source_url_button.setEnabled(False)
            self.export_pdf_button.setEnabled(False)
            self.export_md_button.setEnabled(False)
            self.missing_kpi.value_label.setText("0")
            self.parallel_days_kpi.value_label.setText("0")
            self.sequential_days_kpi.value_label.setText("0")
            self.cost_kpi.value_label.setText("0")
            self.cycle_warning_banner.hide()
            self.prereq_tree.clear()
            self.execution_order_label.setText("")
            self.steps_body_label.setText("")
            self.fees_time_detail_label.setText("")
            self.legal_basis_detail_label.setText("")
            return

        # Header & Metadata
        if self._lang == "ar":
            self.proc_title_label.setText(proc.title_ar)
            self.proc_subtitle_label.setText(proc.title_en)
        else:
            self.proc_title_label.setText(proc.title_en)
            self.proc_subtitle_label.setText(proc.title_ar)

        authority_text = (
            (proc.authority_en or proc.authority) if self._lang == "en" else proc.authority
        )
        self.authority_pill.setText(authority_text)
        self.authority_pill.show()

        if proc.last_verified:
            self.verified_pill.setText(
                strings["verified_label"].format(date=proc.last_verified)
            )
            self.verified_pill.show()
        else:
            self.verified_pill.hide()

        self.source_url_button.setEnabled(True)
        self.export_pdf_button.setEnabled(True)
        self.export_md_button.setEnabled(True)

        # 4-Card KPI Grid (D10 values)
        self.missing_kpi.value_label.setText(str(chain.total_missing_docs))
        self.parallel_days_kpi.value_label.setText(str(chain.total_estimated_days))
        self.sequential_days_kpi.value_label.setText(str(chain.total_sequential_days))
        self.cost_kpi.value_label.setText(f"{chain.total_estimated_fee_egp:.0f}")

        # Cycle Warning Banner
        if chain.cycle_detected or chain.warnings:
            extra = " — ".join(chain.warnings) if chain.warnings else ""
            msg = strings["cycle_warning"] + (f" ({extra})" if extra else "")
            self.cycle_warning_label.setText(msg)
            self.cycle_warning_banner.show()
        else:
            self.cycle_warning_banner.hide()

        # Topological Execution Order Strip
        if chain.ordered_proc_ids:
            ordered_titles: list[str] = []
            for idx, pid in enumerate(chain.ordered_proc_ids, start=1):
                p_doc = self.docs_by_id.get(pid)
                if p_doc is not None:
                    p_title = p_doc.title_ar if self._lang == "ar" else p_doc.title_en
                else:
                    p_title = pid
                ordered_titles.append(f"{idx}. {p_title}")
            self.execution_order_label.setText(
                strings["order_prefix"] + "  →  ".join(ordered_titles)
            )
        else:
            self.execution_order_label.setText(strings["order_none"])

        # Populate Prerequisite Tree
        self.prereq_tree.clear()
        for node in chain.tree:
            item = self._build_tree_item(node)
            self.prereq_tree.addTopLevelItem(item)
        self.prereq_tree.expandAll()

        # Numbered Steps
        active_steps = (proc.steps_en or proc.steps) if self._lang == "en" else proc.steps
        if active_steps:
            lines = [f"{i}. {step}" for i, step in enumerate(active_steps, start=1)]
            self.steps_body_label.setText("\n".join(lines))
        else:
            self.steps_body_label.setText(strings["no_steps"])

        # Fees & Time + Legal Basis
        raw_fees = (
            (proc.fees_and_time_en or proc.fees_and_time)
            if self._lang == "en"
            else proc.fees_and_time
        )
        fees_text = raw_fees or f"{proc.fee_egp:.0f} EGP / {proc.processing_days} d"
        self.fees_time_detail_label.setText(f"{strings['fees_time_label']} {fees_text}")

        raw_legal = (
            (proc.legal_basis_en or proc.legal_basis)
            if self._lang == "en"
            else proc.legal_basis
        )
        self.legal_basis_detail_label.setText(
            f"{strings['legal_label']} {raw_legal or '—'}"
        )

    def _build_tree_item(self, node: PrerequisiteNode) -> QTreeWidgetItem:
        strings = _PREREQ_STRINGS[self._lang]
        doc_name = node.name_ar if self._lang == "ar" else node.name_en
        if not doc_name:
            doc_name = node.doc_id

        if node.cycle_detected:
            status_text = strings["status_cycle"]
        elif node.owned:
            status_text = strings["status_owned"]
        else:
            status_text = strings["status_missing"]

        if node.produced_by_proc_id:
            producer = self.docs_by_id.get(node.produced_by_proc_id)
            if producer is not None:
                p_title = producer.title_ar if self._lang == "ar" else producer.title_en
                p_auth = (
                    (producer.authority_en or producer.authority)
                    if self._lang == "en"
                    else producer.authority
                )
                issuer_text = f"{p_auth} ({p_title})"
            else:
                issuer_text = node.produced_by_proc_id
        else:
            issuer_text = strings["issuer_manual"]

        tree_item = QTreeWidgetItem([doc_name, status_text, issuer_text])
        for child in node.children:
            tree_item.addChild(self._build_tree_item(child))
        return tree_item

    # ------------------------------------------------------------------ #
    # Portal & Exporter Actions
    # ------------------------------------------------------------------ #
    def _on_open_portal(self) -> bool:
        url = self.current_procedure.source_url if self.current_procedure else ""
        return open_official_portal(url)

    def export_to_pdf(self, target_path: Path | str | None = None) -> Path | None:
        """Export the active procedure checklist to PDF via ``ui.exporters``."""
        if self.current_procedure is None or self.current_chain is None:
            return None
        if target_path is None:
            default_name = f"{self.current_procedure.doc_id}_checklist.pdf"
            selected, _ = QFileDialog.getSaveFileName(
                self,
                _PREREQ_STRINGS[self._lang]["save_pdf_title"],
                default_name,
                "PDF Files (*.pdf)",
            )
            if not selected:
                return None
            target_path = selected
        return export_checklist_pdf(
            self.current_procedure,
            self.current_chain,
            self.taxonomy,
            Path(target_path),
        )

    def export_to_markdown(self, target_path: Path | str | None = None) -> Path | None:
        """Export the active procedure checklist to Markdown via ``ui.exporters``."""
        if self.current_procedure is None or self.current_chain is None:
            return None
        if target_path is None:
            default_name = f"{self.current_procedure.doc_id}_checklist.md"
            selected, _ = QFileDialog.getSaveFileName(
                self,
                _PREREQ_STRINGS[self._lang]["save_md_title"],
                default_name,
                "Markdown Files (*.md)",
            )
            if not selected:
                return None
            target_path = selected
        return export_checklist_markdown(
            self.current_procedure,
            self.current_chain,
            self.taxonomy,
            Path(target_path),
        )

    def _on_export_pdf_clicked(self) -> None:
        self.export_to_pdf()

    def _on_export_md_clicked(self) -> None:
        self.export_to_markdown()