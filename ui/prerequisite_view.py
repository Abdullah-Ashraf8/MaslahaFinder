"""Prerequisite chain visualizer and procedure detail panel (GitHub Issue #16).

Renders the recursive prerequisite dependency tree (``✅`` owned / ``❌`` missing),
the D10 summary banner (missing document count, critical-path days, sequential
days, and total EGP), cycle detection warnings, and complete procedure metadata
(steps, fees, legal basis, ``last_verified`` badge, and clickable ``source_url``).

Architectural boundary: contains zero graph traversal or IR/cost math logic;
all chain resolution is delegated to
``retrieval.prerequisite_resolver.resolve_prerequisite_chain``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from urllib.parse import urlparse

from PySide6.QtCore import Qt, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.models import (
    DocTaxonomyItem,
    PrerequisiteChain,
    PrerequisiteNode,
    ProcedureDoc,
)
from retrieval.prerequisite_resolver import resolve_prerequisite_chain

__all__ = ["PrerequisiteView", "DEFAULT_PORTAL_URL"]

DEFAULT_PORTAL_URL = "https://digital.gov.eg/"


def _sanitize_portal_url(url: str) -> str:
    """Return ``url`` if it is a valid http(s) URL, else fallback to Egypt Digital Portal."""
    cleaned = (url or "").strip()
    if not cleaned:
        return DEFAULT_PORTAL_URL
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc):
        return cleaned
    return DEFAULT_PORTAL_URL


def _ordered_sibling_nodes(nodes: list[PrerequisiteNode]) -> list[PrerequisiteNode]:
    """Order sibling nodes prerequisites-first (leaf dependencies before deeper subtrees)."""
    return sorted(
        nodes,
        key=lambda node: (
            1 if node.children else 0,
            0 if node.owned else 1,
            node.doc_id,
        ),
    )


class PrerequisiteView(QWidget):
    """Visualizer for a procedure's prerequisite chain and official metadata."""

    portal_opened = Signal(str)  # Emits the sanitized URL passed to QDesktopServices

    def __init__(
        self,
        taxonomy: Mapping[str, DocTaxonomyItem] | None = None,
        docs_by_id: Mapping[str, ProcedureDoc] | None = None,
        *,
        owned_doc_ids: Iterable[str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("prerequisiteView")
        self.setFont(QFont("Cairo", 10))

        self._taxonomy: dict[str, DocTaxonomyItem] = dict(taxonomy) if taxonomy else {}
        self._docs_by_id: dict[str, ProcedureDoc] = dict(docs_by_id) if docs_by_id else {}
        self._owned_doc_ids: set[str] = set(owned_doc_ids) if owned_doc_ids else set()
        self._current_proc: ProcedureDoc | None = None
        self._current_chain: PrerequisiteChain | None = None
        self._active_portal_url: str = DEFAULT_PORTAL_URL

        self._build_ui()
        self._render_empty_state()

    # ------------------------------------------------------------------ #
    # UI Construction
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(10)

        # Header
        self.header_label = QLabel(
            "مخطط المتطلبات وتفاصيل الإجراء  |  Prerequisite Chain & Procedure Detail",
            self,
        )
        self.header_label.setObjectName("prereqHeaderLabel")
        header_font = QFont("Cairo", 12)
        header_font.setBold(True)
        self.header_label.setFont(header_font)
        root_layout.addWidget(self.header_label)

        # D10 Totals Banner
        self.summary_banner = QFrame(self)
        self.summary_banner.setObjectName("prereqSummaryBanner")
        self.summary_banner.setFrameShape(QFrame.Shape.StyledPanel)
        banner_layout = QHBoxLayout(self.summary_banner)
        banner_layout.setContentsMargins(10, 8, 10, 8)
        banner_layout.setSpacing(12)

        bold_font = QFont("Cairo", 10)
        bold_font.setBold(True)

        self.missing_docs_label = QLabel(self.summary_banner)
        self.missing_docs_label.setObjectName("missingDocsBannerLabel")
        self.missing_docs_label.setFont(bold_font)
        banner_layout.addWidget(self.missing_docs_label)

        self.critical_days_label = QLabel(self.summary_banner)
        self.critical_days_label.setObjectName("criticalDaysBannerLabel")
        self.critical_days_label.setFont(bold_font)
        banner_layout.addWidget(self.critical_days_label)

        self.sequential_days_label = QLabel(self.summary_banner)
        self.sequential_days_label.setObjectName("sequentialDaysBannerLabel")
        self.sequential_days_label.setFont(bold_font)
        banner_layout.addWidget(self.sequential_days_label)

        self.total_fee_label = QLabel(self.summary_banner)
        self.total_fee_label.setObjectName("totalFeeBannerLabel")
        self.total_fee_label.setFont(bold_font)
        banner_layout.addWidget(self.total_fee_label)

        root_layout.addWidget(self.summary_banner)

        # Cycle / Chain Warning Banner
        self.cycle_warning_label = QLabel(self)
        self.cycle_warning_label.setObjectName("cycleWarningBannerLabel")
        self.cycle_warning_label.setWordWrap(True)
        self.cycle_warning_label.setFont(bold_font)
        self.cycle_warning_label.setStyleSheet(
            "QLabel { background-color: #FFF3CD; color: #664D03; "
            "border: 1px solid #FFECB5; border-radius: 4px; padding: 6px 10px; }"
        )
        self.cycle_warning_label.setVisible(False)
        root_layout.addWidget(self.cycle_warning_label)

        # Main Split Area: Left = Prerequisite Tree, Right = Procedure Detail
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setObjectName("prereqSplitter")

        # Left Pane: Tree + Topological Execution Order
        tree_container = QWidget(splitter)
        tree_layout = QVBoxLayout(tree_container)
        tree_layout.setContentsMargins(0, 0, 4, 0)
        tree_layout.setSpacing(6)

        self.tree_title_label = QLabel(
            "شجرة المستندات المطلوبة (✅ متوفر  |  ❌ مفقود)  —  Required Documents Tree",
            tree_container,
        )
        self.tree_title_label.setObjectName("prereqTreeTitleLabel")
        self.tree_title_label.setFont(bold_font)
        tree_layout.addWidget(self.tree_title_label)

        self.tree_widget = QTreeWidget(tree_container)
        self.tree_widget.setObjectName("prerequisiteTreeWidget")
        self.tree_widget.setColumnCount(3)
        self.tree_widget.setHeaderLabels(
            [
                "المستند  |  Document",
                "الحالة  |  Status",
                "جهة الإصدار  |  Produced By",
            ]
        )
        self.tree_widget.setAlternatingRowColors(True)
        self.tree_widget.setWordWrap(True)
        tree_layout.addWidget(self.tree_widget, stretch=1)

        self.ordered_procs_label = QLabel(tree_container)
        self.ordered_procs_label.setObjectName("orderedProcsLabel")
        self.ordered_procs_label.setWordWrap(True)
        tree_layout.addWidget(self.ordered_procs_label)

        splitter.addWidget(tree_container)

        # Right Pane: Scrollable Procedure Details
        detail_scroll = QScrollArea(splitter)
        detail_scroll.setObjectName("procedureDetailScroll")
        detail_scroll.setWidgetResizable(True)
        detail_scroll.setFrameShape(QFrame.Shape.StyledPanel)

        detail_widget = QWidget(detail_scroll)
        detail_layout = QVBoxLayout(detail_widget)
        detail_layout.setContentsMargins(10, 10, 10, 10)
        detail_layout.setSpacing(8)

        self.proc_title_label = QLabel(detail_widget)
        self.proc_title_label.setObjectName("procTitleLabel")
        title_font = QFont("Cairo", 11)
        title_font.setBold(True)
        self.proc_title_label.setFont(title_font)
        self.proc_title_label.setWordWrap(True)
        detail_layout.addWidget(self.proc_title_label)

        meta_row = QHBoxLayout()
        meta_row.setSpacing(8)

        self.authority_label = QLabel(detail_widget)
        self.authority_label.setObjectName("procAuthorityLabel")
        self.authority_label.setWordWrap(True)
        meta_row.addWidget(self.authority_label, stretch=1)

        self.last_verified_badge = QLabel(detail_widget)
        self.last_verified_badge.setObjectName("lastVerifiedBadge")
        self.last_verified_badge.setFont(bold_font)
        self.last_verified_badge.setStyleSheet(
            "QLabel { background-color: #E7F5FF; color: #1864AB; "
            "border: 1px solid #A5D8FF; border-radius: 4px; padding: 3px 8px; }"
        )
        meta_row.addWidget(self.last_verified_badge)
        detail_layout.addLayout(meta_row)

        self.source_url_label = QLabel(detail_widget)
        self.source_url_label.setObjectName("sourceUrlLabel")
        self.source_url_label.setTextFormat(Qt.TextFormat.RichText)
        self.source_url_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextBrowserInteraction
        )
        self.source_url_label.setOpenExternalLinks(False)
        self.source_url_label.setWordWrap(True)
        self.source_url_label.linkActivated.connect(self._on_link_activated)
        detail_layout.addWidget(self.source_url_label)

        self.fees_label = QLabel(detail_widget)
        self.fees_label.setObjectName("procFeesLabel")
        self.fees_label.setWordWrap(True)
        detail_layout.addWidget(self.fees_label)

        self.legal_basis_label = QLabel(detail_widget)
        self.legal_basis_label.setObjectName("procLegalBasisLabel")
        self.legal_basis_label.setWordWrap(True)
        detail_layout.addWidget(self.legal_basis_label)

        steps_header = QLabel(
            "خطوات التنفيذ  |  Procedure Steps",
            detail_widget,
        )
        steps_header.setObjectName("procStepsHeaderLabel")
        steps_header.setFont(bold_font)
        detail_layout.addWidget(steps_header)

        self.steps_list = QListWidget(detail_widget)
        self.steps_list.setObjectName("procStepsList")
        self.steps_list.setAlternatingRowColors(True)
        self.steps_list.setWordWrap(True)
        detail_layout.addWidget(self.steps_list, stretch=1)

        detail_scroll.setWidget(detail_widget)
        splitter.addWidget(detail_scroll)
        splitter.setSizes([520, 480])

        root_layout.addWidget(splitter, stretch=1)

    # ------------------------------------------------------------------ #
    # Public State Accessors & Mutators
    # ------------------------------------------------------------------ #
    @property
    def current_procedure(self) -> ProcedureDoc | None:
        """Return the currently loaded target procedure, if any."""
        return self._current_proc

    @property
    def current_chain(self) -> PrerequisiteChain | None:
        """Return the most recently resolved ``PrerequisiteChain``, if any."""
        return self._current_chain

    def owned_doc_ids(self) -> set[str]:
        """Return a defensive copy of currently known owned document IDs."""
        return set(self._owned_doc_ids)

    def set_context(
        self,
        taxonomy: Mapping[str, DocTaxonomyItem],
        docs_by_id: Mapping[str, ProcedureDoc],
        *,
        owned_doc_ids: Iterable[str] | None = None,
    ) -> None:
        """Update taxonomy and procedure lookup maps, refreshing if a procedure is loaded."""
        self._taxonomy = dict(taxonomy)
        self._docs_by_id = dict(docs_by_id)
        if owned_doc_ids is not None:
            self._owned_doc_ids = set(owned_doc_ids)
        if self._current_proc is not None:
            self.refresh()

    def set_procedure(
        self,
        procedure: ProcedureDoc | str,
        *,
        owned_doc_ids: Iterable[str] | None = None,
        taxonomy: Mapping[str, DocTaxonomyItem] | None = None,
        docs_by_id: Mapping[str, ProcedureDoc] | None = None,
    ) -> PrerequisiteChain | None:
        """Load a target procedure, resolve its prerequisite chain, and render all panes."""
        if taxonomy is not None:
            self._taxonomy = dict(taxonomy)
        if docs_by_id is not None:
            self._docs_by_id = dict(docs_by_id)
        if owned_doc_ids is not None:
            self._owned_doc_ids = set(owned_doc_ids)

        if isinstance(procedure, str):
            resolved_proc = self._docs_by_id.get(procedure)
            if resolved_proc is None:
                self._current_proc = None
                self._current_chain = None
                self._render_empty_state()
                return None
            self._current_proc = resolved_proc
        else:
            self._current_proc = procedure
            self._docs_by_id.setdefault(procedure.doc_id, procedure)

        return self.refresh()

    # Convenient alias matching test/caller vocabulary
    load_procedure = set_procedure

    @Slot(object)
    def on_wallet_changed(self, owned_doc_ids: Iterable[str]) -> None:
        """Slot connected to ``WalletPanel.wallet_changed`` to refresh tree & totals."""
        self._owned_doc_ids = set(owned_doc_ids)
        if self._current_proc is not None:
            self.refresh()

    def refresh(self) -> PrerequisiteChain | None:
        """Re-run ``resolve_prerequisite_chain`` for the active procedure and update UI."""
        if self._current_proc is None:
            self._current_chain = None
            self._render_empty_state()
            return None

        chain = resolve_prerequisite_chain(
            self._current_proc,
            set(self._owned_doc_ids),
            self._taxonomy,
            self._docs_by_id,
        )
        self._current_chain = chain
        self._render_chain_and_details(self._current_proc, chain)
        return chain

    def open_source_url(self) -> bool:
        """Open the active procedure's sanitized ``source_url`` via ``QDesktopServices``."""
        target_url = self._active_portal_url
        self.portal_opened.emit(target_url)
        return QDesktopServices.openUrl(QUrl(target_url))

    # ------------------------------------------------------------------ #
    # Rendering Helpers
    # ------------------------------------------------------------------ #
    def _render_empty_state(self) -> None:
        self._update_banner_totals(
            missing_docs=0,
            critical_days=0,
            sequential_days=0,
            total_fee=0.0,
        )
        self.cycle_warning_label.clear()
        self.cycle_warning_label.setVisible(False)
        self.tree_widget.clear()
        self.ordered_procs_label.setText(
            "ترتيب التنفيذ: —  |  Execution Order: —"
        )
        self.proc_title_label.setText(
            "اختر إجراءً لعرض سلسلة المتطلبات والتفاصيل  |  "
            "Select a procedure to view its prerequisite chain and details"
        )
        self.authority_label.setText("الجهة المختصة / Authority: —")
        self.last_verified_badge.setText("آخر تحقق / Last Verified: —")
        self._active_portal_url = DEFAULT_PORTAL_URL
        self.source_url_label.setText(
            f'البوابة الرسمية / Official Portal: <a href="{DEFAULT_PORTAL_URL}">{DEFAULT_PORTAL_URL}</a>'
        )
        self.fees_label.setText("الرسوم والمدة / Fees & Time: —")
        self.legal_basis_label.setText("السند القانوني / Legal Basis: —")
        self.steps_list.clear()

    def _render_chain_and_details(
        self,
        proc: ProcedureDoc,
        chain: PrerequisiteChain,
    ) -> None:
        # 1. Summary banner (D10 totals)
        self._update_banner_totals(
            missing_docs=chain.total_missing_docs,
            critical_days=chain.total_estimated_days,
            sequential_days=chain.total_sequential_days,
            total_fee=chain.total_estimated_fee_egp,
        )

        # 2. Cycle / warning alert
        if chain.cycle_detected or chain.warnings:
            warning_parts: list[str] = []
            if chain.cycle_detected:
                warning_parts.append(
                    "⚠️ تحذير: تم اكتشاف حلقة اعتمادية في سلسلة المستندات / "
                    "Warning: Dependency cycle detected in prerequisite graph."
                )
            warning_parts.extend(chain.warnings)
            self.cycle_warning_label.setText("\n".join(warning_parts))
            self.cycle_warning_label.setVisible(True)
        else:
            self.cycle_warning_label.clear()
            self.cycle_warning_label.setVisible(False)

        # 3. Prerequisite tree
        self.tree_widget.clear()
        for node in _ordered_sibling_nodes(chain.tree):
            top_item = self._build_tree_item(node)
            self.tree_widget.addTopLevelItem(top_item)
        self.tree_widget.expandAll()
        for col in range(self.tree_widget.columnCount()):
            self.tree_widget.resizeColumnToContents(col)

        # 4. Topological execution order (ordered_proc_ids)
        if chain.ordered_proc_ids:
            ordered_labels: list[str] = []
            for step_num, proc_id in enumerate(chain.ordered_proc_ids, start=1):
                step_proc = self._docs_by_id.get(proc_id)
                if step_proc is not None:
                    ordered_labels.append(
                        f"{step_num}. {step_proc.title_ar} ({step_proc.title_en})"
                    )
                else:
                    ordered_labels.append(f"{step_num}. {proc_id}")
            self.ordered_procs_label.setText(
                "ترتيب التنفيذ المقترح / Topological Execution Plan:\n"
                + "  ←  ".join(ordered_labels)
            )
        else:
            self.ordered_procs_label.setText(
                "ترتيب التنفيذ المقترح / Topological Execution Plan: لا توجد إجراءات مسبقة / Ready to apply"
            )

        # 5. Procedure detail metadata
        self.proc_title_label.setText(f"{proc.title_ar}  —  {proc.title_en}")
        self.authority_label.setText(
            f"الجهة المختصة / Authority: {proc.authority}  |  القناة / Channel: {proc.channel}"
        )

        verified_text = proc.last_verified.strip() or "غير محدد / N/A"
        self.last_verified_badge.setText(
            f"آخر تحقق / Last Verified: {verified_text}"
        )

        safe_url = _sanitize_portal_url(proc.source_url)
        self._active_portal_url = safe_url
        self.source_url_label.setText(
            f'المصدر الرسمي / Official Source: <a href="{safe_url}">{safe_url}</a>'
        )

        fee_summary = (
            f"الرسوم الأساسية / Base Fee: {proc.fee_egp:.2f} EGP  |  "
            f"مدة الإجراء / Processing: {proc.processing_days} يوم (days)"
        )
        if proc.fees_and_time.strip():
            fee_summary += f"\n{proc.fees_and_time.strip()}"
        self.fees_label.setText(fee_summary)

        legal_text = proc.legal_basis.strip() or "غير مذكور / Not specified"
        self.legal_basis_label.setText(
            f"السند القانوني / Legal Basis: {legal_text}"
        )

        self.steps_list.clear()
        for idx, step_text in enumerate(proc.steps, start=1):
            item = QListWidgetItem(f"{idx}. {step_text}")
            self.steps_list.addItem(item)

    def _build_tree_item(self, node: PrerequisiteNode) -> QTreeWidgetItem:
        icon = "✅" if node.owned else "❌"
        cycle_tag = " ⚠️ [CYCLE]" if node.cycle_detected else ""
        doc_label = f"{icon} {node.name_ar} — {node.name_en}{cycle_tag}"

        status_label = (
            "✅ متوفر في المحفظة / Owned"
            if node.owned
            else "❌ مفقود / Missing"
        )

        if node.produced_by_proc_id:
            producer = self._docs_by_id.get(node.produced_by_proc_id)
            if producer is not None:
                producer_label = f"{producer.title_ar} ({producer.doc_id})"
            else:
                producer_label = node.produced_by_proc_id
        else:
            producer_label = "يُستخرج يدوياً / Obtain manually"

        tree_item = QTreeWidgetItem([doc_label, status_label, producer_label])
        tree_item.setData(0, Qt.ItemDataRole.UserRole, node.doc_id)
        tree_item.setData(0, Qt.ItemDataRole.UserRole + 1, node.owned)

        for child in _ordered_sibling_nodes(node.children):
            tree_item.addChild(self._build_tree_item(child))

        return tree_item

    def _update_banner_totals(
        self,
        *,
        missing_docs: int,
        critical_days: int,
        sequential_days: int,
        total_fee: float,
    ) -> None:
        self.missing_docs_label.setText(
            f"المستندات الناقصة: {missing_docs}  |  Missing Docs: {missing_docs}"
        )
        self.critical_days_label.setText(
            f"المدة الحرجة (توازي): {critical_days} يوم  |  Critical-Path Days: {critical_days}"
        )
        self.sequential_days_label.setText(
            f"المدة التتابعية: {sequential_days} يوم  |  Sequential Days: {sequential_days}"
        )
        self.total_fee_label.setText(
            f"إجمالي الرسوم: {total_fee:.2f} ج.م  |  Total Cost: {total_fee:.2f} EGP"
        )

    def _on_link_activated(self, link: str) -> None:
        safe_url = _sanitize_portal_url(link)
        self._active_portal_url = safe_url
        self.portal_opened.emit(safe_url)
        QDesktopServices.openUrl(QUrl(safe_url))