"""Offline Markdown, PDF, and CSV exporters plus safe portal links (Issue #18).

Exports:
* ``export_checklist_markdown``: UTF-8 Markdown checklist with ✅/❌ status,
  topological execution order, procedure steps, D10 dual day totals
  (critical-path and sequential), total fee, legal basis, and D15 disclaimer.
* ``export_checklist_pdf``: Multi-page Arabic-safe PDF rendered natively via
  ``QTextDocument`` + ``QPrinter`` using the bundled Cairo font (zero external
  binaries).
* ``export_evaluation_csv``: Excel-friendly UTF-8 with BOM (``utf-8-sig``) CSV
  containing macro summary metrics and per-query breakdowns across all models.
* ``open_official_portal``: Validates ``http``/``https`` URLs and falls back to
  ``https://digital.gov.eg/`` before opening via ``QDesktopServices``.

Architectural boundary: UI export layer only — zero IR math, scoring, or
stemming logic.
"""

from __future__ import annotations

import csv
import html
from pathlib import Path
from urllib.parse import urlparse

from PySide6.QtCore import QMarginsF, QUrl
from PySide6.QtGui import QDesktopServices, QFont, QPageLayout, QPageSize, QTextDocument
from PySide6.QtPrintSupport import QPrinter

from core.models import (
    DocTaxonomyItem,
    EvaluationReport,
    PrerequisiteChain,
    PrerequisiteNode,
    ProcedureDoc,
)
from ui.main_window import D15_DISCLAIMER_TEXT, load_cairo_font

__all__ = [
    "DEFAULT_PORTAL_URL",
    "sanitize_portal_url",
    "export_checklist_markdown",
    "export_checklist_pdf",
    "export_evaluation_csv",
    "open_official_portal",
]

DEFAULT_PORTAL_URL = "https://digital.gov.eg/"


def sanitize_portal_url(url: str | None) -> str:
    """Return ``url`` if it is a safe ``http``/``https`` URL, else ``DEFAULT_PORTAL_URL``."""
    cleaned = (url or "").strip()
    if not cleaned:
        return DEFAULT_PORTAL_URL
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        return DEFAULT_PORTAL_URL

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc):
        return cleaned
    return DEFAULT_PORTAL_URL


def open_official_portal(url: str) -> bool:
    """Open ``url`` in the default browser, falling back to ``DEFAULT_PORTAL_URL`` if invalid."""
    safe_url = sanitize_portal_url(url)
    return bool(QDesktopServices.openUrl(QUrl(safe_url)))


def _resolve_node_labels(
    node: PrerequisiteNode,
    taxonomy: dict[str, DocTaxonomyItem],
) -> tuple[str, str]:
    """Return ``(name_ar, name_en)`` using node fields with taxonomy fallback."""
    tax_item = taxonomy.get(node.doc_id)
    name_ar = node.name_ar.strip() or (tax_item.name_ar if tax_item else node.doc_id)
    name_en = node.name_en.strip() or (tax_item.name_en if tax_item else node.doc_id)
    return name_ar, name_en


def _render_md_tree_lines(
    nodes: list[PrerequisiteNode],
    taxonomy: dict[str, DocTaxonomyItem],
    depth: int = 0,
) -> list[str]:
    """Recursively format prerequisite nodes as nested Markdown checklist items."""
    lines: list[str] = []
    indent = "  " * depth
    for node in nodes:
        name_ar, name_en = _resolve_node_labels(node, taxonomy)
        checkbox = "[x]" if node.owned else "[ ]"
        icon = "✅" if node.owned else "❌"
        status_label = "متوفر / Owned" if node.owned else "مفقود / Missing"
        producer = (
            f" ← `{node.produced_by_proc_id}`"
            if node.produced_by_proc_id
            else " *(يُستخرج يدوياً / Obtain manually)*"
        )
        cycle_note = " ⚠️ **[CYCLE DETECTED]**" if node.cycle_detected else ""
        lines.append(
            f"{indent}- {checkbox} {icon} **{name_ar}** ({name_en}) — {status_label}{producer}{cycle_note}"
        )
        if node.children:
            lines.extend(_render_md_tree_lines(node.children, taxonomy, depth + 1))
    return lines


def export_checklist_markdown(
    proc: ProcedureDoc,
    chain: PrerequisiteChain,
    taxonomy: dict[str, DocTaxonomyItem],
    path: Path,
) -> Path:
    """Write a complete bilingual Markdown checklist for ``proc`` and ``chain``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    safe_url = sanitize_portal_url(proc.source_url)
    verified = proc.last_verified.strip() or "غير محدد / N/A"
    legal = proc.legal_basis.strip() or "غير مذكور / Not specified"
    fees_note = proc.fees_and_time.strip() or f"{proc.fee_egp:.2f} EGP / {proc.processing_days} days"

    lines: list[str] = [
        f"# {proc.title_ar} — {proc.title_en}",
        "",
        f"- **معرف الإجراء / Procedure ID:** `{proc.doc_id}`",
        f"- **الجهة المختصة / Authority:** {proc.authority}",
        f"- **القناة / Channel:** {proc.channel}",
        f"- **آخر تحقق / Last Verified:** {verified}",
        f"- **المصدر الرسمي / Official Source:** [{safe_url}]({safe_url})",
        f"- **السند القانوني / Legal Basis:** {legal}",
        f"- **الرسوم والمدة الأساسية / Base Fees & Time:** {fees_note}",
        "",
        "## ملخص سلسلة المتطلبات (D10) / Prerequisite Chain Totals",
        "",
        "| البند / Metric | القيمة / Value |",
        "| :--- | :--- |",
        f"| المستندات الناقصة / Missing Documents | {chain.total_missing_docs} |",
        f"| المدة الحرجة (مسار متوازي) / Critical-Path Days | {chain.total_estimated_days} يوم (days) |",
        f"| المدة التتابعية (أسوأ حالة) / Sequential Days | {chain.total_sequential_days} يوم (days) |",
        f"| إجمالي الرسوم التقديرية / Total Estimated Cost | {chain.total_estimated_fee_egp:.2f} ج.م (EGP) |",
        "",
    ]

    if chain.cycle_detected or chain.warnings:
        lines.append("## ⚠️ تنبيهات السلسلة / Chain Warnings")
        lines.append("")
        if chain.cycle_detected:
            lines.append(
                "- ⚠️ تم اكتشاف حلقة اعتمادية في شجرة المتطلبات / Dependency cycle detected in prerequisite graph."
            )
        for warning in chain.warnings:
            lines.append(f"- {warning}")
        lines.append("")

    lines.append("## قائمة المستندات المطلوبة / Required Documents Checklist")
    lines.append("")
    if chain.tree:
        lines.extend(_render_md_tree_lines(chain.tree, taxonomy))
    elif proc.required_doc_ids:
        for req_id in proc.required_doc_ids:
            tax_item = taxonomy.get(req_id)
            label_ar = tax_item.name_ar if tax_item else req_id
            label_en = tax_item.name_en if tax_item else req_id
            is_missing = req_id in chain.missing_doc_ids
            icon = "❌" if is_missing else "✅"
            checkbox = "[ ]" if is_missing else "[x]"
            lines.append(f"- {checkbox} {icon} **{label_ar}** ({label_en})")
    else:
        lines.append("- ✅ لا توجد مستندات مسبقة مطلوبة / No prerequisite documents required.")
    lines.append("")

    lines.append("## ترتيب التنفيذ المقترح / Topological Execution Order")
    lines.append("")
    if chain.ordered_proc_ids:
        for idx, proc_id in enumerate(chain.ordered_proc_ids, start=1):
            lines.append(f"{idx}. `{proc_id}`")
    else:
        lines.append(f"1. `{proc.doc_id}`")
    lines.append("")

    lines.append("## خطوات التقديم / Procedure Steps")
    lines.append("")
    if proc.steps:
        for idx, step in enumerate(proc.steps, start=1):
            lines.append(f"{idx}. {step}")
    else:
        lines.append("1. راجع الجهة المختصة لإتمام الإجراء / Consult the issuing authority.")
    lines.append("")

    lines.extend([
        "---",
        f"*{D15_DISCLAIMER_TEXT}*",
        "",
    ])

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _render_html_tree(
    nodes: list[PrerequisiteNode],
    taxonomy: dict[str, DocTaxonomyItem],
) -> str:
    """Recursively render prerequisite nodes as nested HTML lists for PDF output."""
    if not nodes:
        return ""
    items_html: list[str] = ["<ul class='tree'>"]
    for node in nodes:
        name_ar, name_en = _resolve_node_labels(node, taxonomy)
        icon = "✅" if node.owned else "❌"
        status_cls = "owned" if node.owned else "missing"
        status_text = "متوفر / Owned" if node.owned else "مفقود / Missing"
        producer_text = (
            f"إصدار: {html.escape(node.produced_by_proc_id)}"
            if node.produced_by_proc_id
            else "يُستخرج يدوياً / Obtain manually"
        )
        cycle_badge = (
            " <span class='warn-tag'>⚠️ CYCLE</span>" if node.cycle_detected else ""
        )
        nested = _render_html_tree(node.children, taxonomy) if node.children else ""
        items_html.append(
            f"<li class='{status_cls}'>"
            f"<span class='icon'>{icon}</span> "
            f"<strong>{html.escape(name_ar)}</strong> ({html.escape(name_en)}) "
            f"— <span class='status'>{status_text}</span> "
            f"<span class='meta'>[{producer_text}]</span>{cycle_badge}"
            f"{nested}"
            f"</li>"
        )
    items_html.append("</ul>")
    return "\n".join(items_html)


def _build_checklist_html(
    proc: ProcedureDoc,
    chain: PrerequisiteChain,
    taxonomy: dict[str, DocTaxonomyItem],
) -> str:
    """Assemble RTL bilingual HTML document for ``QTextDocument`` PDF printing."""
    safe_url = sanitize_portal_url(proc.source_url)
    verified = proc.last_verified.strip() or "غير محدد / N/A"
    legal = proc.legal_basis.strip() or "غير مذكور / Not specified"
    fees_note = proc.fees_and_time.strip() or f"{proc.fee_egp:.2f} EGP / {proc.processing_days} days"

    warnings_html = ""
    if chain.cycle_detected or chain.warnings:
        warn_items: list[str] = []
        if chain.cycle_detected:
            warn_items.append(
                "<li>⚠️ تم اكتشاف حلقة اعتمادية في سلسلة المتطلبات / Dependency cycle detected.</li>"
            )
        for w in chain.warnings:
            warn_items.append(f"<li>{html.escape(w)}</li>")
        warnings_html = (
            "<div class='warning-box'>"
            "<strong>⚠️ تنبيهات السلسلة / Chain Warnings</strong>"
            f"<ul>{''.join(warn_items)}</ul>"
            "</div>"
        )

    if chain.tree:
        tree_html = _render_html_tree(chain.tree, taxonomy)
    else:
        tree_html = "<p>✅ لا توجد مستندات مسبقة مطلوبة / No prerequisite documents required.</p>"

    ordered_ids = chain.ordered_proc_ids or [proc.doc_id]
    order_items = "".join(f"<li><code>{html.escape(pid)}</code></li>" for pid in ordered_ids)

    if proc.steps:
        step_items = "".join(f"<li>{html.escape(step)}</li>" for step in proc.steps)
    else:
        step_items = "<li>راجع الجهة المختصة لإتمام الإجراء / Consult the issuing authority.</li>"

    return f"""<!DOCTYPE html>
<html dir="rtl" lang="ar">
<head>
<meta charset="utf-8" />
<style>
  body {{
    font-family: 'Cairo', sans-serif;
    font-size: 10pt;
    color: #102A43;
    line-height: 1.5;
  }}
  h1 {{
    font-size: 15pt;
    color: #102A43;
    border-bottom: 2px solid #0D9488;
    padding-bottom: 6px;
    margin-bottom: 10px;
  }}
  h2 {{
    font-size: 12pt;
    color: #0F766E;
    margin-top: 14px;
    margin-bottom: 6px;
  }}
  .meta-table, .totals-table {{
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 10px;
  }}
  .meta-table td, .totals-table th, .totals-table td {{
    border: 1px solid #CBD5E1;
    padding: 5px 8px;
    text-align: right;
  }}
  .totals-table th {{
    background-color: #102A43;
    color: #FFFFFF;
  }}
  .totals-table td {{
    background-color: #F8FAFC;
    font-weight: bold;
  }}
  .warning-box {{
    background-color: #FFF3CD;
    border: 1px solid #FFECB5;
    color: #664D03;
    padding: 8px 10px;
    margin: 10px 0;
  }}
  ul.tree {{
    list-style-type: none;
    padding-right: 16px;
    margin: 4px 0;
  }}
  ul.tree li {{
    margin: 4px 0;
  }}
  .owned .status {{ color: #0F766E; font-weight: bold; }}
  .missing .status {{ color: #B91C1C; font-weight: bold; }}
  .meta {{ color: #486581; font-size: 9pt; }}
  .warn-tag {{ color: #B45309; font-weight: bold; }}
  ol {{ padding-right: 22px; }}
  ol li {{ margin-bottom: 4px; }}
  .footer {{
    margin-top: 18px;
    padding-top: 8px;
    border-top: 1px solid #CBD5E1;
    font-size: 8.5pt;
    color: #486581;
  }}
</style>
</head>
<body>
  <h1>{html.escape(proc.title_ar)} — {html.escape(proc.title_en)}</h1>

  <table class="meta-table">
    <tr><td><strong>الجهة المختصة / Authority</strong></td><td>{html.escape(proc.authority)}</td></tr>
    <tr><td><strong>القناة / Channel</strong></td><td>{html.escape(proc.channel)}</td></tr>
    <tr><td><strong>آخر تحقق / Last Verified</strong></td><td>{html.escape(verified)}</td></tr>
    <tr><td><strong>المصدر الرسمي / Official Source</strong></td><td><a href="{html.escape(safe_url)}">{html.escape(safe_url)}</a></td></tr>
    <tr><td><strong>السند القانوني / Legal Basis</strong></td><td>{html.escape(legal)}</td></tr>
    <tr><td><strong>الرسوم والمدة الأساسية / Base Fees &amp; Time</strong></td><td>{html.escape(fees_note)}</td></tr>
  </table>

  <h2>ملخص سلسلة المتطلبات (D10) / Prerequisite Chain Totals</h2>
  <table class="totals-table">
    <tr>
      <th>المستندات الناقصة / Missing Docs</th>
      <th>المدة الحرجة (توازي) / Critical-Path Days</th>
      <th>المدة التتابعية / Sequential Days</th>
      <th>إجمالي الرسوم / Total Fee</th>
    </tr>
    <tr>
      <td>{chain.total_missing_docs}</td>
      <td>{chain.total_estimated_days} يوم (days)</td>
      <td>{chain.total_sequential_days} يوم (days)</td>
      <td>{chain.total_estimated_fee_egp:.2f} ج.م (EGP)</td>
    </tr>
  </table>

  {warnings_html}

  <h2>قائمة المستندات المطلوبة / Required Documents Checklist</h2>
  {tree_html}

  <h2>ترتيب التنفيذ المقترح / Topological Execution Order</h2>
  <ol>{order_items}</ol>

  <h2>خطوات التقديم / Procedure Steps</h2>
  <ol>{step_items}</ol>

  <div class="footer">{html.escape(D15_DISCLAIMER_TEXT)}</div>
</body>
</html>"""


def export_checklist_pdf(
    proc: ProcedureDoc,
    chain: PrerequisiteChain,
    taxonomy: dict[str, DocTaxonomyItem],
    path: Path,
) -> Path:
    """Render a multi-page Arabic-compatible PDF checklist via ``QTextDocument`` + ``QPrinter``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cairo_font: QFont = load_cairo_font(10)

    printer = QPrinter(QPrinter.PrinterMode.HighResolution)
    printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
    printer.setOutputFileName(str(out_path))
    printer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    printer.setPageMargins(
        QMarginsF(14.0, 14.0, 14.0, 14.0),
        QPageLayout.Unit.Millimeter,
    )

    document = QTextDocument()
    document.setDefaultFont(cairo_font)
    document.setHtml(_build_checklist_html(proc, chain, taxonomy))

    print_method = getattr(document, "print_", None) or getattr(document, "print")
    print_method(printer)
    return out_path


def export_evaluation_csv(report: EvaluationReport, path: Path) -> Path:
    """Export ``report`` summary and per-query metrics as UTF-8 with BOM CSV (Excel Arabic)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "record_type",
        "model",
        "query_id",
        "query_text",
        "k",
        "P@K",
        "Recall",
        "F1",
        "AP_or_MAP",
        "NDCG@K",
    ]

    with open(out_path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        # 1. Macro summary rows per retrieval model
        for model in sorted(report.summary.keys()):
            metrics = report.summary[model]
            writer.writerow(
                {
                    "record_type": "summary",
                    "model": model,
                    "query_id": "ALL",
                    "query_text": "",
                    "k": report.k,
                    "P@K": f"{float(metrics.get('P@K', 0.0)):.6f}",
                    "Recall": f"{float(metrics.get('Recall', 0.0)):.6f}",
                    "F1": f"{float(metrics.get('F1', 0.0)):.6f}",
                    "AP_or_MAP": f"{float(metrics.get('MAP', 0.0)):.6f}",
                    "NDCG@K": f"{float(metrics.get('NDCG@K', 0.0)):.6f}",
                }
            )

        # 2. Per-query metric rows
        for model in sorted(report.per_query.keys()):
            qmap = report.per_query[model]
            for qid in sorted(qmap.keys()):
                qm = qmap[qid]
                writer.writerow(
                    {
                        "record_type": "query",
                        "model": model,
                        "query_id": qid,
                        "query_text": report.query_texts.get(qid, ""),
                        "k": qm.k,
                        "P@K": f"{qm.precision_at_k:.6f}",
                        "Recall": f"{qm.recall:.6f}",
                        "F1": f"{qm.f1:.6f}",
                        "AP_or_MAP": f"{qm.average_precision:.6f}",
                        "NDCG@K": f"{qm.ndcg_at_k:.6f}",
                    }
                )

    return out_path