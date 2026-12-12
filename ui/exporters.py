"""Markdown, PDF, CSV exporters and safe official portal launcher for MaslahaFinder.

Strictly UI-layer export utilities: zero Information Retrieval math. Uses
explicit UTF-8 encoding everywhere and Qt's built-in QTextDocument + QPrinter
for offline multi-page Arabic/English PDF generation.
"""

from __future__ import annotations

import csv
import html
from pathlib import Path
from urllib.parse import urlparse

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices, QPageLayout, QPageSize, QTextDocument
from PySide6.QtPrintSupport import QPrinter

from core.models import (
    DocTaxonomyItem,
    EvaluationReport,
    PrerequisiteChain,
    PrerequisiteNode,
    ProcedureDoc,
)
from ui.main_window import DISCLAIMER_TEXT, load_cairo_font

__all__ = [
    "DEFAULT_PORTAL_URL",
    "sanitize_portal_url",
    "export_checklist_markdown",
    "export_checklist_pdf",
    "export_evaluation_csv",
    "open_official_portal",
]

DEFAULT_PORTAL_URL = "https://digital.gov.eg/"


def _bilingual_pair(ar_text: str, en_text: str, fallback: str = "N/A") -> str:
    ar_clean = (ar_text or "").strip()
    en_clean = (en_text or "").strip()
    if ar_clean and en_clean and ar_clean != en_clean:
        return f"{ar_clean} / {en_clean}"
    return ar_clean or en_clean or fallback


def _render_markdown_tree(
    nodes: list[PrerequisiteNode],
    taxonomy: dict[str, DocTaxonomyItem],
    depth: int = 0,
) -> list[str]:
    lines: list[str] = []
    indent = "  " * depth
    for node in nodes:
        mark = "[x] [OWNED]" if node.owned else "[ ] [MISSING]"
        tax = taxonomy.get(node.doc_id)
        name_ar = node.name_ar or (tax.name_ar if tax else node.doc_id)
        name_en = node.name_en or (tax.name_en if tax else "")
        title = f"{name_ar} / {name_en}" if name_en else name_ar
        producer = (
            f" *(Produced by: `{node.produced_by_proc_id}`)*"
            if node.produced_by_proc_id
            else " *(Obtain directly from issuing authority)*"
        )
        cycle_tag = " **[CYCLE DETECTED]**" if node.cycle_detected else ""
        lines.append(f"{indent}- {mark} **{title}**{producer}{cycle_tag}")
        if node.children:
            lines.extend(_render_markdown_tree(node.children, taxonomy, depth + 1))
    return lines


def export_checklist_markdown(
    proc: ProcedureDoc,
    chain: PrerequisiteChain,
    taxonomy: dict[str, DocTaxonomyItem],
    path: Path | str,
) -> Path:
    """Write a UTF-8 bilingual prerequisite checklist Markdown file to ``path``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    authority_display = _bilingual_pair(proc.authority, proc.authority_en, fallback="N/A")
    fees_display = _bilingual_pair(proc.fees_and_time, proc.fees_and_time_en, fallback="N/A")
    legal_display = _bilingual_pair(proc.legal_basis, proc.legal_basis_en, fallback="N/A")

    lines: list[str] = [
        f"# {proc.title_ar} — {proc.title_en}",
        "",
        f"- **Procedure ID:** `{proc.doc_id}`",
        f"- **Authority / الجهة:** {authority_display}",
        f"- **Channel / قناة التقديم:** {proc.channel}",
        f"- **Last Verified / آخر تحقق:** {proc.last_verified or 'N/A'}",
        f"- **Official Portal / البوابة الرسمية:** {proc.source_url or DEFAULT_PORTAL_URL}",
        "",
        "## Summary Totals / ملخص المتطلبات والمدة والتكلفة",
        "",
        f"- **Missing Documents / المستندات الناقصة:** {chain.total_missing_docs}",
        f"- **Critical-Path Days (Parallel) / أيام المسار الحرج:** {chain.total_estimated_days}",
        f"- **Sequential Days / إجمالي الأيام المتتابعة:** {chain.total_sequential_days}",
        f"- **Total Estimated Cost / التكلفة التقديرية:** {chain.total_estimated_fee_egp:.2f} EGP",
        "",
    ]

    if chain.cycle_detected or chain.warnings:
        lines.append("> **Dependency Warning:** " + "; ".join(chain.warnings or ["Cycle detected"]))
        lines.append("")

    lines.append("## Prerequisite Documents Checklist / قائمة المستندات المطلوبة")
    lines.append("")
    if chain.tree:
        lines.extend(_render_markdown_tree(chain.tree, taxonomy))
    else:
        lines.append("- No prerequisite documents required / لا يتطلب مستندات مسبقة.")
    lines.append("")

    if chain.ordered_proc_ids:
        lines.append("## Recommended Execution Order / الترتيب المقترح للتنفيذ")
        lines.append("")
        for idx, pid in enumerate(chain.ordered_proc_ids, start=1):
            lines.append(f"{idx}. `{pid}`")
        lines.append("")

    lines.append("## Procedure Steps / خطوات التنفيذ")
    lines.append("")
    if proc.steps:
        for idx, step in enumerate(proc.steps, start=1):
            lines.append(f"{idx}. {step}")
        if proc.steps_en:
            lines.append("")
            lines.append("### Steps (English)")
            lines.append("")
            for idx, step_en in enumerate(proc.steps_en, start=1):
                lines.append(f"{idx}. {step_en}")
    elif proc.steps_en:
        for idx, step_en in enumerate(proc.steps_en, start=1):
            lines.append(f"{idx}. {step_en}")
    else:
        lines.append("1. Follow instructions at the issuing authority.")
    lines.append("")

    lines.append("## Fees, Time & Legal Basis / الرسوم والسند القانوني")
    lines.append("")
    lines.append(f"- **Fees & Time / الرسوم والمدة:** {fees_display}")
    lines.append(f"- **Legal Basis / السند القانوني:** {legal_display}")
    lines.append("")
    lines.append("---")
    lines.append(f"*{DISCLAIMER_TEXT}*")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _render_html_tree(
    nodes: list[PrerequisiteNode],
    taxonomy: dict[str, DocTaxonomyItem],
) -> str:
    if not nodes:
        return "<p>No prerequisite documents required / لا يتطلب مستندات مسبقة.</p>"
    items: list[str] = ["<ul>"]
    for node in nodes:
        badge = "Owned" if node.owned else "Missing"
        color = "#065F46" if node.owned else "#B45309"
        tax = taxonomy.get(node.doc_id)
        name_ar = html.escape(node.name_ar or (tax.name_ar if tax else node.doc_id))
        name_en = html.escape(node.name_en or (tax.name_en if tax else ""))
        label = f"{name_ar} — {name_en}" if name_en else name_ar
        items.append(
            f'<li style="margin-bottom:6px;">'
            f'<strong style="color:{color};">[{badge}]</strong> {label}'
        )
        if node.children:
            items.append(_render_html_tree(node.children, taxonomy))
        items.append("</li>")
    items.append("</ul>")
    return "".join(items)


def export_checklist_pdf(
    proc: ProcedureDoc,
    chain: PrerequisiteChain,
    taxonomy: dict[str, DocTaxonomyItem],
    path: Path | str,
) -> Path:
    """Render a multi-page bilingual checklist PDF using ``QTextDocument`` + ``QPrinter``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cairo = load_cairo_font(10)
    authority_display = _bilingual_pair(proc.authority, proc.authority_en, fallback="N/A")
    fees_display = _bilingual_pair(proc.fees_and_time, proc.fees_and_time_en, fallback="N/A")
    legal_display = _bilingual_pair(proc.legal_basis, proc.legal_basis_en, fallback="N/A")

    steps_ar = proc.steps or ([] if proc.steps_en else ["Follow official instructions."])
    steps_html = "".join(
        f"<li style='margin-bottom:5px;'>{html.escape(step)}</li>"
        for step in steps_ar
    )
    steps_en_block = ""
    if proc.steps_en:
        steps_en_items = "".join(
            f"<li style='margin-bottom:5px;'>{html.escape(step_en)}</li>"
            for step_en in proc.steps_en
        )
        steps_en_block = f"<h3>Steps (English)</h3><ol>{steps_en_items}</ol>"

    tree_html = _render_html_tree(chain.tree, taxonomy)

    doc_html = f"""
    <html>
    <head>
      <meta charset="utf-8" />
      <style>
        body {{
          font-family: "Cairo", "Segoe UI", Tahoma, sans-serif;
          color: #0F172A;
          font-size: 11pt;
        }}
        .banner {{
          background-color: #0B1F3A;
          color: #FFFFFF;
          padding: 14px 18px;
          border-bottom: 4px solid #0D9488;
        }}
        .kpi-table {{
          width: 100%;
          border-collapse: collapse;
          margin-top: 12px;
          margin-bottom: 14px;
        }}
        .kpi-table td {{
          border: 1px solid #CBD5E1;
          padding: 8px 10px;
          text-align: center;
          background-color: #F8FAFC;
        }}
        h2 {{
          color: #0B1F3A;
          border-bottom: 1px solid #CBD5E1;
          padding-bottom: 4px;
          margin-top: 16px;
        }}
        h3 {{
          color: #0F766E;
          margin-top: 12px;
          margin-bottom: 4px;
          font-size: 11.5pt;
        }}
        .footer {{
          margin-top: 20px;
          padding-top: 8px;
          border-top: 1px solid #CBD5E1;
          font-size: 9pt;
          color: #475569;
        }}
      </style>
    </head>
    <body>
      <div class="banner">
        <div style="font-size:15pt; font-weight:bold;">{html.escape(proc.title_ar)}</div>
        <div style="font-size:11pt; color:#CBD5E1;">{html.escape(proc.title_en)}</div>
        <div style="font-size:9.5pt; color:#99F6E4; margin-top:4px;">
          {html.escape(authority_display)} | {html.escape(proc.channel)} | Verified: {html.escape(proc.last_verified or 'N/A')}
        </div>
      </div>

      <table class="kpi-table">
        <tr>
          <td><strong>Missing Docs</strong><br/>{chain.total_missing_docs}</td>
          <td><strong>Critical-Path Days</strong><br/>{chain.total_estimated_days}</td>
          <td><strong>Sequential Days</strong><br/>{chain.total_sequential_days}</td>
          <td><strong>Total Cost</strong><br/>{chain.total_estimated_fee_egp:.0f} EGP</td>
        </tr>
      </table>

      <h2>Prerequisite Documents / المستندات المطلوبة</h2>
      {tree_html}

      <h2>Execution Steps / خطوات التنفيذ</h2>
      <ol>{steps_html}</ol>
      {steps_en_block}

      <h2>Fees &amp; Legal Basis / الرسوم والسند القانوني</h2>
      <p><strong>Fees &amp; Time / الرسوم والمدة:</strong> {html.escape(fees_display)}</p>
      <p><strong>Legal Basis / السند القانوني:</strong> {html.escape(legal_display)}</p>
      <p><strong>Official Portal / البوابة الرسمية:</strong> {html.escape(proc.source_url or DEFAULT_PORTAL_URL)}</p>

      <div class="footer">{html.escape(DISCLAIMER_TEXT)}</div>
    </body>
    </html>
    """

    printer = QPrinter(QPrinter.PrinterMode.HighResolution)
    printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
    printer.setOutputFileName(str(out_path))
    printer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    printer.setPageOrientation(QPageLayout.Orientation.Portrait)

    document = QTextDocument()
    document.setDefaultFont(cairo)
    document.setHtml(doc_html)
    document.print_(printer)

    return out_path


def export_evaluation_csv(report: EvaluationReport, path: Path | str) -> Path:
    """Export benchmark summary and per-query metrics to UTF-8 BOM CSV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Section", "Model", "Query ID", "K", "P@K", "Recall", "F1", "MAP / AP", "NDCG@K", "Query Text"])

        for model, metrics in report.summary.items():
            writer.writerow(
                [
                    "SUMMARY",
                    model,
                    "ALL",
                    report.k,
                    f"{metrics.get('P@K', 0.0):.6f}",
                    f"{metrics.get('Recall', 0.0):.6f}",
                    f"{metrics.get('F1', 0.0):.6f}",
                    f"{metrics.get('MAP', 0.0):.6f}",
                    f"{metrics.get('NDCG@K', 0.0):.6f}",
                    "",
                ]
            )

        for model, qmap in report.per_query.items():
            for qid, qm in qmap.items():
                writer.writerow(
                    [
                        "PER_QUERY",
                        model,
                        qid,
                        qm.k,
                        f"{qm.precision_at_k:.6f}",
                        f"{qm.recall:.6f}",
                        f"{qm.f1:.6f}",
                        f"{qm.average_precision:.6f}",
                        f"{qm.ndcg_at_k:.6f}",
                        (getattr(report, "query_texts", {}) or {}).get(qid, ""),
                    ]
                )

    return out_path


def sanitize_portal_url(url: str) -> str:
    """Return ``url`` if it is a well-formed http(s) URL, else ``DEFAULT_PORTAL_URL``."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if (
        parsed.scheme in {"http", "https"}
        and bool(parsed.netloc)
        and not any(ch.isspace() for ch in cleaned)
    ):
        return cleaned
    return DEFAULT_PORTAL_URL


def open_official_portal(url: str) -> bool:
    """Open ``url`` in the system browser, falling back to ``DEFAULT_PORTAL_URL``."""
    target = sanitize_portal_url(url)
    return bool(QDesktopServices.openUrl(QUrl(target)))