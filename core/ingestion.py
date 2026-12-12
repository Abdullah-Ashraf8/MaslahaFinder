"""Multi-format corpus and taxonomy ingestion (JSON, PDF, DOCX) for MaslahaFinder.

Pure core module: imports only the Python standard library, ``pymupdf``, and
``docx`` (never ``PySide6`` or ``pyqtgraph``).  All text I/O uses explicit
``encoding="utf-8"``.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import docx
import pymupdf

from core.models import DocTaxonomyItem, ProcedureDoc

__all__ = [
    "load_corpus",
    "load_taxonomy",
    "parse_pdf_procedure",
    "parse_docx_procedure",
]

logger = logging.getLogger(__name__)

_TAXONOMY_FILENAME = "doc_taxonomy.json"
_MASTER_PROCEDURES_FILENAME = "procedures.json"
_BIDI_CONTROL_RE = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_BULLET_PREFIX_RE = re.compile(r"^(?:[-*•–—]+|\d+[.)\-])\s+")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_LIST_FIELDS = frozenset({"steps", "required_doc_ids"})

_FIELD_ALIASES: dict[str, str] = {
    "doc_id": "doc_id",
    "id": "doc_id",
    "procedure_id": "doc_id",
    "رقم الإجراء": "doc_id",
    "title_ar": "title_ar",
    "عنوان الإجراء": "title_ar",
    "الاسم بالعربية": "title_ar",
    "title_en": "title_en",
    "title": "title_en",
    "english_title": "title_en",
    "authority": "authority",
    "الجهة": "authority",
    "الجهة المختصة": "authority",
    "channel": "channel",
    "قناة التقديم": "channel",
    "processing_days": "processing_days",
    "days": "processing_days",
    "مدة الإنجاز": "processing_days",
    "fee_egp": "fee_egp",
    "fee": "fee_egp",
    "fees": "fee_egp",
    "الرسوم": "fee_egp",
    "required_doc_ids": "required_doc_ids",
    "required_docs": "required_doc_ids",
    "المستندات المطلوبة": "required_doc_ids",
    "steps": "steps",
    "الخطوات": "steps",
    "fees_and_time": "fees_and_time",
    "الرسوم والمدة": "fees_and_time",
    "legal_basis": "legal_basis",
    "السند القانوني": "legal_basis",
    "source_url": "source_url",
    "url": "source_url",
    "الرابط": "source_url",
    "last_verified": "last_verified",
    "تاريخ التحقق": "last_verified",
}


def _nfkc_clean(text: str) -> str:
    """Apply Unicode NFKC normalization and strip directional control marks."""
    normalized = unicodedata.normalize("NFKC", text)
    return _BIDI_CONTROL_RE.sub("", normalized)


def _normalize_value(value: Any) -> Any:
    """Recursively apply NFKC normalization to strings inside parsed structures."""
    if isinstance(value, str):
        return _nfkc_clean(value).strip()
    if isinstance(value, list):
        return [_normalize_value(item) for item in value]
    if isinstance(value, tuple):
        return [_normalize_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _normalize_value(v) for k, v in value.items()}
    return value


def _resolve_alias(raw_key: str) -> str | None:
    """Map a raw field label to its canonical ``ProcedureDoc`` attribute name."""
    stripped = raw_key.strip()
    return _FIELD_ALIASES.get(stripped.lower()) or _FIELD_ALIASES.get(stripped)


def _merge_wrapped_key_lines(raw_lines: list[str]) -> list[str]:
    """Rejoin lines where bidi extraction split ``key`` and ``: value`` across lines."""
    merged: list[str] = []
    idx = 0
    total = len(raw_lines)
    while idx < total:
        line = raw_lines[idx]
        if ":" not in line and _resolve_alias(line) is not None and idx + 1 < total:
            nxt = raw_lines[idx + 1]
            if nxt.startswith(":"):
                merged.append(f"{line}{nxt}")
                idx += 2
                continue
        elif line.endswith(":") and idx + 1 < total:
            canonical = _resolve_alias(line[:-1])
            if canonical is not None and canonical not in _LIST_FIELDS:
                nxt = raw_lines[idx + 1]
                nxt_has_key = ":" in nxt and _resolve_alias(nxt.split(":", 1)[0]) is not None
                if not nxt_has_key:
                    merged.append(f"{line} {nxt}")
                    idx += 2
                    continue
        merged.append(line)
        idx += 1
    return merged


def _validate_procedure_record(raw: Any, *, source_label: str) -> ProcedureDoc:
    """Validate and convert a raw mapping into a normalized ``ProcedureDoc``."""
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"Malformed procedure record in {source_label}: expected object, got {type(raw).__name__}"
        )

    cleaned: dict[str, Any] = _normalize_value(dict(raw))

    for req_field in ("doc_id", "title_ar", "title_en", "authority"):
        val = cleaned.get(req_field)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(
                f"Malformed procedure record in {source_label}: missing or empty '{req_field}'"
            )

    for list_field in ("required_doc_ids", "steps"):
        if list_field in cleaned and cleaned[list_field] is not None:
            if not isinstance(cleaned[list_field], list):
                raise ValueError(
                    f"Malformed procedure record in {source_label}: '{list_field}' must be a list"
                )

    proc = ProcedureDoc.from_dict(cleaned)
    if proc.processing_days < 0:
        raise ValueError(
            f"Malformed procedure record {proc.doc_id!r} in {source_label}: negative processing_days"
        )
    if proc.fee_egp < 0.0:
        raise ValueError(
            f"Malformed procedure record {proc.doc_id!r} in {source_label}: negative fee_egp"
        )
    return proc


def _validate_taxonomy_record(raw: Any, *, source_label: str) -> DocTaxonomyItem:
    """Validate and convert a raw mapping into a normalized ``DocTaxonomyItem``."""
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"Malformed taxonomy record in {source_label}: expected object, got {type(raw).__name__}"
        )

    cleaned: dict[str, Any] = _normalize_value(dict(raw))

    for req_field in ("doc_id", "name_ar", "name_en"):
        val = cleaned.get(req_field)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(
                f"Malformed taxonomy record in {source_label}: missing or empty '{req_field}'"
            )

    if "aliases" in cleaned and cleaned["aliases"] is not None:
        if not isinstance(cleaned["aliases"], list):
            raise ValueError(
                f"Malformed taxonomy record in {source_label}: 'aliases' must be a list"
            )

    return DocTaxonomyItem.from_dict(cleaned)


def _slugify_doc_id(stem: str) -> str:
    """Build a fallback ``proc_*`` identifier from a file stem when omitted."""
    slug = re.sub(r"[^\w]+", "_", stem.strip().lower(), flags=re.UNICODE).strip("_")
    if not slug:
        slug = "supplementary"
    return slug if slug.startswith("proc_") else f"proc_{slug}"


def _parse_int_field(raw_val: str, *, field_name: str, source_label: str) -> int:
    match = _NUMBER_RE.search(raw_val)
    if match is None:
        raise ValueError(
            f"Invalid integer for '{field_name}' in {source_label}: {raw_val!r}"
        )
    return int(float(match.group(0)))


def _parse_float_field(raw_val: str, *, field_name: str, source_label: str) -> float:
    match = _NUMBER_RE.search(raw_val)
    if match is None:
        raise ValueError(
            f"Invalid float for '{field_name}' in {source_label}: {raw_val!r}"
        )
    return float(match.group(0))


def _parse_doc_id_list(raw_val: str) -> list[str]:
    stripped = raw_val.strip()
    if not stripped:
        return []
    if stripped.startswith("[") and stripped.endswith("]"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            pass
    parts = re.split(r"[,،;|\n]+", stripped)
    return [part.strip() for part in parts if part.strip()]


def _parse_structured_text(text: str, *, file_path: Path) -> ProcedureDoc:
    """Parse NFKC-normalized extracted document text into a validated ``ProcedureDoc``."""
    source_label = file_path.name
    cleaned_text = _nfkc_clean(text)
    if not cleaned_text.strip():
        raise ValueError(f"Extracted text is empty in {source_label}")

    non_empty_lines = [ln.strip() for ln in cleaned_text.splitlines() if ln.strip()]
    lines = _merge_wrapped_key_lines(non_empty_lines)

    fields: dict[str, Any] = {}
    steps_list: list[str] = []
    req_docs_list: list[str] = []
    active_list_field: str | None = None

    for line in lines:
        is_bullet = bool(_BULLET_PREFIX_RE.match(line))
        if is_bullet and active_list_field in _LIST_FIELDS:
            item_text = _BULLET_PREFIX_RE.sub("", line).strip()
            if item_text:
                if active_list_field == "steps":
                    steps_list.append(item_text)
                else:
                    req_docs_list.extend(_parse_doc_id_list(item_text))
            continue

        if ":" in line:
            raw_key, raw_val = line.split(":", 1)
            canonical_key = _resolve_alias(raw_key)
            if canonical_key is not None:
                val = raw_val.strip()
                if canonical_key == "steps":
                    active_list_field = "steps"
                    if val:
                        for part in re.split(r"[|\n]+", val):
                            cleaned_part = _BULLET_PREFIX_RE.sub("", part).strip()
                            if cleaned_part:
                                steps_list.append(cleaned_part)
                elif canonical_key == "required_doc_ids":
                    active_list_field = "required_doc_ids"
                    if val:
                        req_docs_list.extend(_parse_doc_id_list(val))
                else:
                    active_list_field = None
                    fields[canonical_key] = val
                continue

        if active_list_field == "steps":
            cleaned_step = _BULLET_PREFIX_RE.sub("", line).strip()
            if cleaned_step:
                steps_list.append(cleaned_step)
        elif active_list_field == "required_doc_ids":
            req_docs_list.extend(_parse_doc_id_list(line))

    if steps_list:
        fields["steps"] = steps_list
    if req_docs_list:
        fields["required_doc_ids"] = req_docs_list

    # Require at least one title and an issuing authority so unstructured/corrupted
    # documents are rejected cleanly rather than fabricated.
    title_ar = str(fields.get("title_ar", "")).strip()
    title_en = str(fields.get("title_en", "")).strip()
    authority = str(fields.get("authority", "")).strip()

    if not authority or (not title_ar and not title_en):
        raise ValueError(
            f"Document {source_label} lacks required procedure metadata (title and authority)"
        )

    if not title_ar:
        fields["title_ar"] = title_en
    if not title_en:
        fields["title_en"] = title_ar
    if not str(fields.get("doc_id", "")).strip():
        fields["doc_id"] = _slugify_doc_id(file_path.stem)

    if "processing_days" in fields:
        fields["processing_days"] = _parse_int_field(
            str(fields["processing_days"]),
            field_name="processing_days",
            source_label=source_label,
        )
    if "fee_egp" in fields:
        fields["fee_egp"] = _parse_float_field(
            str(fields["fee_egp"]),
            field_name="fee_egp",
            source_label=source_label,
        )

    return _validate_procedure_record(fields, source_label=source_label)


def parse_pdf_procedure(file_path: Path) -> ProcedureDoc:
    """Extract and parse a supplementary procedure from a PDF file via PyMuPDF."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF procedure file not found: {path}")

    try:
        with pymupdf.open(str(path)) as pdf_doc:
            pages_text = [page.get_text("text") for page in pdf_doc]
    except Exception as exc:
        raise ValueError(f"Corrupted or unreadable PDF file {path.name}: {exc}") from exc

    extracted = unicodedata.normalize("NFKC", "\n".join(pages_text))
    return _parse_structured_text(extracted, file_path=path)


def parse_docx_procedure(file_path: Path) -> ProcedureDoc:
    """Extract and parse a supplementary procedure from a DOCX file via python-docx."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"DOCX procedure file not found: {path}")

    try:
        word_doc = docx.Document(str(path))
    except Exception as exc:
        raise ValueError(f"Corrupted or unreadable DOCX file {path.name}: {exc}") from exc

    blocks: list[str] = [p.text for p in word_doc.paragraphs if p.text.strip()]
    for table in word_doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if len(cells) >= 2 and cells[0]:
                blocks.append(f"{cells[0]}: {cells[1]}")
            elif cells and cells[0]:
                blocks.append(cells[0])

    extracted = unicodedata.normalize("NFKC", "\n".join(blocks))
    return _parse_structured_text(extracted, file_path=path)


def _load_json_procedures(json_path: Path) -> list[ProcedureDoc]:
    """Load and validate procedure records from a single JSON file."""
    try:
        raw_text = json_path.read_text(encoding="utf-8").lstrip("\ufeff")
        payload = json.loads(raw_text)
    except Exception as exc:
        logger.warning("Skipping malformed JSON file %s: %s", json_path.name, exc)
        return []

    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, Mapping):
        records = [payload]
    else:
        logger.warning(
            "Skipping JSON file %s: expected list or object, got %s",
            json_path.name,
            type(payload).__name__,
        )
        return []

    valid_docs: list[ProcedureDoc] = []
    for idx, item in enumerate(records):
        try:
            proc = _validate_procedure_record(item, source_label=f"{json_path.name}[{idx}]")
            valid_docs.append(proc)
        except (ValueError, TypeError) as exc:
            logger.warning("Skipping malformed record in %s[%d]: %s", json_path.name, idx, exc)
    return valid_docs


_TEXT_INTEGRITY_ALLOWED_SYMBOLS = frozenset(
    " \n\r\t.,;:!?()[]{}<>/\\|@#%&*+=_~`^$'\"…—–-،؛؟•→←✓✕⚠"
)


def _text_integrity_penalty(doc: ProcedureDoc) -> int:
    """Score extractor corruption so duplicate ``doc_id`` resolution can prefer clean text.

    Penalises control/format characters and characters outside Arabic/ASCII scripts
    (e.g. mojibake such as ``DŽ``, ``ƾ``, ``ǁ``, ``ǂ``).  Lower is better.
    """
    texts = [
        doc.title_ar,
        doc.title_en,
        doc.authority,
        doc.fees_and_time,
        doc.legal_basis,
        *doc.steps,
    ]
    penalty = 0
    for text in texts:
        for ch in text or "":
            category = unicodedata.category(ch)
            if category.startswith("C"):
                penalty += 5
            elif ch.isascii() or ch in _TEXT_INTEGRITY_ALLOWED_SYMBOLS:
                continue
            elif "\u0600" <= ch <= "\u06ff" or "\u0750" <= ch <= "\u077f":
                continue
            else:
                penalty += 1
    return penalty


def load_corpus(corpus_dir: Path) -> list[ProcedureDoc]:
    """Load validated ``ProcedureDoc`` records from JSON, PDF, and DOCX files.

    * Explicitly skips ``doc_taxonomy.json``.
    * Processes ``procedures.json`` first, then other ``.json``, ``.pdf``, and
      ``.docx`` files in deterministic sorted order.
    * Logs warnings and skips malformed records or corrupted files.
    * Deduplicates by ``doc_id`` using text-integrity scoring (cleaner extraction wins)
      and returns ``[]`` when empty.
    """
    directory = Path(corpus_dir)
    if not directory.is_dir():
        logger.warning("Corpus directory does not exist: %s", directory)
        return []

    entries = [p for p in directory.iterdir() if p.is_file()]
    if not entries:
        return []

    json_files: list[Path] = []
    pdf_files: list[Path] = []
    docx_files: list[Path] = []

    for entry in sorted(entries, key=lambda p: p.name.lower()):
        lower_name = entry.name.lower()
        if lower_name == _TAXONOMY_FILENAME:
            continue
        suffix = entry.suffix.lower()
        if suffix == ".json":
            json_files.append(entry)
        elif suffix == ".pdf":
            pdf_files.append(entry)
        elif suffix == ".docx":
            docx_files.append(entry)

    # Ensure master procedures.json is loaded before any auxiliary JSON files.
    json_files.sort(
        key=lambda p: (0 if p.name.lower() == _MASTER_PROCEDURES_FILENAME else 1, p.name.lower())
    )

    candidates: list[ProcedureDoc] = []
    for json_path in json_files:
        candidates.extend(_load_json_procedures(json_path))

    for pdf_path in pdf_files:
        try:
            candidates.append(parse_pdf_procedure(pdf_path))
        except Exception as exc:
            logger.warning("Skipping invalid/corrupted PDF %s: %s", pdf_path.name, exc)

    for docx_path in docx_files:
        try:
            candidates.append(parse_docx_procedure(docx_path))
        except Exception as exc:
            logger.warning("Skipping invalid/corrupted DOCX %s: %s", docx_path.name, exc)

    selected: dict[str, ProcedureDoc] = {}
    order: list[str] = []
    for doc in candidates:
        previous = selected.get(doc.doc_id)
        if previous is None:
            selected[doc.doc_id] = doc
            order.append(doc.doc_id)
            continue

        previous_penalty = _text_integrity_penalty(previous)
        candidate_penalty = _text_integrity_penalty(doc)
        if candidate_penalty < previous_penalty:
            logger.warning(
                "Duplicate doc_id %r encountered during corpus ingestion; keeping cleaner "
                "text extraction (penalty %d -> %d)",
                doc.doc_id,
                previous_penalty,
                candidate_penalty,
            )
            selected[doc.doc_id] = doc
        else:
            logger.warning(
                "Duplicate doc_id %r encountered during corpus ingestion; keeping existing "
                "text extraction (penalty %d <= %d)",
                doc.doc_id,
                previous_penalty,
                candidate_penalty,
            )

    return [selected[doc_id] for doc_id in order]


def load_taxonomy(taxonomy_path: Path) -> dict[str, DocTaxonomyItem]:
    """Load and validate ``doc_taxonomy.json`` keyed by canonical ``doc_id``."""
    path = Path(taxonomy_path)
    if not path.is_file():
        raise FileNotFoundError(f"Taxonomy file not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8").lstrip("\ufeff")
        payload = json.loads(raw_text)
    except Exception as exc:
        raise ValueError(f"Invalid taxonomy JSON in {path.name}: {exc}") from exc

    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, Mapping):
        raw_items = list(payload.values())
    else:
        raise ValueError(
            f"Invalid taxonomy JSON in {path.name}: expected list or object, got {type(payload).__name__}"
        )

    taxonomy: dict[str, DocTaxonomyItem] = {}
    for idx, item in enumerate(raw_items):
        try:
            validated = _validate_taxonomy_record(item, source_label=f"{path.name}[{idx}]")
        except (ValueError, TypeError) as exc:
            logger.warning("Skipping malformed taxonomy item in %s[%d]: %s", path.name, idx, exc)
            continue

        if validated.doc_id in taxonomy:
            logger.warning(
                "Duplicate taxonomy doc_id %r in %s; keeping first occurrence",
                validated.doc_id,
                path.name,
            )
            continue
        taxonomy[validated.doc_id] = validated

    return taxonomy