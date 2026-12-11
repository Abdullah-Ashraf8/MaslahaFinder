"""Validation of the offline IR evaluation benchmark (Issue #22).

Covers queries.json schema and category counts, qrels.csv schema and referential
integrity against procedures.json, and the inter-annotator agreement bookkeeping in
labeling_notes.md (Cohen's kappa is recomputed from the machine-readable label sheet,
never trusted from the prose).
"""
from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from core.paths import get_resource_path

EVAL_DIR = "data/corpus/eval"
CATEGORIES = ("formal_ar", "english", "slang", "franco", "boolean")
MIN_PER_CATEGORY = {"formal_ar": 6, "english": 5, "slang": 6, "franco": 5, "boolean": 4}
QUERY_KEYS = {"query_id", "text", "category", "boolean"}
KAPPA_TARGET = 0.6
GRADES = (0, 1, 2)
BOOLEAN_OPERATORS = {"and", "or", "not", "و", "أو", "او", "ليس"}

ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-z]")


# --------------------------------------------------------------------------- helpers
def cohens_kappa(labels_a: list[int], labels_b: list[int]) -> float:
    """Unweighted Cohen's kappa. Returns 1.0 when chance agreement is already 1.0
    (both labelers used one identical single grade), so the value is never NaN."""
    assert len(labels_a) == len(labels_b)
    n = len(labels_a)
    if n == 0:
        return 0.0
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    count_a, count_b = Counter(labels_a), Counter(labels_b)
    expected = sum((count_a[g] / n) * (count_b[g] / n) for g in set(count_a) | set(count_b))
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)


def _read(relative: str) -> str:
    return get_resource_path(relative).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def queries() -> list[dict]:
    return json.loads(_read(f"{EVAL_DIR}/queries.json"))


@pytest.fixture(scope="module")
def qrels() -> list[dict]:
    with get_resource_path(f"{EVAL_DIR}/qrels.csv").open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def proc_ids() -> set[str]:
    data = json.loads(_read("data/corpus/procedures.json"))
    return {item["doc_id"] for item in data}


@pytest.fixture(scope="module")
def notes_text() -> str:
    return _read(f"{EVAL_DIR}/labeling_notes.md")


@pytest.fixture(scope="module")
def label_sheet(notes_text: str) -> list[dict]:
    blocks = re.findall(r"```csv\n(.*?)```", notes_text, flags=re.DOTALL)
    assert len(blocks) == 1, "labeling_notes.md must contain exactly one ```csv label sheet"
    return list(csv.DictReader(io.StringIO(blocks[0])))


# --------------------------------------------------------------------------- kappa unit tests
def test_kappa_perfect_agreement_is_one():
    assert cohens_kappa([0, 1, 2, 1], [0, 1, 2, 1]) == pytest.approx(1.0, abs=1e-9)


def test_kappa_hand_computed_value():
    # n=4, po=3/4; A: {1:.5, 0:.5}; B: {1:.25, 0:.75}; pe=.5*.25+.5*.75=.5 -> kappa=.5
    assert cohens_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5, abs=1e-9)


def test_kappa_degenerate_single_grade_is_one_not_nan():
    assert cohens_kappa([0, 0, 0], [0, 0, 0]) == 1.0


def test_kappa_empty_is_zero():
    assert cohens_kappa([], []) == 0.0


def test_kappa_below_chance_is_negative():
    assert cohens_kappa([0, 1, 0, 1], [1, 0, 1, 0]) == pytest.approx(-1.0, abs=1e-9)


# --------------------------------------------------------------------------- queries.json
def test_queries_file_is_utf8_json_list(queries):
    assert isinstance(queries, list)


def test_query_count_within_25_to_30(queries):
    assert 25 <= len(queries) <= 30


def test_query_schema_exact_keys_and_types(queries):
    for item in queries:
        assert set(item) == QUERY_KEYS, item
        assert isinstance(item["query_id"], str) and re.fullmatch(r"q\d{2,3}", item["query_id"])
        assert isinstance(item["text"], str) and item["text"].strip() == item["text"] and item["text"]
        assert item["category"] in CATEGORIES
        assert isinstance(item["boolean"], bool)


def test_query_ids_and_texts_are_unique(queries):
    ids = [q["query_id"] for q in queries]
    texts = [q["text"] for q in queries]
    assert len(ids) == len(set(ids))
    assert len(texts) == len(set(texts))


def test_category_minimum_counts(queries):
    counts = Counter(q["category"] for q in queries)
    for category, minimum in MIN_PER_CATEGORY.items():
        assert counts[category] >= minimum, f"{category}: {counts[category]} < {minimum}"


def test_boolean_flag_matches_category(queries):
    for item in queries:
        assert item["boolean"] is (item["category"] == "boolean"), item["query_id"]


def test_boolean_queries_contain_a_standalone_operator(queries):
    for item in queries:
        if item["boolean"]:
            tokens = {tok.lower() for tok in re.split(r"[\s()]+", item["text"]) if tok}
            assert tokens & BOOLEAN_OPERATORS, item["text"]


def test_non_boolean_queries_do_not_use_uppercase_operators(queries):
    for item in queries:
        if not item["boolean"]:
            tokens = set(re.split(r"[\s()]+", item["text"]))
            assert not tokens & {"AND", "OR", "NOT"}, item["text"]


def test_script_matches_category(queries):
    for item in queries:
        has_ar = bool(ARABIC_RE.search(item["text"]))
        has_latin = bool(LATIN_RE.search(item["text"]))
        category = item["category"]
        if category in ("formal_ar", "slang"):
            assert has_ar and not has_latin, item["text"]
        elif category == "english":
            assert has_latin and not has_ar, item["text"]
        elif category == "franco":
            assert has_latin and not has_ar, item["text"]


# --------------------------------------------------------------------------- qrels.csv
def test_qrels_header_is_exact():
    with get_resource_path(f"{EVAL_DIR}/qrels.csv").open("r", encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle))
    assert header == ["query_id", "doc_id", "relevance"]


def test_qrels_relevance_values_are_0_1_2(qrels):
    assert qrels
    for row in qrels:
        assert row["relevance"] in {"0", "1", "2"}, row


def test_qrels_has_no_duplicate_pairs(qrels):
    pairs = [(r["query_id"], r["doc_id"]) for r in qrels]
    assert len(pairs) == len(set(pairs))


def test_every_qrels_doc_id_exists_in_procedures(qrels, proc_ids):
    missing = sorted({r["doc_id"] for r in qrels} - proc_ids)
    assert not missing, f"qrels reference unknown procedures: {missing}"


def test_every_qrels_query_id_exists_in_queries(qrels, queries):
    known = {q["query_id"] for q in queries}
    assert {r["query_id"] for r in qrels} <= known


def test_every_query_has_at_least_one_relevant_document(qrels, queries):
    relevant = {r["query_id"] for r in qrels if int(r["relevance"]) >= 1}
    for item in queries:
        assert item["query_id"] in relevant, f"{item['query_id']} has no relevant document"


def test_every_query_has_a_hard_negative(qrels, queries):
    negatives = {r["query_id"] for r in qrels if r["relevance"] == "0"}
    for item in queries:
        assert item["query_id"] in negatives, f"{item['query_id']} has no judged non-relevant document"


def test_taxonomy_doc_ids_are_not_used_as_qrels_targets(qrels):
    assert not [r for r in qrels if r["doc_id"].startswith("doc_")]


# --------------------------------------------------------------------------- labeling_notes.md
def _reported(notes_text: str, label: str) -> str:
    match = re.search(rf"^Reported {label}[^:\n]*:\s*(\S+)\s*$", notes_text, flags=re.MULTILINE)
    assert match, f"labeling_notes.md is missing the 'Reported {label}' line"
    return match.group(1)


def test_notes_report_kappa_and_disagreement_lines(notes_text):
    _reported(notes_text, "kappa")
    _reported(notes_text, "disagreements")


def test_notes_document_resolution_and_target(notes_text):
    lowered = notes_text.lower()
    assert "cohen" in lowered
    assert "0.6" in notes_text
    assert "disagreement log" in lowered
    assert "resolved" in lowered


def test_label_sheet_covers_exactly_the_qrels_pairs(label_sheet, qrels):
    sheet_pairs = {(r["query_id"], r["doc_id"]) for r in label_sheet}
    qrels_pairs = {(r["query_id"], r["doc_id"]) for r in qrels}
    assert len(sheet_pairs) == len(label_sheet), "duplicate pair in label sheet"
    assert sheet_pairs == qrels_pairs


def test_label_sheet_final_column_equals_qrels(label_sheet, qrels):
    final = {(r["query_id"], r["doc_id"]): r["final"] for r in label_sheet}
    for row in qrels:
        assert final[(row["query_id"], row["doc_id"])] == row["relevance"], row


def _labels_state(label_sheet: list[dict]) -> str:
    filled = [bool(r["labeler_a"].strip()) and bool(r["labeler_b"].strip()) for r in label_sheet]
    if not any(bool(r["labeler_a"].strip()) or bool(r["labeler_b"].strip()) for r in label_sheet):
        return "empty"
    return "complete" if all(filled) else "partial"


def test_agreement_is_reported_and_meets_target(label_sheet, notes_text):
    state = _labels_state(label_sheet)
    if state == "empty":
        pytest.skip("Independent labeling by two annotators has not been performed yet (labeler_a/labeler_b empty).")
    assert state == "complete", "labeler_a and labeler_b must both be filled for every pair"

    for row in label_sheet:
        for column in ("labeler_a", "labeler_b", "final"):
            assert row[column].strip() in {"0", "1", "2"}, row

    labels_a = [int(r["labeler_a"]) for r in label_sheet]
    labels_b = [int(r["labeler_b"]) for r in label_sheet]
    kappa = cohens_kappa(labels_a, labels_b)
    disagreements = sum(1 for a, b in zip(labels_a, labels_b) if a != b)

    reported_kappa = _reported(notes_text, "kappa")
    assert re.fullmatch(r"-?\d+(\.\d+)?", reported_kappa), (
        f"Reported kappa must be a number; computed value is {kappa:.3f}"
    )
    assert float(reported_kappa) == pytest.approx(kappa, abs=0.005), (
        f"Reported kappa {reported_kappa} != computed {kappa:.3f}"
    )
    assert kappa >= KAPPA_TARGET, f"kappa {kappa:.3f} is below the {KAPPA_TARGET} target"

    reported_disagreements = _reported(notes_text, "disagreements")
    assert reported_disagreements.isdigit(), f"Computed disagreements: {disagreements}"
    assert int(reported_disagreements) == disagreements


def test_every_disagreement_is_logged_with_its_final_grade(label_sheet, notes_text):
    if _labels_state(label_sheet) != "complete":
        pytest.skip("Label sheet not fully filled by both labelers yet.")
    section = notes_text.split("## 5.", 1)[1].split("## 6.", 1)[0]
    logged = {}
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 6 and re.fullmatch(r"q\d+", cells[0]):
            logged[(cells[0], cells[1])] = cells
    disputed = {
        (r["query_id"], r["doc_id"]): r
        for r in label_sheet
        if r["labeler_a"].strip() != r["labeler_b"].strip()
    }
    assert set(logged) == set(disputed), "disagreement log must list exactly the pairs where A and B differ"
    for key, row in disputed.items():
        cells = logged[key]
        assert cells[2] == row["labeler_a"].strip()
        assert cells[3] == row["labeler_b"].strip()
        assert cells[4] == row["final"].strip()
        assert cells[5], f"missing rationale for {key}"