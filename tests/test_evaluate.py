import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluate import assert_no_label_leakage, embedding_text, precision_at_k


def test_search_term_not_embedded():
    posting = {
        "title": "Werkstudent Datenanalyse",
        "employer": "Example GmbH",
        "location": "Köln",
        "search_term": "data scientist",
    }
    text = embedding_text(posting)
    assert "data scientist" not in text.lower()
    assert "Werkstudent Datenanalyse" in text


def test_no_label_leakage_guard():
    assert_no_label_leakage(
        [{"title": "Data Scientist", "search_term": "data scientist"}]
    )


def test_precision_at_k():
    labels = ["data", "ml", "data", "data", "other"]
    assert precision_at_k(labels, "data", k=5) == 0.6
    assert precision_at_k([], "data") == 0.0
