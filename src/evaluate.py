"""Leakage-free precision@k evaluation for JobMatch AI.

The search term used to collect a posting is its relevance LABEL. It must
never be part of the embedded text: if it were, the embedding would contain
the answer and precision@k would be inflated.

Use `embedding_text()` everywhere postings are embedded (src/embed.py too),
so training/serving and evaluation see exactly the same text.
"""

# Columns that may be embedded. Deliberately excludes search_term / query /
# label / any collection metadata.
EMBED_FIELDS = ("title", "employer", "location")
LABEL_FIELDS = ("search_term", "query", "label", "collected_for")


def embedding_text(posting: dict) -> str:
    """Text to embed for a posting — label fields are never included."""
    parts = [str(posting[f]).strip() for f in EMBED_FIELDS if posting.get(f)]
    return " — ".join(parts)


def assert_no_label_leakage(postings) -> None:
    """Fail loudly if any posting's label appears in its embedded text."""
    for p in postings:
        text = embedding_text(p).lower()
        for field in LABEL_FIELDS:
            label = str(p.get(field) or "").strip().lower()
            # A label word that is also genuinely in the title (e.g. title
            # "Data Scientist" collected via "data scientist") is real
            # content, not leakage; only flag labels absent from the title.
            if label and label in text and label not in str(p.get("title", "")).lower():
                raise AssertionError(f"label leakage: {label!r} in {text!r}")


def precision_at_k(ranked_labels, relevant_label, k=10) -> float:
    """Fraction of the top-k ranked postings whose held-out label matches."""
    top = list(ranked_labels)[:k]
    if not top:
        return 0.0
    return sum(1 for label in top if label == relevant_label) / len(top)
