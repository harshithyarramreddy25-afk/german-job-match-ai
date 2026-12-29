# JobMatch AI: CV to Germany jobs

**Live demo:** https://german-job-match-ai.streamlit.app

Paste your CV and find the best-matching job postings in Germany using
multilingual sentence embeddings. The app also shows which skills you are
missing.

## How it works

CV text → multilingual embedding → cosine similarity with all postings →
ranked jobs + skill gap

**What is actually embedded (honest scope):** each posting's **title and
search terms**, not its full description — full descriptions are not
collected yet. So this matches a CV against job titles/terms by meaning
(e.g. an English CV against German titles), not against detailed
requirements. The skill-gap view is correspondingly limited: it can only
surface skills present in that title/term text. Collecting full
descriptions is the top next step.

## Tech stack

Python · sentence-transformers · pandas · NumPy · Streamlit

## Data

Job postings from the Bundesagentur für Arbeit (collected Nov 2026).

## Evaluation

No accuracy figures are claimed yet. A precision@10 sanity benchmark is
planned, with one methodological guardrail: the search term used to collect
a posting is the relevance label, so it must **not** be part of the embedded
text — otherwise precision@10 is inflated by label leakage (the model would
match the answer hidden in the input). `src/evaluate.py` enforces this:
embedding text is built from title/employer/location only, labels are held
out, and a test asserts the label never appears in the embedded text.
Results will be published here once measured that way.

## Run locally

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/embed.py
streamlit run src/app.py
```

## Privacy

CV text is processed in memory only and is not stored.

## Next steps

Collect full job descriptions and embed those; add LLM explanations;
Docker + CI.
