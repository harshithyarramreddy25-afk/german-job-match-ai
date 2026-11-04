

   **Live demo:** https://german-job-match-ai.streamlit.app
# JobMatch AI: CV to Germany jobs

Paste your CV and find the best-matching job postings in Germany using
multilingual sentence embeddings. Also shows which skills you are missing.

![Demo](assets/demo.png)

## How it works
CV text → multilingual embedding → cosine similarity with all postings → ranked jobs + skill gap

## Tech stack
Python · sentence-transformers · pandas · NumPy · Streamlit · pytest

## Data
Job postings from the Bundesagentur für Arbeit (collected Nov 2026).

## Evaluation (sanity benchmark)
| Profile | precision@10 |
|---|---|
| Data Analyst | XX% |
| Data Engineer | XX% |
| Data Scientist | XX% |
| Machine Learning | XX% |

Precision is measured against the search term used when collecting each posting.

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/embed.py
streamlit run src/app.py
```

## Privacy
CV text is processed in memory only and is not stored.

## Next steps
Collect full job descriptions, add LLM explanations, Docker + CI
