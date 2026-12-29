# JobMatch AI: CV to Germany jobs

**Live demo:** https://german-job-match-ai.streamlit.app

Paste your CV and find the best-matching job postings in Germany using multilingual sentence embeddings. The app also shows which skills you are missing.

![Demo](assets/demo.png)

## How it works

CV text → multilingual embedding → cosine similarity with all postings → ranked jobs + skill gap

## Tech stack

Python · sentence-transformers · pandas · NumPy · Streamlit

## Data

Job postings from the Bundesagentur für Arbeit (collected Nov 2026).

## Evaluation

A sanity benchmark (precision@10 by profile, measured against the search term used when collecting each posting) is planned. Results will be published here once they have been measured — no figures are claimed yet.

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
