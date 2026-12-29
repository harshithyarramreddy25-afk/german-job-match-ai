# Learning notes — German Job Match AI

## Run it

```bash
git clone https://github.com/harshithyarramreddy25-afk/german-job-match-ai.git
cd german-job-match-ai
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/embed.py        # build job embeddings (first run downloads the model)
streamlit run src/app.py
```

## How it works

1. **Collect** — German job postings are gathered from the Bundesagentur
   für Arbeit source into `data/`.
2. **Embed** — `src/embed.py` encodes each posting with a multilingual
   sentence-transformer model. An embedding is a list of numbers capturing
   meaning, so “data analyst” and “Datenanalyst” end up close together.
3. **Match** — your CV text is embedded the same way; cosine similarity
   between the CV vector and every job vector ranks the postings.
4. **Skill gap** — skills mentioned in top jobs but missing from the CV
   are listed, turning a ranking into an action plan.
5. **UI** — Streamlit (`src/app.py`) takes the CV text and shows ranked
   jobs. CV text is processed in memory only and is not stored.

## Concepts to learn deeply

- **Embeddings vs keywords:** TF-IDF (see `enterprise-rag-demo`) matches
  exact words; embeddings match meaning across languages.
- **Cosine similarity:** angle between vectors, ignoring length — why a
  long CV can still match a short posting.
- **Model choice:** multilingual models trade size/speed for language
  coverage; check model cards before choosing.
- **Evaluation honesty:** precision@10 needs labelled data. This repo
  does not claim a score until that benchmark is actually measured.

## Exercises

- Paste the same CV in English and German; compare the top 5 jobs.
- Add a skill to the CV text and watch the skill-gap list change.
- Time `embed.py` with 10 vs 100 postings and explain the scaling.
