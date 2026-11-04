import re
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from embed import MODEL

SKILLS = ["python", "sql", "dbt", "spark", "airflow", "docker", "kubernetes",
          "aws", "azure", "gcp", "databricks", "snowflake", "power bi", "tableau",
          "pytorch", "tensorflow", "scikit-learn", "rag", "llm", "nlp", "mlops",
          "git", "excel", "kafka", "fastapi"]

def extract_skills(text):
    t = (text or "").lower()
    return {s for s in SKILLS if re.search(rf"(?<![a-z]){re.escape(s)}(?![a-z])", t)}

class Matcher:
    def __init__(self):
        self.df = pd.read_csv("data/jobs_clean.csv")
        self.emb = np.load("data/embeddings.npy")
        self.model = SentenceTransformer(MODEL)

    def match(self, cv_text, top_k=10, cities=None, homeoffice_only=False):
        q = self.model.encode([cv_text], normalize_embeddings=True)[0]
        df = self.df.assign(score=self.emb @ q)
        if cities:
            df = df[df["city"].isin(cities)]
        if homeoffice_only:
            df = df[df["homeoffice"] == True]
        return df.sort_values("score", ascending=False).head(top_k)

    def skill_gap(self, cv_text, matches):
        have = extract_skills(cv_text)
        wanted = {}
        for _, row in matches.iterrows():
            job_text = f"{row['title']} {row.get('description', '')}"
            for s in extract_skills(job_text):
                wanted[s] = wanted.get(s, 0) + 1
        missing = {s: n for s, n in wanted.items() if s not in have}
        return sorted(missing.items(), key=lambda x: -x[1]), have