import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL = "paraphrase-multilingual-MiniLM-L12-v2"   # understands German + English

def build():
    df = pd.read_csv("data/jobs_real.csv")
    df = df.drop_duplicates(subset=["title", "employer", "city"]).reset_index(drop=True)

    # Use description text if your CSV has one, otherwise title + search term
    parts = [df["title"].fillna(""), df["search_term"].fillna("")]
    if "description" in df.columns:
        parts.append(df["description"].fillna(""))
    text = parts[0]
    for p in parts[1:]:
        text = text + ". " + p

    model = SentenceTransformer(MODEL)
    emb = model.encode(text.tolist(), normalize_embeddings=True, show_progress_bar=True)

    np.save("data/embeddings.npy", emb)
    df.to_csv("data/jobs_clean.csv", index=False)
    print(f"Saved {len(df)} postings, embedding shape {emb.shape}")

if __name__ == "__main__":
    build()