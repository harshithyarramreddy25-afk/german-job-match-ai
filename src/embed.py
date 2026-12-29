import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

try:
    from evaluate import embedding_text
except ImportError:  # imported as src.embed from the repo root
    from src.evaluate import embedding_text

MODEL = "paraphrase-multilingual-MiniLM-L12-v2"  # understands German + English


def build():
    df = pd.read_csv("data/jobs_real.csv")
    df = df.drop_duplicates(subset=["title", "employer", "city"]).reset_index(drop=True)

    # Shared with evaluation: title + description only. The search_term
    # label is deliberately excluded so it cannot leak into the embedding.
    text = df.apply(embedding_text, axis=1)

    model = SentenceTransformer(MODEL)
    emb = model.encode(text.tolist(), normalize_embeddings=True, show_progress_bar=True)

    np.save("data/embeddings.npy", emb)
    df.to_csv("data/jobs_clean.csv", index=False)
    print(f"Saved {len(df)} postings, embedding shape {emb.shape}")


if __name__ == "__main__":
    build()
