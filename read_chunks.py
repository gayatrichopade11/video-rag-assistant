import json
import os

import joblib
import pandas as pd
from sentence_transformers import SentenceTransformer

JSON_DIR = "jsons"
OUTPUT_FILE = "embeddings.joblib"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

_model = None


def get_model() -> SentenceTransformer:
    """Lazy-load and reuse the cached SentenceTransformer embedding model."""
    global _model
    if _model is None:
        try:
            _model = SentenceTransformer(EMBED_MODEL, local_files_only=True)
        except Exception:
            _model = SentenceTransformer(EMBED_MODEL)
    return _model


def create_embedding(text_list: list[str]):
    """Generate normalized vector embeddings for a batch of texts."""
    model = get_model()
    return model.encode(
        text_list,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()


def sort_key(filename: str) -> tuple[int, str]:
    prefix = filename.split("_", 1)[0]
    return (int(prefix) if prefix.isdigit() else float("inf"), filename)


def load_and_embed_chunks(json_dir: str = JSON_DIR) -> pd.DataFrame:
    """Read chunk JSON files, batch-embed non-empty texts, and return a DataFrame."""
    json_files = sorted(
        (f for f in os.listdir(json_dir) if f.endswith(".mp3.json")),
        key=sort_key,
    )

    records = []
    chunk_id = 0

    for json_file in json_files:
        file_path = os.path.join(json_dir, json_file)
        with open(file_path, "r", encoding="utf-8") as f:
            content = json.load(f)

        chunks = [c for c in content.get("chunks", []) if c.get("text", "").strip()]
        if not chunks:
            continue

        embed_inputs = [
            f"{str(c.get('title', '')).lstrip('0123456789_').replace('_', ' ')}: {c['text'].strip()}"
            for c in chunks
        ]
        embeddings = create_embedding(embed_inputs)
        for chunk, embedding in zip(chunks, embeddings):
            records.append(
                {
                    "chunk_id": chunk_id,
                    "number": chunk.get("number", ""),
                    "title": chunk.get("title", ""),
                    "start": chunk["start"],
                    "end": chunk["end"],
                    "text": chunk["text"].strip(),
                    "embedding": embedding,
                }
            )
            chunk_id += 1

    return pd.DataFrame.from_records(records)


if __name__ == "__main__":
    df = load_and_embed_chunks()
    joblib.dump(df, OUTPUT_FILE)
    print(f"Saved {len(df)} embedded chunks to {OUTPUT_FILE}")
    print(df[["chunk_id", "number", "title", "start", "end", "text"]].head())
