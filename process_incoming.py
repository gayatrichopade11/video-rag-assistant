import sys

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForCausalLM, AutoTokenizer

from read_chunks import create_embedding

EMBEDDINGS_FILE = "embeddings.joblib"
PROMPT_FILE = "prompt.txt"
RESPONSE_FILE = "response.txt"
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

_tokenizer = None
_llm_model = None


def get_llm():
    """Lazy-load and reuse the local HuggingFace instruction model."""
    global _tokenizer, _llm_model
    if _tokenizer is None or _llm_model is None:
        try:
            _tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL, local_files_only=True)
            _llm_model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, local_files_only=True)
        except Exception:
            _tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
            _llm_model = AutoModelForCausalLM.from_pretrained(LLM_MODEL)
        _llm_model.eval()
    return _tokenizer, _llm_model




def retrieve_top_chunks(
    query: str,
    df: pd.DataFrame,
    top_k: int = 3,
    min_similarity: float = 0.56,
    deduplicate: bool = True,
) -> pd.DataFrame:
    """Embed the query and return the top_k most similar chunks above min_similarity."""
    query_embedding = create_embedding([query])[0]
    chunk_matrix = np.vstack(df["embedding"].values)

    similarities = cosine_similarity(chunk_matrix, [query_embedding]).flatten()
    ranked_indices = np.argsort(similarities)[::-1]

    results = df.iloc[ranked_indices].copy()
    results["similarity"] = similarities[ranked_indices]

    if deduplicate:
        results = results.drop_duplicates(subset=["text", "start", "end"], keep="first")

    return results[results["similarity"] >= min_similarity].head(top_k)


def build_prompt(query: str, top_results: pd.DataFrame) -> str:
    """Build a grounded RAG prompt containing retrieved video chunks and user query."""
    if top_results.empty:
        return f"""No relevant video transcript excerpts were found for: "{query}".
Tell the user clearly that the videos do not cover this topic."""

    lines = []
    for idx, (_, row) in enumerate(top_results.iterrows(), start=1):
        lines.append(
            f"{idx}. Video #{row['number']} ({row['title']}) from {row['start']}s to {row['end']}s says: \"{row['text']}\""
        )
    context_text = "\n".join(lines)

    return f"""Using ONLY the video excerpts below, tell the user which Video #, title, and timestamp answers their question.

{context_text}

Question: {query}"""


def inference(prompt: str, max_new_tokens: int = 120) -> str:
    """Generate a response from the local Qwen2.5-0.5B-Instruct model."""
    tokenizer, model = get_llm()
    messages = [{"role": "user", "content": prompt}]
    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(formatted_prompt, return_tensors="pt")

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


if __name__ == "__main__":
    df = joblib.load(EMBEDDINGS_FILE)
    incoming_query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Ask a Question: ")

    top_results = retrieve_top_chunks(incoming_query, df, top_k=3)
    prompt = build_prompt(incoming_query, top_results)

    with open(PROMPT_FILE, "w", encoding="utf-8") as f:
        f.write(prompt)

    if top_results.empty:
        response = "The videos in this dataset do not cover that topic."
    else:
        response = inference(prompt)
    with open(RESPONSE_FILE, "w", encoding="utf-8") as f:
        f.write(response)

    print(response)
