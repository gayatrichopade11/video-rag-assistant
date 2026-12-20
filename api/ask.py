import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler

CHUNKS_PATH = os.path.join(os.path.dirname(__file__), "chunks.json")
GITHUB_VIDEO_BASE = "https://raw.githubusercontent.com/gayatrichopade11/video-rag-assistant/main/video"


def build_video_url(title: str) -> str:
    """Return a public raw GitHub MP4 URL for a chunk title."""
    filename = urllib.parse.quote(f"{title}.mp4")
    return f"{GITHUB_VIDEO_BASE}/{filename}"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "how", "in", "into", "is", "it", "of", "on", "or",
    "say", "says", "said", "talk", "talks", "that", "the", "this", "to",
    "video", "videos", "was", "what", "where", "which", "who", "why", "with",
    "mentioned", "mention", "about", "explain", "explains", "clip", "clips",
}

NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}


def tokenize(text: str) -> list[str]:
    """Extract normalized tokens for lightweight TF-IDF retrieval."""
    raw = re.findall(r"[a-z0-9]+", text.lower())
    tokens = []
    for tok in raw:
        tok = NUMBER_WORDS.get(tok, tok)
        if tok in STOPWORDS:
            continue
        if len(tok) > 4 and tok.endswith("ing"):
            tok = tok[:-3]
        elif len(tok) > 3 and tok.endswith("ed"):
            tok = tok[:-2]
        elif len(tok) > 3 and tok.endswith("s"):
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


def load_chunks() -> list[dict]:
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def retrieve_top_chunks(query: str, chunks: list[dict], top_k: int = 3) -> list[dict]:
    """Rank deduplicated chunks by TF-IDF cosine similarity over text and title."""
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    ordered_chunks = sorted(
        chunks,
        key=lambda c: (" - Copy" in c.get("title", ""), int(c["chunk_id"]) if str(c.get("chunk_id", "")).isdigit() else 0),
    )

    seen = set()
    unique_chunks = []
    for c in ordered_chunks:
        key = (c.get("text", "").strip(), c.get("start"), c.get("end"))
        if not key[0] or key in seen:
            continue
        seen.add(key)
        unique_chunks.append(c)

    doc_tokens_list = [
        tokenize(f"{c['text']} {c['text']} {c.get('title', '').replace('_', ' ')}")
        for c in unique_chunks
    ]
    n_docs = len(unique_chunks)
    df = Counter()
    for doc_tokens in doc_tokens_list:
        for tok in set(doc_tokens):
            df[tok] += 1

    idf = {tok: math.log((n_docs + 1) / (count + 1)) + 1.0 for tok, count in df.items()}

    q_counts = Counter(query_tokens)
    q_vec = {tok: cnt * idf.get(tok, 1.0) for tok, cnt in q_counts.items()}
    q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
    if q_norm == 0:
        return []

    scored = []
    for chunk, doc_tokens in zip(unique_chunks, doc_tokens_list):
        if not doc_tokens:
            continue
        d_counts = Counter(doc_tokens)
        d_vec = {tok: cnt * idf.get(tok, 1.0) for tok, cnt in d_counts.items()}
        d_norm = math.sqrt(sum(v * v for v in d_vec.values()))
        if d_norm == 0:
            continue

        dot = sum(q_vec[t] * d_vec[t] for t in q_vec if t in d_vec)
        sim = dot / (q_norm * d_norm)
        if sim >= 0.14:
            scored.append(
                {
                    "number": str(chunk.get("number", "")),
                    "title": str(chunk.get("title", "")),
                    "start": float(chunk["start"]),
                    "end": float(chunk["end"]),
                    "similarity": float(sim),
                    "text": str(chunk["text"]).strip(),
                    "video_url": build_video_url(str(chunk.get("title", ""))),
                }
            )

    scored.sort(key=lambda item: item["similarity"], reverse=True)
    return scored[:top_k]


def generate_gemini_answer(query: str, matches: list[dict]) -> str | None:
    """Optionally synthesize a grounded answer via Gemini REST API if GEMINI_API_KEY is set."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None

    excerpts = "\n".join(
        f"{i}. Video #{m['number']} ({m['title']}) from {m['start']}s to {m['end']}s says: \"{m['text']}\""
        for i, m in enumerate(matches, start=1)
    )
    prompt = (
        "Using ONLY the video excerpts below, tell the user which Video #, title, "
        "and timestamp answers their question. Do not use outside knowledge.\n\n"
        f"{excerpts}\n\nQuestion: {query}"
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})

    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (urllib.error.URLError, KeyError, IndexError, TimeoutError):
        return None


def answer_query(query: str) -> dict:
    t0 = time.perf_counter()
    chunks = load_chunks()
    matches = retrieve_top_chunks(query, chunks, top_k=3)
    if not matches:
        return {
            "answer": "The videos in this dataset do not cover that topic.",
            "matches": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    answer = generate_gemini_answer(query, matches)
    if not answer:
        top = matches[0]
        answer = (
            f"Video #{top['number']} ({top['title']}) from {top['start']}s to {top['end']}s "
            f"says: \"{top['text']}\""
        )

    return {
        "answer": answer,
        "matches": matches,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(content_length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            data = {}

        query = str(data.get("query", "")).strip()
        if not query:
            body = json.dumps({"error": "Query cannot be empty"}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        result = answer_query(query)
        body = json.dumps(result, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
