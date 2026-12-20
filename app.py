import json
import mimetypes
import os
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import joblib

from process_incoming import (
    EMBEDDINGS_FILE,
    retrieve_top_chunks,
)
from read_chunks import get_model

HOST = "127.0.0.1"
PORT = 8000
VIDEO_DIR = os.path.abspath("video")
PUBLIC_DIR = os.path.abspath("public")
PUBLIC_HTML = os.path.join(PUBLIC_DIR, "index.html")
CHUNKS_JSON = os.path.abspath(os.path.join("api", "chunks.json"))

_df = joblib.load(EMBEDDINGS_FILE)
_models_ready = False
_model_lock = threading.Lock()


def warmup_models() -> None:
    """Preload embedding model weights in the background after server startup."""
    global _models_ready
    with _model_lock:
        get_model()
        _models_ready = True


def find_video_file(title: str) -> str | None:
    """Locate a matching video file in VIDEO_DIR for a chunk title."""
    for ext in (".mp4", ".mkv", ".mov", ".avi", ".webm"):
        candidate = f"{title}{ext}"
        full_path = os.path.join(VIDEO_DIR, candidate)
        if os.path.isfile(full_path):
            return candidate
    return None


def classify_video(title: str) -> str:
    """Assign a UI filter category from the video filename stem."""
    low = title.lower()
    if low.startswith("gemini_"):
        return "Gemini Clips"
    if "python" in low:
        return "Python"
    if any(k in low for k in ("html", "css", "javascript", "rest_api", "sql", "git", "docker", "cloud")):
        return "Web & APIs"
    if any(k in low for k in ("rag", "chunk", "whisper", "ffmpeg", "prompt")):
        return "RAG & Tools"
    return "AI & ML"


def build_local_video_catalog() -> list[dict]:
    """Build full catalog of all videos in VIDEO_DIR combined with indexed transcripts."""
    by_title = {}
    for _, row in _df.iterrows():
        title = str(row["title"])
        entry = by_title.setdefault(
            title,
            {
                "number": int(row["number"]) if str(row["number"]).isdigit() else 999,
                "title": title,
                "chunks": [],
                "transcript": [],
            },
        )
        text = str(row["text"]).strip()
        if text:
            entry["chunks"].append({"start": float(row["start"]), "end": float(row["end"]), "text": text})
            entry["transcript"].append(text)

    video_files = sorted(
        f for f in os.listdir(VIDEO_DIR) if f.lower().endswith((".mp4", ".mkv", ".mov", ".avi", ".webm"))
    )
    catalog = []
    for idx, fname in enumerate(video_files, start=1):
        stem = os.path.splitext(fname)[0]
        info = by_title.get(stem, {"number": idx, "title": stem, "chunks": [], "transcript": []})
        display = stem.lstrip("0123456789_").replace("_", " ").title() or stem
        catalog.append(
            {
                "number": info["number"],
                "title": stem,
                "display_title": display,
                "category": classify_video(stem),
                "duration": 10.0,
                "chunks": info["chunks"],
                "transcript": " ".join(info["transcript"]),
                "video_url": f"/video/{urllib.parse.quote(fname)}",
            }
        )
    catalog.sort(key=lambda item: item["number"])
    return catalog


class RagHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)

        if parsed.path == "/":
            with open(PUBLIC_HTML, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        rel_public = urllib.parse.unquote(parsed.path.lstrip("/"))
        if rel_public and not rel_public.startswith("api/") and not rel_public.startswith("video/"):
            candidate = os.path.abspath(os.path.join(PUBLIC_DIR, rel_public))
            if os.path.commonpath([PUBLIC_DIR, candidate]) == PUBLIC_DIR and os.path.isfile(candidate):
                mime = mimetypes.guess_type(candidate)[0] or "application/octet-stream"
                if candidate.endswith(".css"):
                    mime = "text/css; charset=utf-8"
                elif candidate.endswith(".js"):
                    mime = "application/javascript; charset=utf-8"
                with open(candidate, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

        if parsed.path == "/api/health":
            video_count = len(
                [f for f in os.listdir(VIDEO_DIR) if f.lower().endswith((".mp4", ".mkv", ".mov", ".avi", ".webm"))]
            )
            self._send_json(
                {
                    "ready": _models_ready,
                    "chunks": len(_df),
                    "videos": video_count,
                    "mode": "local",
                }
            )
            return

        if parsed.path == "/api/videos":
            videos = build_local_video_catalog()
            self._send_json({"videos": videos, "total": len(videos)})
            return

        if parsed.path.startswith("/video/"):
            filename = os.path.basename(urllib.parse.unquote(parsed.path[len("/video/"):]))
            full_path = os.path.join(VIDEO_DIR, filename)
            if not os.path.isfile(full_path):
                self.send_error(404, "Video not found")
                return

            file_size = os.path.getsize(full_path)
            mime_type = mimetypes.guess_type(full_path)[0] or "video/mp4"
            range_header = self.headers.get("Range")

            if range_header and range_header.startswith("bytes="):
                byte_range = range_header[len("bytes="):].split(",")[0].strip()
                start_str, end_str = byte_range.split("-", 1)
                start = int(start_str) if start_str else 0
                end = int(end_str) if end_str else file_size - 1
                end = min(end, file_size - 1)
                length = end - start + 1

                self.send_response(206)
                self.send_header("Content-Type", mime_type)
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(length))
                self.end_headers()
                with open(full_path, "rb") as f:
                    f.seek(start)
                    self.wfile.write(f.read(length))
                return

            self.send_response(200)
            self.send_header("Content-Type", mime_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(file_size))
            self.end_headers()
            with open(full_path, "rb") as f:
                self.wfile.write(f.read())
            return

        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        if self.path == "/api/process":
            global _df
            with _model_lock:
                for script in ("process_videos.py", "create_chunks.py", "read_chunks.py"):
                    subprocess.run([sys.executable, script], check=True)
                _df = joblib.load(EMBEDDINGS_FILE)
                records = _df[["chunk_id", "number", "title", "start", "end", "text"]].to_dict(orient="records")
                with open(CHUNKS_JSON, "w", encoding="utf-8") as f:
                    json.dump(records, f, indent=2, ensure_ascii=False)
            self._send_json({"message": f"Re-indexed {len(_df)} chunks successfully.", "chunks": len(_df)})
            return

        if self.path != "/api/ask":
            self.send_error(404, "Not found")
            return

        t0 = time.perf_counter()
        content_length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(content_length)
        data = json.loads(raw.decode("utf-8"))
        query = data.get("query", "").strip()
        if not query:
            self._send_json({"error": "Query cannot be empty"}, status=400)
            return

        with _model_lock:
            top_results = retrieve_top_chunks(query, _df, top_k=3)

        if top_results.empty:
            answer = "The videos in this dataset do not cover that topic."
        else:
            top = top_results.iloc[0]
            answer = (
                f"Video #{top['number']} ({top['title']}) from {top['start']}s to {top['end']}s "
                f"says: \"{top['text']}\""
            )

        matches = []
        for _, row in top_results.iterrows():
            video_name = find_video_file(str(row["title"]))
            matches.append(
                {
                    "number": str(row["number"]),
                    "title": str(row["title"]),
                    "start": float(row["start"]),
                    "end": float(row["end"]),
                    "similarity": float(row["similarity"]),
                    "text": str(row["text"]),
                    "video_url": f"/video/{urllib.parse.quote(video_name)}" if video_name else None,
                }
            )

        self._send_json(
            {
                "answer": answer,
                "matches": matches,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        )

    def log_message(self, format: str, *args) -> None:
        pass


if __name__ == "__main__":
    threading.Thread(target=warmup_models, daemon=True).start()
    server = ThreadingHTTPServer((HOST, PORT), RagHandler)
    print(f"Video RAG website running at http://{HOST}:{PORT}")
    server.serve_forever()
