import json
import mimetypes
import os
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import joblib

from process_incoming import (
    EMBEDDINGS_FILE,
    build_prompt,
    get_llm,
    inference,
    retrieve_top_chunks,
)
from read_chunks import get_model

HOST = "127.0.0.1"
PORT = 8000
VIDEO_DIR = os.path.abspath("video")

_df = joblib.load(EMBEDDINGS_FILE)
_models_ready = False
_model_lock = threading.Lock()


def warmup_models() -> None:
    """Preload embedding and LLM weights in the background after server startup."""
    global _models_ready
    with _model_lock:
        get_model()
        get_llm()
        _models_ready = True


def find_video_file(title: str) -> str | None:
    """Locate a matching video file in VIDEO_DIR for a chunk title."""
    for ext in (".mp4", ".mkv", ".mov", ".avi", ".webm"):
        candidate = f"{title}{ext}"
        full_path = os.path.join(VIDEO_DIR, candidate)
        if os.path.isfile(full_path):
            return candidate
    return None


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Video RAG Teaching Assistant</title>
  <style>
    :root {
      --bg: #0b1020;
      --card: #131a2e;
      --border: #253052;
      --text: #eef2ff;
      --muted: #94a3b8;
      --accent: #6366f1;
      --accent-hover: #4f46e5;
      --green: #22c55e;
      --amber: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: radial-gradient(circle at top, #182242 0%, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
      padding: 2rem 1rem 4rem;
    }
    .container { max-width: 860px; margin: 0 auto; }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 1rem;
      flex-wrap: wrap;
      margin-bottom: 1.5rem;
    }
    h1 { margin: 0; font-size: 1.75rem; letter-spacing: -0.02em; }
    .subtitle { color: var(--muted); margin: 0.35rem 0 0; font-size: 0.95rem; }
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      padding: 0.4rem 0.85rem;
      border-radius: 999px;
      background: var(--card);
      border: 1px solid var(--border);
      font-size: 0.85rem;
      color: var(--muted);
    }
    .dot {
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: var(--amber);
    }
    .dot.ready { background: var(--green); }
    .search-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 1.25rem;
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.3);
    }
    form { display: flex; gap: 0.75rem; flex-wrap: wrap; }
    input[type="text"] {
      flex: 1 1 300px;
      padding: 0.85rem 1rem;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: #0b1020;
      color: var(--text);
      font-size: 1rem;
      outline: none;
    }
    input[type="text"]:focus { border-color: var(--accent); }
    button.primary {
      padding: 0.85rem 1.4rem;
      border-radius: 10px;
      border: none;
      background: var(--accent);
      color: white;
      font-weight: 600;
      font-size: 0.95rem;
      cursor: pointer;
    }
    button.primary:hover { background: var(--accent-hover); }
    button.primary:disabled { opacity: 0.6; cursor: wait; }
    .chips {
      display: flex;
      gap: 0.5rem;
      flex-wrap: wrap;
      margin-top: 0.9rem;
    }
    .chip {
      background: #1b2440;
      color: #cbd5e1;
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 0.35rem 0.8rem;
      font-size: 0.82rem;
      cursor: pointer;
    }
    .chip:hover { border-color: var(--accent); color: white; }
    .section { margin-top: 1.5rem; display: none; }
    .section.visible { display: block; }
    .answer-box {
      background: linear-gradient(135deg, rgba(99, 102, 241, 0.14), rgba(34, 197, 94, 0.08));
      border: 1px solid #3c4777;
      border-radius: 14px;
      padding: 1.25rem;
      line-height: 1.6;
      font-size: 1.05rem;
    }
    .label {
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      margin-bottom: 0.5rem;
      font-weight: 700;
    }
    .matches { display: grid; gap: 1rem; margin-top: 0.75rem; }
    .match-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1rem 1.2rem;
    }
    .match-head {
      display: flex;
      justify-content: space-between;
      gap: 0.75rem;
      flex-wrap: wrap;
      align-items: center;
      margin-bottom: 0.5rem;
    }
    .match-title { font-weight: 600; font-size: 0.98rem; }
    .match-meta { color: #a5b4fc; font-size: 0.85rem; font-weight: 600; }
    .match-text { color: #e2e8f0; margin: 0.4rem 0 0.75rem; line-height: 1.5; }
    video {
      width: 100%;
      max-height: 300px;
      border-radius: 10px;
      background: black;
      margin-top: 0.5rem;
    }
    .status-msg { color: var(--muted); margin-top: 0.9rem; font-size: 0.92rem; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Video RAG Assistant</h1>
        <p class="subtitle">Ask questions about your videos and jump directly to matching timestamps.</p>
      </div>
      <div class="badge">
        <span id="statusDot" class="dot"></span>
        <span id="statusText">Loading AI models...</span>
      </div>
    </header>

    <div class="search-card">
      <form id="askForm">
        <input id="queryInput" type="text" placeholder="Ask a question about your videos..." required />
        <button id="askBtn" class="primary" type="submit">Ask</button>
      </form>
      <div class="chips">
        <button class="chip" type="button" data-q="Where is Bay 3 mentioned?">Where is Bay 3 mentioned?</button>
        <button class="chip" type="button" data-q="Which video talks about magic living inside every story?">Which video talks about magic living inside every story?</button>
        <button class="chip" type="button" data-q="What is Python list comprehension?">Out-of-topic test: Python list comprehension</button>
      </div>
      <div id="loadingMsg" class="status-msg" style="display:none;">Searching video chunks and generating answer...</div>
    </div>

    <div id="answerSection" class="section">
      <div class="label">AI Answer</div>
      <div id="answerBox" class="answer-box"></div>
    </div>

    <div id="matchesSection" class="section">
      <div class="label">Matched Video Chunks</div>
      <div id="matchesList" class="matches"></div>
    </div>
  </div>

  <script>
    const statusDot = document.getElementById("statusDot");
    const statusText = document.getElementById("statusText");
    const askForm = document.getElementById("askForm");
    const queryInput = document.getElementById("queryInput");
    const askBtn = document.getElementById("askBtn");
    const loadingMsg = document.getElementById("loadingMsg");
    const answerSection = document.getElementById("answerSection");
    const answerBox = document.getElementById("answerBox");
    const matchesSection = document.getElementById("matchesSection");
    const matchesList = document.getElementById("matchesList");

    async function pollHealth() {
      try {
        const res = await fetch("/api/health");
        const data = await res.json();
        if (data.ready) {
          statusDot.classList.add("ready");
          statusText.textContent = `Ready (${data.chunks} chunks indexed)`;
          return;
        }
        statusText.textContent = `Loading AI models (${data.chunks} chunks)...`;
      } catch (e) {}
      setTimeout(pollHealth, 1500);
    }
    pollHealth();

    document.querySelectorAll(".chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        queryInput.value = chip.dataset.q;
        askForm.requestSubmit();
      });
    });

    askForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const query = queryInput.value.trim();
      if (!query) return;

      askBtn.disabled = true;
      loadingMsg.style.display = "block";
      answerSection.classList.remove("visible");
      matchesSection.classList.remove("visible");

      try {
        const res = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query }),
        });
        const data = await res.json();

        answerBox.textContent = data.answer || "No answer returned.";
        answerSection.classList.add("visible");

        matchesList.innerHTML = "";
        if (data.matches && data.matches.length > 0) {
          for (const m of data.matches) {
            const card = document.createElement("div");
            card.className = "match-card";
            const pct = (m.similarity * 100).toFixed(1);
            card.innerHTML = `
              <div class="match-head">
                <span class="match-title">Video #${m.number} — ${m.title}</span>
                <span class="match-meta">${m.start}s – ${m.end}s • ${pct}% match</span>
              </div>
              <p class="match-text">"${m.text}"</p>
            `;
            if (m.video_url) {
              const video = document.createElement("video");
              video.controls = true;
              video.preload = "metadata";
              video.src = `${m.video_url}#t=${m.start},${m.end}`;
              card.appendChild(video);
            }
            matchesList.appendChild(card);
          }
          matchesSection.classList.add("visible");
        }
      } catch (err) {
        answerBox.textContent = "Error querying the RAG server: " + err.message;
        answerSection.classList.add("visible");
      } finally {
        askBtn.disabled = false;
        loadingMsg.style.display = "none";
      }
    });
  </script>
</body>
</html>
"""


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
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/health":
            self._send_json({"ready": _models_ready, "chunks": len(_df)})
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
        if self.path != "/api/ask":
            self.send_error(404, "Not found")
            return

        content_length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(content_length)
        data = json.loads(raw.decode("utf-8"))
        query = data.get("query", "").strip()
        if not query:
            self._send_json({"error": "Query cannot be empty"}, status=400)
            return

        with _model_lock:
            top_results = retrieve_top_chunks(query, _df, top_k=3)
            prompt = build_prompt(query, top_results)
            if top_results.empty:
                answer = "The videos in this dataset do not cover that topic."
            else:
                answer = inference(prompt)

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

        self._send_json({"answer": answer, "matches": matches})

    def log_message(self, format: str, *args) -> None:
        pass


if __name__ == "__main__":
    threading.Thread(target=warmup_models, daemon=True).start()
    server = ThreadingHTTPServer((HOST, PORT), RagHandler)
    print(f"Video RAG website running at http://{HOST}:{PORT}")
    server.serve_forever()
