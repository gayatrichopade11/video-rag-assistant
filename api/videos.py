import json
import os
import urllib.parse
from http.server import BaseHTTPRequestHandler

CHUNKS_PATH = os.path.join(os.path.dirname(__file__), "chunks.json")
GITHUB_VIDEO_BASE = "https://raw.githubusercontent.com/gayatrichopade11/video-rag-assistant/main/video"

SILENT_VIDEOS = [
    {"number": 27, "title": "gemini_generated_video_3585d692"},
    {"number": 28, "title": "gemini_generated_video_bd61670a"},
]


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


def build_video_url(title: str) -> str:
    """Return a public raw GitHub MP4 URL for a video stem."""
    return f"{GITHUB_VIDEO_BASE}/{urllib.parse.quote(title + '.mp4')}"


def get_video_catalog() -> list[dict]:
    """Group chunks into a sorted 30-video catalog."""
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    by_num = {}
    for c in chunks:
        num = int(c["number"]) if str(c.get("number", "")).isdigit() else 999
        title = str(c.get("title", ""))
        entry = by_num.setdefault(
            num,
            {
                "number": num,
                "title": title,
                "display_title": title.lstrip("0123456789_").replace("_", " ").title() or title,
                "category": classify_video(title),
                "duration": 10.0,
                "chunks": [],
                "transcript": [],
                "video_url": build_video_url(title),
            },
        )
        text = str(c.get("text", "")).strip()
        if text:
            entry["chunks"].append(
                {"start": float(c["start"]), "end": float(c["end"]), "text": text}
            )
            entry["transcript"].append(text)

    for v in SILENT_VIDEOS:
        if v["number"] not in by_num:
            by_num[v["number"]] = {
                "number": v["number"],
                "title": v["title"],
                "display_title": v["title"].replace("_", " ").title(),
                "category": classify_video(v["title"]),
                "duration": 10.0,
                "chunks": [],
                "transcript": [],
                "video_url": build_video_url(v["title"]),
            }

    videos = []
    for num in sorted(by_num):
        item = by_num[num]
        item["transcript"] = " ".join(item["transcript"])
        videos.append(item)
    return videos


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        videos = get_video_catalog()
        body = json.dumps({"videos": videos, "total": len(videos)}, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
