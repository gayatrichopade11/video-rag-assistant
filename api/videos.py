import json
import os
from http.server import BaseHTTPRequestHandler

CHUNKS_PATH = os.path.join(os.path.dirname(__file__), "chunks.json")

SILENT_VIDEOS = [
    {"number": 27, "title": "gemini_generated_video_3585d692"},
    {"number": 28, "title": "gemini_generated_video_bd61670a"},
]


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
                "duration": 10.0,
                "chunks": [],
                "transcript": [],
                "video_url": None,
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
                "duration": 10.0,
                "chunks": [],
                "transcript": [],
                "video_url": None,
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
