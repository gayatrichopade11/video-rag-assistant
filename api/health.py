import json
import os
from http.server import BaseHTTPRequestHandler

CHUNKS_PATH = os.path.join(os.path.dirname(__file__), "chunks.json")


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        body = json.dumps(
            {"ready": True, "chunks": len(chunks), "videos": 30, "mode": "cloud"}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
