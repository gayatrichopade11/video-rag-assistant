# Video RAG Teaching Assistant

A local **Retrieval-Augmented Generation (RAG)** system that converts video files into searchable, timestamped transcript chunks and answers user questions with exact video citations and playable timestamp links.

## Pipeline Architecture

1. **Video to Audio (`process_videos.py`)**
   - Scans `video/` for `.mp4`, `.mkv`, `.mov`, `.avi`, and `.webm` files.
   - Extracts audio tracks via `ffmpeg` into `audios/`.
2. **Audio to Timestamped Chunks (`create_chunks.py` / `speech_to_text.py`)**
   - Uses **OpenAI Whisper** (`base`, CPU-safe `fp16=False`) to transcribe/translate speech into timestamped segments.
   - Attaches `number`, `title`, `start`, `end`, and `text` metadata to each chunk and saves JSON files in `jsons/`.
3. **Embeddings & Indexing (`read_chunks.py`)**
   - Reads `jsons/*.mp3.json` in numeric order and filters out empty chunks.
   - Batch-generates normalized 384-dim embeddings with `BAAI/bge-small-en-v1.5` (`sentence-transformers`).
   - Saves the chunk DataFrame and vectors to `embeddings.joblib` using `pandas` and `joblib`.
4. **Retrieval & Grounded LLM Generation (`process_incoming.py`)**
   - Embeds incoming questions and ranks chunks by cosine similarity (`scikit-learn`).
   - Deduplicates repeated clips, filters by `min_similarity=0.56`, builds a grounded prompt (`prompt.txt`), and generates answers locally with `Qwen/Qwen2.5-0.5B-Instruct` (`transformers`), saving output to `response.txt`.
5. **Local Web UI (`app.py`)**
   - Serves an interactive web interface at `http://127.0.0.1:8000` with byte-range `/video/<filename>` streaming so matched clips seek directly to `#t=start,end`.

## Prerequisites

- Python 3.15+ (`.venv` managed with `uv`)
- `ffmpeg` installed and available on `PATH`

## Setup & Usage

Install dependencies:
```powershell
uv sync
```

Run the indexing pipeline when adding new videos to `video/`:
```powershell
.venv\Scripts\python.exe "g:/RAG Project/process_videos.py"
.venv\Scripts\python.exe "g:/RAG Project/create_chunks.py"
.venv\Scripts\python.exe "g:/RAG Project/read_chunks.py"
```

Ask questions in the terminal:
```powershell
.venv\Scripts\python.exe "g:/RAG Project/process_incoming.py"
```

Or start the web app and open `http://127.0.0.1:8000`:
```powershell
.venv\Scripts\python.exe "g:/RAG Project/app.py"
```
