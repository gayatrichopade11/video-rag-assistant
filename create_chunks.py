import whisper
import json
import os

model = whisper.load_model("base")

os.makedirs("jsons", exist_ok=True)
audios = os.listdir("audios")

for audio in audios:
    if "_" in audio and audio.lower().endswith(".mp3"):
        output_path = f"jsons/{audio}.json"
        if os.path.exists(output_path):
            continue

        number = audio.split("_")[0]
        title = audio.split("_", 1)[1][:-4]
        print(number, title)
        result = model.transcribe(
            audio=f"audios/{audio}",
            language="hi",
            task="translate",
            word_timestamps=False,
            fp16=False,
        )

        chunks = []
        for segment in result["segments"]:
            chunks.append({"number": number, "title": title, "start": segment["start"], "end": segment["end"], "text": segment["text"]})

        chunks_with_metadata = {"chunks": chunks, "text": result["text"]}

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(chunks_with_metadata, f, indent=2, ensure_ascii=False)