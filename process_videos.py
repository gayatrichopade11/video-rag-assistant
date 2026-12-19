# Converts the videos to mp3
import os
import subprocess

VIDEO_EXTENSIONS = (".mp4", ".mkv", ".mov", ".avi", ".webm")

os.makedirs("audios", exist_ok=True)

files = sorted(f for f in os.listdir("video") if f.lower().endswith(VIDEO_EXTENSIONS))
for index, file in enumerate(files, start=1):
    tutorial_number = file.split(" [")[0].split(" #")[1] if " #" in file else str(index)
    file_name = file.split(" | ")[0] if " | " in file else os.path.splitext(file)[0]
    print(tutorial_number, file_name)
    subprocess.run(["ffmpeg", "-y", "-i", f"video/{file}", f"audios/{tutorial_number}_{file_name}.mp3"], check=True)
