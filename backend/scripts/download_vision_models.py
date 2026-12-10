import os
import sys
import tempfile
import zlib
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import requests
from dotenv import load_dotenv

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv()
MODEL_DIR = Path(os.getenv("VISION_MODEL_DIR", BACKEND_DIR / "models" / "mediapipe"))

BASE = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "face_landmarker.task": (
        f"{BASE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "face_detector.tflite",
    ),
    "gesture_recognizer.task": (
        f"{BASE}/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
        "hand_landmarker.task",
    ),
    "pose_landmarker_lite.task": (
        f"{BASE}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "pose_detector.tflite",
    ),
}


def is_complete_model(path: Path, required_member: str) -> bool:
    try:
        with ZipFile(path) as archive:
            return required_member in archive.namelist() and archive.testzip() is None
    except (OSError, BadZipFile, EOFError, zlib.error):
        return False


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, (url, required_member) in MODELS.items():
        dest = MODEL_DIR / name
        if is_complete_model(dest, required_member):
            print(f"✅ {name} (이미 있음, {dest.stat().st_size // 1024} KB)")
            continue
        print(f"⬇️  {name} 다운로드 중...")
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        with tempfile.TemporaryDirectory(dir=MODEL_DIR) as staging_dir:
            staged = Path(staging_dir) / name
            staged.write_bytes(r.content)
            if not is_complete_model(staged, required_member):
                raise ValueError(f"불완전한 모델 다운로드: {name}")
            staged.replace(dest)
        print(f"✅ {name} ({len(r.content) // 1024} KB)")
    print(f"\n모델 위치: {MODEL_DIR}")


if __name__ == "__main__":
    main()
