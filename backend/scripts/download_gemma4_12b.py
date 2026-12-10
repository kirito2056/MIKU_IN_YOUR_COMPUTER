from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_ID = "google/gemma-4-12B-it"
LOCAL_DIR = Path(__file__).resolve().parent.parent / "models" / "Gemma4_12B"


def download_model():
    print(f"Downloading {MODEL_ID} to {LOCAL_DIR}...")
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)

    try:
        snapshot_download(
            repo_id=MODEL_ID,
            local_dir=str(LOCAL_DIR),
            ignore_patterns=["*.msgpack", "*.h5", "*.tflite", "*original*"],
        )
        print("\nDownload completed successfully!")
    except Exception as e:
        print(f"\nError downloading model: {e}")
        print("\nNote: Gemma 4 is Apache 2.0 licensed. If download fails, check network or HuggingFace access.")
        print(f"1. Go to https://huggingface.co/{MODEL_ID}")
        print("2. Run 'huggingface-cli login' in terminal if authentication is required")
        raise SystemExit(1) from e


if __name__ == "__main__":
    download_model()
