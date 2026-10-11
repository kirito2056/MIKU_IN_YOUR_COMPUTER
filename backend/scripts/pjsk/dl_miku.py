import sys
sys.path.insert(0, sys.argv[1])
from app import Client

original = Client._parse_and_download_asset


def without_partvoice(self, asset, *args, **kwargs):
    for data in asset.get("TalkData", []):
        data["Voices"] = [v for v in data.get("Voices", []) if not v["VoiceId"].startswith("partvoice")]
    return original(self, asset, *args, **kwargs)


Client._parse_and_download_asset = without_partvoice
with Client(save_path=sys.argv[2], wait_time=0.3, download_workers=3) as c:
    c._save_texts = True
    c.download_pure_voices(21, 2000)
    if c._manifest_file_instance:
        c._manifest_file_instance.close()
print("DOWNLOAD_DONE")
