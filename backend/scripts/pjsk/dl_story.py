import io, json, os, sys, time, urllib.request, wave
from concurrent.futures import ThreadPoolExecutor

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
lines = json.load(open(src, encoding="utf-8"))


def valid_wav(source):
    try:
        with wave.open(source, "rb") as audio:
            frames = audio.getnframes()
            if frames == 0 or audio.getframerate() == 0:
                return False
            expected_bytes = frames * audio.getnchannels() * audio.getsampwidth()
            return len(audio.readframes(frames)) == expected_bytes
    except (OSError, EOFError, RuntimeError, wave.Error):
        return False


def fetch(x):
    path = os.path.join(out, f"{x['scenario']}__{x['voice']}.wav")
    if os.path.exists(path) and valid_wav(path):
        return path
    for _ in range(4):
        try:
            req = urllib.request.Request(x["url"], headers={"User-Agent": "FindUrVoicesPJSK/v1"})
            data = urllib.request.urlopen(req, timeout=30).read()
            if not valid_wav(io.BytesIO(data)):
                raise ValueError("Response is not a readable WAV")
            with open(path + ".part", "wb") as f:
                f.write(data)
            os.replace(path + ".part", path)
            time.sleep(0.2)
            return path
        except Exception:
            time.sleep(2)
    return None


ok = 0
rows = []
with ThreadPoolExecutor(4) as ex:
    for i, (x, p) in enumerate(zip(lines, ex.map(fetch, lines))):
        if p:
            ok += 1
            unit = x["voice"].rsplit("_", 1)[-1]
            rows.append(f"{os.path.abspath(p)}|{x['text']}|{unit}")
        if i % 200 == 0:
            print(i, "ok", ok, flush=True)
if ok != len(lines):
    print("DL_FAILED ok", ok, "of", len(lines), flush=True)
    sys.exit(1)
for name in ("manifest.list", "story_manifest.list"):
    path = os.path.join(out, name)
    with open(path + ".part", "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(path + ".part", path)
print("DL_DONE ok", ok, "of", len(lines), flush=True)
