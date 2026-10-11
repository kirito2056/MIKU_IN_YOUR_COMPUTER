import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
lines = json.load(open(src, encoding="utf-8"))


def fetch(x):
    path = os.path.join(out, f"{x['scenario']}__{x['voice']}.wav")
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return path
    for _ in range(4):
        try:
            req = urllib.request.Request(x["url"], headers={"User-Agent": "FindUrVoicesPJSK/v1"})
            data = urllib.request.urlopen(req, timeout=30).read()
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
open(os.path.join(out, "story_manifest.list"), "w", encoding="utf-8").write("\n".join(rows) + "\n")
print("DL_DONE ok", ok, "of", len(lines), flush=True)
