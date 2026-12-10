import json, os, sys, time, urllib.request
m, out = sys.argv[1], sys.argv[2]
L = lambda n: json.load(open(os.path.join(m, n + ".json"), encoding="utf-8"))
miku2d = {x["id"] for x in L("character2ds") if x["characterId"] == 21}
B = "https://storage.sekai.best/sekai-jp-assets"


def get(url):
    for _ in range(4):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "FindUrVoicesPJSK/v1"}), timeout=20))
        except Exception:
            time.sleep(2)
    return None


targets = []
for u in L("unitStories"):
    for ch in u["chapters"]:
        for ep in ch["episodes"]:
            targets.append((f"{B}/scenario/unitstory/{ch['assetbundleName']}/{ep['scenarioId']}.asset", ep["scenarioId"]))
for e in L("eventStories"):
    for ep in e["eventStoryEpisodes"]:
        targets.append((f"{B}/event_story/{e['assetbundleName']}/scenario/{ep['scenarioId']}.asset", ep["scenarioId"]))
print("scenarios", len(targets), flush=True)
lines, failed = [], 0
for i, (url, sid) in enumerate(targets):
    a = get(url)
    time.sleep(0.25)
    if a is None:
        failed += 1
        continue
    for d in a.get("TalkData", []):
        sp = [x["Character2dId"] for x in d["TalkCharacters"]]
        if len(sp) != 1 or sp[0] not in miku2d:
            continue
        for v in d["Voices"]:
            if v["Character2dId"] in miku2d and not v["VoiceId"].startswith("partvoice"):
                lines.append({"scenario": sid, "voice": v["VoiceId"], "text": d["Body"].replace("\n", ""), "url": f"{B}/sound/scenario/voice/{sid}/{v['VoiceId']}.wav"})
    if i % 100 == 0:
        print(i, "lines", len(lines), "failed", failed, flush=True)
if failed:
    sys.exit(f"SCAN_FAILED {failed} of {len(targets)} scenarios")
json.dump(lines, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("SCAN_DONE lines", len(lines), "failed", failed, flush=True)
