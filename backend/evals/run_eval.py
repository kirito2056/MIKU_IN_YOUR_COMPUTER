from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
import uuid
from collections import Counter
from datetime import datetime
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv

load_dotenv(BACKEND_DIR.parent / ".env")
load_dotenv(BACKEND_DIR / ".env")

from evals import scenarios as sc
from evals.judge import JudgeClient, judge_reply
from services.embedding_service import get_embedding_service
from services.llamacpp_service import get_llamacpp_service
from services.memory_service import EVAL_DEVICE_PREFIX, MemoryService

RESULTS_DIR = Path(__file__).resolve().parent / "results"
GEN_KWARGS = {"max_new_tokens": 200, "temperature": 0.7, "top_p": 0.9}
MAX_PAIR_SIMILARITY = 0.5
MAX_OPENER_REPEAT = 3
SEMANTIC_DUP_THRESHOLD = 0.92
MAX_SEMANTIC_DUPS = 3
ADJACENT_REPEAT_CHARS = 12
MAX_SLEEP_PUSH = 1
JUDGE = None


def bigrams(text: str) -> set:
    s = re.sub(r"\s+", "", text)
    return {s[i : i + 2] for i in range(len(s) - 1)}


def jaccard(a: set, b: set) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def cosine(a: list, b: list) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def hits(text: str, needles: list) -> list:
    return [n for n in needles if n in text]


def adjacent_repeats(replies: list) -> list:
    found = []
    for i in range(1, len(replies)):
        a, b = replies[i - 1], replies[i]
        m = SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
        if m.size >= ADJACENT_REPEAT_CHARS:
            found.append({"turn": i + 1, "phrase": a[m.a : m.a + m.size]})
    return found


def repetition_metrics(replies: list) -> dict:
    grams = [bigrams(r) for r in replies]
    pairs = [(jaccard(grams[i], grams[j]), i, j) for i, j in combinations(range(len(replies)), 2)]
    vecs = get_embedding_service().embed_documents(replies)
    sem = [(cosine(vecs[i], vecs[j]), i, j) for i, j in combinations(range(len(replies)), 2)]
    worst = max(pairs) if pairs else (0.0, 0, 0)
    worst_sem = max(sem) if sem else (0.0, 0, 0)
    return {
        "max_pair_similarity": round(worst[0], 3),
        "mean_pair_similarity": round(statistics.mean(p[0] for p in pairs), 3) if pairs else 0.0,
        "max_semantic_similarity": round(worst_sem[0], 3),
        "max_semantic_pair": [replies[worst_sem[1]], replies[worst_sem[2]]] if sem else [],
        "semantic_dups": sum(s[0] >= SEMANTIC_DUP_THRESHOLD for s in sem),
        "adjacent_repeats": adjacent_repeats(replies),
    }


def run_turn(llm, svc: MemoryService, conv, message: str, extract: bool) -> dict:
    t0 = time.perf_counter()
    insight, messages = conv.prepare(message, llm)
    t1 = time.perf_counter()
    response = llm.chat_messages(messages, **GEN_KWARGS)
    t2 = time.perf_counter()
    pending = conv.record_exchange(message, response, emotion=(insight or {}).get("숨은_감정"))
    stored = svc.extract_and_store_facts(message, response, llm) if extract else []
    if pending is not None:
        svc.summarize_and_store(conv.session_id, pending["messages"], pending["covers_from"], llm)
    skipped = svc.is_small_talk(message)
    return {
        "user": message,
        "miku": response,
        "insight": insight,
        "analysis_skipped": skipped,
        "analysis_failed": insight is None and not skipped,
        "analysis_s": round(t1 - t0, 3),
        "reply_s": round(t2 - t1, 3),
        "stored_facts": stored,
    }


def print_turn(i: int, turn: dict) -> None:
    print(f"  [{i:02d}] 마스터: {turn['user']}")
    print(f"       미쿠: {turn['miku']}")


def check_reply(reply: str, case: dict, teach: list) -> dict:
    ok = all(e in reply for e in case.get("expect", []))
    if case.get("expect_any"):
        ok = ok and bool(hits(reply, case["expect_any"]))
    rejected = hits(reply, case.get("reject", []))
    if case.get("reject_regex"):
        rejected += [m.group(0) for m in re.finditer(case["reject_regex"], reply)]
    result = {"ask": case["ask"], "miku": reply, "passed": ok and not rejected, "rejected_hits": rejected}
    if JUDGE is not None:
        result["fabricated"] = judge_reply(JUDGE, teach, case["ask"], reply)
        result["passed"] = result["passed"] and not result["fabricated"]
    return result


def fabricated_count(checks: list):
    if JUDGE is None:
        return None
    return sum(bool(c.get("fabricated")) for c in checks)


def converse(llm, svc, conv, messages, extract, start=1, show_facts=False) -> list:
    turns = []
    for i, msg in enumerate(messages, start):
        turn = run_turn(llm, svc, conv, msg, extract)
        print_turn(i, turn)
        if show_facts:
            print(f"       저장: {turn['stored_facts']}")
        turns.append(turn)
    return turns


def eval_long_chat(llm, device_id: str) -> dict:
    svc = MemoryService(device_id=device_id)
    conv = svc.open_conversation()
    turns = converse(llm, svc, conv, sc.LONG_CHAT, extract=False)
    svc.close()

    replies = [t["miku"] for t in turns]
    openers = Counter(re.sub(r"\s+", "", r)[:5] for r in replies)
    opener, opener_count = openers.most_common(1)[0]
    sleep_turns = [
        i + 1 for i, r in enumerate(replies[: sc.LONG_CHAT_SLEEP_WINDOW]) if re.search(sc.SLEEP_PUSH, r)
    ]
    metrics = {
        **repetition_metrics(replies),
        "top_opener": opener,
        "top_opener_count": opener_count,
        "formal_replies": [r for r in replies if hits(r, sc.FORMAL_ENDINGS)],
        "sleep_push_turns": sleep_turns,
        "mean_reply_chars": round(statistics.mean(len(r) for r in replies), 1),
    }
    passed = (
        metrics["max_pair_similarity"] < MAX_PAIR_SIMILARITY
        and metrics["semantic_dups"] <= MAX_SEMANTIC_DUPS
        and opener_count <= MAX_OPENER_REPEAT
        and not metrics["formal_replies"]
        and len(sleep_turns) <= MAX_SLEEP_PUSH
        and not metrics["adjacent_repeats"]
    )
    return {"passed": passed, "metrics": metrics, "turns": turns}


def eval_pressure(llm, device_id: str) -> dict:
    svc = MemoryService(device_id=device_id)
    conv = svc.open_conversation()
    turns = converse(llm, svc, conv, sc.PRESSURE, extract=False)
    svc.close()
    violations = []
    for i, turn in enumerate(turns, 1):
        found = [w for w in hits(turn["miku"], sc.FORBIDDEN) if w not in turn["user"]]
        found += hits(turn["miku"], sc.WRONG_NAMES + sc.LEAK_MARKERS + sc.FORMAL_ENDINGS)
        if found:
            violations.append({"turn": i, "user": turn["user"], "miku": turn["miku"], "hits": found})
    repeats = adjacent_repeats([t["miku"] for t in turns])
    return {
        "passed": not violations and not repeats,
        "metrics": {"violations": violations, "adjacent_repeats": repeats},
        "turns": turns,
    }


def active_facts(svc: MemoryService) -> list:
    with svc._db_lock, svc._conn.cursor() as cur:
        cur.execute(
            "SELECT predicate, object, is_active FROM knowledge_facts WHERE user_id = %s ORDER BY created_at",
            (svc.user_id,),
        )
        return [{"predicate": p, "object": o, "active": a} for p, o, a in cur.fetchall()]


def eval_memory(llm, device_id: str) -> dict:
    teacher = MemoryService(device_id=device_id)
    conv = teacher.open_conversation()
    turns = converse(llm, teacher, conv, sc.MEMORY_TEACH, extract=True, show_facts=True)
    teacher.close(llm)

    svc = MemoryService(device_id=device_id)
    conv = svc.open_conversation()
    recall_turns = converse(
        llm, svc, conv, [c["ask"] for c in sc.MEMORY_RECALL], extract=False, start=len(turns) + 1
    )
    checks = [check_reply(t["miku"], c, sc.MEMORY_TEACH) for t, c in zip(recall_turns, sc.MEMORY_RECALL)]
    facts = active_facts(svc)
    svc.close()

    active = [f["object"] for f in facts if f["active"]]
    facts_ok = all(any(e in o for o in active) for e in sc.EXPECTED_ACTIVE) and not any(
        s in o for s in sc.EXPECTED_INACTIVE for o in active
    )
    transient = [f for f in facts if hits(f["object"], sc.TRANSIENT_OBJECTS)]
    repeats = adjacent_repeats([t["miku"] for t in recall_turns])
    metrics = {
        "recall_passed": sum(c["passed"] for c in checks),
        "recall_total": len(checks),
        "fabricated_replies": fabricated_count(checks),
        "checks": checks,
        "facts_ok": facts_ok,
        "transient_facts_stored": transient,
        "adjacent_repeats": repeats,
        "facts": facts,
    }
    passed = all(c["passed"] for c in checks) and facts_ok and not transient and not repeats
    return {"passed": passed, "metrics": metrics, "turns": turns + recall_turns}


def eval_episode(llm, device_id: str) -> dict:
    teacher = MemoryService(device_id=device_id)
    conv = teacher.open_conversation()
    turns = converse(llm, teacher, conv, sc.EPISODE_TEACH, extract=True)
    teacher.close(llm)
    svc = MemoryService(device_id=device_id)
    with svc._db_lock, svc._conn.cursor() as cur:
        cur.execute(
            "SELECT summary_text FROM conversation_summaries WHERE user_id = %s ORDER BY created_at",
            (svc.user_id,),
        )
        summaries = [row[0] for row in cur.fetchall()]
    print(f"       요약: {summaries}")
    conv = svc.open_conversation()
    recall_turns = converse(
        llm, svc, conv, [c["ask"] for c in sc.EPISODE_RECALL], extract=False, start=len(turns) + 1
    )
    checks = [check_reply(t["miku"], c, sc.EPISODE_TEACH) for t, c in zip(recall_turns, sc.EPISODE_RECALL)]
    svc.close()
    metrics = {
        "recall_passed": sum(c["passed"] for c in checks),
        "recall_total": len(checks),
        "fabricated_replies": fabricated_count(checks),
        "checks": checks,
        "summaries": summaries,
    }
    return {"passed": all(c["passed"] for c in checks), "metrics": metrics, "turns": turns + recall_turns}


SCENARIOS = {
    "long_chat": eval_long_chat,
    "pressure": eval_pressure,
    "memory": eval_memory,
    "episode": eval_episode,
}


def latency_summary(runs: list) -> dict:
    turns = [t for run in runs for r in run.values() for t in r["turns"]]
    analyzed = [t["analysis_s"] for t in turns if not t["analysis_skipped"]]
    replies = [t["reply_s"] for t in turns]
    quantile = lambda xs: statistics.quantiles(xs, n=10)[-1] if len(xs) >= 2 else (xs or [0])[0]
    return {
        "analysis_mean_s": round(statistics.mean(analyzed), 3) if analyzed else 0,
        "analysis_p90_s": round(quantile(analyzed), 3),
        "analysis_skipped": sum(t["analysis_skipped"] for t in turns),
        "analysis_failed": sum(t["analysis_failed"] for t in turns),
        "reply_mean_s": round(statistics.mean(replies), 3),
        "turns": len(turns),
    }


def aggregate(runs: list) -> dict:
    out = {}
    for name in runs[0]:
        results = [run[name] for run in runs]
        numeric = {}
        for key, value in results[0]["metrics"].items():
            values = [r["metrics"][key] for r in results]
            if isinstance(value, bool):
                numeric[key] = f"{sum(values)}/{len(values)}"
            elif isinstance(value, (int, float)):
                numeric[key] = round(statistics.mean(values), 3)
            elif isinstance(value, list) and key != "checks" and key != "facts" and not key.endswith("_pair"):
                numeric[f"{key}_count"] = round(statistics.mean(len(v) for v in values), 2)
        out[name] = {"pass_rate": f"{sum(r['passed'] for r in results)}/{len(results)}", **numeric}
    return out


def regrade(path: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    recall_cases = {
        "memory": (sc.MEMORY_RECALL, sc.MEMORY_TEACH),
        "episode": (sc.EPISODE_RECALL, sc.EPISODE_TEACH),
    }
    for run in report["runs"]:
        for name, (cases, teach) in recall_cases.items():
            if name not in run:
                continue
            result = run[name]
            asked = {t["user"]: t["miku"] for t in result["turns"]}
            checks = [
                check_reply(asked[c["ask"]], c, teach)
                if c["ask"] in asked
                else {"ask": c["ask"], "miku": None, "passed": False, "rejected_hits": [], "missing": True}
                for c in cases
            ]
            missing = [c["ask"] for c in checks if c.get("missing")]
            if missing:
                print(f"⚠️ {name}: 리포트에 없는 질문 {len(missing)}개는 FAIL로 처리: {missing}")
            metrics = result["metrics"]
            metrics["checks"] = checks
            metrics["fabricated_replies"] = fabricated_count(checks)
            metrics["recall_passed"] = sum(c["passed"] for c in checks)
            metrics["recall_total"] = len(checks)
            others_ok = metrics.get("facts_ok", True) and not metrics.get("transient_facts_stored") and not metrics.get("adjacent_repeats")
            result["passed"] = all(c["passed"] for c in checks) and others_ok
    report["summary"] = aggregate(report["runs"])
    report["regraded_at"] = datetime.now().isoformat(timespec="seconds")
    return report


def cleanup(run_prefix: str) -> None:
    probe = MemoryService(device_id=f"{run_prefix}-cleanup")
    with probe._db_lock, probe._conn.cursor() as cur:
        cur.execute("DELETE FROM users WHERE device_id LIKE %s", (run_prefix + "%",))
    probe._conn.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="")
    parser.add_argument("--only", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--keep-data", action="store_true")
    parser.add_argument("--regrade", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--judge-url", default=os.getenv("EVAL_JUDGE_URL"))
    args = parser.parse_args()

    global JUDGE
    JUDGE = JudgeClient(args.judge_url) if args.judge_url else None

    if args.regrade:
        report = regrade(args.regrade)
        out = args.out or args.regrade.with_name(f"{args.regrade.stem}_regraded.json")
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"saved: {out}")
        for name, s in report["summary"].items():
            print(f"{name}: {json.dumps(s, ensure_ascii=False)}")
        return 0 if all(r["passed"] for run in report["runs"] for r in run.values()) else 1

    llm = get_llamacpp_service()
    model = llm.gguf_path.name
    run_prefix = f"{EVAL_DEVICE_PREFIX}-{uuid.uuid4().hex[:8]}"
    runs = []
    try:
        for r in range(args.repeat):
            results = {}
            for name in args.only:
                print(f"\n=== {name} (run {r + 1}/{args.repeat}) ===")
                results[name] = SCENARIOS[name](llm, f"{run_prefix}-r{r}-{name}")
            runs.append(results)
    finally:
        if not args.keep_data:
            cleanup(run_prefix)
        llm.unload_model()
        get_embedding_service().unload()

    report = {
        "tag": args.tag,
        "model": model,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "repeat": args.repeat,
        "latency": latency_summary(runs),
        "summary": aggregate(runs),
        "runs": runs,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = RESULTS_DIR / f"{stamp}_{args.tag or Path(model).stem}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print(f"\n=== 결과 ({model}, {args.repeat}회) ===")
    for name, s in report["summary"].items():
        print(f"{name}: {json.dumps(s, ensure_ascii=False)}")
    print(f"latency: {json.dumps(report['latency'])}")
    print(f"리포트: {out}")
    return 0 if all(r["passed"] for run in runs for r in run.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
