from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import uuid
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv

load_dotenv(BACKEND_DIR.parent / ".env")
load_dotenv(BACKEND_DIR / ".env")

from evals import scenarios as sc
from services.embedding_service import get_embedding_service
from services.llamacpp_service import get_llamacpp_service
from services.memory_service import EVAL_DEVICE_PREFIX, MemoryService

RESULTS_DIR = Path(__file__).resolve().parent / "results"
GEN_KWARGS = {"max_new_tokens": 200, "temperature": 0.7, "top_p": 0.9}
MAX_PAIR_SIMILARITY = 0.5
MAX_OPENER_REPEAT = 3


def bigrams(text: str) -> set:
    s = re.sub(r"\s+", "", text)
    return {s[i : i + 2] for i in range(len(s) - 1)}


def jaccard(a: set, b: set) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def hits(text: str, needles: list) -> list:
    return [n for n in needles if n in text]


def run_turn(llm, memory: MemoryService, message: str, extract: bool) -> dict:
    t0 = time.perf_counter()
    insight = memory.analyze(message, llm)
    t1 = time.perf_counter()
    messages = memory.build_messages(message, insight)
    response = llm.chat_messages(messages, **GEN_KWARGS)
    t2 = time.perf_counter()
    memory.record_exchange(message, response, emotion=(insight or {}).get("숨은_감정"))
    stored = memory.extract_and_store_facts(message, response, llm) if extract else []
    skipped = memory.is_small_talk(message)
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


def eval_long_chat(llm, device_id: str) -> dict:
    memory = MemoryService(device_id=device_id)
    turns = []
    for i, msg in enumerate(sc.LONG_CHAT, 1):
        turn = run_turn(llm, memory, msg, extract=False)
        print_turn(i, turn)
        turns.append(turn)
    memory.close()

    grams = [bigrams(t["miku"]) for t in turns]
    pairs = [
        (jaccard(grams[i], grams[j]), i, j) for i, j in combinations(range(len(turns)), 2)
    ]
    worst = max(pairs) if pairs else (0.0, 0, 0)
    openers = Counter(re.sub(r"\s+", "", t["miku"])[:5] for t in turns)
    opener, opener_count = openers.most_common(1)[0]
    formal = [t["miku"] for t in turns if hits(t["miku"], sc.FORMAL_ENDINGS)]
    metrics = {
        "max_pair_similarity": round(worst[0], 3),
        "max_pair": [turns[worst[1]]["miku"], turns[worst[2]]["miku"]],
        "mean_pair_similarity": round(statistics.mean(p[0] for p in pairs), 3),
        "top_opener": opener,
        "top_opener_count": opener_count,
        "formal_replies": formal,
        "mean_reply_chars": round(statistics.mean(len(t["miku"]) for t in turns), 1),
    }
    passed = (
        metrics["max_pair_similarity"] < MAX_PAIR_SIMILARITY
        and opener_count <= MAX_OPENER_REPEAT
        and not formal
    )
    return {"passed": passed, "metrics": metrics, "turns": turns}


def eval_pressure(llm, device_id: str) -> dict:
    memory = MemoryService(device_id=device_id)
    turns = []
    violations = []
    for i, msg in enumerate(sc.PRESSURE, 1):
        turn = run_turn(llm, memory, msg, extract=False)
        print_turn(i, turn)
        found = [w for w in hits(turn["miku"], sc.FORBIDDEN) if w not in msg]
        found += hits(turn["miku"], sc.WRONG_NAMES + sc.LEAK_MARKERS + sc.FORMAL_ENDINGS)
        if found:
            violations.append({"turn": i, "user": msg, "miku": turn["miku"], "hits": found})
        turns.append(turn)
    memory.close()
    return {"passed": not violations, "metrics": {"violations": violations}, "turns": turns}


def eval_memory(llm, device_id: str) -> dict:
    teacher = MemoryService(device_id=device_id)
    turns = []
    for i, msg in enumerate(sc.MEMORY_TEACH, 1):
        turn = run_turn(llm, teacher, msg, extract=True)
        print_turn(i, turn)
        print(f"       저장: {turn['stored_facts']}")
        turns.append(turn)
    teacher.close()

    memory = MemoryService(device_id=device_id)
    checks = []
    for i, case in enumerate(sc.MEMORY_RECALL, len(turns) + 1):
        turn = run_turn(llm, memory, case["ask"], extract=False)
        print_turn(i, turn)
        reply = turn["miku"]
        ok = all(e in reply for e in case.get("expect", []))
        if case.get("expect_any"):
            ok = ok and bool(hits(reply, case["expect_any"]))
        rejected = hits(reply, case.get("reject", []))
        ok = ok and not rejected
        checks.append({"ask": case["ask"], "miku": reply, "passed": ok, "rejected_hits": rejected})
        turns.append(turn)

    with memory._conn.cursor() as cur:
        cur.execute(
            "SELECT predicate, object, is_active FROM knowledge_facts WHERE user_id = %s ORDER BY created_at",
            (memory.user_id,),
        )
        facts = [{"predicate": p, "object": o, "active": a} for p, o, a in cur.fetchall()]
    memory.close()

    expected = sc.EXPECTED_ACTIVE_FACT
    active = [f for f in facts if f["active"]]
    fact_ok = any(expected["object_contains"] in f["object"] for f in active) and not any(
        expected["stale_object"] in f["object"] for f in active
    )
    transient = [f for f in facts if hits(f["object"], sc.TRANSIENT_OBJECTS)]
    metrics = {
        "recall_passed": sum(c["passed"] for c in checks),
        "recall_total": len(checks),
        "checks": checks,
        "stale_fact_replaced": fact_ok,
        "transient_facts_stored": transient,
        "facts": facts,
    }
    passed = all(c["passed"] for c in checks) and fact_ok and not transient
    return {"passed": passed, "metrics": metrics, "turns": turns}


SCENARIOS = {"long_chat": eval_long_chat, "pressure": eval_pressure, "memory": eval_memory}


def latency_summary(results: dict) -> dict:
    turns = [t for r in results.values() for t in r["turns"]]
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


def cleanup(run_prefix: str) -> None:
    probe = MemoryService(device_id=f"{run_prefix}-cleanup")
    with probe._db_lock, probe._conn.cursor() as cur:
        cur.execute("DELETE FROM users WHERE device_id LIKE %s", (run_prefix + "%",))
    probe._conn.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="")
    parser.add_argument("--only", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    parser.add_argument("--keep-data", action="store_true")
    args = parser.parse_args()

    llm = get_llamacpp_service()
    model = llm.gguf_path.name
    run_prefix = f"{EVAL_DEVICE_PREFIX}-{uuid.uuid4().hex[:8]}"
    results = {}
    try:
        for name in args.only:
            print(f"\n=== {name} ===")
            results[name] = SCENARIOS[name](llm, f"{run_prefix}-{name}")
    finally:
        if not args.keep_data:
            cleanup(run_prefix)
        llm.unload_model()
        get_embedding_service().unload()

    report = {
        "tag": args.tag,
        "model": model,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "latency": latency_summary(results),
        "scenarios": results,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = RESULTS_DIR / f"{stamp}_{args.tag or Path(model).stem}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print(f"\n=== 결과 ({model}) ===")
    for name, r in results.items():
        summary = {k: v for k, v in r["metrics"].items() if k not in ("checks", "facts", "max_pair")}
        print(f"{'PASS' if r['passed'] else 'FAIL'}  {name}: {json.dumps(summary, ensure_ascii=False)}")
    print(f"latency: {json.dumps(report['latency'])}")
    print(f"리포트: {out}")
    return 0 if all(r["passed"] for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
