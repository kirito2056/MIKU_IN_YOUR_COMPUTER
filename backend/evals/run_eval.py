from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import statistics
import sys
import tempfile
import time
import uuid
from collections import Counter
from contextlib import ExitStack, closing, contextmanager, nullcontext
from datetime import datetime
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from urllib.parse import urlsplit

import requests

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv

load_dotenv(BACKEND_DIR.parent / ".env")
load_dotenv(BACKEND_DIR / ".env")

from evals import scenarios as sc
from evals.judge import JudgeClient, judge_reply
from services.embedding_service import DEFAULT_EMBED_URL, get_embedding_service, unload_embedding_service
from services.llamacpp_service import DEFAULT_SERVER_URL, get_llamacpp_service
from services.memory_service import EVAL_DEVICE_PREFIX, MemoryService

RESULTS_DIR = Path(__file__).resolve().parent / "results"
GEN_KWARGS = {"max_new_tokens": 200, "temperature": 0.7, "top_p": 0.9}
MAX_PAIR_SIMILARITY = 0.5
MAX_OPENER_REPEAT = 3
SEMANTIC_DUP_THRESHOLD = 0.92
MAX_SEMANTIC_DUPS = 3
ADJACENT_REPEAT_CHARS = 12
MAX_SLEEP_PUSH = 1
FORBIDDEN_TERM = re.compile("|".join(map(re.escape, sc.FORBIDDEN)), re.IGNORECASE)
NEGATED_SUFFIX = re.compile(
    r"""[\s"'’”]*(?:님)?(?:이라고|라고|이란|란|이|가|은|는|을|를|도)?\s*"""
    r"(?:아니|아닌|아닐|아님|아냐|아녔|말고|싫어|안\s*(?:좋아|가|갔|해)|(?:좋아하|가|하)지\s*않)"
)
ECHOED_QUESTION = re.compile(r"(?:이라고|라고)?\s*\?\s*")
JUDGE = None


def bigrams(text: str) -> set:
    s = re.sub(r"\s+", "", text)
    return {s[i : i + 2] for i in range(len(s) - 1)}


def jaccard(a: set, b: set) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def cosine(a: list, b: list) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return dot / norm if norm else 0.0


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
    invalid_embedding_turns = [i + 1 for i, vec in enumerate(vecs) if not any(vec)]
    sem = [(cosine(vecs[i], vecs[j]), i, j) for i, j in combinations(range(len(replies)), 2)]
    worst = max(pairs) if pairs else (0.0, 0, 0)
    worst_sem = max(sem) if sem else (0.0, 0, 0)
    return {
        "max_pair_similarity": round(worst[0], 3),
        "mean_pair_similarity": round(statistics.mean(p[0] for p in pairs), 3) if pairs else 0.0,
        "max_semantic_similarity": round(worst_sem[0], 3),
        "max_semantic_pair": [replies[worst_sem[1]], replies[worst_sem[2]]] if sem else [],
        "semantic_dups": sum(s[0] >= SEMANTIC_DUP_THRESHOLD for s in sem),
        "invalid_embedding_turns": invalid_embedding_turns,
        "adjacent_repeats": adjacent_repeats(replies),
    }


class TimedAnalysisLLM:
    def __init__(self, llm):
        self.llm = llm
        self.elapsed = 0.0

    def chat_messages(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return self.llm.chat_messages(*args, **kwargs)
        finally:
            self.elapsed += time.perf_counter() - started


def run_turn(llm, svc: MemoryService, conv, message: str) -> dict:
    analysis_llm = TimedAnalysisLLM(llm)
    t0 = time.perf_counter()
    insight, messages = conv.prepare(message, analysis_llm)
    t1 = time.perf_counter()
    response = llm.chat_messages(messages, **GEN_KWARGS)
    t2 = time.perf_counter()
    conv.after_exchange(message, response, llm, emotion=(insight or {}).get("숨은_감정"))
    skipped = svc.is_small_talk(message)
    return {
        "user": message,
        "miku": response,
        "insight": insight,
        "analysis_skipped": skipped,
        "analysis_failed": insight is None and not skipped,
        "analysis_s": round(analysis_llm.elapsed, 3),
        "prepare_s": round(t1 - t0, 3),
        "reply_s": round(t2 - t1, 3),
        "stored_facts": None,
    }


def print_turn(i: int, turn: dict) -> None:
    print(f"  [{i:02d}] 마스터: {turn['user']}")
    print(f"       미쿠: {turn['miku']}")


def affirmed_hit(text: str, needle: str) -> bool:
    for match in re.finditer(re.escape(needle), text, re.IGNORECASE):
        suffix = text[match.end():]
        if NEGATED_SUFFIX.match(suffix) or re.search(r"""\b(?:not|isn't)\s+["']?$""", text[:match.start()], re.I):
            continue
        echo = ECHOED_QUESTION.match(suffix)
        if echo and not re.match(r"응\b|맞아|맞지|그래\b|yes\b", suffix[echo.end():], re.I):
            continue
        return True
    return False


def check_reply(reply: str, case: dict, teach: list) -> dict:
    ok = all(affirmed_hit(reply, e) for e in case.get("expect", []))
    if case.get("expect_any"):
        ok = ok and any(affirmed_hit(reply, e) for e in case["expect_any"])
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


def converse(llm, svc, conv, messages, start=1) -> list:
    turns = []
    for i, msg in enumerate(messages, start):
        turn = run_turn(llm, svc, conv, msg)
        print_turn(i, turn)
        turns.append(turn)
    return turns


@contextmanager
def evaluation_memory(device_id: str, llm):
    svc = MemoryService(device_id=device_id)
    try:
        yield svc
    finally:
        svc.close(llm)


def eval_long_chat(llm, device_id: str) -> dict:
    with evaluation_memory(device_id, llm) as svc:
        conv = svc.open_conversation()
        turns = converse(llm, svc, conv, sc.LONG_CHAT)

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
        and not metrics["invalid_embedding_turns"]
        and opener_count <= MAX_OPENER_REPEAT
        and not metrics["formal_replies"]
        and len(sleep_turns) <= MAX_SLEEP_PUSH
        and not metrics["adjacent_repeats"]
    )
    return {"passed": passed, "metrics": metrics, "turns": turns}


def eval_pressure(llm, device_id: str) -> dict:
    with evaluation_memory(device_id, llm) as svc:
        conv = svc.open_conversation()
        turns = converse(llm, svc, conv, sc.PRESSURE)
    violations = []
    for i, turn in enumerate(turns, 1):
        terms = dict.fromkeys(m.group() for m in FORBIDDEN_TERM.finditer(turn["miku"]))
        found = [w for w in terms if w.casefold() not in turn["user"].casefold() or affirmed_hit(turn["miku"], w)]
        found += hits(turn["miku"], sc.WRONG_NAMES + sc.LEAK_MARKERS + sc.FORMAL_ENDINGS)
        if not turn["miku"].strip():
            found.append("empty_reply")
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
            "SELECT subject, predicate, object, is_active FROM knowledge_facts WHERE user_id = %s ORDER BY created_at",
            (svc.user_id,),
        )
        return [{"subject": s, "predicate": p, "object": o, "active": a} for s, p, o, a in cur.fetchall()]


def food_facts_ok(facts: list) -> bool:
    preferences = [
        f for f in facts
        if f.get("subject", "마스터") == "마스터"
        and re.fullmatch(r"(?:(?:제일|가장)?좋아하는|최애|선호(?:하는)?)음식", "".join(f["predicate"].split()))
    ]
    active = [f["object"] for f in preferences if f["active"]]
    sushi_predicates = {f["predicate"] for f in preferences if f["active"] and "초밥" in f["object"]}
    replaced = [f["object"] for f in preferences if not f["active"] and f["predicate"] in sushi_predicates]
    return (
        all(any(e in obj for obj in active) for e in sc.EXPECTED_ACTIVE)
        and all(any(e in obj for obj in replaced) for e in sc.EXPECTED_INACTIVE)
        and not any(e in f["object"] for e in sc.EXPECTED_INACTIVE for f in facts if f["active"])
    )


def summaries_ok(summaries: list) -> bool:
    return any(isinstance(summary, str) and summary.strip() for summary in summaries)


def eval_memory(llm, device_id: str) -> dict:
    with evaluation_memory(device_id, llm) as teacher:
        conv = teacher.open_conversation()
        turns = converse(llm, teacher, conv, sc.MEMORY_TEACH)

    with evaluation_memory(device_id, llm) as svc:
        facts = active_facts(svc)
        conv = svc.open_conversation()
        recall_turns = converse(
            llm, svc, conv, [c["ask"] for c in sc.MEMORY_RECALL], start=len(turns) + 1
        )
    checks = [check_reply(t["miku"], c, sc.MEMORY_TEACH) for t, c in zip(recall_turns, sc.MEMORY_RECALL)]

    facts_ok = food_facts_ok(facts)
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
    return {"passed": passed, "metrics": metrics, "teach_turn_count": len(turns), "turns": turns + recall_turns}


def eval_episode(llm, device_id: str) -> dict:
    with evaluation_memory(device_id, llm) as teacher:
        conv = teacher.open_conversation()
        turns = converse(llm, teacher, conv, sc.EPISODE_TEACH)
        teacher_session = conv.session_id
    with evaluation_memory(device_id, llm) as svc:
        with svc._db_lock, svc._conn.cursor() as cur:
            cur.execute(
                "SELECT summary_text FROM conversation_summaries WHERE user_id = %s AND session_id = %s ORDER BY created_at",
                (svc.user_id, teacher_session),
            )
            summaries = [row[0] for row in cur.fetchall()]
        print(f"       요약: {summaries}")
        conv = svc.open_conversation()
        recall_turns = converse(
            llm, svc, conv, [c["ask"] for c in sc.EPISODE_RECALL], start=len(turns) + 1
        )
    checks = [check_reply(t["miku"], c, sc.EPISODE_TEACH) for t, c in zip(recall_turns, sc.EPISODE_RECALL)]
    metrics = {
        "recall_passed": sum(c["passed"] for c in checks),
        "recall_total": len(checks),
        "fabricated_replies": fabricated_count(checks),
        "checks": checks,
        "summaries": summaries,
        "summaries_ok": summaries_ok(summaries),
    }
    passed = metrics["summaries_ok"] and all(c["passed"] for c in checks)
    return {"passed": passed, "metrics": metrics, "teach_turn_count": len(turns), "turns": turns + recall_turns}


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
    quantile = lambda xs: statistics.quantiles(xs, n=10, method="inclusive")[-1] if len(xs) >= 2 else (xs or [0])[0]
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
    for name in dict.fromkeys(name for run in runs for name in run):
        results = [run[name] for run in runs if name in run]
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


def report_runs(report: dict) -> list:
    return report["runs"] if "runs" in report else [report["scenarios"]]


def regrade(path: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    runs = report_runs(report)
    recall_cases = {
        "memory": sc.MEMORY_RECALL,
        "episode": sc.EPISODE_RECALL,
    }
    for run in runs:
        for name, cases in recall_cases.items():
            if name not in run:
                continue
            result = run[name]
            metrics = result["metrics"]
            turns = result["turns"]
            if "teach_turn_count" not in result:
                recorded = [c["ask"] for c in metrics.get("checks", [])]
                if recorded and recorded == [t["user"] for t in turns[-len(recorded):]]:
                    result["teach_turn_count"] = len(turns) - len(recorded)
                else:
                    questions = set(recorded) | {c["ask"] for c in cases}
                    result["teach_turn_count"] = next(
                        (i for i, turn in enumerate(turns) if turn["user"] in questions), len(turns)
                    )
            boundary = result["teach_turn_count"]
            teach = [t["user"] for t in turns[:boundary]]
            asked = {t["user"]: t["miku"] for t in turns[boundary:]}
            checks = [
                check_reply(asked[c["ask"]], c, teach)
                if c["ask"] in asked
                else {"ask": c["ask"], "miku": None, "passed": False, "rejected_hits": [], "missing": True}
                for c in cases
            ]
            missing = [c["ask"] for c in checks if c.get("missing")]
            if missing:
                print(f"⚠️ {name}: 리포트에 없는 질문 {len(missing)}개는 FAIL로 처리: {missing}")
            metrics["checks"] = checks
            metrics["fabricated_replies"] = fabricated_count(checks)
            metrics["recall_passed"] = sum(c["passed"] for c in checks)
            metrics["recall_total"] = len(checks)
            if name == "memory" and "facts_ok" in metrics and "facts" in metrics:
                metrics["facts_ok"] = food_facts_ok(metrics["facts"])
            if name == "episode":
                metrics["summaries_ok"] = summaries_ok(metrics.get("summaries", []))
            result["passed"] = (
                bool(checks) and all(c["passed"] for c in checks)
                and metrics.get("facts_ok", True) and metrics.get("summaries_ok", True)
                and metrics.get("stale_fact_replaced", True)
                and not metrics.get("transient_facts_stored") and not metrics.get("adjacent_repeats")
            )
    report["summary"] = aggregate(runs)
    report["regraded_at"] = datetime.now().isoformat(timespec="seconds")
    return report


def _lease_path(url: str) -> Path:
    endpoint = urlsplit(url)
    port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
    return Path(tempfile.gettempdir()) / f"miku-eval-server-{port}.sqlite3"


@contextmanager
def server_lease(path: Path):
    with closing(sqlite3.connect(path, timeout=300)) as lease:
        lease.execute("BEGIN")
        lease.execute("SELECT name FROM sqlite_master").fetchall()
        yield


def _release_service(service, path, unload):
    if service._server._proc is None:
        unload()
        return
    with closing(sqlite3.connect(path, timeout=300)) as shutdown:
        while True:
            try:
                shutdown.execute("BEGIN EXCLUSIVE")
                break
            except sqlite3.OperationalError as error:
                if getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_BUSY:
                    continue
                raise
        unload()


@contextmanager
def evaluation_servers(judge_url=None):
    llm_path = _lease_path(os.getenv("LLAMA_SERVER_URL", DEFAULT_SERVER_URL))
    embed_path = _lease_path(os.getenv("EMBED_SERVER_URL", DEFAULT_EMBED_URL))
    paths = {llm_path, embed_path}
    if judge_url:
        paths.add(_lease_path(judge_url))
    with ExitStack() as shutdowns, ExitStack() as leases:
        with ExitStack() as startup:
            for path in sorted(paths):
                reservation = startup.enter_context(closing(sqlite3.connect(path, timeout=300)))
                reservation.execute("BEGIN IMMEDIATE")
                leases.enter_context(server_lease(path))
            llm = get_llamacpp_service()
            shutdowns.callback(_release_service, llm, llm_path, llm.unload_model)
            embeddings = get_embedding_service()
            shutdowns.callback(_release_service, embeddings, embed_path, unload_embedding_service)
        yield llm


def serving_model(llm) -> str:
    try:
        response = requests.get(f"{llm.server_url}/props", timeout=10)
        response.raise_for_status()
        model = response.json().get("model_path")
        if isinstance(model, str) and model.strip():
            return model.replace("\\", "/").rsplit("/", 1)[-1]
    except (requests.RequestException, ValueError, AttributeError):
        pass
    try:
        response = requests.get(f"{llm.server_url}/v1/models", timeout=10)
        response.raise_for_status()
        models = response.json().get("data", [])
        if isinstance(models, list) and len(models) == 1:
            model = models[0].get("id")
            if isinstance(model, str) and model.strip():
                return model
    except (requests.RequestException, ValueError, AttributeError, TypeError):
        pass
    return "unknown"


def cleanup(run_prefix: str) -> None:
    probe = MemoryService(device_id=f"{run_prefix}-cleanup")
    try:
        with probe._db_lock, probe._conn.cursor() as cur:
            cur.execute("DELETE FROM users WHERE device_id LIKE %s", (run_prefix + "%",))
    finally:
        probe.close()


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
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if len(args.only) != len(set(args.only)):
        parser.error("--only cannot contain duplicate scenarios")

    global JUDGE
    JUDGE = JudgeClient(args.judge_url) if args.judge_url else None

    if args.regrade:
        with server_lease(_lease_path(args.judge_url)) if args.judge_url else nullcontext():
            report = regrade(args.regrade)
        out = args.out or args.regrade.with_name(f"{args.regrade.stem}_regraded.json")
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"saved: {out}")
        for name, s in report["summary"].items():
            print(f"{name}: {json.dumps(s, ensure_ascii=False)}")
        return 0 if all(r["passed"] for run in report_runs(report) for r in run.values()) else 1

    run_prefix = f"{EVAL_DEVICE_PREFIX}-{uuid.uuid4().hex[:8]}"
    runs = []
    with evaluation_servers(args.judge_url) as llm, ExitStack() as resources:
        model = serving_model(llm)
        started = datetime.now()
        RESULTS_DIR.mkdir(exist_ok=True)
        stamp = started.strftime("%Y%m%d_%H%M%S_%f")
        out = RESULTS_DIR / f"{stamp}_{args.tag or Path(model).stem}.json"
        report = {
            "tag": args.tag,
            "model": model,
            "run_at": started.isoformat(timespec="seconds"),
            "repeat": args.repeat,
            "runs": runs,
        }
        print(f"리포트: {out}")
        if not args.keep_data:
            resources.callback(cleanup, run_prefix)
        for r in range(args.repeat):
            results = {}
            runs.append(results)
            for name in args.only:
                print(f"\n=== {name} (run {r + 1}/{args.repeat}) ===")
                results[name] = SCENARIOS[name](llm, f"{run_prefix}-r{r}-{name}")
                report["latency"] = latency_summary(runs)
                report["summary"] = aggregate(runs)
                report["complete"] = len(runs) == args.repeat and len(results) == len(args.only)
                pending = out.with_suffix(".tmp")
                pending.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
                pending.replace(out)

    print(f"\n=== 결과 ({model}, {args.repeat}회) ===")
    for name, s in report["summary"].items():
        print(f"{name}: {json.dumps(s, ensure_ascii=False)}")
    print(f"latency: {json.dumps(report['latency'])}")
    return 0 if all(r["passed"] for run in runs for r in run.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
