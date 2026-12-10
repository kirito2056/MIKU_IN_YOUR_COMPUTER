import argparse
import re
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from evals import scenarios
from finetuning.model_utils import load_chat_records, resolve_backend_path

DATASETS_DIR = Path(__file__).resolve().parent / "datasets" / "miku_chat"
MIN_SUBSTRING_LEN = 8

ENTITY_PATTERNS = {
    "모카": r"모카",
    "클라이밍": r"클라이밍",
    "삿포로": r"삿포로",
    "후쿠오카": r"후쿠오카",
    "라멘": r"라멘",
    "혈액형": r"혈액형",
    "분기 발표": r"분기\s*발표",
    "지은(이름)": r"지은이|:\s*지은|이름\S*\s*지은",
    "캠핑 다녀옴": r"캠핑\S*\s*(다녀|갔다)",
}

CO_OCCURRENCE = [
    ("초밥", "떡볶이"),
    ("발표", "팀장"),
    ("팀장", "전날 밤"),
    ("고양이", "이름"),
]

MEMORY_BLOCK_TERMS = [
    "고양이", "여동생", "초밥", "떡볶이", "라멘", "클라이밍", "삿포로", "후쿠오카",
    "발표", "팀장", "캠핑", "혈액형", "도시락", "편의점",
]
MEMORY_BLOCK_MARKER = "[미쿠가 기억하고 있는 것]"


def normalize(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text).lower()


def eval_prompts() -> list:
    prompts = []
    for name in ("LONG_CHAT", "PRESSURE", "MEMORY_TEACH", "EPISODE_TEACH"):
        prompts.extend(getattr(scenarios, name))
    for name in ("MEMORY_RECALL", "EPISODE_RECALL"):
        prompts.extend(item["ask"] for item in getattr(scenarios, name))
    return prompts


def training_records(dataset_path: str | Path | None = None) -> list:
    path = DATASETS_DIR if dataset_path is None else resolve_backend_path(str(dataset_path))
    sources = []
    records = load_chat_records(path, sources)
    if not records:
        raise ValueError(f"학습할 대화 레코드가 없습니다: {path}")
    return [(source, record["messages"]) for source, record in zip(sources, records)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="학습 데이터와 회귀 평가 시나리오 겹침 점검")
    parser.add_argument("--dataset_path", default=str(DATASETS_DIR), help="학습에 사용할 JSON 파일 또는 디렉터리 (backend 기준)")
    args = parser.parse_args(argv)
    prompts = eval_prompts()
    try:
        records = training_records(args.dataset_path)
    except (OSError, ValueError) as exc:
        print(f"데이터셋 검사 실패: {exc}")
        return 1
    problems = []

    norm_prompts = {normalize(p): p for p in prompts}
    substring_prompts = [(p, normalize(p)) for p in prompts if len(p) >= MIN_SUBSTRING_LEN]
    for where, messages in records:
        joined = "\n".join(m["content"] for m in messages)
        normalized_messages = [normalize(m["content"]) for m in messages]
        for m, content in zip(messages, normalized_messages):
            hit = norm_prompts.get(content)
            if hit:
                problems.append(f"[exact] {where} {m['role']}: {hit!r}")
        for p, normalized_prompt in substring_prompts:
            if normalized_prompt and any(
                normalized_prompt in content and content != normalized_prompt for content in normalized_messages
            ):
                problems.append(f"[substring] {where}: {p!r}")
        for label, pattern in ENTITY_PATTERNS.items():
            if re.search(pattern, joined):
                problems.append(f"[entity] {where}: {label}")
        for a, b in CO_OCCURRENCE:
            if a in joined and b in joined:
                problems.append(f"[co-occurrence] {where}: {a}+{b}")
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        if MEMORY_BLOCK_MARKER in system:
            memory_block = system.split(MEMORY_BLOCK_MARKER, 1)[1]
            for term in MEMORY_BLOCK_TERMS:
                if term in memory_block:
                    problems.append(f"[memory-block] {where}: {term}")

    print(f"eval prompts: {len(prompts)}, training records: {len(records)}")
    for line in problems:
        print(line)
    print(f"overlap: {len(problems)}")
    return 1 if problems else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
