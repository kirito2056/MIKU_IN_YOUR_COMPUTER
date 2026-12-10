from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List, Tuple

DATASETS_DIR = Path(__file__).resolve().parent / "datasets" / "miku_chat"

MOTIF_WHITELIST = {"마스터"}


def _responses(record: dict) -> List[str]:
    return [m["content"].strip() for m in record["messages"] if m["role"] == "assistant"]


def _user(record: dict) -> str:
    return next((m["content"].strip() for m in record["messages"] if m["role"] == "user"), "")


def cap_responses(records: List[dict], cap: int) -> Tuple[List[dict], int]:
    if cap < 0:
        raise ValueError("응답 상한은 0 이상이어야 함")
    seen_users = defaultdict(set)
    primary, secondary = [], []
    for index, record in enumerate(records):
        responses = Counter(_responses(record))
        user = _user(record)
        if any(user in seen_users[response] for response in responses):
            secondary.append((index, responses))
        else:
            primary.append((index, responses))
        for response in responses:
            seen_users[response].add(user)

    counts: Counter = Counter()
    selected = set()
    for index, responses in primary + secondary:
        if any(counts[response] + count > cap for response, count in responses.items()):
            continue
        counts.update(responses)
        selected.add(index)
    kept = [record for index, record in enumerate(records) if index in selected]
    return kept, len(records) - len(kept)


def cap_motifs(records: List[dict], motif_caps: Dict[str, int]) -> Tuple[List[dict], int]:
    if any(not motif.strip() for motif in motif_caps):
        raise ValueError("모티프 표현은 비어 있을 수 없음")
    if any(cap < 0 for cap in motif_caps.values()):
        raise ValueError("모티프 상한은 0 이상이어야 함")
    limited = {motif: cap for motif, cap in motif_caps.items() if motif not in MOTIF_WHITELIST}
    if not limited:
        return records, 0
    counts: Counter = Counter()
    kept: List[dict] = []
    for r in records:
        responses = _responses(r)
        matches = {motif: sum(motif in response for response in responses) for motif in limited}
        if any(counts[motif] + matches[motif] > cap for motif, cap in limited.items()):
            continue
        counts.update(matches)
        kept.append(r)
    return kept, len(records) - len(kept)


def parse_motif_caps(items: List[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for it in items or []:
        if ":" not in it:
            raise ValueError(f"--motif-cap 형식은 '표현:정수' 여야 함: {it}")
        k, v = it.rsplit(":", 1)
        k = k.strip()
        if not k:
            raise ValueError("모티프 표현은 비어 있을 수 없음")
        cap = int(v)
        if cap < 0:
            raise ValueError("모티프 상한은 0 이상이어야 함")
        out[k] = cap
    return out


def report(title: str, records: List[dict], top: int = 8) -> None:
    resp = Counter(response for r in records for response in _responses(r))
    print(f"  [{title}] 레코드 {len(records)} | 고유 응답 {len(resp)}")
    for a, c in resp.most_common(top):
        if c <= 1:
            break
        print(f"      {c:>3} | {a[:46]}")


def _write_updates(updates: Dict[Path, list | dict]) -> None:
    with TemporaryDirectory(prefix=".cap-repetition-", dir=DATASETS_DIR) as temp_dir:
        staged = []
        for i, (path, data) in enumerate(updates.items()):
            pending = Path(temp_dir) / f"{i}.new"
            backup = Path(temp_dir) / f"{i}.old"
            with pending.open("w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            if path.exists():
                shutil.copy2(path, backup)
                shutil.copymode(path, pending)
            staged.append((path, pending, backup))

        try:
            for path, pending, _ in staged:
                pending.replace(path)
        except BaseException:
            for path, pending, backup in reversed(staged):
                if not pending.exists():
                    if backup.exists():
                        backup.replace(path)
                    else:
                        path.unlink()
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description="반복 표현 상한 적용")
    parser.add_argument("--cap", type=int, default=8, help="동일 응답 최대 중복 수")
    parser.add_argument("--dry-run", action="store_true", dest="dry_run", help="쓰기 없이 분포만 출력")
    parser.add_argument("--only", type=str, default=None, help="특정 카테고리만(쉼표 구분)")
    parser.add_argument("--files", type=str, default="chat.json", help="대상 파일명(쉼표 구분)")
    parser.add_argument(
        "--motif-cap",
        action="append",
        default=[],
        help="'표현:정수' 형식, 반복 가능. 예: --motif-cap '구석:40'",
    )
    args = parser.parse_args()

    if args.cap < 0:
        parser.error("--cap은 0 이상이어야 합니다")
    try:
        motif_caps = parse_motif_caps(args.motif_cap)
    except ValueError as exc:
        parser.error(str(exc))
    target_files = list(dict.fromkeys(f.strip() for f in args.files.split(",")))

    categories = sorted(p.name for p in DATASETS_DIR.iterdir() if p.is_dir())
    if args.only:
        wanted = {c.strip() for c in args.only.split(",")}
        categories = [c for c in categories if c in wanted]

    grand_before = grand_after = grand_removed = 0
    summary = {}
    updates = {}

    for category in categories:
        cat_dir = DATASETS_DIR / category
        for fname in target_files:
            fpath = cat_dir / fname
            if not fpath.exists():
                continue
            with fpath.open(encoding="utf-8") as f:
                records = json.load(f)
            before = len(records)

            print(f"\n=== {category}/{fname} ===")
            report("before", records)

            capped, r1 = cap_responses(records, args.cap)
            capped, r2 = cap_motifs(capped, motif_caps)
            removed = r1 + r2
            after = len(capped)

            report("after", capped)
            print(f"  -> {before} → {after} (응답중복 {r1} + 모티프 {r2} = {removed} 제거)")

            grand_before += before
            grand_after += after
            grand_removed += removed
            summary[category, fname] = after

            if removed and not args.dry_run:
                updates[fpath] = capped

    print(f"\n총합: {grand_before} → {grand_after} ({grand_removed} 제거){' [dry-run]' if args.dry_run else ''}")

    if not args.dry_run and summary:
        manifest_file = DATASETS_DIR / "_manifest.json"
        manifest = {}
        if manifest_file.exists():
            with manifest_file.open(encoding="utf-8") as f:
                manifest = json.load(f)
        additions = manifest.get("v6_additions", {})
        for (category, fname), count in summary.items():
            shard = f"{category}/{fname}"
            if shard in additions:
                additions[shard] = count
            else:
                section = "folders" if fname == "chat.json" else Path(fname).stem
                manifest.setdefault(section, {})[category] = count
        updates[manifest_file] = manifest
        _write_updates(updates)
        print("_manifest.json 갱신 완료.")


if __name__ == "__main__":
    main()
