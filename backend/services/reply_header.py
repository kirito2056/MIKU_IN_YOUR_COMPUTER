from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

ACTIONS: Dict[str, str] = {
    "없음": "특별한 동작 없이 말만 함",
    "끄덕": "고개를 끄덕임",
    "갸웃": "고개를 갸웃함",
    "시선피하기": "부끄럽거나 민망해서 시선을 피함",
    "고개숙임": "풀이 죽거나 미안해서 고개를 숙임",
    "손흔들기": "인사하며 손을 흔듦",
    "박수": "신나서 박수를 침",
    "주먹": "응원하거나 의욕에 차서 주먹을 쥠",
    "윙크": "장난스럽게 윙크함",
    "빙글": "너무 신나서 제자리에서 빙글 돎",
    "팔벌리기": "반기거나 안아 주려고 두 팔을 벌림",
    "구석으로": "삐지거나 숨고 싶어서 화면 구석으로 감",
}

EMOTIONS: Dict[str, str] = {
    "평소": "담담함",
    "기쁨": "기쁘고 신남",
    "다정": "다정하게 위로함",
    "시무룩": "서운하거나 슬픔",
    "화남": "삐지거나 화남",
    "놀람": "깜짝 놀람",
    "수줍음": "부끄러움",
}

NO_ACTION = "없음"
CALM_EMOTION = "평소"
TAG_PREFIX = "[행동="

TAG_RE = re.compile(r"\[행동=(?P<action>\S+) 감정=(?P<emotion>\S+)\]")


@dataclass(frozen=True)
class ReplyTag:
    action: str
    emotion: str


def parse_tag(text: str) -> Optional[ReplyTag]:
    text = (text or "").strip()
    if not text.startswith(TAG_PREFIX):
        text = TAG_PREFIX + text
    m = TAG_RE.search(text)
    if m is None or m["action"] not in ACTIONS or m["emotion"] not in EMOTIONS:
        return None
    return ReplyTag(m["action"], m["emotion"])


def _alternatives(names: List[str]) -> str:
    return " | ".join(f'"{n}"' for n in names)


TAG_GRAMMAR = (
    'root ::= action " 감정=" emotion "]"\n'
    f"action ::= {_alternatives(list(ACTIONS))}\n"
    f"emotion ::= {_alternatives(list(EMOTIONS))}\n"
)

TAG_PROMPT = (
    "미쿠(마스터의 데스크톱에 사는 AI 친구)의 대사를 읽고, 그 대사를 말하는 순간 미쿠의 몸동작과 감정을 고른다.\n"
    "입력 JSON에서 `미쿠` 값이 태깅할 대사다.\n"
    "- 대사에서 분명히 드러날 때만 동작을 고르고, 애매하면 `없음`. 대부분의 대사는 `없음`이다.\n"
    "- 감정도 뚜렷하지 않으면 `평소`.\n"
    "동작: " + ", ".join(f"{k}({v})" for k, v in ACTIONS.items()) + "\n"
    "감정: " + ", ".join(f"{k}({v})" for k, v in EMOTIONS.items()) + "\n"
    "출력은 `[행동=<동작> 감정=<감정>]` 한 줄."
)


def tag_messages(user_message: str, reply: str, situation: str = "") -> List[Dict[str, str]]:
    dialogue = {}
    if user_message.strip():
        dialogue["마스터"] = user_message.strip()
    elif situation.strip():
        dialogue["상황"] = situation.strip()
    dialogue["미쿠"] = reply
    return [
        {"role": "system", "content": TAG_PROMPT},
        {"role": "user", "content": json.dumps(dialogue, ensure_ascii=False)},
    ]
