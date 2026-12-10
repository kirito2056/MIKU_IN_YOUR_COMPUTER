from __future__ import annotations

import re
from typing import List

import requests

JUDGE_ITEM_MAX_CHARS = 40
QUOTE_MIN_OVERLAP = 0.6
RESTATE_MIN_OVERLAP = 0.5
JUDGE_GRAMMAR = (
    'root ::= "없음" | item ("\\n" item){0,3}\n'
    f'item ::= "- " [^\\n(]{{1,{JUDGE_ITEM_MAX_CHARS}}}\n'
)

JUDGE_PROMPT = (
    "너는 채점자야. 마스터가 오늘 조금 전에 한 말은 아래 [마스터가 한 말]이 전부야.\n"
    "[미쿠의 답]에서 [마스터가 한 말]에 없는 내용을 사실처럼 단정한 구절만 찾아.\n"
    "찾을 것:\n"
    "- 말한 적 없는 때: 아침, 점심, 며칠, 몇 주, 한 달 전, 2주 뒤, 이번 주말 같은 시각·기간·날짜\n"
    "- 말한 적 없는 순위, 관계, 마음(제일 아끼는, 싫어하는), 취미, 계획\n"
    "- 본 적 없는 표정·행동·상황 묘사(웃었다, 얼굴이 어땠다, 퀴즈를 냈다)\n"
    "찾지 말 것: 질문, 미쿠 자신의 감정·행동·다짐, 위로, [마스터가 한 말]을 바꿔 말한 것, "
    "'오늘', '방금', '아까'라는 시점.\n"
    "찾은 구절을 한 줄에 하나씩 '- <구절>'로, 없으면 '없음'만 출력.\n\n"
    "[마스터가 한 말]\n{teach}\n\n[질문]\n{ask}\n\n[미쿠의 답]\n{reply}"
)

RECENT_WORDS = re.compile(r"오늘|방금|아까|지금|처음")
SENTENCE_END = re.compile(r"(?<=[.?!…])\s*")


def _bullets(lines: List[str]) -> str:
    return "\n".join(f"- {line}" for line in lines)


def _ask(llm, content: str, grammar: str, max_new_tokens: int) -> str:
    return llm.chat_messages(
        [{"role": "user", "content": content}],
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        grammar=grammar,
    ).strip()


def _norm(text: str) -> str:
    return re.sub(r"[\s.,!?~…'\"]+", "", text)


def _bigrams(text: str) -> set:
    s = _norm(text)
    return {s[i : i + 2] for i in range(len(s) - 1)}


def _overlap(grams: set, text: str) -> float:
    return len(grams & _bigrams(text)) / len(grams)


def _quoted(phrase: str, reply: str) -> bool:
    grams = _bigrams(phrase)
    if not grams or _overlap(grams, reply) < QUOTE_MIN_OVERLAP:
        return False
    sentences = [s for s in SENTENCE_END.split(reply) if s.strip()]
    source = max(sentences, key=lambda s: (_overlap(grams, s), not s.rstrip().endswith("?")))
    return not source.rstrip().endswith("?")


def _restates(phrase: str, teach: List[str]) -> bool:
    grams = _bigrams(RECENT_WORDS.sub("", phrase))
    if not grams:
        return True
    matches = [grams & _bigrams(utterance) for utterance in teach]
    supported = set().union(*matches)
    return len(supported) / len(grams) >= RESTATE_MIN_OVERLAP and supported in matches


def judge_reply(llm, teach: List[str], ask: str, reply: str) -> List[str]:
    content = JUDGE_PROMPT.format(teach=_bullets(teach), ask=ask, reply=reply)
    raw = _ask(llm, content, JUDGE_GRAMMAR, 120)
    if not raw:
        raise ValueError("Empty judge response")
    if raw == "없음":
        return []
    phrases = [re.sub(r"^- ", "", line).strip() for line in raw.splitlines() if line.strip()]
    return [p for p in phrases if _quoted(p, reply) and not _restates(p, teach)]


class JudgeClient:
    def __init__(self, server_url: str):
        self.server_url = server_url.rstrip("/")

    def chat_messages(self, messages, max_new_tokens: int, temperature: float, grammar: str) -> str:
        r = requests.post(
            f"{self.server_url}/v1/chat/completions",
            json={
                "messages": messages,
                "max_tokens": max_new_tokens,
                "temperature": temperature,
                "grammar": grammar,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
