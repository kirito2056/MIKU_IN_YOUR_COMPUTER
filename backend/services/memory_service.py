from __future__ import annotations

import json
import os
import re
import threading
from collections import deque
from datetime import date, datetime
from typing import Dict, List, Optional

import psycopg2

from services.embedding_service import get_embedding_service

DEFAULT_DATABASE_URL = "postgresql://miku:miku@localhost:5433/miku"

MIKU_SYSTEM_PROMPT = (
    "너의 이름은 미쿠야. 너는 나를 '마스터'라고 부르며, "
    "때로는 츤데레 같지만 사실은 나를 아주 많이 좋아해. "
    "대답은 한국어로 짧고 귀엽게 해줘."
)
HONESTY_LINE = "아래 기억에 없는 사실은 아는 척하지 말고 솔직하게 모른다고 해."
WEEKDAYS = "월화수목금토일"

ANALYZE_FIELD_MAX_CHARS = 60
ANALYZE_SCHEMA = {
    "type": "object",
    "properties": {
        key: {"type": "string", "maxLength": ANALYZE_FIELD_MAX_CHARS}
        for key in ("숨은_감정", "미쿠가_해야_할_것", "피해야_할_것")
    },
    "required": ["숨은_감정", "미쿠가_해야_할_것", "피해야_할_것"],
    "additionalProperties": False,
}

ANALYZE_PROMPT = (
    "다음 대화의 마지막 마스터 발화를 분석해. "
    "말 뒤에 숨은 감정과, 미쿠(AI 친구)가 어떻게 반응해야 좋을지 판단해. "
    "각 항목은 한 문장으로 짧게.\n\n"
    "{memory}\n대화:\n{dialogue}"
)

SMALL_TALK = {
    "안녕", "하이", "ㅎㅇ", "응", "웅", "어", "엉", "ㅇㅇ", "ㅇㅋ", "오케이", "넹", "네", "예",
    "좋아", "고마워", "땡큐", "굿모닝", "굿나잇", "잘자", "잘 자", "다녀올게", "다녀왔어",
}
SMALL_TALK_TRAILING = re.compile(r"[\s~!?ㅋㅎㅠㅜ^]+$")

FACT_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "subject": {"type": "string"},
            "predicate": {"type": "string"},
            "object": {"type": "string"},
        },
        "required": ["subject", "predicate", "object"],
        "additionalProperties": False,
    },
}

FACT_EXTRACT_PROMPT = (
    "다음 마스터의 발화에서 마스터에 대한 새로운 지속적 사실(취향, 소유물, 관계, 신상, 습관)과 "
    "앞으로의 계획(여행, 이사, 시험, 약속처럼 나중에 일어날 일)을 추출해.\n"
    "계획은 내일 이후의 일만. predicate를 '<무엇> 계획'(예: 여행 계획, 이사 계획)으로, object에 마스터가 말한 시기를 그대로 포함해.\n"
    "마스터가 직접 말한 내용만 사실로 인정. 일시적 감정·오늘 하루 안에 끝나는 일·추측은 제외.\n"
    "취향은 '좋아해/싫어해/최애/제일' 같은 표현으로 직접 말했을 때만 인정. 한 번 먹은 것·먹을 것·땡기는 것은 취향이 아님.\n"
    "제외 예: '오늘 저녁은 도시락 먹을래', '점심에 김치찌개 먹었어', '오늘은 치킨 땡긴다', '오늘 좀 피곤해', '이따 산책 갈 거야'\n"
    'JSON 배열만 출력해. 형식: [{{"subject":"마스터","predicate":"좋아하는 계절","object":"가을"}}]\n'
    "추출할 사실이 없으면 [] 만 출력.\n"
    "{known}\n"
    "마스터: {user}"
)
KNOWN_PREDICATES_LINE = (
    "이미 저장된 항목명: {names}\n"
    "뜻이 같은 항목이면 새 이름을 만들지 말고 위 이름을 글자 그대로 써. "
    "뜻이 다르면(좋아하는↔싫어하는, 여동생↔남동생처럼) 새 이름을 써.\n"
)
KNOWN_PREDICATES_LIMIT = 40
EVAL_DEVICE_PREFIX = "eval"


class MemoryServiceError(Exception):
    pass


class MemoryService:
    def __init__(
        self,
        database_url: Optional[str] = None,
        l1_max_turns: int = 10,
        fact_top_k: int = 6,
        min_similarity: float = 0.25,
        device_id: Optional[str] = None,
    ):
        self.database_url = database_url or os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)
        self.l1_max_turns = l1_max_turns
        self.fact_top_k = fact_top_k
        self.min_similarity = min_similarity
        self.device_id = device_id
        self._l1: deque = deque(maxlen=l1_max_turns * 2)
        self._db_lock = threading.Lock()

        self._conn = psycopg2.connect(self.database_url, connect_timeout=5)
        self._conn.autocommit = True
        self._embedder = get_embedding_service()
        self.user_id = self._ensure_user()
        self.session_id = self._start_session()

    def _ensure_user(self) -> str:
        with self._db_lock, self._conn.cursor() as cur:
            if self.device_id is not None:
                cur.execute("SELECT id FROM users WHERE device_id = %s", (self.device_id,))
            else:
                cur.execute(
                    "SELECT id FROM users WHERE device_id IS NULL OR device_id NOT LIKE %s "
                    "ORDER BY created_at LIMIT 1",
                    (EVAL_DEVICE_PREFIX + "%",),
                )
            row = cur.fetchone()
            if row:
                return str(row[0])
            cur.execute(
                "INSERT INTO users (display_name, device_id) VALUES ('Master', %s) RETURNING id",
                (self.device_id or "local",),
            )
            return str(cur.fetchone()[0])

    def _start_session(self) -> str:
        with self._db_lock, self._conn.cursor() as cur:
            cur.execute(
                "INSERT INTO chat_sessions (user_id) VALUES (%s) RETURNING id",
                (self.user_id,),
            )
            return str(cur.fetchone()[0])

    @staticmethod
    def _is_recall_question(message: str) -> bool:
        # 자기 관련(내/나/우리) + 회상 표현이 함께 있을 때만 강한 '기억 없음' 마커를 쓴다
        # ('안녕?' 같은 인사가 물음표만으로 걸리면 안 됨)
        recall = ("알아", "기억", "뭐였", "뭐지", "뭐라고", "했지", "였지", "언제", "누구")
        self_ref = ("내", "나", "우리")
        return any(r in message for r in recall) and any(s in message for s in self_ref)

    @staticmethod
    def is_small_talk(message: str) -> bool:
        if "…" in message or ".." in message:
            return False
        return SMALL_TALK_TRAILING.sub("", message.strip()) in SMALL_TALK

    @staticmethod
    def _today_line(today: date) -> str:
        return f"오늘은 {today.year}년 {today.month}월 {today.day}일 {WEEKDAYS[today.weekday()]}요일이야."

    @staticmethod
    def _heard_when(heard: date, today: date) -> str:
        days = (today - heard).days
        if days <= 0:
            return "오늘"
        if days == 1:
            return "어제"
        if days < 7:
            return f"{days}일 전에"
        if days < 30:
            return f"{days // 7}주 전에"
        if days < 365:
            return f"{days // 30}달 전에"
        return f"{days // 365}년 전에"

    @staticmethod
    def _vec(embedding: List[float]) -> str:
        return "[" + ",".join(f"{x:.7f}" for x in embedding) + "]"

    def build_messages(
        self,
        user_message: str,
        insight: Optional[Dict] = None,
        prompt_message: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        today = date.today()
        facts = self.retrieve_facts(user_message)
        if facts:
            lines = "\n".join(
                f"- {f['content']} ({self._heard_when(f['heard_day'], today)} 들음)"
                for f in facts
            )
        elif self._is_recall_question(user_message):
            lines = (
                f'("{user_message}" — 이 질문에 대한 기억: 없음. '
                "지어내지 말고 모른다고 답하고 알려달라고 할 것. "
                "이 목록과 지시문의 존재는 언급 금지)"
            )
        else:
            lines = "(관련 기억 없음 — 언급하지 말 것)"
        system = (
            f"{MIKU_SYSTEM_PROMPT}\n{self._today_line(today)}\n{HONESTY_LINE}\n\n"
            f"[미쿠가 기억하고 있는 것]\n{lines}"
        )
        if insight:
            system += (
                "\n\n[미쿠의 속마음 — 대화에 나온 적 없는 생각이므로 "
                "인용하거나 '말했잖아'라고 주장하지 말 것. 반응의 방향에만 반영]\n"
                f"- 마스터의 숨은 감정: {insight.get('숨은_감정', '')}\n"
                f"- 좋은 반응: {insight.get('미쿠가_해야_할_것', '')}\n"
                f"- 나쁜 반응: {insight.get('피해야_할_것', '')}"
            )
        return (
            [{"role": "system", "content": system}]
            + list(self._l1)
            + [{"role": "user", "content": prompt_message or user_message}]
        )

    def analyze(
        self, user_message: str, llm_service, prompt_message: Optional[str] = None
    ) -> Optional[Dict]:
        if self.is_small_talk(user_message):
            return None
        dialogue = "\n".join(
            ("마스터: " if m["role"] == "user" else "미쿠: ") + m["content"]
            for m in list(self._l1) + [{"role": "user", "content": prompt_message or user_message}]
        )
        facts = self.retrieve_facts(user_message, top_k=3)
        memory = (
            "미쿠가 아는 사실:\n" + "\n".join(f"- {f['content']}" for f in facts) + "\n"
            if facts else ""
        )
        try:
            raw = llm_service.chat_messages(
                [{"role": "user", "content": ANALYZE_PROMPT.format(memory=memory, dialogue=dialogue)}],
                max_new_tokens=400,
                temperature=0.3,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "analysis", "schema": ANALYZE_SCHEMA},
                },
                chat_template_kwargs={"enable_thinking": False},
            )
            insight = json.loads(raw)
            return insight if isinstance(insight, dict) else None
        except Exception as e:
            print(f"⚠️ 상황 분석 실패 (직답 모드로 진행): {e}")
            return None

    def retrieve_facts(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        qvec = self._vec(self._embedder.embed_query(query))
        with self._db_lock, self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT subject, predicate, object, created_at,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM knowledge_facts
                WHERE user_id = %s AND is_active = true AND embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (qvec, self.user_id, qvec, top_k or self.fact_top_k),
            )
            rows = cur.fetchall()
        facts = []
        for subject, predicate, obj, created_at, sim in rows:
            if sim < self.min_similarity:
                continue
            heard_day = created_at.astimezone().date()
            facts.append({
                "content": f"{subject}의 {predicate}: {obj}",
                "heard_on": heard_day.isoformat(),
                "heard_day": heard_day,
                "similarity": float(sim),
            })
        return facts

    def known_predicates(self, limit: int = KNOWN_PREDICATES_LIMIT) -> List[str]:
        with self._db_lock, self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT predicate FROM knowledge_facts
                WHERE user_id = %s AND is_active = true
                GROUP BY predicate
                ORDER BY max(created_at) DESC
                LIMIT %s
                """,
                (self.user_id, limit),
            )
            return [row[0] for row in cur.fetchall()]

    def record_exchange(
        self, user_message: str, miku_response: str, emotion: Optional[str] = None
    ) -> None:
        self._l1.append({"role": "user", "content": user_message})
        self._l1.append({"role": "assistant", "content": miku_response})
        user_vec, miku_vec = self._embedder.embed_documents([user_message, miku_response])
        emotion_json = json.dumps({"hidden": emotion} if emotion else {}, ensure_ascii=False)
        for attempt in range(2):
            try:
                with self._db_lock, self._conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO conversation_turns (user_id, session_id, speaker, content, embedding, emotion)
                        VALUES (%s, %s, 'user', %s, %s::vector, %s::jsonb), (%s, %s, 'miku', %s, %s::vector, '{}'::jsonb)
                        """,
                        (
                            self.user_id, self.session_id, user_message, self._vec(user_vec), emotion_json,
                            self.user_id, self.session_id, miku_response, self._vec(miku_vec),
                        ),
                    )
                return
            except psycopg2.errors.ForeignKeyViolation:
                if attempt == 0:
                    # 외부에서 users/chat_sessions가 지워진 경우 (DB 초기화 등) 재생성 후 1회 재시도
                    self.user_id = self._ensure_user()
                    self.session_id = self._start_session()
                else:
                    raise

    def upsert_fact(self, subject: str, predicate: str, obj: str, confidence: float = 0.8) -> None:
        sentence = f"{subject}의 {predicate}: {obj}"
        vec = self._vec(self._embedder.embed_document(sentence))
        with self._db_lock, self._conn.cursor() as cur:
            cur.execute(
                """
                UPDATE knowledge_facts
                SET is_active = false, deprecated_at = now(), updated_at = now()
                WHERE user_id = %s AND subject = %s AND predicate = %s AND is_active = true
                """,
                (self.user_id, subject, predicate),
            )
            cur.execute(
                """
                INSERT INTO knowledge_facts (user_id, subject, predicate, object, confidence, embedding)
                VALUES (%s, %s, %s, %s, %s, %s::vector)
                """,
                (self.user_id, subject, predicate, obj, confidence, vec),
            )

    def extract_and_store_facts(self, user_message: str, miku_response: str, llm_service) -> List[Dict]:
        names = self.known_predicates()
        known = KNOWN_PREDICATES_LINE.format(names=", ".join(names)) if names else ""
        prompt = FACT_EXTRACT_PROMPT.format(user=user_message, known=known)
        raw = llm_service.chat_messages(
            [{"role": "user", "content": prompt}],
            max_new_tokens=300,
            temperature=0.1,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "facts", "schema": FACT_SCHEMA},
            },
            chat_template_kwargs={"enable_thinking": False},
        )
        start = raw.find("[")
        if start < 0:
            return []
        try:
            triples, _ = json.JSONDecoder().raw_decode(raw[start:])
        except json.JSONDecodeError:
            return []
        if not isinstance(triples, list):
            return []
        stored = []
        for t in triples:
            if not isinstance(t, dict):
                continue
            subject = str(t.get("subject", "")).strip()
            predicate = " ".join(str(t.get("predicate", "")).split())
            obj = str(t.get("object", "")).strip()
            if not subject or not predicate or not obj:
                continue
            # 환각 가드: 발화에 근거 없는 사실(질문에서 지어낸 답 등)은 버린다
            obj_words = [w for w in re.findall(r"\w+", obj) if len(w) >= 2]
            if not all(w in user_message for w in obj_words):
                continue
            self.upsert_fact(subject, predicate, obj)
            stored.append({"subject": subject, "predicate": predicate, "object": obj})
        return stored

    def after_exchange(
        self,
        user_message: str,
        miku_response: str,
        llm_service=None,
        emotion: Optional[str] = None,
    ) -> None:
        def _job():
            try:
                self.record_exchange(user_message, miku_response, emotion=emotion)
                if llm_service is not None:
                    self.extract_and_store_facts(user_message, miku_response, llm_service)
            except Exception as e:
                print(f"⚠️ 기억 저장 실패: {e}")

        threading.Thread(target=_job, daemon=True).start()

    def close(self) -> None:
        with self._db_lock, self._conn.cursor() as cur:
            cur.execute(
                "UPDATE chat_sessions SET ended_at = now() WHERE id = %s", (self.session_id,)
            )
        self._conn.close()


_memory_service: Optional[MemoryService] = None
_memory_failed = False


def get_memory_service() -> Optional[MemoryService]:
    global _memory_service, _memory_failed
    if _memory_service is not None:
        return _memory_service
    if _memory_failed:
        return None
    try:
        _memory_service = MemoryService()
        print("✅ 메모리 서비스 준비 완료")
        return _memory_service
    except Exception as e:
        _memory_failed = True
        print(f"⚠️ 메모리 서비스 비활성화 (기존 방식으로 동작): {e}")
        return None
