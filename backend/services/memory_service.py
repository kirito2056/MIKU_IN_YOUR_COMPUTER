from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from contextvars import Context, ContextVar
from datetime import date, datetime
from queue import SimpleQueue
from typing import Callable, Dict, List, Optional, Tuple, TypeVar

import psycopg2

from db.config import database_url as configured_database_url
from services.embedding_service import get_embedding_service, unload_embedding_service
from services.persona import MIKU_SYSTEM_PROMPT

DEFAULT_DEVICE_ID = "local"
RETRY_INIT_AFTER_S = 30.0
CLOSE_WAIT_TIMEOUT_S = 120.0
HNSW_EF_SEARCH = 100
REQUIRED_SCHEMA_OBJECTS = (
    "conversation_turns_user_embedding_hnsw_idx",
    "knowledge_facts_active_embedding_hnsw_idx",
    "knowledge_facts_active_spo_uniq",
)
T = TypeVar("T")
_TURN_RECEIVED_AT: ContextVar[Optional[datetime]] = ContextVar("turn_received_at", default=None)

HONESTY_LINE = "현재 대화 이력과 아래 기억을 함께 참고해. 어느 쪽에서도 확인할 수 없는 사실은 솔직하게 모른다고 해."
RECALL_LINE = (
    "기억을 꺼낼 때는 적힌 내용만 말해. 적혀 있지 않은 때(아침, 며칠 전, 몇 주 뒤), "
    "순위, 관계, 마스터의 표정·행동은 덧붙이지 마."
)
WEEKDAYS = "월화수목금토일"
FACTS_HEADER = "[미쿠가 기억하고 있는 것]"
EPISODES_HEADER = "[예전 대화에서 떠오르는 것 — 마스터가 했던 이야기. 위 기억 목록과 다르면 각각의 날짜와 발화 내용을 비교해 최신 내용을 판단해]"
RECALL_WORDS = (
    "알아", "기억", "뭐였", "뭐지", "뭐라고", "했지", "였지", "언제", "누구",
    "했었", "했나", "얘기했", "말했", "그랬지", "그랬나",
)
QUESTION_ENDINGS = re.compile(
    r"(?:[?？]|나요|습니까|입니까|"
    r"(?:했|됐|였|났|있|없|하|맞|좋|먹|갔|왔|보|봤|알|았|었|겠|되|이|아|으)(?:니|냐|나)|"
    r"(?:을|일|할|될|볼|갈|올|줄|걸|낼|살|쓸|놀|들)까)\s*$"
)
RECALL_SUBJECT = re.compile(
    r"(?<!\w)(?:내(?:가|게|거|꺼|것|건|걸|의)?|"
    r"(?:나|우리(?:들)?)(?:는|가|를|에게|한테|의|랑|와|도)?)(?:는|도|만|은)?(?!\w)"
)

ANALYZE_LINE_MAX_CHARS = 40
ANALYZE_GRAMMAR = (
    'root ::= "감정: " line "\\n반응: " line\n'
    f"line ::= [^\\n]{{1,{ANALYZE_LINE_MAX_CHARS}}}\n"
)
ANALYZE_LINE = re.compile(r"감정: (?P<emotion>.+)\n반응: (?P<reaction>.+)")

ANALYZE_PROMPT = (
    "다음 대화의 마지막 마스터 발화를 분석해. "
    "말 뒤에 숨은 감정과, 미쿠(AI 친구)가 어떻게 반응해야 좋을지 판단해.\n"
    "아래 두 줄 형식으로만, 각 줄은 짧은 구절로:\n"
    "감정: <숨은 감정>\n"
    "반응: <해야 할 반응> (<피해야 할 반응> 금지)\n\n"
    "{memory}\n대화:\n{dialogue}"
)

SMALL_TALK = {
    "안녕", "하이", "ㅎㅇ", "응", "웅", "어", "엉", "ㅇㅇ", "ㅇㅋ", "오케이", "넹", "네", "예",
    "좋아", "고마워", "땡큐", "굿모닝", "굿나잇", "잘자", "잘 자", "다녀올게", "다녀왔어",
}
SMALL_TALK_TRAILING = re.compile(r"[\s.~!?ㅋㅎㅠㅜ^]+$")

FACT_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "subject": {"type": "string"},
            "predicate": {"type": "string"},
            "object": {"type": "string"},
            "mode": {"type": "string", "enum": ["replace", "add"]},
        },
        "required": ["subject", "predicate", "object", "mode"],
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
    "object에는 이번 발화에 나온 값만 써.\n"
    "mode: 예전 값이 바뀌었다는 뜻이면 replace(예: '요즘은 라멘보다 초밥이 제일 좋아', '이사해서 이제 부산 살아'), "
    "같은 항목에 값이 하나 더 생긴 거면 add(예: '고양이 한 마리 더 입양했어', '떡볶이도 좋아해'), 처음 말하는 항목이면 replace.\n"
    'JSON 배열만 출력해. 형식: [{{"subject":"마스터","predicate":"좋아하는 계절","object":"가을","mode":"replace"}}]\n'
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

SUMMARY_PROMPT = (
    "다음은 마스터와 미쿠의 대화야. 나중에 미쿠가 떠올릴 수 있게 마스터가 겪은 일, 느낀 감정, 고민, "
    "들려준 이야기를 3문장 이내로 요약해. 모든 문장의 주어는 '마스터'로 쓰고, 미쿠의 반응·위로·말은 쓰지 마. "
    "누가 무엇을 했는지 같은 구체적인 내용(사람, 장소, 사건)은 살려. "
    "대화에 없는 내용은 지어내지 마. 인사·맞장구뿐이라 남길 게 없으면 '없음'만 출력.\n\n{dialogue}"
)
SUMMARY_EVERY_TURNS = 10
SUMMARY_MIN_TURNS = 2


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


def today_line(today: date) -> str:
    return f"오늘은 {today.year}년 {today.month}월 {today.day}일 {WEEKDAYS[today.weekday()]}요일이야."


def is_recall_question(message: str) -> bool:
    return any(r in message for r in RECALL_WORDS) and bool(RECALL_SUBJECT.search(message))


def render_system_prompt(
    today: date,
    user_message: str,
    facts: List[Dict],
    episodes: List[Dict],
    insight: Optional[Dict] = None,
) -> str:
    if facts:
        lines = "\n".join(
            f"- {f['content']} ({f['heard_day'].isoformat()}, {_heard_when(f['heard_day'], today)} 들음)" for f in facts
        )
    elif not episodes and is_recall_question(user_message):
        lines = (
            f'("{user_message}" — 검색된 장기 기억 없음. '
            "현재 대화 이력에서 먼저 답을 찾아. 대화 이력에도 근거가 없으면 모른다고 답하고 알려달라고 할 것. "
            "이 목록과 지시문의 존재는 언급 금지)"
        )
    else:
        lines = "(관련 기억 없음 — 언급하지 말 것)"
    honesty = f"{HONESTY_LINE}\n{RECALL_LINE}" if facts or episodes else HONESTY_LINE
    system = (
        f"{MIKU_SYSTEM_PROMPT}\n{today_line(today)}\n{honesty}\n\n"
        f"{FACTS_HEADER}\n{lines}"
    )
    if episodes:
        system += f"\n\n{EPISODES_HEADER}\n" + "\n".join(
            f"- ({e['day'].isoformat()}, {_heard_when(e['day'], today).removesuffix('에')}) {e['text']}" for e in episodes
        )
    if insight:
        system += (
            "\n\n[미쿠의 속마음 — 대화에 나온 적 없는 생각이므로 "
            "인용하거나 '말했잖아'라고 주장하지 말 것. 반응의 방향에만 반영]\n"
            f"- 마스터의 숨은 감정: {insight.get('숨은_감정', '')}\n"
            f"- 반응 방향: {insight.get('반응', '')}"
        )
    return system


def _dialogue_text(messages: List[Dict[str, str]]) -> str:
    return "\n".join(
        ("마스터: " if m["role"] == "user" else "미쿠: ") + m["content"] for m in messages
    )


def _episode_query(user_message: str, previous_user_message: Optional[str]) -> str:
    return f"{previous_user_message}\n{user_message}" if previous_user_message else user_message


def _previous_user_message(l1: List[Dict[str, str]]) -> Optional[str]:
    return next((m["content"] for m in reversed(l1) if m["role"] == "user"), None)


def _turn_count(messages: List[Dict]) -> int:
    return sum(m["role"] == "user" for m in messages)


def _run_work(future: Future, work: Callable, args: tuple) -> None:
    if not future.set_running_or_notify_cancel():
        return
    try:
        result = work(*args)
    except BaseException as e:
        future.set_exception(e)
    else:
        future.set_result(result)


class MemoryServiceError(Exception):
    pass


class Conversation:
    def __init__(self, service: "MemoryService", l1_max_turns: int):
        self.service = service
        self.session_id = service._start_session()
        self._l1: deque = deque(maxlen=l1_max_turns * 2)
        self._unsummarized: List[Dict] = []
        self._unsummarized_turns = 0
        self._lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._close_future: Optional[Future] = None
        self._jobs = SimpleQueue()
        self._worker = threading.Thread(target=self._drain_writes, name="memory-conv", daemon=True)
        self.closed = False

    @property
    def l1(self) -> List[Dict[str, str]]:
        return list(self._l1)

    @staticmethod
    def _compose(system: str, l1: List[Dict[str, str]], message: str) -> List[Dict[str, str]]:
        return [{"role": "system", "content": system}] + l1 + [{"role": "user", "content": message}]

    def prepare(
        self, user_message: str, llm_service, prompt_message: Optional[str] = None
    ) -> Tuple[Optional[Dict], List[Dict[str, str]]]:
        service = self.service
        message = prompt_message or user_message
        l1 = self.l1
        qvec = service.query_vector(user_message)
        episode_query = _episode_query(user_message, _previous_user_message(l1))
        episodes = service._pool.submit(
            service.retrieve_episodes,
            episode_query,
            self.session_id,
            qvec if episode_query == user_message else None,
        )
        analyze = not MemoryService.is_small_talk(user_message)
        fact_limit = service.fact_top_k
        retrieved = service.retrieve_facts(
            user_message, top_k=max(3, fact_limit) if analyze else fact_limit, qvec=qvec
        )
        facts = retrieved[:fact_limit]
        insight = None
        if analyze:
            dialogue = _dialogue_text(l1 + [{"role": "user", "content": message}])
            insight = service.analyze_dialogue(dialogue, user_message, llm_service, facts=retrieved[:3])
        system = render_system_prompt(date.today(), user_message, facts, episodes.result(), insight)
        return insight, self._compose(system, l1, message)

    def prepare_proactive(
        self, today: date, memory_query: str, situation: str, cue: str
    ) -> List[Dict[str, str]]:
        service = self.service
        qvec = service.query_vector(memory_query)
        episodes = service._pool.submit(
            service.retrieve_episodes, memory_query, self.session_id, qvec
        )
        facts = service.retrieve_facts(memory_query, qvec=qvec)
        system = render_system_prompt(today, memory_query, facts, episodes.result())
        return self._compose(f"{system}\n\n{situation}", self.l1, cue)

    def _remember(self, user_message: str, miku_response: str, at: datetime) -> Optional[Dict]:
        return self._append([
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": miku_response},
        ], at=at)

    def _append(self, messages: List[Dict[str, str]], at: datetime) -> Optional[Dict]:
        with self._lock:
            self._l1.extend(messages)
            self._unsummarized.extend(dict(m, created_at=at) for m in messages)
            self._unsummarized_turns += _turn_count(messages)
            return self._take_summary(SUMMARY_EVERY_TURNS)

    def _take_summary(self, min_turns: int) -> Optional[Dict]:
        if self._unsummarized_turns < min_turns:
            return None
        chunk, self._unsummarized = self._unsummarized, []
        self._unsummarized_turns = 0
        return {"messages": chunk, "covers_from": chunk[0]["created_at"]}

    def _submit_turn(self, at: datetime, work: Callable, *args) -> Future:
        context = Context()
        context.run(_TURN_RECEIVED_AT.set, at)
        return self._enqueue(context.run, work, *args)

    def _enqueue(self, work: Callable, *args) -> Future:
        if self._worker.ident is None:
            self._worker.start()
        future = Future()
        self._jobs.put((future, work, args))
        return future

    def _drain_writes(self) -> None:
        for job in iter(self._jobs.get, None):
            _run_work(*job)

    def record_exchange(
        self, user_message: str, miku_response: str, emotion: Optional[str] = None
    ) -> Optional[Dict]:
        with self._close_lock:
            if self.closed:
                raise MemoryServiceError("대화가 종료됨")
            at = datetime.now().astimezone()
            pending = self._remember(user_message, miku_response, at)
            stored = self._submit_turn(
                at, self.service.store_turns, self, user_message, miku_response, emotion
            )
        stored.result()
        return pending

    def _summarize_chunk(self, pending: Optional[Dict], llm_service) -> None:
        if pending is None or llm_service is None:
            return
        try:
            self.service.summarize_and_store(
                self.session_id, pending["messages"], pending["covers_from"], llm_service
            )
        except Exception as e:
            print(f"⚠️ 세션 요약 실패: {e}")

    def _persist(
        self,
        user_message: str,
        miku_response: str,
        llm_service,
        emotion: Optional[str],
        pending: Optional[Dict],
    ) -> None:
        try:
            self.service.store_turns(self, user_message, miku_response, emotion)
        except Exception as e:
            print(f"⚠️ 기억 저장 실패: {e}")
            return
        if llm_service is not None:
            try:
                self.service.extract_and_store_facts(user_message, miku_response, llm_service)
            except Exception as e:
                print(f"⚠️ 사실 저장 실패: {e}")
        self._summarize_chunk(pending, llm_service)

    def after_exchange(
        self,
        user_message: str,
        miku_response: str,
        llm_service=None,
        emotion: Optional[str] = None,
    ) -> None:
        with self._close_lock:
            if self.closed:
                return
            at = datetime.now().astimezone()
            pending = self._remember(user_message, miku_response, at)
            try:
                self._submit_turn(
                    at, self._persist, user_message, miku_response, llm_service, emotion, pending
                )
            except RuntimeError as e:
                print(f"⚠️ 기억 저장 실패 (대화 종료됨): {e}")

    def _persist_proactive(self, miku_message: str, trigger_id: str) -> None:
        try:
            self.service.store_miku_turn(self, miku_message, {"proactive": trigger_id})
        except Exception as e:
            print(f"⚠️ 선제 발화 저장 실패: {e}")

    def after_proactive(self, miku_message: str, trigger_id: str, llm_service=None) -> None:
        with self._close_lock:
            if self.closed:
                return
            at = datetime.now().astimezone()
            self._append([{"role": "assistant", "content": miku_message}], at)
            try:
                self._submit_turn(at, self._persist_proactive, miku_message, trigger_id)
            except RuntimeError as e:
                print(f"⚠️ 선제 발화 저장 실패 (대화 종료됨): {e}")

    def _begin_close(self, llm_service) -> Future:
        with self._close_lock:
            self.closed = True
            future = self._close_future
            if future is None or (future.done() and not future.result()):
                self._close_future = self._enqueue(self._finish_close, llm_service)
            return self._close_future

    def _finish_close(self, llm_service) -> bool:
        with self._lock:
            pending = self._take_summary(SUMMARY_MIN_TURNS)
            self._unsummarized.clear()
            self._unsummarized_turns = 0
        self._summarize_chunk(pending, llm_service)
        try:
            self.service._end_session(self.session_id)
        except Exception as e:
            print(f"⚠️ 세션 종료 기록 실패: {e}")
            return False
        with self.service._conv_lock:
            self.service._conversations.discard(self)
        self._jobs.put(None)
        return True

    def close(self, llm_service=None, timeout: Optional[float] = None) -> bool:
        future = self._begin_close(llm_service)
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError:
            return False


class MemoryService:
    def __init__(
        self,
        database_url: Optional[str] = None,
        l1_max_turns: int = 10,
        fact_top_k: int = 6,
        min_similarity: float = 0.25,
        episode_top_k: int = 3,
        min_summary_similarity: float = 0.30,
        min_turn_similarity: float = 0.40,
        device_id: Optional[str] = None,
    ):
        self.database_url = database_url or configured_database_url()
        self.l1_max_turns = l1_max_turns
        self.fact_top_k = fact_top_k
        self.min_similarity = min_similarity
        self.episode_top_k = episode_top_k
        self.min_summary_similarity = min_summary_similarity
        self.min_turn_similarity = min_turn_similarity
        self.device_id = device_id or DEFAULT_DEVICE_ID
        self._db_lock = threading.Lock()
        self._conv_lock = threading.Lock()
        self._default_lock = threading.Lock()
        self._conversations: set = set()
        self._default: Optional[Conversation] = None
        self._close_future: Optional[Future] = None
        self._closing = False
        self._shutdown = False

        self._conn = None
        self._pool: Optional[ThreadPoolExecutor] = None
        try:
            self._connect()
            self._embedder = get_embedding_service()
            self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="memory-prep")
            self._check_schema()
            self.user_id = self._ensure_user()
        except BaseException:
            self._shutdown = True
            if self._pool is not None:
                self._pool.shutdown(wait=False)
            if self._conn is not None:
                self._conn.close()
            raise

    def _connect(self) -> None:
        if self._conn is not None and not self._conn.closed:
            try:
                self._conn.close()
            except psycopg2.Error:
                pass
        self._conn = psycopg2.connect(self.database_url, connect_timeout=5)
        self._conn.autocommit = True

    def _db(self, work: Callable[..., T]) -> T:
        with self._db_lock:
            for attempt in range(2):
                if self._shutdown:
                    raise MemoryServiceError("메모리 서비스가 종료됨")
                committing = False
                try:
                    if self._conn is None or self._conn.closed:
                        self._connect()
                    with self._conn.cursor() as cur:
                        cur.execute("BEGIN")
                        try:
                            result = work(cur)
                        except BaseException:
                            if not self._conn.closed:
                                try:
                                    cur.execute("ROLLBACK")
                                except psycopg2.Error:
                                    pass
                            raise
                        committing = True
                        cur.execute("COMMIT")
                        return result
                except (psycopg2.OperationalError, psycopg2.InterfaceError) as e:
                    lost = self._conn is None or bool(self._conn.closed)
                    if attempt or committing or not lost:
                        raise
                    print(f"⚠️ DB 연결 끊김, 재연결 후 재시도: {e}")

    def _check_schema(self) -> None:
        def work(cur) -> List[str]:
            cur.execute(
                "SELECT name FROM unnest(%s::text[]) AS name WHERE to_regclass(name) IS NULL",
                (list(REQUIRED_SCHEMA_OBJECTS),),
            )
            return [row[0] for row in cur.fetchall()]

        missing = self._db(work)
        if missing:
            raise MemoryServiceError(
                f"DB 스키마가 최신이 아님 (없음: {', '.join(missing)}). backend에서 python db/apply_schema.py 실행"
            )

    def _ensure_user(self) -> str:
        def work(cur) -> str:
            cur.execute(
                """
                INSERT INTO users (display_name, device_id) VALUES ('Master', %s)
                ON CONFLICT (device_id) DO UPDATE SET device_id = EXCLUDED.device_id
                RETURNING id
                """,
                (self.device_id,),
            )
            return str(cur.fetchone()[0])

        return self._db(work)

    def _start_session(self) -> str:
        def work(cur) -> str:
            cur.execute(
                "INSERT INTO chat_sessions (user_id) VALUES (%s) RETURNING id",
                (self.user_id,),
            )
            return str(cur.fetchone()[0])

        return self._db(work)

    def _end_session(self, session_id: str) -> None:
        self._db(lambda cur: cur.execute(
            "UPDATE chat_sessions SET ended_at = now() WHERE id = %s AND ended_at IS NULL", (session_id,)
        ))

    def open_conversation(self) -> Conversation:
        if self._closing:
            raise MemoryServiceError("메모리 서비스가 종료 중")
        conv = Conversation(self, self.l1_max_turns)
        with self._conv_lock:
            if not self._closing:
                self._conversations.add(conv)
                return conv
        conv.close()
        raise MemoryServiceError("메모리 서비스가 종료 중")

    def default_conversation(self) -> Conversation:
        with self._default_lock:
            if self._default is None or self._default.closed:
                self._default = self.open_conversation()
            return self._default

    @staticmethod
    def _set_recall_scan(cur) -> None:
        cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        cur.execute("SET LOCAL hnsw.ef_search = %s", (HNSW_EF_SEARCH,))

    @staticmethod
    def _is_question(message: str) -> bool:
        return bool(QUESTION_ENDINGS.search(message.strip())) or is_recall_question(message)

    @staticmethod
    def is_small_talk(message: str) -> bool:
        if "…" in message or ".." in message:
            return False
        return SMALL_TALK_TRAILING.sub("", message.strip()) in SMALL_TALK

    @staticmethod
    def _vec(embedding: List[float]) -> str:
        return "[" + ",".join(f"{x:.7f}" for x in embedding) + "]"

    def query_vector(self, text: str) -> str:
        return self._vec(self._embedder.embed_query(text))

    def analyze_dialogue(
        self, dialogue: str, user_message: str, llm_service, qvec: Optional[str] = None,
        facts: Optional[List[Dict]] = None,
    ) -> Optional[Dict]:
        try:
            if facts is None:
                facts = self.retrieve_facts(user_message, top_k=3, qvec=qvec)
            memory = (
                "미쿠가 아는 사실:\n" + "\n".join(f"- {f['content']}" for f in facts) + "\n"
                if facts else ""
            )
            raw = llm_service.chat_messages(
                [{"role": "user", "content": ANALYZE_PROMPT.format(memory=memory, dialogue=dialogue)}],
                max_new_tokens=120,
                temperature=0.3,
                grammar=ANALYZE_GRAMMAR,
            )
            match = ANALYZE_LINE.fullmatch(raw.strip())
            if match is None:
                print(f"⚠️ 상황 분석 형식 불일치 (직답 모드로 진행): {raw!r}")
                return None
            return {"숨은_감정": match["emotion"].strip(), "반응": match["reaction"].strip()}
        except Exception as e:
            print(f"⚠️ 상황 분석 실패 (직답 모드로 진행): {e}")
            return None

    def retrieve_facts(
        self, query: str, top_k: Optional[int] = None, qvec: Optional[str] = None
    ) -> List[Dict]:
        limit = self.fact_top_k if top_k is None else top_k
        if limit == 0:
            return []
        qvec = qvec or self.query_vector(query)

        def work(cur):
            self._set_recall_scan(cur)
            cur.execute(
                """
                WITH hits AS MATERIALIZED (
                    SELECT subject, predicate, object, created_at,
                           embedding <=> %s::vector AS distance
                    FROM knowledge_facts
                    WHERE user_id = %s AND is_active AND embedding IS NOT NULL
                    ORDER BY distance
                    LIMIT %s
                )
                SELECT subject, predicate, object, created_at, 1 - distance
                FROM hits
                ORDER BY distance
                """,
                (qvec, self.user_id, limit),
            )
            return cur.fetchall()

        facts = []
        for subject, predicate, obj, created_at, sim in self._db(work):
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

    def retrieve_episodes(
        self, query: str, session_id: Optional[str] = None, qvec: Optional[str] = None
    ) -> List[Dict]:
        qvec = qvec or self.query_vector(query)

        def work(cur):
            self._set_recall_scan(cur)
            cur.execute(
                """
                WITH hits AS MATERIALIZED (
                    SELECT summary_text, coalesce(covers_until, created_at) AS at,
                           embedding <=> %s::vector AS distance
                    FROM conversation_summaries
                    WHERE user_id = %s AND embedding IS NOT NULL
                    ORDER BY distance
                    LIMIT %s
                )
                SELECT summary_text, at, 1 - distance FROM hits ORDER BY distance
                """,
                (qvec, self.user_id, self.episode_top_k),
            )
            summary_rows = cur.fetchall()
            turn_rows = []
            batch_size = max(1, self.episode_top_k * 5)
            cur.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            cur.execute(
                """
                DECLARE memory_raw_recall NO SCROLL CURSOR FOR
                SELECT t.content, t.created_at, 1 - (t.embedding <=> %s::vector)
                FROM conversation_turns t
                WHERE t.user_id = %s AND t.speaker = 'user' AND t.embedding IS NOT NULL
                  AND t.session_id IS DISTINCT FROM %s
                  AND NOT EXISTS (
                      SELECT 1 FROM conversation_summaries s
                      WHERE s.session_id = t.session_id
                        AND t.created_at >= coalesce(s.covers_from, '-infinity'::timestamptz)
                        AND t.created_at <= coalesce(s.covers_until, s.created_at)
                  )
                ORDER BY t.embedding <=> %s::vector
                """,
                (qvec, self.user_id, session_id, qvec),
            )
            seen = set()
            while len(turn_rows) < self.episode_top_k:
                cur.execute("FETCH FORWARD %s FROM memory_raw_recall", (batch_size,))
                rows = cur.fetchall()
                for row in rows:
                    if row[2] < self.min_turn_similarity:
                        break
                    if row[0] in seen or self._is_question(row[0]) or self.is_small_talk(row[0]):
                        continue
                    seen.add(row[0])
                    turn_rows.append(row)
                if len(rows) < batch_size or rows[-1][2] < self.min_turn_similarity:
                    break
            return summary_rows, turn_rows

        summary_rows, turn_rows = self._db(work)
        summaries = [
            ("summary", *row) for row in summary_rows if row[2] >= self.min_summary_similarity
        ]
        turns = [("turn", *row) for row in turn_rows]
        episodes = []
        for kind, text, at, sim in sorted(summaries + turns, key=lambda r: -r[3]):
            text = text if kind == "summary" else f'마스터: "{text}"'
            if any(text == e["text"] for e in episodes):
                continue
            episodes.append({
                "kind": kind,
                "text": text,
                "day": at.astimezone().date(),
                "similarity": float(sim),
            })
            if len(episodes) >= self.episode_top_k:
                break
        return episodes

    def known_predicates(self, limit: int = KNOWN_PREDICATES_LIMIT) -> List[str]:
        def work(cur) -> List[str]:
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

        return self._db(work)

    def _insert_turns(self, conv: Conversation, work: Callable) -> None:
        for attempt in range(2):
            try:
                self._db(work)
                return
            except psycopg2.errors.ForeignKeyViolation:
                if attempt == 0:
                    self.user_id = self._ensure_user()
                    conv.session_id = self._start_session()
                else:
                    raise

    def store_turns(
        self, conv: Conversation, user_message: str, miku_response: str, emotion: Optional[str]
    ) -> None:
        at = _TURN_RECEIVED_AT.get() or datetime.now().astimezone()
        try:
            user_vec = self._vec(self._embedder.embed_document(user_message))
        except Exception as e:
            print(f"⚠️ 발화 임베딩 실패 (임베딩 없이 저장): {e}")
            user_vec = None
        emotion_json = json.dumps({"hidden": emotion} if emotion else {}, ensure_ascii=False)

        def work(cur) -> None:
            cur.execute(
                """
                INSERT INTO conversation_turns (user_id, session_id, speaker, content, embedding, emotion, created_at)
                VALUES (%s, %s, 'user', %s, %s::vector, %s::jsonb, %s), (%s, %s, 'miku', %s, NULL, '{}'::jsonb, %s)
                """,
                (
                    self.user_id, conv.session_id, user_message, user_vec, emotion_json, at,
                    self.user_id, conv.session_id, miku_response, at,
                ),
            )

        self._insert_turns(conv, work)

    def store_miku_turn(self, conv: Conversation, miku_message: str, metadata: Dict) -> None:
        at = _TURN_RECEIVED_AT.get() or datetime.now().astimezone()
        metadata_json = json.dumps(metadata, ensure_ascii=False)

        def work(cur) -> None:
            cur.execute(
                """
                INSERT INTO conversation_turns (user_id, session_id, speaker, content, metadata, created_at)
                VALUES (%s, %s, 'miku', %s, %s::jsonb, %s)
                """,
                (self.user_id, conv.session_id, miku_message, metadata_json, at),
            )

        self._insert_turns(conv, work)

    def upsert_fact(
        self, subject: str, predicate: str, obj: str, mode: str = "replace", confidence: float = 0.8
    ) -> bool:
        fact = {"subject": subject, "predicate": predicate, "object": obj, "mode": mode}
        return bool(self._store_facts([fact], confidence))

    def _store_facts(self, facts: List[Dict], confidence: float = 0.8) -> List[Dict]:
        if not facts:
            return []
        sentences = [f"{f['subject']}의 {f['predicate']}: {f['object']}" for f in facts]
        vectors = [self._vec(v) for v in self._embedder.embed_documents(sentences)]
        received_at = _TURN_RECEIVED_AT.get()

        def work(cur) -> List[Dict]:
            replacements = {
                (fact["subject"], fact["predicate"])
                for fact in facts if fact["mode"] != "add"
            }
            for subject, predicate in sorted(replacements):
                cur.execute(
                    """
                    UPDATE knowledge_facts
                    SET is_active = false, deprecated_at = now(), updated_at = now()
                    WHERE user_id = %s AND subject = %s AND predicate = %s AND is_active = true
                    """,
                    (self.user_id, subject, predicate),
                )
            stored = []
            for fact, vec in zip(facts, vectors, strict=True):
                cur.execute(
                    """
                    INSERT INTO knowledge_facts (user_id, subject, predicate, object, confidence, embedding, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s::vector, coalesce(%s, now()))
                    ON CONFLICT (user_id, subject, predicate, object) WHERE is_active DO NOTHING
                    RETURNING id
                    """,
                    (self.user_id, fact["subject"], fact["predicate"], fact["object"], confidence, vec, received_at),
                )
                if cur.fetchone() is not None:
                    stored.append(fact)
            return stored

        return self._db(work)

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
        )
        start = raw.find("[")
        if start < 0:
            print("⚠️ 사실 추출 JSON 배열 없음")
            return []
        decoder = json.JSONDecoder()
        try:
            triples, _ = decoder.raw_decode(raw[start:])
        except json.JSONDecodeError as e:
            print(f"⚠️ 사실 추출 JSON 파싱 실패: {e}")
            triples = []
            remaining = raw[start + 1:].lstrip()
            while remaining:
                try:
                    triple, end = decoder.raw_decode(remaining)
                except json.JSONDecodeError:
                    break
                triples.append(triple)
                remaining = remaining[end:].lstrip()
                if not remaining.startswith(","):
                    break
                remaining = remaining[1:].lstrip()
        if not isinstance(triples, list):
            return []
        facts = []
        for t in triples:
            if not isinstance(t, dict):
                continue
            subject = str(t.get("subject", "")).strip()
            predicate = " ".join(str(t.get("predicate", "")).split())
            obj = str(t.get("object", "")).strip()
            mode = "add" if t.get("mode") == "add" else "replace"
            if not subject or not predicate or not obj:
                continue
            obj_words = re.findall(r"\w+", obj) or [obj]
            if not all(
                re.search(rf"(?<!\d){re.escape(w)}(?!\d)", user_message)
                if w.isdigit() else w in user_message
                for w in obj_words
            ):
                continue
            facts.append({"subject": subject, "predicate": predicate, "object": obj, "mode": mode})
        return self._store_facts(facts)

    def summarize_and_store(
        self,
        session_id: str,
        messages: List[Dict],
        covers_from: Optional[datetime],
        llm_service,
    ) -> Optional[str]:
        if not any(m["role"] == "user" and not self.is_small_talk(m["content"]) for m in messages):
            return None
        summary = llm_service.chat_messages(
            [{"role": "user", "content": SUMMARY_PROMPT.format(dialogue=_dialogue_text(messages))}],
            max_new_tokens=250,
            temperature=0.2,
        ).strip()
        if not summary or summary.startswith("없음"):
            return None
        vec = self._vec(self._embedder.embed_document(summary))
        self._db(lambda cur: cur.execute(
            """
            INSERT INTO conversation_summaries
                (user_id, session_id, summary_text, embedding, covers_from, covers_until, turn_count)
            VALUES (%s, %s, %s, %s::vector, %s, coalesce(%s, now()), %s)
            """,
            (
                self.user_id, session_id, summary, vec, covers_from,
                messages[-1].get("created_at"), _turn_count(messages),
            ),
        ))
        return summary

    def _begin_close(self, llm_service) -> Future:
        with self._conv_lock:
            self._closing = True
            future = self._close_future
            if future is None or (future.done() and not future.result()):
                future = Future()
                threading.Thread(
                    target=_run_work,
                    args=(future, self._finish_close, (list(self._conversations), llm_service)),
                    name="memory-close",
                    daemon=True,
                ).start()
                self._close_future = future
            return self._close_future

    def _finish_close(self, conversations: List[Conversation], llm_service) -> bool:
        futures = [conv._begin_close(llm_service) for conv in conversations]
        results = [future.result() for future in futures]
        if not all(results):
            return False
        self._pool.shutdown(wait=True)
        with self._db_lock:
            self._shutdown = True
            if self._conn is not None:
                self._conn.close()
        return True

    def close(self, llm_service=None, timeout: float = CLOSE_WAIT_TIMEOUT_S) -> bool:
        try:
            return self._begin_close(llm_service).result(timeout=timeout)
        except FutureTimeoutError:
            print(f"⚠️ 메모리 서비스 종료 대기 시간 초과 ({timeout:.0f}초)")
            return False


_memory_service: Optional[MemoryService] = None
_memory_failed_at: Optional[float] = None
_memory_init_lock = threading.Lock()
_memory_closed = False


def get_memory_service() -> Optional[MemoryService]:
    global _memory_service, _memory_failed_at
    if _memory_closed:
        return None
    if _memory_service is not None:
        return _memory_service
    with _memory_init_lock:
        if _memory_closed:
            return None
        if _memory_service is not None:
            return _memory_service
        if _memory_failed_at is not None and time.monotonic() - _memory_failed_at < RETRY_INIT_AFTER_S:
            return None
        try:
            _memory_service = MemoryService()
            _memory_failed_at = None
            print("✅ 메모리 서비스 준비 완료")
            return _memory_service
        except Exception as e:
            _memory_failed_at = time.monotonic()
            print(f"⚠️ 메모리 서비스 비활성화 ({RETRY_INIT_AFTER_S:.0f}초 후 재시도): {e}")
            return None


def close_memory_service(llm_service=None) -> None:
    global _memory_closed
    with _memory_init_lock:
        _memory_closed = True
        service = _memory_service
    if service is None:
        unload_embedding_service()
        return

    released = threading.Event()

    def release(future: Future) -> None:
        global _memory_service
        try:
            if future.result():
                with _memory_init_lock:
                    if _memory_service is service:
                        unload_embedding_service()
                        _memory_service = None
        finally:
            released.set()

    future = service._begin_close(llm_service)
    future.add_done_callback(release)
    if not released.wait(timeout=CLOSE_WAIT_TIMEOUT_S):
        print(f"⚠️ 메모리 서비스 종료 대기 시간 초과 ({CLOSE_WAIT_TIMEOUT_S:.0f}초)")
