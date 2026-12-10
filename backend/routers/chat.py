import asyncio
import base64
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from threading import Event, Thread
from typing import Awaitable, Callable, Dict, List, Mapping, Optional, Tuple, TypeVar

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from pydantic import ValidationError
from starlette.concurrency import iterate_in_threadpool

from schemas.chat import ChatRequest, ChatResponse
from schemas.tts import TTSRequest
from services.idle_service import (
    ActivitySample,
    IdlePolicy,
    IdleState,
    IdleTrigger,
    choose_reaction,
    choose_trigger,
    get_idle_clock,
    load_policy,
    next_activity,
    reaction_blocked_reason,
    register_session,
    render_cue,
    situation_block,
    system_input_idle_s,
    unregister_session,
)
from services.llamacpp_service import ContextLimitError
from services.memory_service import Conversation, get_memory_service, today_line
from services.persona import MIKU_SYSTEM_PROMPT
from services.reply_header import ACTIONS
from services.tts_service import TTSServiceError
from services.vision_service import get_vision_service

router = APIRouter(tags=["chat"])
logger = logging.getLogger(__name__)
T = TypeVar("T")

TTS_WS_CHUNK_BYTES = 48 * 1024
MAX_PENDING_WS_REQUESTS = 32
PARENTHETICAL_RE = re.compile(r"\(([^()]{1,120})\)")
STAGE_DIRECTION_RE = re.compile(
    r"끄덕|갸웃|박수를 치|안아준|안아주|미소를 짓|웃음|웃으며|"
    r"고개를 숙|시선을 피|손을 흔|팔을 벌|주먹을 쥐|얼굴이 빨개|화면 구석으로 이동|커서를 톡"
)


class _RequestSocket:
    def __init__(self, websocket: WebSocket, data: dict):
        self.websocket = websocket
        self.app = websocket.app
        self.request_id = data.get("request_id")

    async def send_json(self, message: dict) -> None:
        if self.request_id is not None:
            message = {**message, "request_id": self.request_id}
        await self.websocket.send_json(message)


def _with_vision_context(user_message: str) -> str:
    ctx = get_vision_service().get_context_text()
    if ctx is None:
        return user_message
    return f"현재 시각 맥락: {ctx}\n\n{user_message}"


async def get_loaded_llm(request: Request):
    llm_service = request.app.state.llm_service
    if llm_service is None or not await asyncio.to_thread(llm_service.is_available):
        raise HTTPException(
            status_code=503,
            detail="모델이 로드되지 않았거나 llama-server에 연결할 수 없습니다. 서버 로그를 확인하세요."
        )
    return llm_service


async def require_allowed_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin is None or origin in getattr(request.app.state, "allowed_origins", []):
        return
    host = request.headers.get("host")
    if host and origin == f"{request.url.scheme}://{host}":
        return
    raise HTTPException(status_code=403, detail="허용되지 않은 Origin입니다.")


async def _memory_service_for(use_memory: bool):
    if not use_memory:
        return None
    return await asyncio.to_thread(get_memory_service)


async def _prepare_with_memory(
    open_conversation: Callable[[], Awaitable[Optional[Conversation]]],
    prepare: Callable[[Conversation], T],
) -> Tuple[Optional[Conversation], Optional[T]]:
    memory = None
    try:
        memory = await open_conversation()
        if memory is not None:
            return memory, await asyncio.to_thread(prepare, memory)
    except Exception:
        logger.exception("기억 준비 실패 (기억 없이 진행)")
    return memory, None


_rest_conversation_lock = asyncio.Lock()


@router.post(
    "/api/chat",
    response_model=ChatResponse,
    dependencies=[Depends(require_allowed_origin)],
)
async def chat_endpoint(request: ChatRequest, llm_service=Depends(get_loaded_llm)):
    try:
        message = _with_vision_context(request.message) if request.use_vision else request.message
        gen_kwargs = {
            "max_new_tokens": request.max_new_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
        }
        memory_service = await _memory_service_for(request.use_memory)
        if memory_service is not None:
            async with _rest_conversation_lock:
                memory, prepared = await _prepare_with_memory(
                    lambda: asyncio.to_thread(memory_service.default_conversation),
                    lambda conversation: conversation.prepare(request.message, llm_service, message),
                )
                insight, messages = prepared or (None, None)
                if messages is not None:
                    response = await asyncio.to_thread(
                        llm_service.chat_messages, messages, **gen_kwargs
                    )
                else:
                    response = await asyncio.to_thread(llm_service.chat, message, **gen_kwargs)
                if memory is not None:
                    memory.after_exchange(
                        request.message, response, llm_service,
                        emotion=(insight or {}).get("숨은_감정"),
                    )
        else:
            response = await asyncio.to_thread(llm_service.chat, message, **gen_kwargs)
        return ChatResponse(
            response=response,
            model_loaded=True
        )
    except ContextLimitError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception:
        logger.exception("REST 채팅 응답 생성 실패")
        raise HTTPException(status_code=500, detail="응답 생성 실패")


def _spoken_text(text: str) -> str:
    def spoken(match: re.Match) -> str:
        phrase = match[1].strip()
        if phrase in ACTIONS or STAGE_DIRECTION_RE.search(phrase):
            return " "
        return match[0]

    return " ".join(PARENTHETICAL_RE.sub(spoken, text).split())


async def _select_reaction(reaction_service, raw: str, spoken: str, user_message: str, situation: str):
    if reaction_service is None:
        return None
    return await asyncio.to_thread(
        reaction_service.react, user_message, spoken, situation, raw
    )


async def _react_without_tts(
    websocket: WebSocket | _RequestSocket, text: str, user_message: str = "", situation: str = ""
) -> None:
    spoken = _spoken_text(text)
    if spoken:
        service = getattr(websocket.app.state, "reaction_service", None)
        reaction = await _select_reaction(service, text, spoken, user_message, situation)
        if reaction is not None:
            await websocket.send_json({**reaction.message(), "audio": False})


async def _stream_tts_over_ws(
    websocket: WebSocket | _RequestSocket, raw: str, user_message: str = "", situation: str = "",
    *, strip_stage_directions: bool = True,
) -> None:
    text = _spoken_text(raw) if strip_stage_directions else raw.strip()
    if not text:
        await websocket.send_json({"type": "audio_end"})
        return
    tts_service = websocket.app.state.tts_service
    if tts_service is None:
        await websocket.send_json({"type": "tts_error", "message": "TTS가 설정되지 않았습니다."})
        return

    reaction_service = getattr(websocket.app.state, "reaction_service", None)
    reaction = await _select_reaction(reaction_service, raw, text, user_message, situation)
    ref = reaction_service.ref_for(reaction) if reaction_service else None
    if ref is None and not await asyncio.to_thread(tts_service.is_configured):
        await websocket.send_json({"type": "tts_error", "message": "TTS가 설정되지 않았습니다."})
        return
    if reaction is not None:
        await websocket.send_json({**reaction.message(), "audio": True})

    def audio_chunks():
        if hasattr(tts_service, "synthesize_stream"):
            yield from tts_service.synthesize_stream(text, ref)
        else:
            yield tts_service.synthesize(text, ref)

    started = False
    try:
        async for payload in iterate_in_threadpool(audio_chunks()):
            if not payload:
                continue
            if not started:
                await websocket.send_json({"type": "audio_start", "format": "ogg"})
                started = True
            for i in range(0, len(payload), TTS_WS_CHUNK_BYTES):
                await websocket.send_json({
                    "type": "audio_chunk",
                    "data": base64.b64encode(payload[i : i + TTS_WS_CHUNK_BYTES]).decode("ascii"),
                })
    except TTSServiceError as e:
        await websocket.send_json({"type": "tts_error", "message": str(e)})
        return

    if not started:
        await websocket.send_json({"type": "tts_error", "message": "TTS 결과가 비어 있습니다."})
        return
    await websocket.send_json({"type": "audio_end"})


async def _stream_llm_over_ws(
    websocket: WebSocket | _RequestSocket,
    llm_service,
    user_message: str,
    *,
    messages: list | None = None,
    max_new_tokens: int = 200,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    await websocket.send_json({"type": "stream_start"})

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    cancelled = Event()

    def emit(item) -> None:
        if cancelled.is_set():
            return
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:
            cancelled.set()

    def producer() -> None:
        stream = None
        try:
            if messages is not None:
                stream = llm_service.chat_messages_stream(
                    messages,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
            else:
                stream = llm_service.chat_stream(
                    user_message,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
            for chunk in stream:
                if cancelled.is_set():
                    break
                emit(("chunk", chunk))
            emit(("done", None))
        except Exception as exc:
            emit(("error", exc))
        finally:
            if hasattr(stream, "close"):
                stream.close()

    Thread(target=producer, daemon=True).start()

    parts: list[str] = []
    has_text = False
    try:
        while True:
            kind, payload = await queue.get()
            if kind == "chunk":
                parts.append(payload)
                if not has_text:
                    if not payload.strip():
                        continue
                    has_text = True
                    payload = "".join(parts)
                await websocket.send_json({"type": "stream_chunk", "text": payload})
            elif kind == "done":
                break
            elif kind == "error":
                raise payload
    finally:
        cancelled.set()

    full_text = "".join(parts)
    if not has_text:
        raise RuntimeError("모델 응답이 비어 있습니다.")
    await websocket.send_json({"type": "stream_end", "message": full_text})
    return full_text


@dataclass(eq=False)
class WsSession:
    websocket: WebSocket
    llm_service: object
    idle: IdleState
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    conversation: Optional[Conversation] = None
    with_tts: bool = True
    tts_setting: Optional[bool] = None
    use_memory: bool = True
    reported_mode: Optional[str] = None
    tasks: set = field(default_factory=set)
    closed: bool = False

    @property
    def busy(self) -> bool:
        return self.lock.locked()


async def _session_conversation(session: WsSession) -> Optional[Conversation]:
    memory_service = await _memory_service_for(session.use_memory)
    if memory_service is None:
        return None
    if session.conversation is None:
        opening = asyncio.get_running_loop().run_in_executor(None, memory_service.open_conversation)
        try:
            conversation = await asyncio.shield(opening)
        except asyncio.CancelledError:
            def close_opened(task):
                if task.cancelled():
                    return
                try:
                    conversation = task.result()
                except Exception:
                    logger.exception("취소된 대화 생성 실패")
                    return
                Thread(target=conversation.close, args=(session.llm_service,), daemon=True).start()

            opening.add_done_callback(close_opened)
            raise
        if session.closed:
            Thread(target=conversation.close, args=(session.llm_service,), daemon=True).start()
            return None
        session.conversation = conversation
    return session.conversation


async def _proactive_messages(
    session: WsSession, trigger: IdleTrigger, now: datetime, values: Optional[Mapping[str, str]]
) -> Tuple[Optional[Conversation], List[Dict[str, str]]]:
    situation = situation_block(trigger, now, session.idle, values)
    cue = render_cue(trigger, now, session.idle, values)
    memory, messages = await _prepare_with_memory(
        lambda: _session_conversation(session),
        lambda conversation: conversation.prepare_proactive(
            now.date(), trigger.memory_query, situation, cue
        ),
    )
    if messages is not None:
        return memory, messages
    system = f"{MIKU_SYSTEM_PROMPT}\n{today_line(now.date())}\n\n{situation}"
    return memory, [
        {"role": "system", "content": system},
        {"role": "user", "content": cue},
    ]


async def speak_proactively(
    session: WsSession,
    trigger: IdleTrigger,
    policy: IdlePolicy,
    values: Optional[Mapping[str, str]] = None,
    started: Optional[asyncio.Future] = None,
) -> bool:
    if session.closed or session.busy:
        return False
    task = asyncio.current_task()
    if task not in session.tasks:
        session.tasks.add(task)
        task.add_done_callback(session.tasks.discard)
    async with session.lock:
        websocket, llm_service = session.websocket, session.llm_service
        if llm_service is None or not await asyncio.to_thread(llm_service.is_available):
            return False
        clock = get_idle_clock()
        now = clock.now()
        memory, messages = await _proactive_messages(session, trigger, now, values)
        if session.closed:
            return False
        await websocket.send_json({"type": "proactive_start", "trigger": trigger.id})
        if started is not None and not started.done():
            started.set_result("fired")
        try:
            text = (await _stream_llm_over_ws(
                websocket,
                llm_service,
                messages[-1]["content"],
                messages=messages,
                max_new_tokens=policy.max_new_tokens,
            )).strip()
            if not text:
                return False
            session.idle.on_proactive(clock.now(), trigger.id)
            if memory is not None:
                memory.after_proactive(text, trigger.id, llm_service)
            with_tts = session.tts_setting if session.tts_setting is not None else session.with_tts
            if with_tts:
                await _stream_tts_over_ws(websocket, text, situation=messages[-1]["content"])
            else:
                await _react_without_tts(websocket, text, situation=messages[-1]["content"])
            session.idle.on_miku(clock.now())
        finally:
            if not session.closed:
                await websocket.send_json({"type": "proactive_end"})
    return True


async def _idle_loop(session: WsSession, policy: IdlePolicy) -> None:
    clock = get_idle_clock()
    while True:
        await asyncio.sleep(policy.tick_s)
        trigger = choose_trigger(clock.now(), session.idle, policy, busy=session.busy)
        if trigger is None:
            continue
        try:
            await speak_proactively(session, trigger, policy)
        except Exception:
            logger.exception("선제 발화 실패 (%s)", trigger.id)


def _activity_sample(now: datetime) -> ActivitySample:
    return ActivitySample(
        now=now,
        input_idle_s=system_input_idle_s(),
        face=get_vision_service().face_present(),
    )


async def _react(
    session: WsSession, trigger: IdleTrigger, policy: IdlePolicy, values: Mapping[str, str]
) -> None:
    try:
        await speak_proactively(session, trigger, policy, values)
    except Exception:
        logger.exception("활동 반응 발화 실패 (%s)", trigger.id)


async def _activity_loop(session: WsSession, policy: IdlePolicy) -> None:
    clock = get_idle_clock()
    while True:
        now = clock.now()
        try:
            sample = await asyncio.to_thread(_activity_sample, now)
        except Exception:
            logger.exception("활동 상태 수집 실패")
            sample = ActivitySample(now=now, input_idle_s=None, face=None)
        activity, event = next_activity(session.idle.activity, sample, policy)
        session.idle.activity = activity
        if activity.mode != session.reported_mode:
            session.reported_mode = activity.mode
            try:
                await session.websocket.send_json({"type": "activity", "state": activity.mode})
            except Exception:
                return
        reaction = choose_reaction(event, activity, policy) if event is not None else None
        if reaction is not None:
            trigger, values = reaction
            blocked = reaction_blocked_reason(now, session.idle, policy, trigger, busy=session.busy)
            if blocked is None:
                task = asyncio.create_task(_react(session, trigger, policy, values))
                session.tasks.add(task)
                task.add_done_callback(session.tasks.discard)
            else:
                logger.info("활동 반응 건너뜀 (%s: %s)", trigger.id, blocked)
        await asyncio.sleep(policy.activity_tick_s)


async def _handle_chat(session: WsSession, data: dict) -> None:
    websocket, llm_service = _RequestSocket(session.websocket, data), session.llm_service
    user_message = data.get("message", "")

    if not user_message or (isinstance(user_message, str) and not user_message.strip()):
        await websocket.send_json({
            "type": "error",
            "message": "메시지가 비어있습니다."
        })
        return

    try:
        params = ChatRequest(
            message=user_message,
            **{
                key: data[key]
                for key in ("max_new_tokens", "temperature", "top_p")
                if key in data
            },
        )
    except ValidationError as e:
        await websocket.send_json({
            "type": "error",
            "message": f"잘못된 요청 파라미터: {e}"
        })
        return

    if llm_service is None or not await asyncio.to_thread(llm_service.is_available):
        await websocket.send_json({
            "type": "error",
            "message": "llama-server에 연결할 수 없습니다."
        })
        return

    session.idle.on_user(get_idle_clock().now())

    session.with_tts = bool(data.get("with_tts"))
    session.use_memory = bool(data.get("use_memory", True))

    try:
        gen_kwargs = {
            "max_new_tokens": params.max_new_tokens,
            "temperature": params.temperature,
            "top_p": params.top_p,
        }
        use_stream = data.get("stream", True)
        raw_message = user_message
        if data.get("use_vision", True):
            user_message = _with_vision_context(user_message)

        memory, prepared = await _prepare_with_memory(
            lambda: _session_conversation(session),
            lambda conversation: conversation.prepare(raw_message, llm_service, user_message),
        )
        insight, messages = prepared or (None, None)

        if use_stream:
            response = await _stream_llm_over_ws(
                websocket,
                llm_service,
                user_message,
                messages=messages,
                **gen_kwargs,
            )
        else:
            if messages is not None:
                response = await asyncio.to_thread(
                    llm_service.chat_messages, messages, **gen_kwargs
                )
            else:
                response = await asyncio.to_thread(
                    llm_service.chat, user_message, **gen_kwargs
                )
            if not response.strip():
                raise RuntimeError("모델 응답이 비어 있습니다.")
            await websocket.send_json({
                "type": "response",
                "message": response,
            })

        if memory is not None:
            memory.after_exchange(
                raw_message, response, llm_service,
                emotion=(insight or {}).get("숨은_감정"),
            )

        if data.get("with_tts"):
            await _stream_tts_over_ws(websocket, response, user_message=raw_message)
        else:
            await _react_without_tts(websocket, response, user_message=raw_message)

        session.idle.on_miku(get_idle_clock().now())

    except Exception as e:
        await websocket.send_json({
            "type": "error",
            "message": f"응답 생성 실패: {str(e)}"
        })


async def _receive_requests(session: WsSession, requests: asyncio.Queue) -> None:
    websocket = session.websocket
    while True:
        frame = await websocket.receive()
        if frame["type"] == "websocket.disconnect":
            return
        raw = frame.get("text")
        try:
            data = json.loads(raw) if raw is not None else None
        except ValueError:
            data = None
        if not isinstance(data, dict):
            await websocket.send_json({
                "type": "error",
                "message": "JSON 객체 형식의 텍스트 메시지만 받습니다.",
            })
            continue
        msg_type = data.get("type")
        if msg_type in ("chat", "tts"):
            try:
                requests.put_nowait(data)
            except asyncio.QueueFull:
                await _RequestSocket(websocket, data).send_json({
                    "type": "error", "message": "대기 중인 요청이 너무 많습니다.",
                })
            continue
        reply = _RequestSocket(websocket, data)
        if msg_type == "ping":
            await reply.send_json({"type": "pong"})
        elif msg_type == "settings":
            if isinstance(data.get("with_tts"), bool):
                session.tts_setting = data["with_tts"]
            else:
                await reply.send_json({"type": "error", "message": "with_tts에는 불리언 값이 필요합니다."})
        else:
            await reply.send_json({"type": "error", "message": "알 수 없는 메시지 유형입니다."})


async def _process_requests(session: WsSession, requests: asyncio.Queue) -> None:
    websocket = session.websocket
    while True:
        data = await requests.get()
        reply = _RequestSocket(websocket, data)
        request_id = data.get("request_id")
        tracked = data["type"] == "chat" and type(request_id) is int and request_id >= 0
        async with session.lock:
            if tracked:
                await websocket.send_json({"type": "request_start", "request_id": request_id})
            try:
                if data["type"] == "chat":
                    await _handle_chat(session, data)
                    continue
                text = data.get("text")
                if not isinstance(text, str) or not text.strip():
                    await reply.send_json({"type": "error", "message": "텍스트가 비어있습니다."})
                    continue
                try:
                    text = TTSRequest(text=text).text
                except ValidationError as e:
                    await reply.send_json({"type": "error", "message": f"잘못된 요청 파라미터: {e}"})
                    continue
                await _stream_tts_over_ws(reply, text.strip(), strip_stage_directions=False)
            except WebSocketDisconnect:
                session.closed = True
                raise
            except Exception as exc:
                await reply.send_json({"type": "error", "message": str(exc)})
            finally:
                if tracked and not session.closed:
                    await websocket.send_json({"type": "request_end", "request_id": request_id})


@router.websocket("/ws/chat")
async def websocket_endpoint(websocket: WebSocket):
    origin = websocket.headers.get("origin")
    allowed = getattr(websocket.app.state, "allowed_origins", [])
    if origin is None or origin not in allowed:
        await websocket.close(code=1008)
        return
    await websocket.accept()

    llm_service = websocket.app.state.llm_service
    session = WsSession(websocket, llm_service, IdleState(connected_at=get_idle_clock().now()))
    policy = load_policy()
    register_session(session)
    requests = asyncio.Queue(maxsize=MAX_PENDING_WS_REQUESTS)
    receiver = asyncio.create_task(_receive_requests(session, requests))
    worker = asyncio.create_task(_process_requests(session, requests))
    if policy.enabled:
        session.tasks.add(asyncio.create_task(_idle_loop(session, policy)))
    if policy.activity_enabled:
        session.tasks.add(asyncio.create_task(_activity_loop(session, policy)))
    try:
        done, _ = await asyncio.wait((receiver, worker), return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    except WebSocketDisconnect:
        print("WebSocket 연결 종료")
    except Exception as e:
        print(f"WebSocket error: {e}")
        try:
            await websocket.send_json({
                "type": "error",
                "message": str(e)
            })
        except Exception:
            pass
    finally:
        session.closed = True
        unregister_session(session)
        tasks = {receiver, worker, *session.tasks}
        for task in tasks:
            task.cancel()
        try:
            await asyncio.shield(asyncio.gather(*tasks, return_exceptions=True))
        finally:
            if session.conversation is not None:
                Thread(target=session.conversation.close, args=(llm_service,), daemon=True).start()


