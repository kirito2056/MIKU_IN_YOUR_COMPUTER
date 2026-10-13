import asyncio
import base64
import json
import logging
from threading import Event, Thread

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from pydantic import ValidationError

from schemas.chat import ChatRequest, ChatResponse
from services.memory_service import get_memory_service
from services.tts_service import TTSServiceError
from services.vision_service import get_vision_service

router = APIRouter(tags=["chat"])
logger = logging.getLogger(__name__)

TTS_WS_CHUNK_BYTES = 48 * 1024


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


async def _memory_service_for(use_memory: bool):
    if not use_memory:
        return None
    return await asyncio.to_thread(get_memory_service)


_rest_conversation_lock = asyncio.Lock()


@router.post("/api/chat", response_model=ChatResponse)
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
                memory = await asyncio.to_thread(memory_service.default_conversation)
                insight, messages = await asyncio.to_thread(
                    memory.prepare, request.message, llm_service, message
                )
                response = await asyncio.to_thread(
                    llm_service.chat_messages, messages, **gen_kwargs
                )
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
    except Exception:
        logger.exception("REST 채팅 응답 생성 실패")
        raise HTTPException(status_code=500, detail="응답 생성 실패")


async def _stream_tts_over_ws(websocket: WebSocket, text: str) -> None:
    tts_service = websocket.app.state.tts_service
    if tts_service is None or not await asyncio.to_thread(tts_service.is_configured):
        await websocket.send_json({
            "type": "tts_error",
            "message": "TTS가 설정되지 않았습니다.",
        })
        return

    expression_service = getattr(websocket.app.state, "expression_service", None)
    expression = (
        await asyncio.to_thread(expression_service.try_pick, text)
        if expression_service is not None
        else None
    )
    if expression is not None:
        await websocket.send_json({
            "type": "expression",
            "motion": expression.motion,
            "emotion": expression.emotion,
        })

    try:
        audio = await asyncio.to_thread(
            tts_service.synthesize, text, expression.ref if expression else None
        )
    except TTSServiceError as e:
        await websocket.send_json({"type": "tts_error", "message": str(e)})
        return

    if not audio:
        await websocket.send_json({
            "type": "tts_error",
            "message": "TTS 결과가 비어 있습니다.",
        })
        return

    await websocket.send_json({"type": "audio_start", "format": "ogg"})
    for i in range(0, len(audio), TTS_WS_CHUNK_BYTES):
        chunk = audio[i : i + TTS_WS_CHUNK_BYTES]
        await websocket.send_json({
            "type": "audio_chunk",
            "data": base64.b64encode(chunk).decode("ascii"),
        })
    await websocket.send_json({"type": "audio_end"})


async def _stream_llm_over_ws(
    websocket: WebSocket,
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
            if stream is not None:
                stream.close()

    Thread(target=producer, daemon=True).start()

    parts: list[str] = []
    try:
        while True:
            kind, payload = await queue.get()
            if kind == "chunk":
                parts.append(payload)
                await websocket.send_json({"type": "stream_chunk", "text": payload})
            elif kind == "done":
                break
            elif kind == "error":
                raise payload
    finally:
        cancelled.set()

    full_text = "".join(parts)
    await websocket.send_json({"type": "stream_end", "message": full_text})
    return full_text


@router.websocket("/ws/chat")
async def websocket_endpoint(websocket: WebSocket):
    origin = websocket.headers.get("origin")
    allowed = getattr(websocket.app.state, "allowed_origins", [])
    if origin is None or origin not in allowed:
        await websocket.close(code=1008)
        return
    await websocket.accept()

    llm_service = websocket.app.state.llm_service
    if llm_service is None or not llm_service._is_loaded:
        await websocket.send_json({
            "type": "error",
            "message": "모델이 로드되지 않았습니다."
        })
        await websocket.close()
        return

    conversation = None
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                data = json.loads(raw)
            except ValueError:
                data = None
            if not isinstance(data, dict):
                await websocket.send_json({
                    "type": "error",
                    "message": "JSON 객체 형식의 메시지만 받습니다."
                })
                continue
            msg_type = data.get("type")

            if msg_type == "chat":
                user_message = data.get("message", "")

                if not user_message:
                    await websocket.send_json({
                        "type": "error",
                        "message": "메시지가 비어있습니다."
                    })
                    continue

                if not await asyncio.to_thread(llm_service.is_available):
                    await websocket.send_json({
                        "type": "error",
                        "message": "llama-server에 연결할 수 없습니다."
                    })
                    continue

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
                    continue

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

                    memory = None
                    memory_service = await _memory_service_for(
                        data.get("use_memory", True)
                    )
                    if memory_service is not None:
                        if conversation is None:
                            conversation = await asyncio.to_thread(
                                memory_service.open_conversation
                            )
                        memory = conversation
                    insight = None
                    messages = None
                    if memory is not None:
                        insight, messages = await asyncio.to_thread(
                            memory.prepare, raw_message, llm_service, user_message
                        )

                    if use_stream:
                        response = await _stream_llm_over_ws(
                            websocket,
                            llm_service,
                            user_message,
                            messages=messages,
                            **gen_kwargs,
                        )
                    elif messages is not None:
                        response = await asyncio.to_thread(
                            llm_service.chat_messages, messages, **gen_kwargs
                        )
                        await websocket.send_json({
                            "type": "response",
                            "message": response,
                        })
                    else:
                        response = await asyncio.to_thread(
                            llm_service.chat, user_message, **gen_kwargs
                        )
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
                        await _stream_tts_over_ws(websocket, response)

                except Exception as e:
                    await websocket.send_json({
                        "type": "error",
                        "message": f"응답 생성 실패: {str(e)}"
                    })

            elif msg_type == "tts":
                text = data.get("text")
                text = text.strip() if isinstance(text, str) else ""
                if not text:
                    await websocket.send_json({
                        "type": "error",
                        "message": "텍스트가 비어있습니다."
                    })
                    continue
                await _stream_tts_over_ws(websocket, text)

            elif msg_type == "ping":
                await websocket.send_json({"type": "pong"})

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
        if conversation is not None:
            Thread(target=conversation.close, args=(llm_service,), daemon=True).start()
