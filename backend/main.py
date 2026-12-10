import asyncio
import os
import sys
from contextlib import AsyncExitStack, asynccontextmanager

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import HTTPConnection

load_dotenv()

from services import vision_service
from services.expression_service import get_expression_service
from services.llama_server import health_ok
from services.llamacpp_service import get_llamacpp_service
from services.memory_service import close_memory_service, get_memory_service
from services.reaction_service import build_reaction_service
from services.tagger_service import get_tagger_service, unload_tagger_service
from services.tts_service import get_tts_service
from services.vision_service import get_vision_service, VisionServiceError
from routers import chat, idle, tts, vision

DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "app://miku",
]
ALLOWED_HOSTS = ["127.0.0.1", "localhost", "testserver"]


def load_allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_ALLOWED_ORIGINS)
    return [o.strip() for o in raw.split(",") if o.strip()]


ALLOWED_ORIGINS = load_allowed_origins()


def initialize_chat_services():
    get_memory_service()
    expression_service = None
    try:
        expression_service = get_expression_service()
        print("✅ 응답 표현(모션·감정 음원) 임베딩 선택 준비 완료")
    except Exception as e:
        print(f"⚠️  응답 표현 임베딩 선택 비활성: {e}")
    tagger_service = None
    try:
        tagger_service = get_tagger_service()
        if tagger_service is None:
            print("⚠️  응답 태거 꺼짐 (TAGGER_ENABLED=false), 임베딩 선택만 사용")
    except Exception as e:
        print(f"⚠️  응답 태거 비활성 (임베딩 선택으로 폴백): {e}")
    try:
        return build_reaction_service(tagger_service, expression_service)
    except Exception as e:
        print(f"⚠️  응답 표현 비활성 (기본 모션·음원 사용): {e}")


async def model_available(llm_service) -> bool:
    if llm_service is None:
        return False
    if llm_service._is_loaded:
        return await asyncio.to_thread(llm_service.is_available)
    return await asyncio.to_thread(health_ok, llm_service.server_url)


async def reconnect_llm(connection: HTTPConnection):
    state = connection.app.state
    llm_service = state.llm_service
    if llm_service is None or llm_service._is_loaded:
        return
    if (
        connection.scope["type"] == "websocket"
        and connection.headers.get("origin") not in state.allowed_origins
    ):
        return
    if not await model_available(llm_service):
        return
    async with state.llm_connect_lock:
        if not llm_service._is_loaded:
            state.reaction_service = await asyncio.to_thread(initialize_chat_services)
            llm_service._is_loaded = True
            print("✅ llama-server 연결 완료!")


def stop_vision_if_initialized():
    service = vision_service._vision_service
    if service is not None:
        service.stop()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.tts_service = None
    try:
        tts_service = get_tts_service()
        tts_status = await asyncio.to_thread(tts_service.health_status)
        if tts_status["ready"]:
            print(f"✅ TTS 서비스 준비 완료 ({tts_service.base_url})")
        elif tts_status["configured"]:
            print(f"⚠️  TTS 참조 음원 OK, API 미연결 ({tts_service.base_url})")
        else:
            print("⚠️  TTS 참조 음원 미설정 (음성 합성 비활성)")
        app.state.tts_service = tts_service
    except Exception as e:
        print(f"⚠️  TTS 서비스 초기화 실패 (음성 합성 비활성): {e}")

    app.state.llm_service = None
    app.state.llm_connect_lock = asyncio.Lock()
    app.state.reaction_service = None
    async with AsyncExitStack() as cleanup:
        try:
            print("🚀 LLM 서비스 초기화 중... (llama.cpp)")
            llm_service = await asyncio.to_thread(get_llamacpp_service)
            app.state.llm_service = llm_service
            cleanup.callback(setattr, app.state, "llm_service", None)
            cleanup.push_async_callback(asyncio.to_thread, llm_service.unload_model)
            if llm_service._is_loaded:
                print("✅ LLM 서비스 준비 완료!")
            else:
                print("⚠️  llama-server 미연결 (LLAMA_AUTOSTART=false). /api/chat 요청 시 다시 연결합니다.")
        except Exception as e:
            print(f"⚠️  모델 로딩 실패: {e}")
            print("   API는 모델 없이 실행됩니다. /api/chat 엔드포인트는 사용할 수 없습니다.")

        cleanup.push_async_callback(asyncio.to_thread, unload_tagger_service)
        cleanup.push_async_callback(asyncio.to_thread, close_memory_service, app.state.llm_service)
        cleanup.push_async_callback(asyncio.to_thread, stop_vision_if_initialized)

        if app.state.llm_service is not None and app.state.llm_service._is_loaded:
            app.state.reaction_service = await asyncio.to_thread(initialize_chat_services)

        if os.getenv("VISION_AUTOSTART", "false").lower() == "true":
            try:
                await asyncio.to_thread(get_vision_service().start)
                print("Vision(Eye1) 웹캠 캡처 스레드 시작 요청 완료")
            except (VisionServiceError, ValueError) as e:
                print(f"⚠️  Vision 시작 실패: {e}")

        yield


app = FastAPI(title="MIKU IN YOUR COMPUTER (Backend)", lifespan=lifespan)
app.state.allowed_origins = ALLOWED_ORIGINS

app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router, dependencies=[Depends(reconnect_llm)])
app.include_router(idle.router)
app.include_router(tts.router)
app.include_router(vision.router)


@app.get("/vision", tags=["vision"], dependencies=[Depends(vision.require_vision_auth)])
async def vision_monitor_page():
    response = await vision.vision_monitor_page()
    response.headers["Content-Security-Policy"] = "frame-ancestors 'self'"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    return response


@app.get("/")
async def root(request: Request):
    llm_service = request.app.state.llm_service
    tts_service = request.app.state.tts_service
    tts_ready = tts_service is not None and (
        await asyncio.to_thread(tts_service.health_status)
    )["ready"]
    return {
        "message": "Miku Backend is running!",
        "platform": sys.platform,
        "model_loaded": await model_available(llm_service),
        "tts_ready": tts_ready,
    }


@app.get("/health")
async def health_check(request: Request):
    llm_service = request.app.state.llm_service
    tts_service = request.app.state.tts_service
    tts_status = (
        await asyncio.to_thread(tts_service.health_status) if tts_service else {"ready": False}
    )
    return {
        "status": "healthy",
        "model_loaded": await model_available(llm_service),
        "tts": tts_status,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
