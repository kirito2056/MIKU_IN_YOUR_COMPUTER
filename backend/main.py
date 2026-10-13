import asyncio
import os
import sys
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware

load_dotenv()

from services.expression_service import get_expression_service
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    tts_service = get_tts_service()
    app.state.tts_service = tts_service
    tts_status = await asyncio.to_thread(tts_service.health_status)
    if tts_status["ready"]:
        print(f"✅ TTS 서비스 준비 완료 ({tts_service.base_url})")
    elif tts_status["configured"]:
        print(f"⚠️  TTS 참조 음원 OK, API 미연결 ({tts_service.base_url})")
    else:
        print("⚠️  TTS 참조 음원 미설정 (음성 합성 비활성)")

    app.state.llm_service = None
    try:
        print("🚀 LLM 서비스 초기화 중... (llama.cpp)")
        app.state.llm_service = await asyncio.to_thread(get_llamacpp_service)
        if app.state.llm_service._is_loaded:
            print("✅ LLM 서비스 준비 완료!")
        else:
            print("⚠️  llama-server 미연결 (LLAMA_AUTOSTART=false). /chat 엔드포인트는 사용할 수 없습니다.")
            app.state.llm_service = None
    except Exception as e:
        print(f"⚠️  모델 로딩 실패: {e}")
        print("   API는 모델 없이 실행됩니다. /chat 엔드포인트는 사용할 수 없습니다.")

    app.state.reaction_service = None
    if app.state.llm_service is not None:
        await asyncio.to_thread(get_memory_service)
        expression_service = None
        try:
            expression_service = await asyncio.to_thread(get_expression_service)
            print("✅ 응답 표현(모션·감정 음원) 임베딩 선택 준비 완료")
        except Exception as e:
            print(f"⚠️  응답 표현 임베딩 선택 비활성: {e}")
        tagger_service = None
        try:
            tagger_service = await asyncio.to_thread(get_tagger_service)
            if tagger_service is None:
                print("⚠️  응답 태거 꺼짐 (TAGGER_ENABLED=false), 임베딩 선택만 사용")
        except Exception as e:
            print(f"⚠️  응답 태거 비활성 (임베딩 선택으로 폴백): {e}")
        try:
            app.state.reaction_service = await asyncio.to_thread(
                build_reaction_service, tagger_service, expression_service
            )
        except Exception as e:
            print(f"⚠️  응답 표현 비활성 (기본 모션·음원 사용): {e}")

    if os.getenv("VISION_AUTOSTART", "false").lower() == "true":
        try:
            await asyncio.to_thread(get_vision_service().start)
            print("✅ Vision(Eye1) 서비스 시작 (웹캠 캡처 중)")
        except VisionServiceError as e:
            print(f"⚠️  Vision 시작 실패: {e}")

    yield

    await asyncio.to_thread(get_vision_service().stop)
    await asyncio.to_thread(close_memory_service, app.state.llm_service)
    await asyncio.to_thread(unload_tagger_service)
    if app.state.llm_service is not None:
        app.state.llm_service.unload_model()
        app.state.llm_service = None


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

app.include_router(chat.router)
app.include_router(idle.router)
app.include_router(tts.router)
app.include_router(vision.router)
app.include_router(vision.page_router)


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
        "model_loaded": llm_service is not None and llm_service._is_loaded,
        "tts_ready": tts_ready,
    }


@app.get("/health")
async def health_check(request: Request):
    llm_service = request.app.state.llm_service
    tts_service = request.app.state.tts_service
    tts_status = (
        await asyncio.to_thread(tts_service.health_status) if tts_service else {"ready": False}
    )
    model_loaded = llm_service is not None and await asyncio.to_thread(llm_service.is_available)
    return {
        "status": "healthy",
        "model_loaded": model_loaded,
        "tts": tts_status,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
