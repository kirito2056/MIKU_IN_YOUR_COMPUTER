import asyncio

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from schemas.tts import TTSRequest
from services.tts_service import TTSServiceError

router = APIRouter(prefix="/api/tts", tags=["tts"])


@router.get("/health")
async def tts_health(request: Request):
    tts_service = request.app.state.tts_service
    if tts_service is None:
        return {"configured": False, "api_reachable": False, "ready": False}
    return await asyncio.to_thread(tts_service.health_status)


@router.post("/synthesize")
async def tts_synthesize(request: Request, body: TTSRequest):
    tts_service = request.app.state.tts_service
    if tts_service is None or not await asyncio.to_thread(tts_service.is_configured):
        raise HTTPException(
            status_code=503,
            detail="TTS가 설정되지 않았습니다. TTS_REF_WAV_PATH 또는 sliced.list 확인.",
        )

    stream = tts_service.synthesize_stream(body.text)
    try:
        first = await asyncio.to_thread(next, stream, b"")
    except TTSServiceError as e:
        raise HTTPException(status_code=503, detail=str(e))

    def iter_audio():
        try:
            if first:
                yield first
            yield from stream
        finally:
            stream.close()

    return StreamingResponse(iter_audio(), media_type="audio/ogg")
