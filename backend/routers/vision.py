import asyncio
import os
import secrets
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from schemas.vision import (
    VisionCamerasResponse,
    VisionRunStatus,
    VisionStateResponse,
)
from services.vision_service import VisionServiceError, get_vision_service

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

CLIENT_HEADER_VALUE = "1"
basic_auth = HTTPBasic(auto_error=False)


async def require_vision_auth(
    credentials: Optional[HTTPBasicCredentials] = Depends(basic_auth),
):
    token = os.getenv("VISION_API_TOKEN", "")
    if not token:
        raise HTTPException(status_code=503, detail="VISION_API_TOKEN 설정이 필요합니다.")
    if credentials is None or not (
        secrets.compare_digest(credentials.username.encode("utf-8"), b"miku")
        and secrets.compare_digest(credentials.password.encode("utf-8"), token.encode("utf-8"))
    ):
        raise HTTPException(
            status_code=401,
            detail="비전 인증이 필요합니다.",
            headers={"WWW-Authenticate": 'Basic realm="Miku Vision"'},
        )


page_router = APIRouter(tags=["vision"], dependencies=[Depends(require_vision_auth)])
router = APIRouter(
    prefix="/api/vision", tags=["vision"], dependencies=[Depends(require_vision_auth)]
)


@page_router.get("/vision")
async def vision_monitor_page():
    return FileResponse(
        STATIC_DIR / "vision_monitor.html",
        headers={
            "X-Frame-Options": "DENY",
            "Content-Security-Policy": "frame-ancestors 'none'",
        },
    )


async def require_miku_client(x_miku_client: Optional[str] = Header(default=None)):
    if x_miku_client != CLIENT_HEADER_VALUE:
        raise HTTPException(status_code=403, detail="X-Miku-Client 헤더가 필요합니다.")


@router.post("/start", response_model=VisionRunStatus, dependencies=[Depends(require_miku_client)])
async def vision_start(camera_index: Optional[int] = None):
    service = get_vision_service()
    try:
        await asyncio.to_thread(service.start, camera_index=camera_index)
    except VisionServiceError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return VisionRunStatus(running=service.is_running, camera_index=service.camera_index)


@router.post("/stop", response_model=VisionRunStatus, dependencies=[Depends(require_miku_client)])
async def vision_stop():
    service = get_vision_service()
    if not await asyncio.to_thread(service.stop):
        raise HTTPException(
            status_code=503,
            detail="캡처 스레드가 아직 종료되지 않았습니다. 잠시 후 다시 시도하세요.",
        )
    return VisionRunStatus(running=service.is_running, camera_index=service.camera_index)


@router.post("/cameras", response_model=VisionCamerasResponse, dependencies=[Depends(require_miku_client)])
async def vision_cameras():
    service = get_vision_service()
    try:
        cameras, was_running = await asyncio.to_thread(service.probe)
    except VisionServiceError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return VisionCamerasResponse(
        cameras=cameras,
        was_running=was_running,
        current_index=service.camera_index,
    )


@router.get("/preview")
async def vision_preview():
    service = get_vision_service()
    if not service.is_running:
        raise HTTPException(status_code=503, detail="Vision이 실행 중이 아닙니다.")

    async def gen():
        last = None
        while service.is_running:
            jpeg = service.get_preview_jpeg()
            if jpeg is not None and jpeg is not last:
                last = jpeg
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                    + jpeg
                    + b"\r\n"
                )
            await asyncio.sleep(0.02)

    return StreamingResponse(
        gen(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


@router.get("/state", response_model=VisionStateResponse)
async def vision_state():
    service = get_vision_service()
    state, context_text = service.get_state_and_context()
    return VisionStateResponse(
        running=service.is_running,
        error=service.last_error,
        context_text=context_text,
        eye1=state,
    )
