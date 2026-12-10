import argparse
import asyncio
import io
import os
import sys
from pathlib import Path
from typing import Optional

SOVITS_ROOT = Path(__file__).resolve().parents[1] / "models" / "GPT-SoVITS-v3"

OGG_WRITE_BLOCK = 4096
INFER_QUEUE_TIMEOUT = 120.0

LANGUAGE_ALIASES = {
    "zh": "all_zh",
    "ja": "all_ja",
    "ko": "all_ko",
    "yue": "all_yue",
    "en": "en",
    "auto": "auto",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--sovits", default="SoVITS_weights_v3/miku_pjsk_e4_s3532_l32.pth")
    parser.add_argument("-g", "--gpt", default="GPT_weights_v3/miku_pjsk-e10.ckpt")
    parser.add_argument("-a", "--host", default="127.0.0.1")
    parser.add_argument("-p", "--port", type=int, default=9880)
    parser.add_argument("--sample-steps", type=int, default=32)
    return parser.parse_args()


args = parse_args()
os.chdir(SOVITS_ROOT)
sys.path[:0] = [str(SOVITS_ROOT), str(SOVITS_ROOT / "GPT_SoVITS"), str(SOVITS_ROOT / "GPT_SoVITS" / "BigVGAN")]
os.environ["version"] = "v3"
os.environ["gpt_path"] = args.gpt
os.environ["sovits_path"] = args.sovits
os.environ["language"] = "zh_CN"
sys.argv = [sys.argv[0]]

import anyio
import soundfile as sf
import uvicorn
from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

import inference_webui as webui

app = FastAPI()
infer_lock = asyncio.Lock()


class TTSBody(BaseModel):
    text: Optional[str] = None
    text_language: str = "ja"
    refer_wav_path: Optional[str] = None
    prompt_text: Optional[str] = None
    prompt_language: str = "ja"


def language_label(code: str) -> Optional[str]:
    value = LANGUAGE_ALIASES.get(code.lower(), code.lower())
    for label, mapped in webui.dict_language.items():
        if mapped == value:
            return label
    return None


def synthesize(text: str, text_language: str, refer_wav_path: str, prompt_text: str, prompt_language: str):
    result = None
    for result in webui.get_tts_wav(
        ref_wav_path=refer_wav_path,
        prompt_text=prompt_text,
        prompt_language=prompt_language,
        text=text,
        text_language=text_language,
        how_to_cut=webui.i18n("按标点符号切"),
        sample_steps=args.sample_steps,
    ):
        pass
    if result is None:
        raise RuntimeError("합성 결과가 비어 있습니다.")
    return result


def encode_ogg(sr, audio) -> bytes:
    buf = io.BytesIO()
    with sf.SoundFile(buf, "w", samplerate=sr, channels=1, format="OGG", subtype="VORBIS") as f:
        for i in range(0, len(audio), OGG_WRITE_BLOCK):
            f.write(audio[i : i + OGG_WRITE_BLOCK])
    return buf.getvalue()


async def cancel_on_disconnect(request: Request, scope: anyio.CancelScope) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass
    scope.cancel()


@app.get("/")
async def tts(
    request: Request,
    text: Optional[str] = Query(None),
    text_language: str = Query("ja"),
    refer_wav_path: Optional[str] = Query(None),
    prompt_text: Optional[str] = Query(None),
    prompt_language: str = Query("ja"),
):
    if not text or not refer_wav_path or not prompt_text:
        return JSONResponse({"message": "text, refer_wav_path, prompt_text 필요"}, status_code=400)
    text_label = language_label(text_language)
    prompt_label = language_label(prompt_language)
    if text_label is None or prompt_label is None:
        return JSONResponse({"message": "지원하지 않는 언어"}, status_code=400)
    owns_lock = False
    try:
        with anyio.move_on_after(INFER_QUEUE_TIMEOUT) as wait_scope:
            async with anyio.create_task_group() as watchers:
                watchers.start_soon(cancel_on_disconnect, request, wait_scope)
                await infer_lock.acquire()
                owns_lock = True
                watchers.cancel_scope.cancel()
        if anyio.current_time() >= wait_scope.deadline:
            return JSONResponse({"message": "합성 대기 시간이 초과되었습니다."}, status_code=503)
        if wait_scope.cancel_called or await request.is_disconnected():
            return Response(status_code=499)

        loop = asyncio.get_running_loop()
        work = loop.run_in_executor(
            None, synthesize, text, text_label, refer_wav_path, prompt_text, prompt_label
        )
        work.add_done_callback(lambda _: infer_lock.release())
        owns_lock = False
        sr, audio = await asyncio.shield(work)
        data = await asyncio.to_thread(encode_ogg, sr, audio)
    except Exception as e:
        return JSONResponse({"message": str(e)}, status_code=500)
    finally:
        if owns_lock:
            infer_lock.release()
    return Response(content=data, media_type="audio/ogg")


@app.post("/")
async def tts_post(request: Request, body: TTSBody):
    return await tts(
        request,
        text=body.text,
        text_language=body.text_language,
        refer_wav_path=body.refer_wav_path,
        prompt_text=body.prompt_text,
        prompt_language=body.prompt_language,
    )


if __name__ == "__main__":
    uvicorn.run(app, host=args.host, port=args.port)
