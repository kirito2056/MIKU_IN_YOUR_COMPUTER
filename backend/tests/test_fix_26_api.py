import asyncio
import importlib.util
import os
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from starlette.requests import Request


@pytest.fixture
def api(monkeypatch):
    webui = ModuleType("inference_webui")
    webui.dict_language = {"Japanese": "all_ja"}
    path = Path(__file__).resolve().parents[1] / "scripts" / "sovits_v3_api.py"
    spec = importlib.util.spec_from_file_location("fix_26_api", path)
    module = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as startup:
        startup.setitem(sys.modules, "soundfile", ModuleType("soundfile"))
        startup.setitem(sys.modules, "inference_webui", webui)
        startup.setattr(os, "chdir", lambda path: None)
        startup.setattr(sys, "argv", [str(path)])
        startup.setattr(sys, "path", list(sys.path))
        for name in ("version", "gpt_path", "sovits_path", "language"):
            startup.setenv(name, os.environ.get(name, ""))
        spec.loader.exec_module(module)
    module.encode_ogg = lambda samplerate, audio: audio
    return module


class Client:
    def __init__(self):
        self.disconnected = asyncio.Event()
        self.waiting = asyncio.Event()
        self.request = Request({"type": "http"}, self.receive)
        self.body_sent = False

    async def receive(self):
        if not self.body_sent:
            self.body_sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        self.waiting.set()
        await self.disconnected.wait()
        return {"type": "http.disconnect"}


@pytest.fixture
def inference(api, monkeypatch):
    state = SimpleNamespace(started=threading.Event(), release=threading.Event(), calls=[])

    def synthesize(text, *args):
        state.calls.append(text)
        if text == "active":
            state.started.set()
            if not state.release.wait(timeout=3):
                raise RuntimeError("test inference was not released")
        return 24000, b"ogg audio"

    monkeypatch.setattr(api, "synthesize", synthesize)
    return state


async def call_tts(api, request, text):
    return await api.tts(
        request=request,
        text=text,
        text_language="ja",
        refer_wav_path="reference.wav",
        prompt_text="reference",
        prompt_language="ja",
    )


async def wait_until_started(started):
    async def wait():
        while not started.is_set():
            await asyncio.sleep(0.001)

    await asyncio.wait_for(wait(), timeout=1)


@pytest.mark.parametrize("expired", [False, True])
def test_abandoned_queued_request_skips_inference_and_next_request_succeeds(api, inference, monkeypatch, expired):
    monkeypatch.setattr(api, "INFER_QUEUE_TIMEOUT", 0.02 if expired else 1.0)

    async def run():
        active = asyncio.create_task(call_tts(api, Client().request, "active"))
        try:
            await wait_until_started(inference.started)
            client = Client()
            queued = asyncio.create_task(call_tts(api, client.request, "abandoned"))
            await asyncio.wait_for(client.waiting.wait(), timeout=1)
            if not expired:
                client.disconnected.set()
            response = await asyncio.wait_for(queued, timeout=1)
            assert response.status_code == (503 if expired else 499)
            assert inference.calls == ["active"]
        finally:
            inference.release.set()
            await asyncio.wait_for(active, timeout=1)
        response = await asyncio.wait_for(call_tts(api, Client().request, "next"), timeout=1)
        assert response.status_code == 200
        assert response.body == b"ogg audio"
        assert inference.calls == ["active", "next"]

    asyncio.run(run())


def test_cancelled_queued_request_skips_inference(api, inference):
    async def run():
        active = asyncio.create_task(call_tts(api, Client().request, "active"))
        try:
            await wait_until_started(inference.started)
            client = Client()
            queued = asyncio.create_task(call_tts(api, client.request, "cancelled"))
            await asyncio.wait_for(client.waiting.wait(), timeout=1)
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued
        finally:
            inference.release.set()
            await asyncio.wait_for(active, timeout=1)
        response = await asyncio.wait_for(call_tts(api, Client().request, "next"), timeout=1)
        assert response.status_code == 200
        assert inference.calls == ["active", "next"]

    asyncio.run(run())


def test_cancelled_active_request_holds_inference_slot_until_work_finishes(api, inference):
    async def run():
        active = asyncio.create_task(call_tts(api, Client().request, "active"))
        try:
            await wait_until_started(inference.started)
            active.cancel()
            with pytest.raises(asyncio.CancelledError):
                await active
            client = Client()
            following = asyncio.create_task(call_tts(api, client.request, "next"))
            await asyncio.wait_for(client.waiting.wait(), timeout=1)
            assert inference.calls == ["active"]
        finally:
            inference.release.set()
        response = await asyncio.wait_for(following, timeout=1)
        assert response.status_code == 200
        assert response.body == b"ogg audio"
        assert inference.calls == ["active", "next"]

    asyncio.run(run())


def test_post_body_is_synthesized_without_query_string(api, inference):
    from fastapi.testclient import TestClient

    with TestClient(api.app) as client:
        response = client.post("/", json={
            "text": "next",
            "text_language": "ja",
            "refer_wav_path": "reference.wav",
            "prompt_text": "reference",
            "prompt_language": "ja",
        })
    assert response.status_code == 200
    assert response.content == b"ogg audio"
    assert response.request.url.query == b""
    assert inference.calls == ["next"]


def test_post_body_without_text_is_rejected_before_inference(api, inference):
    from fastapi.testclient import TestClient

    with TestClient(api.app) as client:
        response = client.post("/", json={"refer_wav_path": "reference.wav", "prompt_text": "reference"})
    assert response.status_code == 400
    assert inference.calls == []
