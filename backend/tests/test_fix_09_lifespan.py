import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI, Request

import main
from services import tts_service, vision_service


@pytest.fixture
def services(monkeypatch):
    llm = Mock(_is_loaded=True)
    llm.is_available.return_value = True
    tts = Mock(base_url="http://unused")
    tts.health_status.return_value = {"ready": False, "configured": False}
    memory_close = Mock()
    tagger_unload = Mock()
    monkeypatch.setenv("VISION_AUTOSTART", "false")
    monkeypatch.setattr(main, "get_tts_service", Mock(return_value=tts))
    monkeypatch.setattr(main, "get_llamacpp_service", Mock(return_value=llm))
    monkeypatch.setattr(main, "get_memory_service", Mock(return_value=None))
    monkeypatch.setattr(main, "get_expression_service", Mock(return_value=None))
    monkeypatch.setattr(main, "get_tagger_service", Mock(return_value=None))
    monkeypatch.setattr(main, "build_reaction_service", Mock(return_value=None))
    monkeypatch.setattr(main, "close_memory_service", memory_close)
    monkeypatch.setattr(main, "unload_tagger_service", tagger_unload)
    monkeypatch.setattr(vision_service, "_vision_service", None)
    return SimpleNamespace(
        app=FastAPI(), llm=llm, memory_close=memory_close,
        tagger_unload=tagger_unload,
    )


def test_tts_initialization_failure_allows_status_endpoints(services, monkeypatch):
    monkeypatch.setattr(tts_service.TTSService, "from_env", Mock(side_effect=ValueError("TTS 설정 오류")))
    monkeypatch.setattr(tts_service, "_tts_service", None)
    monkeypatch.setattr(main, "get_tts_service", tts_service.get_tts_service)

    async def exercise():
        async with main.lifespan(services.app):
            assert services.app.state.tts_service is None
            request = Request({"type": "http", "app": services.app})
            assert (await main.root(request))["tts_ready"] is False
            assert (await main.health_check(request))["tts"]["ready"] is False

    asyncio.run(exercise())
    services.llm.unload_model.assert_called_once()


@pytest.mark.parametrize("autostart", ["true", "false"])
def test_invalid_vision_fps_preserves_lifecycle(services, monkeypatch, autostart):
    monkeypatch.setenv("VISION_FPS", "invalid")
    monkeypatch.setenv("VISION_AUTOSTART", autostart)
    getter = Mock(wraps=vision_service.get_vision_service)
    monkeypatch.setattr(main, "get_vision_service", getter)

    async def exercise():
        async with main.lifespan(services.app):
            assert services.app.state.llm_service is services.llm

    asyncio.run(exercise())
    assert getter.call_count == (1 if autostart == "true" else 0)
    services.llm.unload_model.assert_called_once()


def test_startup_failure_still_unloads_llm_off_event_loop(services, monkeypatch):
    monkeypatch.setattr(main, "get_memory_service", Mock(side_effect=RuntimeError("memory init")))
    unload_threads = []
    services.llm.unload_model.side_effect = lambda: unload_threads.append(threading.get_ident())

    async def exercise():
        loop_thread = threading.get_ident()
        with pytest.raises(RuntimeError, match="memory init"):
            async with main.lifespan(services.app):
                pytest.fail("startup should fail")
        assert len(unload_threads) == 1
        assert unload_threads[0] != loop_thread

    asyncio.run(exercise())


@pytest.mark.parametrize("failing_cleanup", ["vision", "memory", "tagger"])
def test_cleanup_failure_still_runs_remaining_cleanup(services, monkeypatch, failing_cleanup):
    camera = Mock()
    cleanup = {
        "vision": camera.stop,
        "memory": services.memory_close,
        "tagger": services.tagger_unload,
    }
    cleanup[failing_cleanup].side_effect = RuntimeError("cleanup failed")

    async def exercise():
        with pytest.raises(RuntimeError, match="cleanup failed"):
            async with main.lifespan(services.app):
                monkeypatch.setattr(vision_service, "_vision_service", camera)

    asyncio.run(exercise())
    camera.stop.assert_called_once()
    services.memory_close.assert_called_once_with(services.llm)
    services.tagger_unload.assert_called_once()
    services.llm.unload_model.assert_called_once()


def test_vision_start_log_does_not_claim_capture_ready(services, monkeypatch, capsys):
    monkeypatch.setenv("VISION_AUTOSTART", "true")
    camera = Mock(last_error="camera open failed", is_running=False)
    monkeypatch.setattr(main, "get_vision_service", Mock(return_value=camera))
    monkeypatch.setattr(vision_service, "_vision_service", camera)

    async def exercise():
        async with main.lifespan(services.app):
            pass

    asyncio.run(exercise())
    camera.start.assert_called_once()
    assert "웹캠 캡처 중" not in capsys.readouterr().out
