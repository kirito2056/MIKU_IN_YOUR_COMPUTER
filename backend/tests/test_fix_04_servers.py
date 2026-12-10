import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests

from evals import run_eval


def test_serving_model_uses_remote_model_path(monkeypatch):
    get = Mock(return_value=Mock(json=lambda: {"model_path": "/models/v5.gguf"}))
    monkeypatch.setattr(run_eval.requests, "get", get)
    llm = SimpleNamespace(server_url="http://model", gguf_path="v6.gguf")
    assert run_eval.serving_model(llm) == "v5.gguf"
    get.assert_called_once_with("http://model/props", timeout=10)


def test_serving_model_falls_back_to_models_endpoint(monkeypatch):
    get = Mock(side_effect=[
        Mock(json=lambda: {}),
        Mock(json=lambda: {"data": [{"id": "v5.gguf"}]}),
    ])
    monkeypatch.setattr(run_eval.requests, "get", get)
    assert run_eval.serving_model(SimpleNamespace(server_url="http://model")) == "v5.gguf"


def test_serving_model_reports_unknown_when_metadata_unavailable(monkeypatch):
    monkeypatch.setattr(run_eval.requests, "get", Mock(side_effect=requests.Timeout))
    llm = SimpleNamespace(server_url="http://model", gguf_path="v6.gguf")
    assert run_eval.serving_model(llm) == "unknown"


def test_overlapping_service_users_hold_shutdown_until_released(tmp_path, monkeypatch):
    owner_ready = threading.Event()
    borrower_ready = threading.Event()
    shutdown_started = threading.Event()
    stopped = threading.Event()
    owner_llm, borrower_llm = Mock(), Mock()
    owner_embed, borrower_embed = Mock(), Mock()
    borrower_llm._server._proc = borrower_embed._server._proc = None
    monkeypatch.setattr(run_eval.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(run_eval, "get_llamacpp_service", Mock(side_effect=[owner_llm, borrower_llm]))
    monkeypatch.setattr(run_eval, "get_embedding_service", Mock(side_effect=[owner_embed, borrower_embed]))
    unload_embeddings = Mock(side_effect=stopped.set)
    monkeypatch.setattr(run_eval, "unload_embedding_service", unload_embeddings)
    release = run_eval._release_service

    def release_service(service, path, unload):
        if service is owner_embed:
            shutdown_started.set()
        release(service, path, unload)

    def owner():
        with run_eval.evaluation_servers():
            owner_ready.set()
            assert borrower_ready.wait(5)

    monkeypatch.setattr(run_eval, "_release_service", release_service)
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(owner)
        assert owner_ready.wait(5)
        with run_eval.evaluation_servers() as llm:
            assert llm is borrower_llm
            borrower_ready.set()
            assert shutdown_started.wait(5)
            assert not stopped.wait(0.05)
            owner_llm.unload_model.assert_not_called()
        task.result(timeout=5)
    owner_llm.unload_model.assert_called_once_with()
    assert unload_embeddings.call_count == 2


def test_embedding_start_failure_releases_owned_llm(tmp_path, monkeypatch):
    llm = Mock()
    monkeypatch.setattr(run_eval.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(run_eval, "get_llamacpp_service", lambda: llm)
    monkeypatch.setattr(run_eval, "get_embedding_service", Mock(side_effect=RuntimeError("embedding startup")))
    with pytest.raises(RuntimeError, match="embedding startup"):
        with run_eval.evaluation_servers():
            pytest.fail("startup should fail")
    llm.unload_model.assert_called_once_with()
