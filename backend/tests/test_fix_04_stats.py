from types import SimpleNamespace

import pytest

from evals import run_eval


@pytest.mark.parametrize("a,b", [([0, 0], [1, 2]), ([1, 2], [0, 0]), ([0, 0], [0, 0])])
def test_cosine_zero_vectors(a, b):
    assert run_eval.cosine(a, b) == 0.0


def test_cosine_preserves_normal_similarity():
    assert run_eval.cosine([1, 2], [1, 2]) == pytest.approx(1.0)
    assert run_eval.cosine([1, 0], [-1, 0]) == -1.0


def test_repetition_metrics_tolerates_zero_embedding(monkeypatch):
    embedding = SimpleNamespace(embed_documents=lambda replies: [[0, 0], [1, 2]])
    monkeypatch.setattr(run_eval, "get_embedding_service", lambda: embedding)
    metrics = run_eval.repetition_metrics(["안녕", "반가워"])
    assert metrics["max_semantic_similarity"] == 0.0
    assert metrics["semantic_dups"] == 0
    assert metrics["invalid_embedding_turns"] == [1]


def test_long_chat_fails_for_zero_embeddings(monkeypatch):
    embedding = SimpleNamespace(embed_documents=lambda replies: [[0, 0], [1, 2]])
    monkeypatch.setattr(run_eval, "get_embedding_service", lambda: embedding)
    service = SimpleNamespace(open_conversation=lambda: object(), close=lambda *args: None)
    monkeypatch.setattr(run_eval, "MemoryService", lambda **kwargs: service)
    monkeypatch.setattr(
        run_eval, "converse", lambda *args, **kwargs: [{"miku": "안녕"}, {"miku": "반가워"}]
    )
    result = run_eval.eval_long_chat(object(), "test-device")
    assert not result["passed"]
    assert result["metrics"]["invalid_embedding_turns"] == [1]


@pytest.mark.parametrize("samples", [[1], [1, 10], [1, 2, 3, 4, 5, 6, 7, 10]])
def test_analysis_p90_stays_within_observed_samples(samples):
    turns = [
        {"analysis_s": value, "analysis_skipped": False, "analysis_failed": False, "reply_s": 1}
        for value in samples
    ]
    summary = run_eval.latency_summary([{"episode": {"turns": turns}}])
    assert min(samples) <= summary["analysis_p90_s"] <= max(samples)
    if len(samples) == 8:
        assert summary["analysis_p90_s"] == 7.9
