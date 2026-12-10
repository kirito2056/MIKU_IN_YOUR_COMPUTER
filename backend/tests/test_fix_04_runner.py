import json
from unittest.mock import Mock

import pytest

from evals import run_eval


def completed_scenario(llm, device_id):
    turn = {"analysis_s": 1.0, "analysis_skipped": False, "analysis_failed": False, "reply_s": 2.0}
    return {"passed": True, "metrics": {}, "turns": [turn]}


@pytest.fixture
def runner(monkeypatch, tmp_path):
    llm = Mock()
    unload_embeddings = Mock()
    monkeypatch.delenv("EVAL_JUDGE_URL", raising=False)
    monkeypatch.setattr(run_eval, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run_eval.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(run_eval, "get_embedding_service", Mock())
    monkeypatch.setattr(run_eval, "get_llamacpp_service", lambda: llm)
    monkeypatch.setattr(run_eval, "unload_embedding_service", unload_embeddings)
    monkeypatch.setattr(run_eval, "serving_model", lambda service: "served-v5.gguf")
    return llm, unload_embeddings


def test_completed_scenarios_survive_judge_failure(monkeypatch, tmp_path, runner):
    llm, unload_embeddings = runner
    episode = Mock(side_effect=[completed_scenario(None, None), TimeoutError("judge")])
    monkeypatch.setattr(run_eval, "SCENARIOS", {"memory": completed_scenario, "episode": episode})
    monkeypatch.setattr(run_eval.sys, "argv", ["run_eval", "--repeat", "2"])

    def check_before_delete(prefix):
        report, = tmp_path.glob("*.json")
        saved = json.loads(report.read_text(encoding="utf-8"))
        assert saved["model"] == "served-v5.gguf"
        assert saved["complete"] is False
        assert [list(run) for run in saved["runs"]] == [["memory", "episode"], ["memory"]]
        assert saved["summary"]["memory"]["pass_rate"] == "2/2"
        assert saved["summary"]["episode"]["pass_rate"] == "1/1"
        assert saved["latency"]["turns"] == 3

    cleanup = Mock(side_effect=check_before_delete)
    monkeypatch.setattr(run_eval, "cleanup", cleanup)
    with pytest.raises(TimeoutError, match="judge"):
        run_eval.main()
    cleanup.assert_called_once()
    llm.unload_model.assert_called_once_with()
    unload_embeddings.assert_called_once_with()


def test_cleanup_failure_preserves_report_and_releases_servers(monkeypatch, tmp_path, runner):
    llm, unload_embeddings = runner
    monkeypatch.setattr(run_eval, "SCENARIOS", {"memory": completed_scenario})
    monkeypatch.setattr(run_eval.sys, "argv", ["run_eval"])
    monkeypatch.setattr(run_eval, "cleanup", Mock(side_effect=ConnectionError("cleanup")))
    with pytest.raises(ConnectionError, match="cleanup"):
        run_eval.main()
    report, = tmp_path.glob("*.json")
    assert json.loads(report.read_text(encoding="utf-8"))["complete"] is True
    llm.unload_model.assert_called_once_with()
    unload_embeddings.assert_called_once_with()


@pytest.mark.parametrize("args", [["--only", "memory", "memory"], ["--repeat", "0"], ["--repeat", "-1"]])
def test_invalid_args_rejected_before_service_start(monkeypatch, args):
    get_service = Mock()
    monkeypatch.setattr(run_eval, "get_llamacpp_service", get_service)
    monkeypatch.setattr(run_eval.sys, "argv", ["run_eval", *args])
    with pytest.raises(SystemExit) as error:
        run_eval.main()
    assert error.value.code == 2
    get_service.assert_not_called()
