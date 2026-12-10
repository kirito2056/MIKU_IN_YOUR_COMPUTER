import json
from pathlib import Path

import pytest

from evals import run_eval


@pytest.mark.parametrize("filename", ["2026-10-04_v5.json", "2026-10-04_v5_r2.json"])
def test_regrade_archived_scenarios_reports(filename, monkeypatch):
    monkeypatch.setattr(run_eval, "JUDGE", None)
    path = Path(__file__).resolve().parents[2] / "docs" / "changelog" / "evals" / filename
    report = run_eval.regrade(path)
    assert report["scenarios"]["memory"]["metrics"]["recall_total"] > 0
    assert report["summary"]["memory"]["recall_total"] > 0
    assert report["regraded_at"]


@pytest.mark.parametrize("schema", ["runs", "scenarios"])
def test_regrade_judge_uses_original_teaching_turns(tmp_path, monkeypatch, schema):
    original_teach = ["다음 달 여행지는 부산이야", "고양이 이름은 모카야"]
    question = run_eval.sc.MEMORY_RECALL[0]["ask"]
    result = {
        "passed": True,
        "metrics": {"checks": [{"ask": question}]},
        "turns": [
            *[{"user": message, "miku": "알겠어"} for message in original_teach],
            {"user": question, "miku": "모카야"},
        ],
    }
    run = {"memory": result}
    report = {schema: [run] if schema == "runs" else run}
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    judged_teach = []

    def judge(client, teach, ask, reply):
        judged_teach.append(teach)
        return False

    monkeypatch.setattr(run_eval, "JUDGE", object())
    monkeypatch.setattr(run_eval, "judge_reply", judge)
    monkeypatch.setattr(run_eval.sc, "MEMORY_TEACH", ["다음 달 여행지는 삿포로야"])
    regraded = run_eval.regrade(path)
    assert judged_teach == [original_teach]
    run = regraded["runs"][0] if schema == "runs" else regraded["scenarios"]
    assert run["memory"]["metrics"]["recall_passed"] == 1
