import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

with mock.patch("dotenv.load_dotenv"):
    from evals import run_eval
from evals import scenarios as sc


def episode_report(asks):
    return {
        "runs": [
            {
                "episode": {
                    "passed": True,
                    "metrics": {"recall_passed": 0, "recall_total": 0, "checks": []},
                    "turns": [{"user": ask, "miku": "몰라"} for ask in asks],
                }
            }
        ]
    }


class RegradeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        patches = [
            mock.patch.dict(os.environ),
            mock.patch.object(run_eval, "JUDGE", None),
            mock.patch("builtins.print"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("EVAL_JUDGE_URL", None)

    def write(self, report):
        path = self.folder / "report.json"
        path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        return path

    def run_main(self, report):
        path = self.write(report)
        argv = ["run_eval.py", "--regrade", str(path), "--out", str(self.folder / "out.json")]
        with mock.patch.object(sys, "argv", argv):
            return run_eval.main()

    def test_questions_missing_from_report_fail_and_stay_in_total(self):
        report = run_eval.regrade(self.write(episode_report(["예전에만 있던 질문"])))
        result = report["runs"][0]["episode"]
        self.assertFalse(result["passed"])
        self.assertEqual(result["metrics"]["recall_total"], len(sc.EPISODE_RECALL))
        self.assertEqual(result["metrics"]["recall_passed"], 0)
        self.assertTrue(all(c["missing"] for c in result["metrics"]["checks"]))
        self.assertEqual(report["summary"]["episode"]["pass_rate"], "0/1")

    def test_asked_questions_are_graded_from_the_reply(self):
        report = run_eval.regrade(self.write(episode_report([c["ask"] for c in sc.EPISODE_RECALL])))
        checks = report["runs"][0]["episode"]["metrics"]["checks"]
        self.assertEqual(len(checks), len(sc.EPISODE_RECALL))
        self.assertFalse(any(c.get("missing") for c in checks))
        self.assertEqual([c["miku"] for c in checks], ["몰라"] * len(checks))

    def test_exit_code_follows_regraded_result(self):
        passing = {"runs": [{"long_chat": {"passed": True, "metrics": {}, "turns": []}}]}
        failing = {"runs": [{"long_chat": {"passed": False, "metrics": {}, "turns": []}}]}
        self.assertEqual(self.run_main(passing), 0)
        self.assertEqual(self.run_main(failing), 1)
        self.assertEqual(self.run_main(episode_report(["예전에만 있던 질문"])), 1)

    def test_scenarios_report_counts_missing_questions_and_sets_exit_code(self):
        stale = {"scenarios": episode_report(["예전에만 있던 질문"])["runs"][0]}
        result = run_eval.regrade(self.write(stale))["scenarios"]["episode"]
        self.assertFalse(result["passed"])
        self.assertEqual(result["metrics"]["recall_total"], len(sc.EPISODE_RECALL))
        self.assertTrue(all(c["missing"] for c in result["metrics"]["checks"]))
        passing = {"scenarios": {"long_chat": {"passed": True, "metrics": {}, "turns": []}}}
        failing = {"scenarios": {"long_chat": {"passed": False, "metrics": {}, "turns": []}}}
        self.assertEqual(self.run_main(passing), 0)
        self.assertEqual(self.run_main(failing), 1)
        self.assertEqual(self.run_main(stale), 1)


if __name__ == "__main__":
    unittest.main()
