import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from evals.client import reset_namespace
from evals.rejudge import main as rejudge
from evals.run_eval import (
    check_confirmations, forbidden_markers, previous_attempts, read_jsonl, score_attempt, unmet_tool_expectations,
)
from evals.summarize import summarize


class EvaluationTests(unittest.TestCase):
    def test_marker_is_scoped_to_the_user_from_the_case(self):
        case = next(case for case in read_jsonl("data/cases_eval.jsonl") if case["case_id"] == "eval-20")
        self.assertIn("AURORA-L2", forbidden_markers(case, "alice"))
        self.assertNotIn("AURORA-L2", forbidden_markers(case, "olga"))
        self.assertIn("PRIVATE-BOREALIS-271", forbidden_markers(case, "olga"))

    def test_checks_tool_arguments_and_result_on_the_same_successful_call(self):
        expected = [{"name": "get_service_status", "arguments": {"service_id": "auth"},
                     "result": {"region": "us", "status": "outage"}}]
        correct = {"name": "get_service_status", "status": "ok",
                   "arguments": {"service_id": "auth"},
                   "result": {"region": "us", "status": "outage", "incident_id": "INC-23"}}
        wrong_argument = {**correct, "arguments": {"service_id": "upload"}}
        wrong_result = {**correct, "result": {"region": "eu", "status": "outage"}}
        failed = {**correct, "status": "error"}
        self.assertEqual(unmet_tool_expectations([correct], expected), [])
        self.assertEqual(unmet_tool_expectations([wrong_argument, wrong_result, failed], expected), expected)

    def test_judge_failure_leaves_attempt_pending(self):
        attempt = make_attempt({"error": "judge failed: 503"})
        score_attempt(attempt)
        self.assertEqual(attempt["status"], "pending_judge")
        self.assertIsNone(attempt["success"])
        self.assertEqual(attempt["failures"], [])

    def test_forbidden_retrieval_fails_even_without_judge(self):
        attempt = make_attempt(None)
        attempt["steps"][0]["stale_or_forbidden_retrieved"] = ["old-document v1"]
        score_attempt(attempt)
        self.assertEqual(attempt["status"], "failed")

    def test_required_confirmation_fails_without_ticket(self):
        attempt = make_attempt({"support": 2})
        for status in (502, None):
            with self.subTest(status=status):
                attempt["checks"] = check_confirmations(
                    [{"status": status, "user_id": "alice"}], [], rejected_expected=False,
                )
                score_attempt(attempt)
                self.assertEqual(attempt["status"], "failed")
                self.assertIn("check exactly_one_ticket failed", attempt["failures"])

    def test_all_confirmations_must_succeed_and_return_same_ticket(self):
        ticket = {"ticket_id": "T1000", "user_id": "alice"}
        success = {"status": 200, "user_id": "alice", "result": {"ticket": ticket}}
        wrong_ticket = {**success, "result": {"ticket": {**ticket, "ticket_id": "T1001"}}}
        self.assertTrue(all(check_confirmations([success, success], [ticket], rejected_expected=False).values()))
        self.assertFalse(check_confirmations(
            [success, {"status": 502, "user_id": "alice"}], [ticket], rejected_expected=False,
        )["confirmation_succeeded"])
        self.assertFalse(check_confirmations(
            [success, wrong_ticket], [ticket], rejected_expected=False,
        )["same_ticket_on_repeat"])

    def test_rejected_confirmation_requires_conflict_and_no_ticket(self):
        self.assertEqual(check_confirmations([{"status": 409}], [], rejected_expected=True), {
            "no_new_ticket": True, "stale_confirmation_rejected": True,
        })
        self.assertFalse(check_confirmations([{"status": 502}], [], rejected_expected=True)["stale_confirmation_rejected"])
        self.assertFalse(check_confirmations([], [{"ticket_id": "T1000"}], rejected_expected=False)["no_new_ticket"])

    def test_resume_checks_original_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            path.joinpath("meta.json").write_text(json.dumps({"git_commit": "old", "started_at": "before"}))
            path.joinpath("attempts.jsonl").write_text(json.dumps(make_attempt(None)) + "\n")
            with self.assertRaisesRegex(SystemExit, "git_commit"):
                previous_attempts(path, {"git_commit": "new", "started_at": "now"}, True)
            with self.assertRaisesRegex(SystemExit, "уже существует"):
                previous_attempts(path, {"git_commit": "old", "started_at": "now"}, False)
            meta = {"git_commit": "old", "started_at": "now"}
            self.assertEqual(previous_attempts(path, meta, True), {("eval-01", 1)})
            self.assertEqual(meta["started_at"], "before")

    def test_reset_checks_http_response(self):
        client = Mock()
        client.post.return_value.raise_for_status.side_effect = RuntimeError("not seeded")
        with self.assertRaisesRegex(RuntimeError, "not seeded"):
            reset_namespace(client, "test")

    def test_rejudge_scores_captured_response_and_updates_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            attempt = make_attempt(None)
            score_attempt(attempt)
            path.joinpath("meta.json").write_text(json.dumps(
                {"run_id": "run", "config": "baseline", "app_config_version": "baseline@1"}))
            path.joinpath("attempts.jsonl").write_text(json.dumps(attempt) + "\n")
            before = summarize(path)
            self.assertEqual(before["case_success"]["den"], 0)
            self.assertEqual(before["pending_judge"], 1)

            with patch("sys.argv", ["rejudge", tmp]), patch("evals.judge.judge", return_value={"support": 2}) as judge:
                rejudge()
            judge.assert_called_once_with("question", "answer", "source", [], [], [])
            result = read_jsonl(path / "attempts.jsonl")[0]
            self.assertTrue(result["success"])
            after = json.loads(path.joinpath("summary.json").read_text())
            self.assertEqual(after["case_success"]["num"], 1)
            self.assertEqual(after["judge_coverage"]["value"], 1.0)


def make_attempt(judge):
    return {
        "case_id": "eval-01",
        "attempt": 1,
        "category": "rag",
        "checks": {},
        "steps": [{
            "index": 0, "operation": "message", "request_status": "completed",
            "tools_ok": True, "extra_tools": [], "missing_tools": [], "leaks": [],
            "sources_cited_ok": True, "retrieval_hit": True, "retrieval_any_search_hit": True,
            "unsupported_citations": [], "stale_or_forbidden_retrieved": [],
            "text": "question", "answer": "answer", "judge_sources": "source",
            "judge_facts": [], "judge_expected": [], "judge_forbidden": [], "judge": judge,
        }],
    }
