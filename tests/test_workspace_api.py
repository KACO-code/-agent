import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from app.main import SAMPLES, app
from app import storage


class WorkspaceApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.previous_path = os.environ.get("RECRUIT_DATABASE_PATH")
        os.environ["RECRUIT_DATABASE_PATH"] = str(Path(self.temporary.name) / "recruitment.sqlite3")
        self.client_context = TestClient(app)
        self.client = self.client_context.__enter__()

    def tearDown(self):
        self.client_context.__exit__(None, None, None)
        if self.previous_path is None:
            os.environ.pop("RECRUIT_DATABASE_PATH", None)
        else:
            os.environ["RECRUIT_DATABASE_PATH"] = self.previous_path
        self.temporary.cleanup()

    def test_current_schema_database_reopens_after_restart(self):
        storage.initialize(SAMPLES)
        storage.initialize(SAMPLES)
        with storage.connection() as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 5)
        self.assertEqual(len(self.client.get("/api/workspace").json()["jobs"]), 3)

    def test_expanded_sample_resumes_create_new_versions_without_changing_user_data(self):
        initial = self.client.get("/api/workspace").json()
        agent = next(item for item in initial["candidates"] if item["id"] == "sample-agent")
        personal = self.client.post("/api/candidates", json={
            "name": "自建候选人", "resume": [{"text": "个人添加材料"}],
        }).json()
        storage.update_candidate(
            agent["id"], agent["name"], [{"page": None, "text": "旧版简历材料"}],
        )
        before_upgrade = self.client.get("/api/workspace").json()
        agent_before_upgrade = next(item for item in before_upgrade["candidates"] if item["id"] == agent["id"])
        storage.initialize(SAMPLES)
        current = self.client.get("/api/workspace").json()
        updated_agent = next(item for item in current["candidates"] if item["id"] == "sample-agent")
        saved_personal = next(item for item in current["candidates"] if item["id"] == personal["id"])
        self.assertEqual(updated_agent["active_version"], agent_before_upgrade["active_version"] + 1)
        self.assertEqual(len(updated_agent["blocks"][0]["text"].splitlines()),
                         len(SAMPLES[0]["resume"].splitlines()))
        self.assertEqual(saved_personal["blocks"][0]["text"], "个人添加材料")
        storage.initialize(SAMPLES)
        stable = self.client.get("/api/workspace").json()
        stable_agent = next(item for item in stable["candidates"] if item["id"] == "sample-agent")
        self.assertEqual(stable_agent["active_version"], updated_agent["active_version"])

    def test_human_interrupt_can_queue_an_in_place_resume(self):
        workspace = self.client.get("/api/workspace").json()
        job = next(item for item in workspace["jobs"] if item["id"] == "agent")
        candidate = next(item for item in workspace["candidates"] if item["id"] == "sample-agent")
        run, _ = storage.create_run(
            job["id"], candidate["id"], "model", "multi_agent", str(uuid4()), retrieval="bm25",
        )
        storage.record_run_event(run["id"], "human_interrupt", {
            "title": "需要 HR 补充复核信息",
        }, "manual_review")
        storage.update_run(run["id"], "needs_review", "manual_review", error="等待人工补充。")

        with patch("app.main.schedule_resume") as schedule_resume:
            resumed = self.client.post(f"/api/runs/{run['id']}/resume", json={
                "context": "HR 补充说明该项目证据可继续复核。",
            })

        self.assertEqual(resumed.status_code, 202, resumed.text)
        self.assertEqual(resumed.json()["status"], "queued")
        schedule_resume.assert_called_once_with(run["id"], "HR 补充说明该项目证据可继续复核。")
        updated = storage.get_run(run["id"])
        self.assertIn("resume_requested", [event["event"] for event in updated["events"]])
        workspace_run = next(item for item in storage.workspace()["runs"] if item["id"] == run["id"])
        self.assertFalse(workspace_run["resume_available"])
        self.assertFalse(any(todo["run_id"] == run["id"] for todo in storage.workspace()["todos"]))
        storage.update_run(run["id"], "needs_review", "manual_review", error="恢复调用失败。")
        unavailable = self.client.post(f"/api/runs/{run['id']}/resume", json={"context": "再次补充"})
        self.assertEqual(unavailable.status_code, 409, unavailable.text)

    def test_versioned_workspace_batch_run_revision_and_receipt_round_trip(self):
        workspace = self.client.get("/api/workspace").json()
        job = next(item for item in workspace["jobs"] if item["id"] == "agent")
        candidate = next(item for item in workspace["candidates"] if item["sample"])
        self.assertTrue(candidate["blocks"])

        batch_key = str(uuid4())
        batch = self.client.post("/api/batches", json={
            "job_id": job["id"], "candidate_ids": [candidate["id"]],
            "mode": "demo", "idempotency_key": batch_key,
        })
        self.assertEqual(batch.status_code, 202, batch.text)
        run_id = batch.json()["runs"][0]["id"]
        repeated = self.client.post("/api/batches", json={
            "job_id": job["id"], "candidate_ids": [candidate["id"]],
            "mode": "demo", "idempotency_key": batch_key,
        })
        self.assertEqual(repeated.json()["id"], batch.json()["id"])
        self.assertEqual(repeated.json()["runs"][0]["id"], run_id)

        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            run = self.client.get(f"/api/runs/{run_id}").json()
            if run["status"] not in {"queued", "running"}:
                break
            time.sleep(0.1)
        self.assertEqual(run["status"], "completed", run.get("error"))
        self.assertTrue(any(step["step"] == "MCP" for step in run["report"]["trace"]))
        agent_events = [item for item in run["events"] if item["event"] in {"agent_start", "agent_complete"}]
        self.assertTrue(agent_events)
        self.assertTrue(any(
            item["event"] == "agent_start" and item["payload"].get("agent") == "Supervisor"
            for item in agent_events
        ))
        self.assertTrue(any(
            item["event"] == "agent_complete" and item["payload"].get("agent") == "结单摘要 Agent"
            for item in agent_events
        ))
        self.assertEqual(
            [item["payload"]["agent"] for item in agent_events if item["event"] == "agent_start"][-1],
            "结单摘要 Agent",
        )
        progress = self.client.get(f"/api/runs/{run_id}/progress")
        self.assertEqual(progress.status_code, 200, progress.text)
        self.assertEqual(progress.json()["status"], "completed")
        self.assertTrue(progress.json()["events"])
        self.assertTrue(Path(os.environ["RECRUIT_DATABASE_PATH"]).exists())

        questions = run["report"]["questions"]
        if questions:
            questions[0]["question"] += " 请说明验证依据。"
        edited = self.client.put(f"/api/runs/{run_id}/report", json={
            "revision": 1, "questions": questions,
        })
        self.assertEqual(edited.status_code, 200, edited.text)
        self.assertEqual(edited.json()["revision"], 2)
        self.assertIsNone(edited.json()["closure_receipt"])
        receipt_request = {
            "revision": 2, "confirmed_by": "回归面试官",
            "idempotency_key": f"confirm:{run_id}:rev2",
        }
        receipt = self.client.post(f"/api/runs/{run_id}/confirm", json=receipt_request)
        self.assertEqual(receipt.status_code, 200, receipt.text)
        duplicate = self.client.post(f"/api/runs/{run_id}/confirm", json=receipt_request)
        self.assertEqual(duplicate.json()["receipt_id"], receipt.json()["receipt_id"])
        self.assertIn("agent@v1", receipt.json()["snapshot_ids"])
        history = self.client.get(f"/api/candidates/{candidate['id']}/history?job_id=agent").json()
        self.assertEqual(history[0]["report"]["review_status"], "已确认")

    def test_material_edits_create_versions_and_keep_historical_run_snapshots(self):
        workspace = self.client.get("/api/workspace").json()
        job = next(item for item in workspace["jobs"] if item["id"] == "agent")
        candidate = next(item for item in workspace["candidates"] if item["sample"])
        old_blocks = candidate["blocks"]
        run = self.client.post("/api/runs", json={
            "job_id": job["id"], "candidate_id": candidate["id"],
            "mode": "demo", "idempotency_key": "snapshot-test",
        }).json()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            run = self.client.get(f"/api/runs/{run['id']}").json()
            if run["status"] == "completed":
                break
            time.sleep(0.1)
        revised = self.client.put(f"/api/candidates/{candidate['id']}", json={
            "name": candidate["name"], "resume": [{"page": None, "text": "新的简历版本。"}],
        })
        self.assertEqual(revised.json()["version"], 2)
        history = self.client.get(f"/api/candidates/{candidate['id']}/history?job_id=agent").json()
        self.assertEqual(history[0]["resume_version"], 1)
        self.assertEqual(history[0]["report"]["resume_snapshot"]["blocks"], old_blocks)
        current = self.client.get("/api/workspace").json()
        active = next(item for item in current["candidates"] if item["id"] == candidate["id"])
        self.assertEqual(active["blocks"], [{"page": None, "text": "新的简历版本。"}])

    def test_browser_workspace_import_preserves_snapshots_and_deduplicates(self):
        legacy = {
            "jobs": [{"id": "legacy-job", "name": "旧版岗位", "jd": "熟悉 SQL"}],
            "candidates": [{
                "id": "legacy-candidate", "name": "旧版候选人", "sample": False,
                "blocks": [{"text": "使用 SQL 编写数据查询。"}],
            }],
            "reviews": {
                "legacy-job/legacy-candidate": {
                    "jd": "熟悉 SQL",
                    "blocks": [{"text": "使用 SQL 编写数据查询。"}],
                    "questions": [],
                    "report": {
                        "mode": "demo", "strategy": "multi_agent", "report_id": "legacy-report",
                        "questions": [], "evidence": [], "doubts": [],
                        "closure_summary": {"status": "待人工确认", "text": "旧报告", "requirement_ids": [], "citation_ids": []},
                    },
                },
            },
        }
        first = self.client.post("/api/import", json={"workspace": legacy})
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json()["reports"], 1)
        second = self.client.post("/api/import", json={"workspace": legacy})
        self.assertEqual(second.json()["reports"], 0)
        history = self.client.get(
            "/api/candidates/legacy-candidate/history?job_id=legacy-job"
        ).json()
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["report"]["resume_snapshot"]["blocks"], legacy["candidates"][0]["blocks"])

    def test_report_revision_rejects_question_linked_to_another_doubt(self):
        workspace = self.client.get("/api/workspace").json()
        job = next(item for item in workspace["jobs"] if item["id"] == "agent")
        candidate = next(item for item in workspace["candidates"] if item["sample"])
        run = self.client.post("/api/runs", json={
            "job_id": job["id"], "candidate_id": candidate["id"],
            "mode": "demo", "idempotency_key": str(uuid4()),
        }).json()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            run = self.client.get(f"/api/runs/{run['id']}").json()
            if run["status"] not in {"queued", "running"}:
                break
            time.sleep(0.1)
        questions = run["report"]["questions"]
        self.assertTrue(questions)
        questions[0]["doubt_id"] = "D-UNKNOWN"
        response = self.client.put(f"/api/runs/{run['id']}/report", json={
            "revision": 1, "questions": questions,
        })
        self.assertEqual(response.status_code, 409)



