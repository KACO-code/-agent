from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import httpx
from docx import Document
from fastapi.testclient import TestClient

from app.documents import SourceBlock
from app.evidence_search import search_resume_evidence, tokenize
from app.main import RunInput, SAMPLES, app
from app.workflow import (
    CombinedReviewOutput,
    CandidateProfileOutput,
    ClosureSummaryOutput,
    EvidenceOutput,
    HardConditionOutput,
    InterviewOutput,
    ModelResponseFormatError,
    Report,
    ScoreAssessmentOutput,
    SupervisorOutput,
    WorkflowError,
    WorkflowInterrupted,
    call_model,
    is_explicit_hard_requirement,
    model_breaker,
    index_sources,
    model_configured,
    run_review,
)


class RecruitmentTests(unittest.TestCase):
    def setUp(self):
        model_breaker.success()
        self.client = TestClient(app)

    def review(self, jd, resume, mode="demo"):
        return self.client.post("/api/review", json={
            "jd": jd, "resume": [{"text": resume}], "mode": mode,
        })

    def test_samples_return_expected_citations_and_questions(self):
        samples = self.client.get("/api/samples").json()
        self.assertEqual(len(samples), 3)
        self.assertNotIn("expected", samples[0])
        for sample in SAMPLES:
            with self.subTest(sample=sample["id"]):
                response = self.review(sample["jd"], sample["resume"])
                self.assertEqual(response.status_code, 200, response.text)
                report = response.json()
                citations = [[source["id"] for source in item["citations"]]
                             for item in report["evidence"]]
                for actual, expected in zip(citations, sample["expected"], strict=True):
                    self.assertEqual(actual[:len(expected)] if expected else actual, expected)
                self.assertEqual(len(report["questions"]), len(report["evidence"]))
                doubts = {item["id"]: item for item in report["doubts"]}
                self.assertEqual(len(doubts), len(report["questions"]))
                for question in report["questions"]:
                    doubt = doubts[question["doubt_id"]]
                    self.assertEqual(doubt["requirement_id"], question["requirement_id"])
                    row = next(item for item in report["evidence"] if item["requirement"]["id"] == doubt["requirement_id"])
                    self.assertEqual(doubt["citation_ids"], [item["id"] for item in row["citations"]])
                agent_steps = [
                    step["step"] for step in report["trace"]
                    if step["step"] not in {
                        "Supervisor 调度", "简历解析 Agent", "硬性条件核验 Agent",
                        "匹配评分 Agent", "结单摘要 Agent",
                    }
                ]
                self.assertEqual(agent_steps, ["证据核验", "原文校验", "面试准备"])
                self.assertEqual(
                    [step["step"] for step in report["trace"]].count("Supervisor 调度"), 2,
                )

    def test_report_v1_contract_adds_recruitment_sections_without_removing_legacy_fields(self):
        sample = SAMPLES[0]
        response = self.review(sample["jd"], sample["resume"])
        self.assertEqual(response.status_code, 200, response.text)

        report = response.json()
        self.assertEqual(report["schema_version"], "1.0")
        self.assertIn("evidence", report)
        self.assertIn("questions", report)
        self.assertIn("trace", report)
        self.assertTrue(report["candidate_profile"])
        self.assertTrue(all(fact["citation_ids"] for fact in report["candidate_profile"]))
        self.assertEqual(report["hard_checks"], [])
        self.assertEqual(len(report["match_scores"]), len(report["evidence"]))
        self.assertTrue(all(score["ruleset_version"] == "equal-v1" for score in report["match_scores"]))
        self.assertEqual(len(report["doubts"]), len(report["evidence"]))
        self.assertRegex(report["report_id"], r"^R-[0-9a-f-]{36}$")
        self.assertEqual(report["closure_summary"]["status"], "待人工确认")
        self.assertIsNone(report["closure_receipt"])
        self.assertEqual(report["review_status"], "待复核")

        schema_path = Path(__file__).parents[1] / "data" / "evaluation" / "report-v1.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(schema, Report.model_json_schema())

    def test_gold_labels_cover_every_requirement_and_resolve_all_citations(self):
        gold_path = Path(__file__).parents[1] / "data" / "evaluation" / "gold-v1.json"
        gold = json.loads(gold_path.read_text(encoding="utf-8"))
        samples_by_id = {sample["id"]: sample for sample in SAMPLES}
        self.assertEqual(gold["schema_version"], "1.0")
        self.assertEqual({item["sample_id"] for item in gold["samples"]}, set(samples_by_id))

        for expected_sample in gold["samples"]:
            with self.subTest(sample=expected_sample["sample_id"]):
                sample = samples_by_id[expected_sample["sample_id"]]
                response = self.review(sample["jd"], sample["resume"])
                self.assertEqual(response.status_code, 200, response.text)
                actual_evidence = response.json()["evidence"]
                jd_count = len(sample["jd"].splitlines())
                resume_count = len(sample["resume"].splitlines())
                expectations = expected_sample["requirements"]
                self.assertEqual(len(expectations), jd_count)
                self.assertEqual(len(sample["expected"]), jd_count)
                self.assertEqual(
                    [item["requirement_id"] for item in expectations],
                    [f"JD-{index:02}" for index in range(1, jd_count + 1)],
                )
                for item in expectations:
                    with self.subTest(requirement=item["requirement_id"]):
                        self.assertIn(item["kind"], {"hard", "ability"})
                        self.assertIn(item["semantic_status"], {"有证据", "证据不足", "待确认"})
                        self.assertIn(item["demo_status"], {"有证据", "证据不足", "待确认"})
                        self.assertIn(item["match_band"], {"强匹配", "部分匹配", "证据不足", "待评估"})
                        valid_citations = {f"CV-{index:03}" for index in range(1, resume_count + 1)}
                        self.assertEqual(len(item["resume_citation_ids"]), len(set(item["resume_citation_ids"])))
                        self.assertTrue(set(item["resume_citation_ids"]).issubset(valid_citations))
                        self.assertEqual(
                            item["demo_status"], "待确认" if item["resume_citation_ids"] else "证据不足",
                        )
                        self.assertEqual(item["demo_status"], actual_evidence[
                            int(item["requirement_id"][-2:]) - 1
                        ]["status"])
                        self.assertEqual(
                            item["resume_citation_ids"],
                            sample["expected"][int(item["requirement_id"][-2:]) - 1],
                        )

                for fact in expected_sample["profile_facts"]:
                    self.assertTrue(fact["resume_citation_ids"])
                    self.assertTrue(set(fact["resume_citation_ids"]).issubset(valid_citations))

    def test_accepts_utf8_and_docx_tables(self):
        response = self.client.post("/api/extract", files={
            "file": ("resume.txt", "熟悉 Python".encode("utf-8-sig"), "text/plain"),
        })
        self.assertEqual(response.json(), [{"page": None, "text": "熟悉 Python"}])
        stream = BytesIO()
        doc = Document()
        doc.add_paragraph("项目经历")
        doc.add_table(rows=1, cols=2).rows[0].cells[1].text = "FastAPI"
        doc.save(stream)
        response = self.client.post("/api/extract", files={"file": ("resume.docx", stream.getvalue())})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("FastAPI", response.json()[0]["text"])

    def test_rejects_empty_and_unsupported_input(self):
        self.assertEqual(self.review("岗位要求：", "示例").status_code, 422)
        self.assertEqual(self.review("测试", " \n").status_code, 422)
        response = self.client.post("/api/extract", files={"file": ("resume.exe", b"fake")})
        self.assertEqual(response.status_code, 422)

    def test_model_handoff_only_uses_verified_sources(self):
        review_calls = 0

        def fake_model(schema, instruction, payload):
            if schema is SupervisorOutput:
                return schema.model_validate({
                    "next_step": payload["allowed_step"],
                    "reason": "当前阶段已准备好继续",
                }), 5
            if schema is CandidateProfileOutput:
                self.assertEqual(len(payload["resume_lines"]), 1)
                return schema.model_validate({"facts": [
                    {"field": "开发经历", "value": "Python 接口实现", "citation_ids": ["CV-001"]},
                ]}), 13
            if schema is HardConditionOutput:
                self.assertEqual(len(payload["requirements"]), 2)
                return schema.model_validate({"checks": []}), 7
            if schema is ScoreAssessmentOutput:
                return schema.model_validate({"scores": [
                    {"requirement_id": "JD-01", "band": "强匹配", "reason": "有直接实现证据",
                     "citation_ids": ["CV-001"]},
                ]}), 17
            if schema is ClosureSummaryOutput:
                return schema.model_validate({
                    "text": "JD-01 有简历证据，JD-02 仍待复核。",
                    "requirement_ids": ["JD-01", "JD-02"],
                    "citation_ids": ["CV-001"],
                }), 29
            if schema is EvidenceOutput:
                nonlocal review_calls
                review_calls += 1
                if review_calls == 2:
                    self.assertEqual(
                        [item["id"] for item in payload["requirements"]], ["JD-02"],
                    )
                    return schema.model_validate({"notes": [
                        {"requirement_id": "JD-02", "status": "待确认",
                         "citation_ids": [], "reason": "补查后没有找到对应原文"},
                    ]}), 61
                self.assertIn("CV-001", {
                    item["citation_id"]
                    for candidates in payload["evidence_candidates"].values()
                    for item in candidates
                })
                return schema.model_validate({"notes": [
                    {"requirement_id": "JD-01", "status": "有证据",
                     "citation_ids": ["CV-001"], "reason": "简历提到实现 Python 接口"},
                    {"requirement_id": "JD-02", "status": "有证据",
                     "citation_ids": ["CV-999"], "reason": "无效引用"},
                ]}), 120
            self.assertIs(schema, InterviewOutput)
            self.assertEqual(len(payload["pending"]), 1)
            doubt = payload["pending"][0]["doubt"]
            self.assertEqual(doubt["id"], "D-JD-02")
            self.assertEqual(doubt["requirement_id"], "JD-02")
            self.assertIn("补查后没有找到对应原文", doubt["reason"])
            self.assertEqual(doubt["citation_ids"], [])
            return schema.model_validate({"questions": [
                {"requirement_id": "JD-02", "doubt_id": "D-JD-02",
                 "question": "如何验证检索效果？", "focus": "评测方法"},
            ]}), 60

        with patch("app.workflow.call_model", side_effect=fake_model) as mock:
            response = self.review("使用 Python 开发接口\n做过 RAG 评测", "用 Python 实现了接口。", "model")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(mock.call_count, 9)
        self.assertEqual(review_calls, 2)
        report = response.json()
        self.assertEqual(report["evidence"][0]["citations"][0]["text"], "用 Python 实现了接口。")
        self.assertEqual(report["questions"][0]["requirement_id"], "JD-02")
        self.assertEqual(report["questions"][0]["doubt_id"], report["doubts"][0]["id"])
        self.assertEqual(report["questions"][0]["question"], "如何验证检索效果？")
        self.assertEqual([item["step"] for item in report["trace"]].count("Supervisor 调度"), 3)
        self.assertEqual(report["candidate_profile"][0]["citation_ids"], ["CV-001"])
        self.assertEqual(report["hard_checks"], [])
        self.assertEqual(report["match_scores"][0]["score"], 100)
        self.assertEqual(report["overall_match_score"], 100)
        self.assertEqual(report["score_coverage"], 0.5)
        self.assertEqual(report["closure_summary"]["status"], "待人工确认")
        self.assertEqual(report["closure_summary"]["requirement_ids"], ["JD-01", "JD-02"])
        self.assertEqual(report["closure_summary"]["citation_ids"], ["CV-001"])
        self.assertTrue(any("补查 1 条" in item["detail"] for item in report["trace"]))
        self.assertEqual([item["tokens"] for item in report["trace"]],
                         [5, 13, None, 120, None, None, 5, 61, None, 17, 5, 60, 29])

    def test_supervisor_invalid_route_is_sent_to_manual_review(self):
        def invalid_route(schema, instruction, payload):
            self.assertIs(schema, SupervisorOutput)
            self.assertEqual(payload["allowed_step"], "parse")
            return schema.model_validate({
                "next_step": "finish",
                "reason": "跳过必需步骤",
            }), 12

        with patch("app.workflow.call_model", side_effect=invalid_route) as mock:
            response = self.review("使用 Python 开发接口", "用 Python 实现了接口。", "model")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(mock.call_count, 1)
        report = response.json()
        self.assertEqual(report["evidence"], [])
        self.assertIn("manual_review", report["trace"][0]["detail"])
        self.assertIn("路由不符合", report["trace"][0]["detail"])

    def test_manual_interrupt_resumes_from_saved_checkpoint_with_hr_context(self):
        supervisor_calls = 0
        review_contexts = []

        def fake_model(schema, instruction, payload):
            nonlocal supervisor_calls
            if schema is SupervisorOutput:
                supervisor_calls += 1
                next_step = "manual_review" if supervisor_calls == 1 else payload["allowed_step"]
                return schema.model_validate({
                    "next_step": next_step,
                    "reason": "按当前流程阶段继续复核",
                }), 5
            if schema is CandidateProfileOutput:
                return schema.model_validate({"facts": [
                    {"field": "项目", "value": "接口项目", "citation_ids": ["CV-001"]},
                ]}), 8
            if schema is EvidenceOutput:
                review_contexts.append(payload["manual_review_context"])
                return schema.model_validate({"notes": [
                    {"requirement_id": "JD-01", "status": "有证据",
                     "citation_ids": ["CV-001"], "reason": "补充复核后仍与原文一致"},
                ]}), 10
            if schema is ScoreAssessmentOutput:
                return schema.model_validate({"scores": [
                    {"requirement_id": "JD-01", "band": "强匹配",
                     "reason": "简历原文直接支持", "citation_ids": ["CV-001"]},
                ]}), 7
            if schema is ClosureSummaryOutput:
                return schema.model_validate({
                    "text": "JD-01 有原文证据，待 HR 确认。",
                    "requirement_ids": ["JD-01"],
                    "citation_ids": ["CV-001"],
                }), 6
            raise AssertionError(f"Unexpected model schema: {schema.__name__}")

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_db = Path(temp_dir) / "interrupt.sqlite3"
            run_id = "manual-resume-regression"
            with patch("app.workflow.call_model", side_effect=fake_model):
                with self.assertRaises(WorkflowInterrupted) as interrupted:
                    run_review(
                        "使用 Python 开发服务接口", [SourceBlock(text="用 Python 实现服务接口")],
                        "model", "multi_agent", run_id=run_id, checkpoint_db=checkpoint_db,
                    )
                self.assertEqual(interrupted.exception.prompt["title"], "需要 HR 补充复核信息")
                report = run_review(
                    "使用 Python 开发服务接口", [SourceBlock(text="用 Python 实现服务接口")],
                    "model", "multi_agent", run_id=run_id, checkpoint_db=checkpoint_db,
                    resume_value="HR 复核确认该项目对应岗位要求。",
                )

        self.assertEqual(review_contexts, ["HR 复核确认该项目对应岗位要求。"])
        self.assertEqual(report.evidence[0].status, "有证据")
        self.assertEqual(report.evidence[0].citations[0].id, "CV-001")
        self.assertEqual(report.closure_summary.status, "待人工确认")

    def test_supervisor_finishes_completed_report_without_creating_manual_work(self):
        def fake_model(schema, instruction, payload):
            if schema is SupervisorOutput:
                if payload["allowed_step"] == "summary":
                    self.assertFalse(payload["manual_review_allowed"])
                    return schema.model_validate({
                        "next_step": "manual_review",
                        "reason": "模型误以为每份报告都必须转人工",
                    }), 5
                return schema.model_validate({
                    "next_step": payload["allowed_step"],
                    "reason": "执行已允许阶段",
                }), 5
            if schema is CandidateProfileOutput:
                return schema.model_validate({"facts": [
                    {"field": "技能", "value": "Python", "citation_ids": ["CV-001"]},
                ]}), 11
            if schema is HardConditionOutput:
                return schema.model_validate({"checks": []}), 7
            if schema is EvidenceOutput:
                return schema.model_validate({"notes": [
                    {"requirement_id": "JD-01", "status": "有证据", "citation_ids": ["CV-001"],
                     "reason": "原文直接说明了接口实现"},
                ]}), 19
            if schema is ScoreAssessmentOutput:
                return schema.model_validate({"scores": [
                    {"requirement_id": "JD-01", "band": "强匹配", "reason": "直接证据",
                     "citation_ids": ["CV-001"]},
                ]}), 10
            if schema is ClosureSummaryOutput:
                if simulate_summary_failure:
                    raise WorkflowError("模型返回格式无效。")
                return schema.model_validate({
                    "text": "JD-01 有直接证据，待 HR 复核。",
                    "requirement_ids": ["JD-01"],
                    "citation_ids": ["CV-001"],
                }), 12
            raise AssertionError(f"Unexpected model schema: {schema.__name__}")

        simulate_summary_failure = False
        with patch("app.workflow.call_model", side_effect=fake_model):
            response = self.review("使用 Python 开发接口", "使用 Python 实现接口。", "model")
            simulate_summary_failure = True
            fallback_response = self.review("使用 Python 开发接口", "使用 Python 实现接口。", "model")

        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()
        supervisor_steps = [step for step in report["trace"] if step["step"] == "Supervisor 调度"]
        self.assertEqual(len(supervisor_steps), 2)
        self.assertIn("summary", supervisor_steps[-1]["detail"])
        self.assertIn("忽略了不适用的人工复核请求", supervisor_steps[-1]["detail"])
        self.assertEqual(report["evidence"][0]["status"], "有证据")
        self.assertEqual(report["questions"], [])
        self.assertEqual(fallback_response.status_code, 200, fallback_response.text)
        fallback = fallback_response.json()
        self.assertEqual(fallback["evidence"], report["evidence"])
        self.assertEqual(fallback["closure_summary"]["status"], "待人工确认")
        self.assertEqual(fallback["closure_summary"]["citation_ids"], ["CV-001"])
        self.assertIsNone(fallback["closure_receipt"])
        self.assertIn("已使用本地摘要", fallback["trace"][-1]["detail"])

    def test_missing_hard_condition_result_remains_pending(self):
        def fake_model(schema, instruction, payload):
            if schema is SupervisorOutput:
                return schema.model_validate({
                    "next_step": payload["allowed_step"],
                    "reason": "按当前运行阶段继续",
                }), 5
            if schema is CandidateProfileOutput:
                return schema.model_validate({"facts": [
                    {"field": "学历", "value": "Bachelor's degree", "citation_ids": ["CV-001"]},
                ]}), 9
            if schema is HardConditionOutput:
                self.assertEqual(payload["hard_requirements"][0]["id"], "JD-01")
                return schema.model_validate({"checks": []}), 12
            if schema is EvidenceOutput:
                return schema.model_validate({"notes": [
                    {"requirement_id": "JD-01", "status": "有证据", "citation_ids": ["CV-001"],
                     "reason": "简历说明已完成学士学历"},
                ]}), 16
            if schema is InterviewOutput:
                return schema.model_validate({"questions": [
                    {"requirement_id": "JD-01", "doubt_id": "D-JD-01",
                     "question": "请说明该项学历要求如何核验？", "focus": "学历核验"},
                ]}), 14
            if schema is ClosureSummaryOutput:
                return schema.model_validate({
                    "text": "学历要求没有可校验结论，待 HR 确认。",
                    "requirement_ids": ["JD-01"],
                    "citation_ids": [],
                }), 15
            raise AssertionError(f"Unexpected model schema: {schema.__name__}")

        with patch("app.workflow.call_model", side_effect=fake_model):
            response = self.review(
                "Must have a bachelor's degree",
                "Bachelor's degree completed.",
                "model",
            )

        self.assertEqual(response.status_code, 200, response.text)
        check = response.json()["hard_checks"][0]
        self.assertEqual(check["requirement_id"], "JD-01")
        self.assertEqual(check["status"], "待确认")
        self.assertEqual(check["citation_ids"], [])
        self.assertEqual(response.json()["match_scores"], [])
        doubt = response.json()["doubts"][0]
        self.assertIn("硬性条件待确认", doubt["reason"])
        self.assertEqual(response.json()["questions"][0]["doubt_id"], doubt["id"])

    def test_model_failure_is_reported(self):
        with patch("app.workflow.call_model", side_effect=WorkflowError("模型响应超时，请稍后重试。")):
            response = self.review("使用 Python 开发接口", "用 Python 实现了接口。", "model")
        self.assertEqual(response.status_code, 502)
        self.assertIn("模型响应超时", response.json()["detail"])

    @patch.dict(os.environ, {
        "RECRUIT_MODEL_BASE_URL": "https://model.example/v1",
        "RECRUIT_MODEL_NAME": "test-model",
        "RECRUIT_MODEL_API_KEY": "test-secret",
        "RECRUIT_MODEL_API_KEY_REQUIRED": "false",
        "RECRUIT_MODEL_MAX_OUTPUT_TOKENS": "768",
    })
    @patch("app.workflow.httpx.Client")
    def test_model_request_uses_bounded_json_output_and_validates_usage(self, client_class):
        client = client_class.return_value.__enter__.return_value
        client.post.return_value = httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"notes": []}'}}],
                "usage": {"total_tokens": 42},
            },
            request=httpx.Request("POST", "https://model.example/v1/chat/completions"),
        )

        result, total_tokens = call_model(EvidenceOutput, "核验 JD", {"requirements": []})

        self.assertEqual(result, EvidenceOutput(notes=[]))
        self.assertEqual(total_tokens, 42)
        request = client.post.call_args.kwargs
        self.assertEqual(request["json"]["max_tokens"], 768)
        self.assertEqual(request["json"]["response_format"], {"type": "json_object"})
        self.assertEqual(request["headers"]["Authorization"], "Bearer test-secret")

    @patch.dict(os.environ, {
        "RECRUIT_MODEL_BASE_URL": "https://model.example/v1",
        "RECRUIT_MODEL_NAME": "test-model",
        "RECRUIT_MODEL_API_KEY_REQUIRED": "false",
    })
    @patch("app.workflow.httpx.Client")
    def test_model_http_errors_are_classified_without_echoing_credentials(self, client_class):
        cases = (
            (401, "模型认证失败"),
            (429, "模型服务限流"),
            (503, "模型服务暂时不可用"),
        )
        client = client_class.return_value.__enter__.return_value

        for status_code, expected_message in cases:
            with self.subTest(status_code=status_code):
                response = httpx.Response(
                    status_code,
                    request=httpx.Request("POST", "https://model.example/v1/chat/completions"),
                )
                client.post.return_value = response

                with self.assertRaises(WorkflowError) as error:
                    call_model(EvidenceOutput, "核验 JD", {"requirements": []})

                self.assertIn(expected_message, str(error.exception))
                self.assertNotIn("test-secret", str(error.exception))

    def test_run_token_budget_accounts_for_prompt_before_request(self):
        from app.workflow import RunBudget, active_budget
        budget = RunBudget(token_limit=128, duration_seconds=60)
        token = active_budget.set(budget)
        try:
            with patch.dict(os.environ, {"RECRUIT_MODEL_MAX_OUTPUT_TOKENS": "2048"}), \
                 patch("app.workflow.model_configured", return_value=True), \
                 patch("app.workflow.httpx.Client") as client:
                with self.assertRaises(WorkflowError) as error:
                    call_model(EvidenceOutput, "检查岗位条件", {
                        "resume_lines": [{"text": "这是一段用于提示词预算边界校验的简历正文。"}],
                    })
            self.assertIn("累计 Token 预算", str(error.exception))
            client.assert_not_called()
            self.assertEqual(budget.calls, 0)
        finally:
            active_budget.reset(token)

    @patch.dict(os.environ, {
        "RECRUIT_MODEL_BASE_URL": "https://model.example/v1",
        "RECRUIT_MODEL_NAME": "test-model",
        "RECRUIT_MODEL_API_KEY_REQUIRED": "false",
        "RECRUIT_MODEL_MAX_OUTPUT_TOKENS": "8193",
    })
    def test_model_rejects_invalid_output_token_limit_before_request(self):
        with patch("app.workflow.httpx.Client") as client_class:
            with self.assertRaisesRegex(WorkflowError, "64 至 8192"):
                call_model(EvidenceOutput, "核验 JD", {"requirements": []})
            client_class.assert_not_called()

    def test_required_relay_key_keeps_model_unavailable_until_filled(self):
        with patch.dict(os.environ, {
            "RECRUIT_MODEL_BASE_URL": "https://relay.example/v1",
            "RECRUIT_MODEL_NAME": "deepseek-v4.1-flash",
            "RECRUIT_MODEL_API_KEY_REQUIRED": "true",
            "RECRUIT_MODEL_API_KEY": "",
        }, clear=True):
            self.assertFalse(model_configured())

            with patch.dict(os.environ, {"RECRUIT_MODEL_API_KEY": "test-key"}):
                self.assertTrue(model_configured())

    @patch.dict(os.environ, {
        "RECRUIT_MODEL_BASE_URL": "https://model.example/v1",
        "RECRUIT_MODEL_NAME": "test-model",
        "RECRUIT_MODEL_API_KEY_REQUIRED": "false",
    })
    @patch("app.workflow.httpx.Client")
    def test_model_malformed_json_has_a_format_error(self, client_class):
        client = client_class.return_value.__enter__.return_value
        client.post.return_value = httpx.Response(
            200,
            json={"choices": [{"message": {"content": "not JSON"}}]},
            request=httpx.Request("POST", "https://model.example/v1/chat/completions"),
        )

        with self.assertRaisesRegex(WorkflowError, "响应格式错误.*JSON"):
            call_model(EvidenceOutput, "核验 JD", {"requirements": []})

    def test_model_retries_truncated_json_once_and_counts_both_responses(self):
        valid_result = EvidenceOutput(notes=[])
        with patch("app.workflow._call_model_request", side_effect=[
            ModelResponseFormatError("模型响应格式错误（EvidenceOutput）：输出达到 Token 上限，JSON 已截断。", 73),
            (valid_result, 41),
        ]) as request:
            result, total_tokens = call_model(EvidenceOutput, "核验 JD", {"requirements": []})

        self.assertEqual(result, valid_result)
        self.assertEqual(total_tokens, 114)
        self.assertEqual(request.call_count, 2)
        self.assertFalse(request.call_args_list[0].kwargs["format_retry"])
        self.assertTrue(request.call_args_list[1].kwargs["format_retry"])

    def test_model_format_retry_failure_reports_accumulated_tokens(self):
        error_message = "模型响应格式错误（EvidenceOutput）：输出达到 Token 上限，JSON 已截断。"
        with patch("app.workflow._call_model_request", side_effect=[
            ModelResponseFormatError(error_message, 73),
            ModelResponseFormatError(error_message, 41),
        ]):
            with self.assertRaises(ModelResponseFormatError) as error:
                call_model(EvidenceOutput, "核验 JD", {"requirements": []})

        self.assertEqual(error.exception.tokens, 114)

    @patch.dict(os.environ, {
        "RECRUIT_MODEL_BASE_URL": "https://model.example/v1",
        "RECRUIT_MODEL_NAME": "test-model",
        "RECRUIT_MODEL_API_KEY_REQUIRED": "false",
    })
    @patch("app.workflow.httpx.Client")
    def test_model_timeout_and_connection_failures_are_distinct(self, client_class):
        request = httpx.Request("POST", "https://model.example/v1/chat/completions")
        client = client_class.return_value.__enter__.return_value
        cases = (
            (httpx.ReadTimeout("read timeout", request=request), "模型响应超时"),
            (httpx.ConnectError("connection refused", request=request), "无法连接模型服务"),
        )

        for failure, expected_message in cases:
            with self.subTest(failure=type(failure).__name__):
                client.post.side_effect = failure
                with self.assertRaises(WorkflowError) as error:
                    call_model(EvidenceOutput, "核验 JD", {"requirements": []})
                self.assertIn(expected_message, str(error.exception))

    def test_single_agent_baseline_uses_one_call_and_preserves_report_contract(self):
        def fake_model(schema, instruction, payload):
            self.assertIs(schema, CombinedReviewOutput)
            self.assertEqual([row["doubt_id"] for row in payload["requirements"]], ["D-JD-01", "D-JD-02"])
            return schema.model_validate({
                "notes": [
                    {"requirement_id": "JD-01", "status": "有证据", "citation_ids": ["CV-001"],
                     "reason": "简历原文说明了 Python 接口实现"},
                    {"requirement_id": "JD-02", "status": "待确认", "citation_ids": [],
                     "reason": "简历没有说明实际测试方法"},
                ],
                "questions": [
                    {"requirement_id": "JD-02", "doubt_id": "D-JD-01",
                     "question": "使用了哪个云平台？", "focus": "错绑疑点"},
                    {"requirement_id": "JD-02", "doubt_id": "D-JD-99",
                     "question": "用了哪种数据库？", "focus": "不存在的疑点"},
                    {"requirement_id": "JD-01", "doubt_id": "D-JD-02",
                     "question": "无须追问", "focus": "无关条目"},
                ],
            }), 88

        with patch("app.workflow.call_model", side_effect=fake_model) as mock:
            response = self.client.post("/api/review", json={
                "jd": "使用 Python 开发接口\n说明接口测试方法",
                "resume": [{"text": "使用 Python 开发接口。"}],
                "mode": "model",
                "strategy": "single_agent",
            })

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(mock.call_count, 1)
        report = response.json()
        self.assertEqual(report["strategy"], "single_agent")
        self.assertEqual(report["evidence"][0]["citations"][0]["id"], "CV-001")
        self.assertEqual([question["requirement_id"] for question in report["questions"]], ["JD-02"])
        self.assertEqual(report["questions"][0]["doubt_id"], "D-JD-02")
        self.assertIn("说明接口测试方法", report["questions"][0]["question"])
        self.assertIn("使用本地追问", report["trace"][-1]["detail"])
        self.assertEqual([step["tokens"] for step in report["trace"]], [88, None, None])

    def test_fixed_multi_agent_strategy_runs_without_supervisor_calls(self):
        report = self.client.post("/api/review", json={
            "jd": "使用 Python 开发接口",
            "resume": [{"text": "使用 Python 实现后端接口。"}],
            "mode": "demo",
            "strategy": "fixed_multi_agent",
        }).json()
        self.assertEqual(report["strategy"], "fixed_multi_agent")
        self.assertFalse(any(item["step"] == "Supervisor 调度" for item in report["trace"]))
        self.assertEqual(report["trace"][0]["step"], "简历解析 Agent")
        self.assertEqual(report["trace"][-1]["step"], "结单摘要 Agent")

    def test_hard_requirement_detection_includes_available_days_phrasing(self):
        self.assertTrue(is_explicit_hard_requirement("每周可到岗五天"))
        self.assertTrue(is_explicit_hard_requirement("每周能到岗四天"))
        self.assertTrue(is_explicit_hard_requirement("每周至少五天到岗"))

    def test_new_run_defaults_to_embedding_retrieval(self):
        request = RunInput(job_id="job", candidate_id="candidate", idempotency_key="run-key")
        self.assertEqual(request.retrieval, "embedding")

    def test_read_only_search_ranks_chinese_and_technical_terms_with_source_lines(self):
        sample = SAMPLES[0]
        lines = index_sources([SourceBlock(text=sample["resume"])])
        hits = search_resume_evidence("Python FastAPI 服务开发", lines, top_k=2)
        keyword_hits = search_resume_evidence("Python FastAPI", lines, strategy="keyword")

        self.assertEqual(hits[0].citation_id, "CV-001")
        self.assertEqual(keyword_hits[0].citation_id, "CV-001")
        self.assertEqual(hits[0].text, sample["resume"].splitlines()[0])
        self.assertGreater(hits[0].score, 0)
        self.assertEqual(tokenize("简历 Python FastAPI"), ["简历", "python", "fastapi"])

    def test_read_only_search_is_limited_to_supplied_candidate_and_validates_budget(self):
        first_candidate = index_sources([SourceBlock(text=SAMPLES[0]["resume"])])
        hits = search_resume_evidence("比赛数据地图", first_candidate)

        self.assertEqual(hits, [])
        for invalid_top_k in (0, 21, True):
            with self.subTest(top_k=invalid_top_k):
                with self.assertRaisesRegex(ValueError, "top_k"):
                    search_resume_evidence("Python", first_candidate, top_k=invalid_top_k)
        with self.assertRaisesRegex(ValueError, "1 至 300"):
            search_resume_evidence(" ", first_candidate)



if __name__ == "__main__":
    unittest.main()

