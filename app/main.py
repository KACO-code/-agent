from pathlib import Path
import json
import logging
from contextlib import asynccontextmanager
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from .documents import MAX_FILE_BYTES, MAX_TEXT_CHARS, SourceBlock, extract_document
from .workflow import Mode, Report, Strategy, WorkflowError, WorkflowInterrupted, model_configured, run_review
from .retrieval import embedding_configured
from . import storage

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
SAMPLES = json.loads((ROOT / "data" / "samples.json").read_text(encoding="utf-8"))
logger = logging.getLogger("zhiyin.recruitment")
run_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="recruitment-run")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    storage.initialize(SAMPLES)
    recovered = storage.mark_interrupted_runs()
    if recovered:
        logger.warning("Marked %s interrupted runs as retryable.", recovered)
    yield


app = FastAPI(title="职引招聘助手", version="0.2.0", lifespan=lifespan)


class JobInput(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    jd: str = Field(min_length=1, max_length=10000)


class CandidateInput(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    resume: list[SourceBlock] = Field(min_length=1, max_length=30)

    @model_validator(mode="after")
    def text_limit(self):
        if sum(len(block.text) for block in self.resume) > MAX_TEXT_CHARS:
            raise ValueError("简历最多支持 24,000 字。")
        return self


class RunInput(BaseModel):
    job_id: str
    candidate_id: str
    mode: Mode = "demo"
    strategy: Strategy = "multi_agent"
    retrieval: str = Field(default="embedding", pattern="^(keyword|bm25|embedding|rrf)$")
    idempotency_key: str = Field(min_length=1, max_length=120)


class BatchInput(BaseModel):
    job_id: str
    candidate_ids: list[str] = Field(min_length=1, max_length=100)
    mode: Mode = "demo"
    strategy: Strategy = "multi_agent"
    retrieval: str = Field(default="embedding", pattern="^(keyword|bm25|embedding|rrf)$")
    idempotency_key: str = Field(min_length=1, max_length=120)


class LegacyImportInput(BaseModel):
    workspace: dict

    @model_validator(mode="after")
    def size_limit(self):
        if len(json.dumps(self.workspace, ensure_ascii=False)) > 4_000_000:
            raise ValueError("浏览器旧数据超过 4 MB。")
        return self


class ReportEditInput(BaseModel):
    revision: int = Field(ge=1)
    questions: list[dict] = Field(max_length=100)


class ReceiptInput(BaseModel):
    revision: int = Field(ge=1)
    confirmed_by: str = Field(min_length=1, max_length=80)
    idempotency_key: str = Field(min_length=1, max_length=120)


class ResumeInput(BaseModel):
    context: str = Field(min_length=1, max_length=2000)

    @model_validator(mode="after")
    def context_not_blank(self):
        self.context = self.context.strip()
        if not self.context:
            raise ValueError("请填写人工复核信息。")
        return self


class ReviewRequest(BaseModel):
    jd: str = Field(min_length=1, max_length=10000)
    resume: list[SourceBlock] = Field(min_length=1, max_length=30)
    mode: Mode = "demo"
    strategy: Strategy = "multi_agent"

    @model_validator(mode="after")
    def text_limit(self):
        if sum(len(block.text) for block in self.resume) > MAX_TEXT_CHARS:
            raise ValueError("简历最多支持 24,000 字。")
        return self


def execute_run(run_id: str, resume_value: str | None = None) -> None:
    row = storage.get_run(run_id)
    snapshot = storage.run_snapshot(run_id)
    if not row or not snapshot or row["status"] != "queued":
        return
    _, frozen = snapshot
    storage.update_run(run_id, "running", "mcp")

    def report_progress(event: str, payload: dict, phase: str | None = None) -> None:
        storage.record_run_event(run_id, event, payload, phase)

    try:
        report = run_review(
            frozen["job"]["jd"],
            [SourceBlock.model_validate(item) for item in frozen["candidate"]["blocks"]],
            row["mode"], row["strategy"], use_mcp=True, retrieval=row.get("retrieval", "embedding"), run_id=run_id,
            checkpoint_db=storage.database_path(), progress_callback=report_progress,
            resume_value=resume_value,
        ).model_dump(mode="json")
        report["revision"] = 1
        report["job_version"] = frozen["job"]["version"]
        report["resume_version"] = frozen["candidate"]["version"]
        report["job_snapshot"] = frozen["job"]
        report["resume_snapshot"] = frozen["candidate"]
        storage.update_run(run_id, "completed", "completed", report=report)
    except WorkflowInterrupted as error:
        storage.record_run_event(run_id, "human_interrupt", error.prompt, "manual_review")
        storage.update_run(run_id, "needs_review", "manual_review", error=str(error))
    except WorkflowError as error:
        storage.update_run(run_id, "needs_review", "manual_review", error=str(error))
    except Exception as error:
        logger.exception("Recruitment run failed. run_id=%s", run_id)
        storage.update_run(run_id, "failed", "failed", error=f"运行失败：{type(error).__name__}")


def schedule_run(run_id: str) -> None:
    run_executor.submit(execute_run, run_id)


def schedule_resume(run_id: str, context: str) -> None:
    run_executor.submit(execute_run, run_id, context)


@app.get("/api/workspace")
def get_workspace():
    return storage.workspace()


@app.post("/api/import")
def import_legacy(request: LegacyImportInput):
    try:
        return storage.import_legacy_workspace(request.workspace)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@app.post("/api/jobs")
def add_job(request: JobInput):
    return storage.create_job(request.name.strip(), request.jd)


@app.put("/api/jobs/{job_id}")
def edit_job(job_id: str, request: JobInput):
    result = storage.update_job(job_id, request.name.strip(), request.jd)
    if result is None:
        raise HTTPException(404, "岗位不存在。")
    return result


@app.post("/api/candidates")
def add_candidate(request: CandidateInput):
    return storage.create_candidate(request.name.strip(), [item.model_dump(mode="json") for item in request.resume])


@app.put("/api/candidates/{candidate_id}")
def edit_candidate(candidate_id: str, request: CandidateInput):
    result = storage.update_candidate(
        candidate_id, request.name.strip(), [item.model_dump(mode="json") for item in request.resume],
    )
    if result is None:
        raise HTTPException(404, "候选人不存在。")
    return result


@app.post("/api/runs", status_code=202)
def add_run(request: RunInput):
    try:
        row, created = storage.create_run(
            request.job_id, request.candidate_id, request.mode, request.strategy,
            request.idempotency_key, retrieval=request.retrieval,
        )
    except ValueError as error:
        raise HTTPException(404, str(error)) from error
    if created:
        schedule_run(row["id"])
    result = storage.get_run(row["id"]) or row
    result["reused"] = not created
    return result


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    row = storage.get_run(run_id)
    if row is None:
        raise HTTPException(404, "运行不存在。")
    return row


@app.get("/api/runs/{run_id}/events")
def get_run_events(run_id: str):
    if storage.get_run(run_id) is None:
        raise HTTPException(404, "运行不存在。")
    return storage.events(run_id)


@app.get("/api/runs/{run_id}/progress")
def get_run_progress(run_id: str):
    result = storage.run_progress(run_id)
    if result is None:
        raise HTTPException(404, "运行不存在。")
    return result


@app.get("/api/candidates/{candidate_id}/history")
def candidate_history(candidate_id: str, job_id: str | None = None):
    if storage.candidate_detail(candidate_id) is None:
        raise HTTPException(404, "候选人不存在。")
    return storage.list_history(candidate_id, job_id)


@app.post("/api/batches", status_code=202)
def add_batch(request: BatchInput):
    try:
        batch_id, runs, created = storage.create_batch(
            request.job_id, request.candidate_ids, request.mode, request.strategy, request.idempotency_key,
        )
    except ValueError as error:
        raise HTTPException(404, str(error)) from error
    for row, is_new in zip(runs, created, strict=True):
        if is_new:
            schedule_run(row["id"])
    return {"id": batch_id, "runs": [storage.get_run(row["id"]) for row in runs]}


@app.post("/api/runs/{run_id}/retry", status_code=202)
def retry_run(run_id: str):
    row = storage.get_run(run_id)
    if row is None:
        raise HTTPException(404, "运行不存在。")
    if row["status"] not in {"failed", "needs_review"}:
        raise HTTPException(409, "只有失败或待人工处理的运行可以重试。")
    key = f"retry:{run_id}:{uuid4()}"
    retry, _ = storage.create_run(
        row["job_id"], row["candidate_id"], row["mode"], row["strategy"],
        key, row["batch_id"], row.get("retrieval", "embedding"),
    )
    with storage.connection() as db:
        db.execute("UPDATE runs SET attempt=? WHERE id=?", (row["attempt"] + 1, retry["id"]))
    schedule_run(retry["id"])
    return storage.get_run(retry["id"])


@app.post("/api/runs/{run_id}/resume", status_code=202)
def resume_run(run_id: str, request: ResumeInput):
    row = storage.get_run(run_id)
    if row is None:
        raise HTTPException(404, "运行不存在。")
    if not storage.queue_run_resume(run_id):
        raise HTTPException(409, "此运行没有可恢复的 LangGraph 人工中断，请使用普通重试。")
    schedule_resume(run_id, request.context)
    return storage.get_run(run_id)


@app.put("/api/runs/{run_id}/report")
def edit_report(run_id: str, request: ReportEditInput):
    try:
        return storage.update_report(run_id, request.revision, request.questions)
    except ValueError as error:
        raise HTTPException(409, str(error)) from error


@app.get("/api/receipts/{receipt_id}")
def get_receipt(receipt_id: str):
    receipt = storage.get_receipt(receipt_id)
    if receipt is None:
        raise HTTPException(404, "结单凭据不存在。")
    return receipt


@app.post("/api/runs/{run_id}/confirm")
def confirm_run(run_id: str, request: ReceiptInput):
    snapshot = storage.run_snapshot(run_id)
    if snapshot is None:
        raise HTTPException(404, "运行不存在。")
    run, frozen = snapshot
    source = {
        "job_version_id": f"{run['job_id']}@v{run['job_version']}",
        "resume_version_id": f"{run['candidate_id']}@v{run['resume_version']}",
    }
    try:
        return storage.confirm_receipt(
            run_id, request.revision, request.confirmed_by.strip(), request.idempotency_key, source,
        )
    except ValueError as error:
        raise HTTPException(409, str(error)) from error


@app.post("/api/todos/{todo_id}/close")
def finish_todo(todo_id: str, request: dict):
    if not storage.close_todo(todo_id, str(request.get("note", "")).strip()):
        raise HTTPException(409, "待办不存在或已经处理。")
    return {"status": "closed"}


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_configured": model_configured(),
        "embedding_configured": embedding_configured(),
    }


@app.get("/api/samples")
def samples():
    return [{key: value for key, value in sample.items() if key != "expected"} for sample in SAMPLES]


@app.post("/api/extract", response_model=list[SourceBlock])
def extract(file: Annotated[UploadFile, File()]):
    try:
        return extract_document(file.filename or "", file.file.read(MAX_FILE_BYTES + 1))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except Exception as error:
        raise HTTPException(422, "无法读取文件，请确认文件完整且格式正确。") from error


@app.post("/api/review", response_model=Report)
def review(request: ReviewRequest):
    try:
        return run_review(request.jd, request.resume, request.mode, request.strategy)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except WorkflowError as error:
        raise HTTPException(502, str(error)) from error


app.mount("/", StaticFiles(directory=ROOT / "app" / "static", html=True), name="web")
