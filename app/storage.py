"""Versioned SQLite records for jobs, candidates, runs, batches, todos and receipts."""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]


def database_path() -> Path:
    configured = os.getenv("RECRUIT_DATABASE_PATH", "").strip()
    return Path(configured) if configured else ROOT / "data" / "recruitment.sqlite3"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connection() -> Iterator[sqlite3.Connection]:
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=WAL")
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def initialize(samples: list[dict]) -> None:
    with connection() as db:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version > 5:
            raise RuntimeError(f"Database schema version {version} is newer than this app.")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                active_version INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS job_versions (
                job_id TEXT NOT NULL REFERENCES jobs(id),
                version INTEGER NOT NULL,
                jd TEXT NOT NULL,
                requirements_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY(job_id, version)
            );
            CREATE TABLE IF NOT EXISTS candidates (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                active_version INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS resume_versions (
                candidate_id TEXT NOT NULL REFERENCES candidates(id),
                version INTEGER NOT NULL,
                blocks_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY(candidate_id, version)
            );
            CREATE TABLE IF NOT EXISTS batches (
                id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL REFERENCES jobs(id),
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                idempotency_key TEXT UNIQUE
            );
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                idempotency_key TEXT UNIQUE,
                batch_id TEXT REFERENCES batches(id),
                job_id TEXT NOT NULL REFERENCES jobs(id),
                job_version INTEGER NOT NULL,
                candidate_id TEXT NOT NULL REFERENCES candidates(id),
                resume_version INTEGER NOT NULL,
                mode TEXT NOT NULL,
                strategy TEXT NOT NULL,
                retrieval TEXT NOT NULL DEFAULT 'bm25',
                status TEXT NOT NULL,
                phase TEXT NOT NULL,
                attempt INTEGER NOT NULL DEFAULT 1,
                report_json TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(job_id, job_version) REFERENCES job_versions(job_id, version),
                FOREIGN KEY(candidate_id, resume_version) REFERENCES resume_versions(candidate_id, version)
            );
            CREATE TABLE IF NOT EXISTS todos (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES runs(id),
                title TEXT NOT NULL,
                detail TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS receipts (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES runs(id),
                revision INTEGER NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                confirmed_by TEXT NOT NULL,
                confirmed_at TEXT NOT NULL,
                snapshot_json TEXT NOT NULL,
                receipt_json TEXT NOT NULL,
                UNIQUE(run_id, revision)
            );
            CREATE TABLE IF NOT EXISTS run_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL REFERENCES runs(id),
                event TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS embedding_cache (
                model TEXT NOT NULL,
                text_hash TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY(model, text_hash)
            );
            CREATE INDEX IF NOT EXISTS runs_job_candidate_idx ON runs(job_id, candidate_id, created_at);
            CREATE INDEX IF NOT EXISTS todos_status_idx ON todos(status, updated_at);
        """)
        batch_columns = {row["name"] for row in db.execute("PRAGMA table_info(batches)")}
        if "idempotency_key" not in batch_columns:
            db.execute("ALTER TABLE batches ADD COLUMN idempotency_key TEXT")
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS batches_idempotency_idx ON batches(idempotency_key)")
        run_columns = {row["name"] for row in db.execute("PRAGMA table_info(runs)")}
        if "retrieval" not in run_columns:
            db.execute("ALTER TABLE runs ADD COLUMN retrieval TEXT NOT NULL DEFAULT 'bm25'")
        candidate_columns = {row["name"] for row in db.execute("PRAGMA table_info(candidates)")}
        if "active_version" not in candidate_columns:
            db.execute("ALTER TABLE candidates ADD COLUMN active_version INTEGER NOT NULL DEFAULT 1")
        sample_names = {"agent": "Agent 样例", "backend": "后端样例", "rag": "RAG 样例"}
        for sample in samples:
            candidate_id = "sample-" + sample["id"]
            now = utc_now()
            existing_job = db.execute("SELECT 1 FROM jobs WHERE id=?", (sample["id"],)).fetchone()
            if not existing_job:
                db.execute(
                    "INSERT INTO jobs(id,name,active_version,created_at) VALUES(?,?,1,?)",
                    (sample["id"], sample["name"], now),
                )
                db.execute(
                    "INSERT INTO job_versions(job_id,version,jd,requirements_json,created_at) VALUES(?,1,?,?,?)",
                    (sample["id"], sample["jd"], json.dumps(sample["jd"].splitlines(), ensure_ascii=False), now),
                )
            else:
                db.execute("UPDATE jobs SET name=? WHERE id=?", (sample["name"], sample["id"]))
                active_version = db.execute(
                    "SELECT active_version FROM jobs WHERE id=?", (sample["id"],)
                ).fetchone()[0]
                current = db.execute(
                    "SELECT jd FROM job_versions WHERE job_id=? AND version=?",
                    (sample["id"], active_version),
                ).fetchone()
                if current and current["jd"] != sample["jd"]:
                    next_version = db.execute(
                        "SELECT COALESCE(MAX(version),0)+1 FROM job_versions WHERE job_id=?",
                        (sample["id"],),
                    ).fetchone()[0]
                    db.execute("UPDATE jobs SET active_version=? WHERE id=?", (next_version, sample["id"]))
                    db.execute(
                        "INSERT INTO job_versions VALUES(?,?,?,?,?)",
                        (sample["id"], next_version, sample["jd"],
                         json.dumps(sample["jd"].splitlines(), ensure_ascii=False), now),
                    )
            candidate = db.execute(
                "SELECT active_version FROM candidates WHERE id=?", (candidate_id,)
            ).fetchone()
            if not candidate:
                db.execute(
                    "INSERT INTO candidates(id,name,created_at,active_version) VALUES(?,?,?,1)",
                    (candidate_id, sample_names.get(sample["id"], "合成样例"), now),
                )
                db.execute(
                    "INSERT INTO resume_versions(candidate_id,version,blocks_json,created_at) VALUES(?,1,?,?)",
                    (candidate_id, json.dumps([{"text": sample["resume"]}], ensure_ascii=False), now),
                )
                continue
            db.execute(
                "UPDATE candidates SET name=? WHERE id=?",
                (sample_names.get(sample["id"], "合成样例"), candidate_id),
            )
            active_resume = db.execute(
                "SELECT blocks_json FROM resume_versions WHERE candidate_id=? AND version=?",
                (candidate_id, candidate["active_version"]),
            ).fetchone()
            expanded = json.dumps([{"text": sample["resume"]}], ensure_ascii=False)
            if active_resume and active_resume["blocks_json"] != expanded:
                next_version = db.execute(
                    "SELECT COALESCE(MAX(version),0)+1 FROM resume_versions WHERE candidate_id=?",
                    (candidate_id,),
                ).fetchone()[0]
                db.execute(
                    "UPDATE candidates SET active_version=? WHERE id=?",
                    (next_version, candidate_id),
                )
                db.execute(
                    "INSERT INTO resume_versions VALUES(?,?,?,?)",
                    (candidate_id, next_version, expanded, now),
                )
        if version < 5:
            db.execute("PRAGMA user_version=5")


def workspace() -> dict:
    with connection() as db:
        jobs = [dict(row) for row in db.execute("""
            SELECT j.id,j.name,j.active_version,v.jd,v.created_at AS version_created_at
            FROM jobs j JOIN job_versions v ON v.job_id=j.id AND v.version=j.active_version
            ORDER BY j.created_at,j.id
        """)]
        candidates = [dict(row) for row in db.execute("""
            SELECT c.id,c.name,c.active_version,
              CASE WHEN c.id LIKE 'sample-%' THEN 1 ELSE 0 END AS sample,
              (SELECT blocks_json FROM resume_versions r WHERE r.candidate_id=c.id AND r.version=c.active_version) AS blocks_json
            FROM candidates c ORDER BY c.created_at,c.id
        """)]
        for candidate in candidates:
            candidate["blocks"] = json.loads(candidate.pop("blocks_json"))
        runs = [json.loads(row[0]) for row in db.execute("""
            SELECT json_object(
              'id',r.id,'batch_id',r.batch_id,'job_id',r.job_id,'job_version',r.job_version,
              'candidate_id',r.candidate_id,'resume_version',r.resume_version,'mode',r.mode,
              'strategy',r.strategy,'retrieval',r.retrieval,'status',r.status,'phase',r.phase,'attempt',r.attempt,
              'resume_available',EXISTS(
                SELECT 1 FROM run_events e WHERE e.run_id=r.id AND e.event='human_interrupt'
                AND e.id > COALESCE((SELECT MAX(requested.id) FROM run_events requested
                                     WHERE requested.run_id=r.id AND requested.event='resume_requested'),0)
              ),
              'report',json(COALESCE(r.report_json,'null')),'error',r.error,
              'created_at',r.created_at,'updated_at',r.updated_at
            ) FROM runs r ORDER BY r.created_at DESC LIMIT 200
        """)]
        batches = [dict(row) for row in db.execute("""
            SELECT b.id,b.job_id,b.status,b.created_at,COUNT(r.id) AS total,
              SUM(CASE WHEN r.status='completed' THEN 1 ELSE 0 END) AS completed,
              SUM(CASE WHEN r.status='failed' OR r.status='needs_review' THEN 1 ELSE 0 END) AS pending
            FROM batches b LEFT JOIN runs r ON r.batch_id=b.id
            GROUP BY b.id ORDER BY b.created_at DESC LIMIT 50
        """)]
        todos = [dict(row) for row in db.execute("""
            SELECT id,run_id,title,detail,status,created_at,updated_at FROM todos
            WHERE status='open' ORDER BY updated_at DESC LIMIT 100
        """)]
        return {"jobs": jobs, "candidates": candidates, "runs": runs, "batches": batches, "todos": todos}


def job_detail(job_id: str) -> dict | None:
    with connection() as db:
        row = db.execute("""
            SELECT j.id,j.name,j.active_version,v.jd,v.requirements_json
            FROM jobs j JOIN job_versions v ON v.job_id=j.id AND v.version=j.active_version WHERE j.id=?
        """, (job_id,)).fetchone()
        return dict(row) if row else None


def candidate_detail(candidate_id: str) -> dict | None:
    with connection() as db:
        row = db.execute("""
            SELECT c.id,c.name,c.active_version AS version,r.blocks_json FROM candidates c
            JOIN resume_versions r ON r.candidate_id=c.id
            WHERE c.id=? AND r.version=c.active_version
        """, (candidate_id,)).fetchone()
        return dict(row) if row else None


def create_job(name: str, jd: str) -> dict:
    job_id = str(uuid4())
    now = utc_now()
    with connection() as db:
        db.execute("INSERT INTO jobs VALUES(?,?,1,?)", (job_id, name, now))
        db.execute(
            "INSERT INTO job_versions VALUES(?,1,?,?,?)",
            (job_id, jd, json.dumps(jd.splitlines(), ensure_ascii=False), now),
        )
    return job_detail(job_id) or {}


def update_job(job_id: str, name: str, jd: str) -> dict | None:
    with connection() as db:
        current = db.execute("SELECT active_version,name FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not current:
            return None
        if current["name"] != name or db.execute(
            "SELECT jd FROM job_versions WHERE job_id=? AND version=?", (job_id, current["active_version"])
        ).fetchone()[0] != jd:
            version = current["active_version"] + 1
            now = utc_now()
            db.execute("UPDATE jobs SET name=?,active_version=? WHERE id=?", (name, version, job_id))
            db.execute(
                "INSERT INTO job_versions VALUES(?,?,?,?,?)",
                (job_id, version, jd, json.dumps(jd.splitlines(), ensure_ascii=False), now),
            )
    return job_detail(job_id)


def create_candidate(name: str, blocks: list[dict]) -> dict:
    candidate_id = str(uuid4())
    now = utc_now()
    with connection() as db:
        db.execute("INSERT INTO candidates(id,name,created_at,active_version) VALUES(?,?,?,1)",
                   (candidate_id, name, now))
        db.execute(
            "INSERT INTO resume_versions VALUES(?,1,?,?)",
            (candidate_id, json.dumps(blocks, ensure_ascii=False), now),
        )
    return candidate_detail(candidate_id) or {}


def update_candidate(candidate_id: str, name: str, blocks: list[dict]) -> dict | None:
    with connection() as db:
        current = db.execute("SELECT name,active_version FROM candidates WHERE id=?", (candidate_id,)).fetchone()
        version = db.execute(
            "SELECT version,blocks_json FROM resume_versions WHERE candidate_id=? AND version=?",
            (candidate_id, current["active_version"] if current else 0),
        ).fetchone()
        if not current or not version:
            return None
        encoded = json.dumps(blocks, ensure_ascii=False)
        if current["name"] != name or version["blocks_json"] != encoded:
            next_version = db.execute(
                "SELECT COALESCE(MAX(version),0)+1 FROM resume_versions WHERE candidate_id=?", (candidate_id,)
            ).fetchone()[0]
            db.execute("UPDATE candidates SET name=?,active_version=? WHERE id=?", (name, next_version, candidate_id))
            db.execute(
                "INSERT INTO resume_versions VALUES(?,?,?,?)",
                (candidate_id, next_version, encoded, utc_now()),
            )
    return candidate_detail(candidate_id)


def create_run(job_id: str, candidate_id: str, mode: str, strategy: str, idempotency_key: str,
               batch_id: str | None = None, retrieval: str = "embedding") -> tuple[dict, bool]:
    now = utc_now()
    run_id = str(uuid4())
    with connection() as db:
        existing = db.execute("SELECT * FROM runs WHERE idempotency_key=?", (idempotency_key,)).fetchone()
        if existing:
            return dict(existing), False
        job = db.execute("SELECT active_version FROM jobs WHERE id=?", (job_id,)).fetchone()
        candidate = db.execute("SELECT active_version FROM candidates WHERE id=?", (candidate_id,)).fetchone()
        if not job or candidate is None or candidate[0] is None:
            raise ValueError("岗位或候选人材料不存在。")
        db.execute("""
            INSERT INTO runs(id,idempotency_key,batch_id,job_id,job_version,candidate_id,resume_version,
              mode,strategy,retrieval,status,phase,created_at,updated_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,'queued','queued',?,?)
        """, (run_id, idempotency_key, batch_id, job_id, job["active_version"],
              candidate_id, candidate["active_version"], mode, strategy, retrieval, now, now))
        db.execute(
            "INSERT INTO run_events(run_id,event,payload_json,created_at) VALUES(?,?,?,?)",
            (run_id, "queued", "{}", now),
        )
        row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        return dict(row), True


def get_run(run_id: str) -> dict | None:
    with connection() as db:
        row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if not row:
            return None
        result = dict(row)
        result["report"] = json.loads(result["report_json"]) if result["report_json"] else None
    result["events"] = events(run_id)
    return result


def run_snapshot(run_id: str) -> tuple[dict, dict] | None:
    with connection() as db:
        row = db.execute("""
            SELECT r.*,j.name AS job_name,jv.jd,c.name AS candidate_name,rv.blocks_json
            FROM runs r JOIN jobs j ON j.id=r.job_id
            JOIN job_versions jv ON jv.job_id=r.job_id AND jv.version=r.job_version
            JOIN candidates c ON c.id=r.candidate_id
            JOIN resume_versions rv ON rv.candidate_id=r.candidate_id AND rv.version=r.resume_version
            WHERE r.id=?
        """, (run_id,)).fetchone()
        if not row:
            return None
        record = dict(row)
        return record, {
            "job": {"id": row["job_id"], "version": row["job_version"], "name": row["job_name"], "jd": row["jd"]},
            "candidate": {"id": row["candidate_id"], "version": row["resume_version"], "name": row["candidate_name"],
                          "blocks": json.loads(row["blocks_json"])},
        }


def update_run(run_id: str, status: str, phase: str, report: dict | None = None, error: str | None = None) -> None:
    now = utc_now()
    with connection() as db:
        db.execute(
            "UPDATE runs SET status=?,phase=?,report_json=?,error=?,updated_at=? WHERE id=?",
            (status, phase, json.dumps(report, ensure_ascii=False) if report is not None else None,
             error, now, run_id),
        )
        db.execute(
            "INSERT INTO run_events(run_id,event,payload_json,created_at) VALUES(?,?,?,?)",
            (run_id, status, json.dumps({"phase": phase, "error": error}, ensure_ascii=False), now),
        )
        if status in {"needs_review", "failed"}:
            todo_id = str(uuid4())
            db.execute(
                "INSERT INTO todos VALUES(?,?,?,?,'open',?,?)",
                (todo_id, run_id, "核验任务需要人工处理", error or "报告需要人工补充或复核。", now, now),
            )
        batch_id = db.execute("SELECT batch_id FROM runs WHERE id=?", (run_id,)).fetchone()[0]
        if batch_id:
            statuses = [row[0] for row in db.execute(
                "SELECT status FROM runs WHERE batch_id=?", (batch_id,)
            )]
            batch_status = "running" if any(item in {"queued", "running"} for item in statuses) else (
                "completed" if all(item == "completed" for item in statuses) else "needs_review"
            )
            db.execute("UPDATE batches SET status=? WHERE id=?", (batch_status, batch_id))


def record_run_event(run_id: str, event: str, payload: dict, phase: str | None = None) -> None:
    now = utc_now()
    with connection() as db:
        if phase:
            db.execute(
                "UPDATE runs SET phase=?,updated_at=? WHERE id=? AND status='running'",
                (phase, now, run_id),
            )
        db.execute(
            "INSERT INTO run_events(run_id,event,payload_json,created_at) VALUES(?,?,?,?)",
            (run_id, event, json.dumps(payload, ensure_ascii=False), now),
        )


def update_report(run_id: str, revision: int, questions: list[dict]) -> dict:
    now = utc_now()
    with connection() as db:
        row = db.execute("SELECT status,report_json FROM runs WHERE id=?", (run_id,)).fetchone()
        if not row or row["status"] != "completed" or not row["report_json"]:
            raise ValueError("只有已完成报告可以编辑。")
        report = json.loads(row["report_json"])
        if report.get("revision", 1) != revision:
            raise ValueError("报告修订版本已变化，请刷新后重试。")
        requirements = {item["requirement"]["id"] for item in report.get("evidence", [])}
        doubts = {item["id"]: item["requirement_id"] for item in report.get("doubts", [])}
        for question in questions:
            if question["requirement_id"] not in requirements or doubts.get(question["doubt_id"]) != question["requirement_id"]:
                raise ValueError("追问关联的岗位要求或疑点无效。")
        if report.get("questions") == questions:
            return report
        report["questions"] = questions
        report["revision"] = revision + 1
        report["closure_receipt"] = None
        report["review_status"] = "待复核"
        report["closure_summary"]["status"] = "待人工确认"
        db.execute("UPDATE runs SET report_json=?,updated_at=? WHERE id=?",
                   (json.dumps(report, ensure_ascii=False), now, run_id))
        db.execute(
            "INSERT INTO run_events(run_id,event,payload_json,created_at) VALUES(?,?,?,?)",
            (run_id, "report_revised", json.dumps({"revision": revision + 1}, ensure_ascii=False), now),
        )
        return report


def create_batch(job_id: str, candidate_ids: list[str], mode: str, strategy: str,
                 key: str, retrieval: str = "embedding") -> tuple[str, list[dict], list[bool]]:
    batch_id = str(uuid4())
    now = utc_now()
    with connection() as db:
        if not db.execute("SELECT 1 FROM jobs WHERE id=?", (job_id,)).fetchone():
            raise ValueError("岗位不存在。")
        placeholders = ",".join("?" for _ in candidate_ids)
        existing = {row[0] for row in db.execute(
            f"SELECT id FROM candidates WHERE id IN ({placeholders})", candidate_ids
        )}
        if existing != set(candidate_ids):
            raise ValueError("批次包含不存在的候选人。")
        existing_batch = db.execute(
            "SELECT id FROM batches WHERE idempotency_key=?", (key,)
        ).fetchone()
        if existing_batch:
            batch_id = existing_batch["id"]
            existing_runs = [dict(row) for row in db.execute(
                "SELECT * FROM runs WHERE batch_id=? ORDER BY created_at", (batch_id,)
            )]
            return batch_id, existing_runs, [False] * len(existing_runs)
        db.execute(
            "INSERT INTO batches(id,job_id,status,created_at,idempotency_key) VALUES(?,?,'queued',?,?)",
            (batch_id, job_id, now, key),
        )
    runs, created = [], []
    for candidate_id in candidate_ids:
        row, is_new = create_run(job_id, candidate_id, mode, strategy, f"{key}:{candidate_id}", batch_id, retrieval)
        runs.append(row)
        created.append(is_new)
    return batch_id, runs, created


def confirm_receipt(run_id: str, revision: int, confirmed_by: str, idem_key: str, snapshot: dict) -> dict:
    now = utc_now()
    with connection() as db:
        existing = db.execute("SELECT receipt_json FROM receipts WHERE idempotency_key=?", (idem_key,)).fetchone()
        if existing:
            return json.loads(existing[0])
        row = db.execute("SELECT report_json,status FROM runs WHERE id=?", (run_id,)).fetchone()
        existing_revision = db.execute(
            "SELECT receipt_json FROM receipts WHERE run_id=? AND revision=?", (run_id, revision),
        ).fetchone()
        if existing_revision:
            return json.loads(existing_revision[0])
        if not row or row["status"] != "completed" or not row["report_json"]:
            raise ValueError("只有已完成报告可以确认结单。")
        report = json.loads(row["report_json"])
        current_revision = report.get("revision", 1)
        if current_revision != revision:
            raise ValueError("报告修订版本已变化，请刷新后确认。")
        receipt_id = "RC-" + str(uuid4())
        receipt = {
            "receipt_id": receipt_id,
            "run_id": run_id,
            "report_version": f"{report.get('report_id', run_id)}/rev-{revision}",
            "confirmed_at": now,
            "confirmed_by": confirmed_by,
            "snapshot_ids": [snapshot["job_version_id"], snapshot["resume_version_id"]],
            "summary": report.get("closure_summary", {}).get("text", ""),
            "snapshot": snapshot,
        }
        db.execute(
            "INSERT INTO receipts VALUES(?,?,?,?,?,?,?,?)",
            (receipt_id, run_id, revision, idem_key, confirmed_by, now,
             json.dumps(snapshot, ensure_ascii=False), json.dumps(receipt, ensure_ascii=False)),
        )
        report["closure_receipt"] = receipt
        report["review_status"] = "已确认"
        report["closure_summary"]["status"] = "已确认"
        db.execute("UPDATE runs SET report_json=?,updated_at=? WHERE id=?",
                   (json.dumps(report, ensure_ascii=False), now, run_id))
        db.execute(
            "INSERT INTO run_events(run_id,event,payload_json,created_at) VALUES(?,?,?,?)",
            (run_id, "confirmed", json.dumps({"receipt_id": receipt_id}, ensure_ascii=False), now),
        )
        return receipt


def events(run_id: str) -> list[dict]:
    with connection() as db:
        result = []
        for row in db.execute(
            "SELECT id,event,payload_json,created_at FROM run_events WHERE run_id=? ORDER BY id",
            (run_id,),
        ):
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            result.append(item)
        return result


def run_progress(run_id: str) -> dict | None:
    with connection() as db:
        row = db.execute(
            "SELECT id,status,phase,error,updated_at FROM runs WHERE id=?",
            (run_id,),
        ).fetchone()
        if not row:
            return None
        result = dict(row)
    result["events"] = events(run_id)
    return result


def queue_run_resume(run_id: str) -> bool:
    now = utc_now()
    with connection() as db:
        cursor = db.execute(
            """UPDATE runs SET status='queued',phase='resuming',error=NULL,updated_at=?
               WHERE id=? AND status='needs_review'
               AND EXISTS (SELECT 1 FROM run_events interrupted
                 WHERE interrupted.run_id=? AND interrupted.event='human_interrupt'
                 AND interrupted.id > COALESCE((SELECT MAX(requested.id) FROM run_events requested
                   WHERE requested.run_id=interrupted.run_id AND requested.event='resume_requested'),0))""",
            (now, run_id, run_id),
        )
        if cursor.rowcount != 1:
            return False
        db.execute(
            "INSERT INTO run_events(run_id,event,payload_json,created_at) VALUES(?,?,?,?)",
            (run_id, "resume_requested", "{}", now),
        )
        db.execute(
            "UPDATE todos SET status='closed',detail='已补充人工复核信息并恢复运行。',updated_at=? "
            "WHERE run_id=? AND status='open'",
            (now, run_id),
        )
        return True


def mark_interrupted_runs() -> int:
    now = utc_now()
    with connection() as db:
        interrupted = [row["id"] for row in db.execute(
            "SELECT id FROM runs WHERE status IN ('queued','running')"
        )]
        db.execute(
            "UPDATE runs SET status='failed',phase='recovery',error='服务重启时任务中断，可安全重试。',updated_at=? WHERE status IN ('queued','running')",
            (now,),
        )
        for run_id in interrupted:
            db.execute(
                "INSERT INTO todos VALUES(?,?,?,?,'open',?,?)",
                (str(uuid4()), run_id, "核验任务因服务重启中断", "已有快照保留，可从岗位看板安全重试。", now, now),
            )
            db.execute(
                "INSERT INTO run_events(run_id,event,payload_json,created_at) VALUES(?,?,?,?)",
                (run_id, "interrupted", "{}", now),
            )
        return len(interrupted)


def list_history(candidate_id: str, job_id: str | None = None) -> list[dict]:
    with connection() as db:
        query = "SELECT id,status,phase,job_id,job_version,resume_version,created_at,updated_at,report_json FROM runs WHERE candidate_id=?"
        args: list[str] = [candidate_id]
        if job_id:
            query += " AND job_id=?"
            args.append(job_id)
        query += " ORDER BY created_at DESC"
        result = []
        for row in db.execute(query, args):
            item = dict(row)
            item["report"] = json.loads(item.pop("report_json")) if item["report_json"] else None
            result.append(item)
        return result


def close_todo(todo_id: str, note: str) -> bool:
    with connection() as db:
        cursor = db.execute(
            "UPDATE todos SET status='closed',detail=?,updated_at=? WHERE id=? AND status='open'",
            (note or "由 HR 标记完成。", utc_now(), todo_id),
        )
        return cursor.rowcount == 1


def import_legacy_workspace(data: dict) -> dict:
    if not isinstance(data, dict) or not isinstance(data.get("jobs"), list) or not isinstance(data.get("candidates"), list):
        raise ValueError("浏览器旧数据缺少岗位或候选人列表。")
    if len(data["jobs"]) > 100 or len(data["candidates"]) > 500 or len(data.get("reviews", {})) > 2000:
        raise ValueError("浏览器旧数据超出导入数量限制。")
    jobs_by_id = {}
    candidates_by_id = {}
    now = utc_now()
    with connection() as db:
        for job in data["jobs"]:
            job_id = str(job.get("id", ""))
            name = str(job.get("name", "")).strip()
            jd = str(job.get("jd", ""))
            if not job_id or not name or not jd or len(name) > 120 or len(jd) > 10000:
                raise ValueError("旧岗位数据格式无效。")
            row = db.execute("SELECT active_version FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not row:
                db.execute("INSERT INTO jobs VALUES(?,?,1,?)", (job_id, name, now))
                db.execute("INSERT INTO job_versions VALUES(?,1,?,?,?)",
                           (job_id, jd, json.dumps(jd.splitlines(), ensure_ascii=False), now))
                version = 1
            else:
                version = row["active_version"]
                current = db.execute("SELECT jd FROM job_versions WHERE job_id=? AND version=?", (job_id, version)).fetchone()[0]
                if current != jd:
                    version += 1
                    db.execute("UPDATE jobs SET name=?,active_version=? WHERE id=?", (name, version, job_id))
                    db.execute("INSERT INTO job_versions VALUES(?,?,?,?,?)",
                               (job_id, version, jd, json.dumps(jd.splitlines(), ensure_ascii=False), now))
            jobs_by_id[job_id] = version
        for candidate in data["candidates"]:
            old_id = str(candidate.get("id", ""))
            candidate_id = "sample-" + old_id if candidate.get("sample") else old_id
            name = str(candidate.get("name", "")).strip()
            blocks = candidate.get("blocks")
            if not candidate_id or not name or not isinstance(blocks, list) or not blocks:
                raise ValueError("旧候选人数据格式无效。")
            encoded = json.dumps(blocks, ensure_ascii=False)
            if not db.execute("SELECT 1 FROM candidates WHERE id=?", (candidate_id,)).fetchone():
                db.execute("INSERT INTO candidates(id,name,created_at,active_version) VALUES(?,?,?,1)",
                   (candidate_id, name, now))
                db.execute("INSERT INTO resume_versions VALUES(?,1,?,?)", (candidate_id, encoded, now))
            else:
                active_version = db.execute(
                    "SELECT active_version FROM candidates WHERE id=?", (candidate_id,)
                ).fetchone()[0]
                active = db.execute(
                    "SELECT blocks_json FROM resume_versions WHERE candidate_id=? AND version=?",
                    (candidate_id, active_version),
                ).fetchone()
                if active["blocks_json"] != encoded:
                    version = db.execute(
                        "SELECT COALESCE(MAX(version),0)+1 FROM resume_versions WHERE candidate_id=?",
                        (candidate_id,),
                    ).fetchone()[0]
                    db.execute("UPDATE candidates SET name=?,active_version=? WHERE id=?",
                               (name, version, candidate_id))
                    db.execute("INSERT INTO resume_versions VALUES(?,?,?,?)",
                               (candidate_id, version, encoded, now))
                else:
                    db.execute("UPDATE candidates SET name=? WHERE id=?", (name, candidate_id))
            candidates_by_id[old_id] = candidate_id
        imported_reviews = 0
        for old_key, review in data.get("reviews", {}).items():
            try:
                old_job_id, old_candidate_id = old_key.split("/", 1)
                job_id = old_job_id
                candidate_id = candidates_by_id[old_candidate_id]
                job_version = jobs_by_id[job_id]
                review_jd = str(review.get("jd", ""))
                if review_jd:
                    existing_job_version = db.execute(
                        "SELECT version FROM job_versions WHERE job_id=? AND jd=? ORDER BY version DESC LIMIT 1",
                        (job_id, review_jd),
                    ).fetchone()
                    if existing_job_version:
                        job_version = existing_job_version["version"]
                    else:
                        job_version = db.execute(
                            "SELECT COALESCE(MAX(version),0)+1 FROM job_versions WHERE job_id=?", (job_id,)
                        ).fetchone()[0]
                        db.execute("INSERT INTO job_versions VALUES(?,?,?,?,?)",
                                   (job_id, job_version, review_jd,
                                    json.dumps(review_jd.splitlines(), ensure_ascii=False), now))
                review_blocks = review.get("blocks") or []
                if review_blocks:
                    blocks_json = json.dumps(review_blocks, ensure_ascii=False)
                    existing_resume_version = db.execute(
                        "SELECT version FROM resume_versions WHERE candidate_id=? AND blocks_json=? ORDER BY version DESC LIMIT 1",
                        (candidate_id, blocks_json),
                    ).fetchone()
                    if existing_resume_version:
                        candidate_version = existing_resume_version["version"]
                    else:
                        candidate_version = db.execute(
                            "SELECT COALESCE(MAX(version),0)+1 FROM resume_versions WHERE candidate_id=?",
                            (candidate_id,),
                        ).fetchone()[0]
                        db.execute("INSERT INTO resume_versions VALUES(?,?,?,?)",
                                   (candidate_id, candidate_version, blocks_json, now))
                else:
                    candidate_version = db.execute(
                        "SELECT active_version FROM candidates WHERE id=?", (candidate_id,)
                    ).fetchone()[0]
                report = review["report"]
                if not isinstance(report, dict) or not isinstance(review.get("questions"), list):
                    continue
                report_id = report.get("report_id") or "legacy-" + str(uuid4())
                run_id = "legacy-" + str(uuid4())
                key = f"legacy:{job_id}:{candidate_id}:{report_id}"
                if db.execute("SELECT 1 FROM runs WHERE idempotency_key=?", (key,)).fetchone():
                    continue
                report["report_id"] = report_id
                report["questions"] = review["questions"]
                report["revision"] = max(1, int(review.get("revision", 1)))
                report["job_version"] = job_version
                report["resume_version"] = candidate_version
                report["job_snapshot"] = {"id": job_id, "version": job_version, "jd": review_jd}
                report["resume_snapshot"] = {
                    "id": candidate_id, "version": candidate_version, "blocks": review_blocks,
                }
                receipt = review.get("receipt")
                if receipt:
                    report["closure_receipt"] = receipt
                    report["review_status"] = "已确认"
                    if report.get("closure_summary"):
                        report["closure_summary"]["status"] = "已确认"
                db.execute("""
                    INSERT INTO runs(id,idempotency_key,job_id,job_version,candidate_id,resume_version,mode,
                    strategy,status,phase,attempt,report_json,created_at,updated_at)
                    VALUES(?,?,?,?,?,?,?,?,'completed','imported',1,?,?,?)
                """, (run_id, key, job_id, job_version, candidate_id, candidate_version,
                      report.get("mode", "demo"), report.get("strategy", "multi_agent"),
                      json.dumps(report, ensure_ascii=False), now, now))
                imported_reviews += 1
            except (KeyError, ValueError, TypeError):
                continue
    return {"jobs": len(jobs_by_id), "candidates": len(candidates_by_id), "reports": imported_reviews}




def get_receipt(receipt_id: str) -> dict | None:
    with connection() as db:
        row = db.execute("SELECT receipt_json FROM receipts WHERE id=?", (receipt_id,)).fetchone()
        return json.loads(row[0]) if row else None

