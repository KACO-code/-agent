"""Reproducible synthetic evaluation without external model calls."""
import argparse
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from dotenv import load_dotenv

from app.documents import SourceBlock
from app.evidence_search import search_resume_evidence
from app.retrieval import search as search_with_retrieval
from app.workflow import WorkflowError, index_sources, run_review

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/evaluation/suite-v1.jsonl"
load_dotenv(ROOT / ".env")


def load_cases(split, case_ids=None, dataset=DATASET):
    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    if split != "all":
        rows = [row for row in rows if row["split"] == split]
    if case_ids:
        requested = set(case_ids)
        rows = [row for row in rows if row["case_id"] in requested]
        found = {row["case_id"] for row in rows}
        missing = requested - found
        if missing:
            raise ValueError(f"Unknown evaluation case IDs: {', '.join(sorted(missing))}")
    return rows


def retrieval(cases):
    rows = []
    for case in cases:
        lines = index_sources([SourceBlock.model_validate(item) for item in case["resume"]])
        relevant = set(case["expected_citation_ids"])
        for strategy in ("keyword", "bm25", "embedding", "rrf"):
            if strategy in {"keyword", "bm25"}:
                hits = search_resume_evidence(case["jd"], lines, strategy=strategy, top_k=5)
                actual_strategy = strategy
                tokens = None
            else:
                hits, actual_strategy, tokens = search_with_retrieval(
                    case["jd"], lines, strategy=strategy, top_k=5,
                )
            returned = [hit.citation_id for hit in hits]
            ranks = [index + 1 for index, item in enumerate(returned) if item in relevant]
            rows.append({
                "case_id": case["case_id"], "family": case["family"],
                "strategy": strategy, "actual_strategy": actual_strategy,
                "relevant_ids": sorted(relevant), "returned_ids": returned,
                "recall_at_5": len(set(returned) & relevant) / len(relevant) if relevant else None,
                "mrr_at_5": 1 / min(ranks) if ranks else 0 if relevant else None,
                "no_answer_candidates_nonempty": bool(returned) if not relevant else None,
                "embedding_tokens": tokens,
            })
    summary = {}
    for strategy in ("keyword", "bm25", "embedding", "rrf"):
        subset = [row for row in rows if row["strategy"] == strategy]
        answered = [row for row in subset if row["recall_at_5"] is not None]
        no_answer = [row for row in subset if row["no_answer_candidates_nonempty"] is not None]
        family_summary = {}
        for family in sorted({row["family"] for row in subset}):
            family_rows = [row for row in subset if row["family"] == family]
            family_answered = [row for row in family_rows if row["recall_at_5"] is not None]
            family_summary[family] = {
                "queries": len(family_rows),
                "recall_at_5": round(statistics.mean(row["recall_at_5"] for row in family_answered), 4)
                if family_answered else None,
                "mrr_at_5": round(statistics.mean(row["mrr_at_5"] for row in family_answered), 4)
                if family_answered else None,
                "no_answer_candidates_nonempty": sum(
                    row["no_answer_candidates_nonempty"] is True for row in family_rows
                ),
                "actual_strategies": dict(Counter(row["actual_strategy"] for row in family_rows)),
            }
        summary[strategy] = {
            "queries": len(subset),
            "recall_at_5": round(statistics.mean(row["recall_at_5"] for row in answered), 4) if answered else None,
            "mrr_at_5": round(statistics.mean(row["mrr_at_5"] for row in answered), 4) if answered else None,
            "no_answer_candidates_nonempty": sum(row["no_answer_candidates_nonempty"] for row in no_answer),
            "no_answer_queries": len(no_answer),
            "actual_strategies": dict(Counter(row["actual_strategy"] for row in subset)),
            "embedding_tokens": sum(row["embedding_tokens"] or 0 for row in subset),
            "by_family": family_summary,
        }
    return {"summary": summary, "cases": rows}


def orchestration(cases, mode, retrieval_strategy, selected_strategies):
    rows = []
    elapsed = {}
    for strategy in selected_strategies:
        elapsed[strategy] = []
        for case in cases:
            start = perf_counter()
            try:
                report = run_review(
                    case["jd"], [SourceBlock.model_validate(item) for item in case["resume"]],
                    mode, strategy, use_mcp=mode == "model", retrieval=retrieval_strategy,
                )
            except WorkflowError as error:
                rows.append({
                    "case_id": case["case_id"], "family": case["family"], "strategy": strategy,
                    "mode": mode, "retrieval": retrieval_strategy, "run_completed": False,
                    "expected_status": case["expected_status"],
                    "failure": str(error), "elapsed_ms": round((perf_counter() - start) * 1000),
                    "model_tokens": None,
                })
                elapsed[strategy].append((perf_counter() - start) * 1000)
                continue
            duration = (perf_counter() - start) * 1000
            elapsed[strategy].append(duration)
            evidence_by_id = {item.requirement.id: item for item in report.evidence}
            evidence = evidence_by_id.get("JD-01")
            cited = {citation.id for citation in evidence.citations} if evidence else set()
            doubts = {item.id: item.requirement_id for item in report.doubts}
            question_links = all(
                any(doubt.id == question.doubt_id and doubt.requirement_id == question.requirement_id
                    for doubt in report.doubts)
                for question in report.questions
            )
            source_ids = set(index_sources([SourceBlock.model_validate(item) for item in case["resume"]]))
            acceptable_citation_sets = [
                set(item) for item in case.get("acceptable_citation_sets", [case["expected_citation_ids"]])
            ]
            cited_hard_conditions = {
                item.requirement_id: item for item in report.hard_checks
            }
            hard_condition = cited_hard_conditions.get(evidence.requirement.id)
            expected_hard_status = case.get("expected_hard_condition_status")
            rows.append({
                "case_id": case["case_id"], "family": case["family"], "strategy": strategy,
                "mode": mode, "retrieval": retrieval_strategy, "run_completed": True,
                "expected_status": case["expected_status"], "actual_status": evidence.status,
                "evidence_reason": evidence.reason,
                "status_correct": evidence.status == case["expected_status"],
                "expected_citations": case["expected_citation_ids"],
                "acceptable_citation_sets": [sorted(item) for item in acceptable_citation_sets],
                "reported_citations": sorted(cited),
                "required_sources_hit": any(item <= cited for item in acceptable_citation_sets),
                "citation_set_match": any(item == cited for item in acceptable_citation_sets),
                "citations_traceable": cited <= source_ids,
                "question_count": len(report.questions),
                "question_link_valid": question_links,
                "expected_question_focus": case["expected_question_focus"],
                "reported_questions": [item.model_dump() for item in report.questions],
                "hard_requirement": case["hard_requirement"],
                "hard_condition_reported": any(item.requirement_id == evidence.requirement.id
                                                for item in report.hard_checks),
                "expected_hard_condition_status": expected_hard_status,
                "reported_hard_condition_status": hard_condition.status if hard_condition else None,
                "hard_condition_correct": (
                    hard_condition.status == expected_hard_status
                    if expected_hard_status and hard_condition else None
                ),
                "reported_hard_conditions": [item.model_dump() for item in report.hard_checks],
                "score_coverage": report.score_coverage,
                "elapsed_ms": round(duration, 2),
                "model_tokens": sum(item.tokens or 0 for item in report.trace),
                "trace": [item.model_dump() for item in report.trace],
            })
    summary = {}
    for strategy in elapsed:
        subset = [row for row in rows if row["strategy"] == strategy]
        completed = [row for row in subset if row.get("run_completed")]
        hard = [row for row in completed if row["hard_requirement"]]
        adjudicated_hard = [
            row for row in hard
            if row.get("expected_hard_condition_status") and row.get("reported_hard_condition_status")
        ]
        timings = sorted(elapsed[strategy])
        status_accuracy_key = "demo_status_accuracy" if mode == "demo" else "status_accuracy"
        summary[strategy] = {
            "cases": len(subset),
            "evaluation_type": "offline_demo_rules_baseline" if mode == "demo" else "real_model_workflow",
            "semantic_model_quality_measured": mode == "model",
            "completed_cases": sum(row.get("run_completed", False) for row in subset),
            "failed_cases": sum(not row.get("run_completed", False) for row in subset),
            status_accuracy_key: round(statistics.mean(row["status_correct"] for row in completed), 4) if completed else None,
            "required_source_recall": round(statistics.mean(row["required_sources_hit"] for row in completed), 4) if completed else None,
            "citation_set_accuracy": round(statistics.mean(row["citation_set_match"] for row in completed), 4) if completed else None,
            "citation_traceability": round(statistics.mean(row["citations_traceable"] for row in completed), 4) if completed else None,
            "question_coverage": round(statistics.mean(row["question_count"] > 0 for row in completed), 4) if completed else None,
            "question_link_validity": round(statistics.mean(row["question_link_valid"] for row in completed), 4) if completed else None,
            "hard_condition_coverage": (
                round(statistics.mean(row["hard_condition_reported"] for row in hard), 4)
                if hard and any(row["reported_hard_conditions"] for row in completed) else None
            ),
            "adjudicated_hard_condition_accuracy": (
                round(statistics.mean(row["hard_condition_correct"] for row in adjudicated_hard), 4)
                if adjudicated_hard else None
            ),
            "mean_score_coverage": round(statistics.mean(row["score_coverage"] for row in completed), 4) if completed else None,
            "latency_ms_p50": round(statistics.median(timings), 2),
            "latency_ms_p95": round(timings[min(len(timings)-1, int((len(timings)-1)*.95))], 2),
            "model_tokens": sum(row["model_tokens"] or 0 for row in subset),
            "reported_model_calls": sum(
                1 for row in subset for step in row.get("trace", []) if step.get("tokens") is not None
            ),
        }
    failures = [row for row in rows if not row.get("run_completed") or
                not row["status_correct"] or not row["citations_traceable"] or
                not row["question_link_valid"]][:2]
    return {"summary": summary, "cases": rows, "failure_examples": failures}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "blind", "all"), default="all")
    parser.add_argument("--suite", choices=("retrieval", "orchestration", "all"), default="all")
    parser.add_argument("--dataset", default=str(DATASET), help="Evaluation JSONL dataset path")
    parser.add_argument("--mode", choices=("demo", "model"), default="demo")
    parser.add_argument("--retrieval", choices=("keyword", "bm25", "embedding", "rrf"), default="bm25")
    parser.add_argument("--case-ids", help="Comma-separated case IDs for a focused evaluation")
    parser.add_argument(
        "--strategies", default="single_agent,fixed_multi_agent,multi_agent",
        help="Comma-separated orchestration strategies for focused comparisons",
    )
    args = parser.parse_args()
    dataset = Path(args.dataset)
    if not dataset.is_absolute():
        dataset = ROOT / dataset
    if not dataset.is_file():
        parser.error(f"Evaluation dataset not found: {dataset}")
    case_ids = [item.strip() for item in args.case_ids.split(",") if item.strip()] if args.case_ids else None
    selected_strategies = [item.strip() for item in args.strategies.split(",") if item.strip()]
    allowed_strategies = {"single_agent", "fixed_multi_agent", "multi_agent"}
    if not selected_strategies or not set(selected_strategies) <= allowed_strategies:
        parser.error("--strategies must contain single_agent, fixed_multi_agent, and/or multi_agent")
    cases = load_cases(args.split, case_ids, dataset)
    dataset_version = "2.0" if dataset.name == "suite-v2.jsonl" else "1.0"
    result = {
        "dataset": dataset.name, "dataset_version": dataset_version, "split": args.split,
        "suite": args.suite, "mode": args.mode, "retrieval_strategy": args.retrieval,
        "cases": len(cases),
        "execution_mode": "offline rules and orchestration" if args.mode == "demo" else "real model with MCP retrieval",
        "external_chat_model_calls": None if args.mode == "model" else 0,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if args.suite in {"retrieval", "all"}:
        result["retrieval"] = retrieval(cases)
    if args.suite in {"orchestration", "all"}:
        result["orchestration"] = orchestration(cases, args.mode, args.retrieval, selected_strategies)
    output = ROOT / "data/evaluation/results"
    output.mkdir(parents=True, exist_ok=True)
    case_scope = "-".join(case_ids) if case_ids else args.split
    scope = f"{args.split}-focused-{case_scope}" if case_ids else args.split
    stem = f"{dataset.stem}-{scope}-{args.suite}-{args.mode}-{args.retrieval}"
    report_path = output / f"{stem}-report.json"
    cases_path = output / f"{stem}-cases.jsonl"
    compact = {key: value for key, value in result.items() if key not in {"retrieval", "orchestration"}}
    for name in ("retrieval", "orchestration"):
        if name in result and isinstance(result[name], dict):
            compact[name] = {key: value for key, value in result[name].items() if key != "cases"}
    report_path.write_text(json.dumps(compact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rows = [row for name in ("retrieval", "orchestration")
            if name in result and isinstance(result[name], dict) and "cases" in result[name]
            for row in result[name]["cases"]]
    cases_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"report": str(report_path.relative_to(ROOT)),
                      "cases": str(cases_path.relative_to(ROOT)),
                      "summary": {key: value["summary"] for key, value in result.items()
                                  if key in {"retrieval", "orchestration"}},
                      "external_chat_model_calls": result["external_chat_model_calls"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
