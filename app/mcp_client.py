"""Bounded stdio MCP client for workflow evidence retrieval."""
from __future__ import annotations

import json
import os
import sys
import anyio
from time import perf_counter
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .documents import SourceBlock
from .evidence_search import EvidenceSearchHit
from .workflow import Requirement
from .resilience import CircuitBreaker

mcp_breaker = CircuitBreaker()


async def _search(
    requirements: list[Requirement],
    blocks: list[SourceBlock],
    retrieval: str,
    progress_callback=None,
) -> tuple[dict, list[str], int]:
    timeout = float(os.getenv("RECRUIT_MCP_TIMEOUT_SECONDS", "15"))
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server"],
        env={**os.environ, "PYTHONPATH": str(__import__("pathlib").Path(__file__).resolve().parents[1])},
    )
    with anyio.fail_after(timeout):
        async with stdio_client(parameters) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = {item.name for item in (await session.list_tools()).tools}
                if not {"get_job_requirements", "search_resume_evidence"} <= tools:
                    raise RuntimeError("Required MCP tools were not discovered.")
                if progress_callback:
                    progress_callback(
                        "mcp_progress",
                        {"agent": "MCP 证据检索", "detail": "MCP 握手完成，已发现只读工具", "state": "completed"},
                        "evidence",
                    )
                return await _call_run(session, requirements, blocks, retrieval, progress_callback)


async def _call_run(session, requirements, blocks, retrieval, progress_callback=None):
    from mcp.types import TextContent
    jd = "\n".join(item.text for item in requirements)
    parsed = await session.call_tool("get_job_requirements", {"jd": jd})
    parsed_content = parsed.structuredContent
    if not parsed_content and parsed.content and isinstance(parsed.content[0], TextContent):
        parsed_content = json.loads(parsed.content[0].text)
    if [item["id"] for item in parsed_content["requirements"]] != [item.id for item in requirements]:
        raise RuntimeError("MCP requirement IDs did not match the frozen run.")
    results = {}
    events = ["MCP 握手与工具发现通过"]
    actual_strategies = set()
    total_tokens = 0
    blocks_json = json.dumps([item.model_dump() for item in blocks], ensure_ascii=False)
    for requirement in requirements:
        started_at = perf_counter()
        if progress_callback:
            progress_callback(
                "mcp_progress",
                {
                    "agent": "MCP 证据检索",
                    "requirement_id": requirement.id,
                    "detail": f"正在检索 {requirement.id} 的简历证据",
                    "state": "running",
                },
                "evidence",
            )
        result = await session.call_tool(
            "search_resume_evidence",
            {"requirement": requirement.text, "resume_blocks_json": blocks_json, "top_k": 5,
             "strategy": retrieval},
        )
        payload = result.structuredContent
        if not payload and result.content and isinstance(result.content[0], TextContent):
            payload = json.loads(result.content[0].text)
        actual_strategies.add(payload["strategy"])
        if isinstance(payload.get("tokens"), int):
            total_tokens += payload["tokens"]
        results[requirement.id] = [EvidenceSearchHit.model_validate(item) for item in payload["hits"]]
        if progress_callback:
            progress_callback(
                "mcp_progress",
                {
                    "agent": "MCP 证据检索",
                    "requirement_id": requirement.id,
                    "detail": f"{requirement.id} 检索完成，找到 {len(payload['hits'])} 个候选片段",
                    "state": "completed",
                    "elapsed_ms": round((perf_counter() - started_at) * 1000),
                },
                "evidence",
            )
    events.append(f"MCP tools/call 完成 {len(requirements)} 条岗位检索")
    events.append("实际检索策略：" + "、".join(sorted(actual_strategies)))
    if total_tokens:
        events.append(f"Embedding 输入共 {total_tokens} Token")
    return results, events, total_tokens


def search_with_mcp(
    requirements: list[Requirement],
    blocks: list[SourceBlock],
    retrieval: str = "bm25",
    progress_callback=None,
):
    if not mcp_breaker.allow():
        raise RuntimeError("MCP 熔断器开启中，请稍后重试。")
    try:
        result = anyio.run(_search, requirements, blocks, retrieval, progress_callback)
    except TimeoutError as error:
        mcp_breaker.failure()
        raise TimeoutError("MCP 证据工具超过运行时限。") from error
    except Exception as error:
        mcp_breaker.failure()
        raise RuntimeError(f"MCP 证据工具失败：{type(error).__name__}") from error
    mcp_breaker.success()
    return result


