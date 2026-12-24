"""Read-only MCP tools scoped to the materials passed by one workflow run."""
import json

from mcp.server.fastmcp import FastMCP

from .documents import SourceBlock
from .retrieval import search
from .workflow import index_sources, requirements_from

server = FastMCP("zhiyin-recruitment-evidence", json_response=True)


@server.tool()
def get_job_requirements(jd: str) -> dict:
    """Parse requirement IDs from the current immutable JD text."""
    return {"requirements": [item.model_dump() for item in requirements_from(jd)]}


@server.tool()
def search_resume_evidence(
    requirement: str, resume_blocks_json: str, top_k: int = 5, strategy: str = "bm25"
) -> dict:
    """Search the supplied immutable resume snapshot and return source-linked evidence candidates."""
    blocks = [SourceBlock.model_validate(item) for item in json.loads(resume_blocks_json)]
    lines = index_sources(blocks)
    hits, actual_strategy, tokens = search(requirement, lines, top_k=top_k, strategy=strategy)
    return {"hits": [hit.model_dump() for hit in hits], "strategy": actual_strategy, "tokens": tokens}


if __name__ == "__main__":
    server.run(transport="stdio")
