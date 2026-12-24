"""Optional OpenAI-compatible embeddings with a versioned SQLite cache and BM25 fallback."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
from datetime import datetime, timezone

import httpx

from .evidence_search import EvidenceSearchHit, search_resume_evidence


def embedding_configured() -> bool:
    return bool(
        os.getenv("RECRUIT_EMBEDDING_MODEL", "").strip()
        and os.getenv("RECRUIT_EMBEDDING_BASE_URL", "").strip()
        and os.getenv("RECRUIT_EMBEDDING_API_KEY", "").strip()
    )


def _cached_vectors(model: str, texts: list[str]) -> tuple[dict[str, list[float]], list[str]]:
    from .storage import connection
    keys = {hashlib.sha256(text.encode("utf-8")).hexdigest(): text for text in texts}
    with connection() as db:
        rows = db.execute(
            f"SELECT text_hash,vector_json FROM embedding_cache WHERE model=? AND text_hash IN "
            f"({','.join('?' for _ in keys)})",
            [model, *keys],
        ).fetchall() if keys else []
    vectors = {row["text_hash"]: json.loads(row["vector_json"]) for row in rows}
    tokens = 0
    missing = [key for key in keys if key not in vectors]
    if missing:
        base_url = os.environ["RECRUIT_EMBEDDING_BASE_URL"].strip().rstrip("/")
        headers = {
            "Authorization": f"Bearer {os.environ['RECRUIT_EMBEDDING_API_KEY'].strip()}"
        }
        try:
            response = httpx.post(
                f"{base_url}/embeddings",
                headers=headers,
                json={"model": model, "input": [keys[digest] for digest in missing]},
                timeout=httpx.Timeout(20, connect=5),
            )
            response.raise_for_status()
            payload = response.json()
            usage = payload.get("usage") or {}
            value = usage.get("total_tokens")
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                tokens += value
            ordered = sorted(payload["data"], key=lambda row: row["index"])
            if len(ordered) != len(missing):
                raise ValueError("Embedding response count mismatch.")
            now = datetime.now(timezone.utc).isoformat()
            with connection() as db:
                for digest, row in zip(missing, ordered, strict=True):
                    vector = row["embedding"]
                    if not vector or not all(isinstance(value, (int, float)) for value in vector):
                        raise ValueError("Invalid embedding vector.")
                    vectors[digest] = vector
                    db.execute(
                        "INSERT OR REPLACE INTO embedding_cache VALUES(?,?,?,?)",
                        (model, digest, json.dumps(vector), now),
                    )
        except (httpx.HTTPError, KeyError, ValueError, TypeError) as error:
            raise RuntimeError(f"Embedding 请求失败：{type(error).__name__}") from error
    return {text: vectors[digest] for digest, text in keys.items()}, [
        key for key in keys if key in missing
    ], tokens


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm_left = math.sqrt(sum(value * value for value in left))
    norm_right = math.sqrt(sum(value * value for value in right))
    return dot / (norm_left * norm_right) if norm_left and norm_right else 0


def search(
    query: str, lines: dict, *, top_k: int, strategy: str
) -> tuple[list[EvidenceSearchHit], str, int | None]:
    if strategy not in {"keyword", "bm25", "embedding", "rrf"}:
        raise ValueError("不支持此检索策略。")
    bm25 = search_resume_evidence(query, lines, top_k=top_k, strategy="bm25")
    if strategy in {"keyword", "bm25"}:
        result = search_resume_evidence(query, lines, top_k=top_k, strategy=strategy)
        return result, strategy, None
    if not embedding_configured():
        return bm25, "bm25", None
    try:
        model = os.environ["RECRUIT_EMBEDDING_MODEL"].strip()
        texts = [query, *[line.text for line in lines.values()]]
        vectors, missing, tokens = _cached_vectors(model, texts)
        query_vector = vectors[query]
        embedded = sorted(
            (
                EvidenceSearchHit(
                    citation_id=key, page=line.page, line=line.line, text=line.text,
                    score=max(0, _cosine(query_vector, vectors[line.text])),
                )
                for key, line in lines.items()
            ),
            key=lambda item: -item.score,
        )[:top_k]
        if strategy == "embedding":
            return embedded, "embedding", tokens
        bm25_ranks = {item.citation_id: index + 1 for index, item in enumerate(bm25)}
        vector_ranks = {item.citation_id: index + 1 for index, item in enumerate(embedded)}
        all_ids = set(bm25_ranks) | set(vector_ranks)
        hits_by_id = {item.citation_id: item for item in [*bm25, *embedded]}
        fused = sorted(all_ids, key=lambda item:
                       1 / (60 + bm25_ranks.get(item, 10000)) +
                       1 / (60 + vector_ranks.get(item, 10000))
                       , reverse=True)
        hits = [
            EvidenceSearchHit(**{
                **hits_by_id[key].model_dump(),
                "score": 1 / (60 + bm25_ranks.get(key, 10000)) +
                         1 / (60 + vector_ranks.get(key, 10000)),
            })
            for key in fused[:top_k]
        ]
        return hits, "rrf", tokens
    except (RuntimeError, KeyError, ValueError):
        return bm25, "bm25-fallback", None
