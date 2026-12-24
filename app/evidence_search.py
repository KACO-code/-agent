"""Read-only evidence search constrained to one pre-indexed resume snapshot."""
from __future__ import annotations

import math
import re
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from .matching import evidence_hits

SearchStrategy = Literal["keyword", "bm25"]


class CitationLike(Protocol):
    id: str
    page: int | None
    line: int
    text: str


class EvidenceSearchHit(BaseModel):
    citation_id: str
    page: int | None = None
    line: int
    text: str
    score: float = Field(ge=0)


def tokenize(text: str) -> list[str]:
    """Keep Latin technical terms whole and use overlapping bigrams for Chinese."""
    tokens = []
    for part in re.findall(r"[a-z][a-z0-9_+#./-]*|[\u3400-\u9fff]+", text.casefold()):
        if re.fullmatch(r"[\u3400-\u9fff]+", part):
            if len(part) == 1:
                tokens.append(part)
            else:
                tokens.extend(part[index:index + 2] for index in range(len(part) - 1))
        else:
            tokens.append(part)
    return tokens


def search_resume_evidence(
    query: str,
    lines: dict[str, CitationLike],
    *,
    top_k: int = 5,
    strategy: SearchStrategy = "bm25",
) -> list[EvidenceSearchHit]:
    """Search only the supplied run-scoped citation map and preserve its source IDs."""
    if not query.strip() or len(query) > 300:
        raise ValueError("检索内容须为 1 至 300 个字符。")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 20:
        raise ValueError("top_k 必须为 1 至 20 之间的整数。")
    if strategy not in {"keyword", "bm25"}:
        raise ValueError("不支持此检索策略。")

    if strategy == "keyword":
        matches = evidence_hits(query, {key: value.text for key, value in lines.items()})
        ranked = [(key, float(score)) for key, score in matches]
    else:
        query_terms = tokenize(query)
        documents = {key: tokenize(citation.text) for key, citation in lines.items()}
        document_count = len(documents)
        average_length = sum(len(tokens) for tokens in documents.values()) / max(document_count, 1)
        document_frequency = {
            term: sum(term in set(tokens) for tokens in documents.values())
            for term in set(query_terms)
        }
        ranked = []
        for key, terms in documents.items():
            frequencies = {term: terms.count(term) for term in set(query_terms)}
            score = 0.0
            for term, frequency in frequencies.items():
                if not frequency:
                    continue
                count = document_frequency[term]
                inverse_frequency = math.log(1 + (document_count - count + 0.5) / (count + 0.5))
                length_norm = 1.2 * (0.25 + 0.75 * len(terms) / max(average_length, 1))
                score += inverse_frequency * frequency * 2.2 / (frequency + length_norm)
            if score > 0:
                ranked.append((key, score))

    ranked.sort(key=lambda match: -match[1])
    return [
        EvidenceSearchHit(
            citation_id=citation_id,
            page=lines[citation_id].page,
            line=lines[citation_id].line,
            text=lines[citation_id].text,
            score=score,
        )
        for citation_id, score in ranked[:top_k]
    ]
