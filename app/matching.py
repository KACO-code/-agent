"""Small text matching rules adapted from Zhiyin's skill matching."""
import re


def normalize(value: str) -> str:
    return re.sub(r"\s+", "", value.strip().casefold())


def skills_match(left: str, right: str) -> bool:
    left, right = normalize(left), normalize(right)
    if not left or not right:
        return False
    if left == right:
        return True
    if any(value.isascii() and value.isalnum() and len(value) <= 2 for value in (left, right)):
        return False
    return left in right or right in left


SKILL_GROUPS = (
    ("Python",), ("FastAPI",), ("LangGraph",), ("LangChain",), ("Java",),
    ("Spring Boot",), ("PostgreSQL", "Postgres"), ("Redis",), ("Docker",),
    ("RAG", "检索增强生成"), ("pgvector",), ("Embedding", "向量化"),
    ("Function Calling", "工具调用"), ("Checkpoint", "检查点", "断点恢复"),
    ("评测", "回归评估", "Recall@", "MRR"), ("测试", "pytest", "JUnit"),
    ("文档切分", "文本切分"), ("引用", "溯源"), ("部署", "上线"),
    ("流式", "SSE"), ("人工审核", "人工复核"), ("可观测", "链路追踪"),
)


def has_term(text: str, term: str) -> bool:
    if term.isascii() and term.replace(" ", "").isalnum():
        pattern = r"(?<![a-z0-9_])" + re.escape(term.casefold()) + r"(?![a-z0-9_])"
        return re.search(pattern, text.casefold()) is not None
    return normalize(term) in normalize(text)


def evidence_hits(requirement: str, lines: dict[str, str]) -> list[tuple[str, int]]:
    groups = [group for group in SKILL_GROUPS if any(has_term(requirement, term) for term in group)]
    if groups:
        hits = [
            (key, sum(any(has_term(text, term) for term in group) for group in groups))
            for key, text in lines.items()
        ]
    else:
        hits = [(key, int(skills_match(requirement, text))) for key, text in lines.items()]
    return sorted(((key, count) for key, count in hits if count), key=lambda item: -item[1])

