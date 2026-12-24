"""Local document extraction adapted from Zhiyin's resume TextExtractor."""
from io import BytesIO
from pathlib import PurePath

import pdfplumber
from docx import Document
from pydantic import BaseModel, Field

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_TEXT_CHARS = 24000


class SourceBlock(BaseModel):
    page: int | None = Field(default=None, ge=1, le=30)
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


def extract_document(filename: str, content: bytes) -> list[SourceBlock]:
    suffix = PurePath(filename).suffix.lower()
    if suffix not in {".pdf", ".docx", ".txt"}:
        raise ValueError("请上传 PDF、DOCX 或 UTF-8 TXT 文件。")
    if not content or len(content) > MAX_FILE_BYTES:
        raise ValueError("请选择非空文件，大小应在 5 MB 以内。")
    if suffix == ".pdf":
        with pdfplumber.open(BytesIO(content)) as document:
            if len(document.pages) > 30:
                raise ValueError("PDF 最多支持 30 页。")
            pages = [(page.page_number, page.extract_text() or "") for page in document.pages]
    elif suffix == ".docx":
        document = Document(BytesIO(content))
        paragraphs = [paragraph.text for paragraph in document.paragraphs]
        rows = [" | ".join(cell.text.strip() for cell in row.cells)
                for table in document.tables for row in table.rows]
        pages = [(None, "\n".join([*paragraphs, *rows]))]
    else:
        try:
            pages = [(None, content.decode("utf-8-sig"))]
        except UnicodeDecodeError as error:
            raise ValueError("TXT 文件请使用 UTF-8 编码。") from error
    if sum(len(text.strip()) for _, text in pages) > MAX_TEXT_CHARS:
        raise ValueError("提取文本超过 24,000 字，请分段处理。")
    blocks = [SourceBlock(page=page, text=text.strip()) for page, text in pages if text.strip()]
    if not blocks:
        raise ValueError("文件没有可提取的文本。扫描件请先进行 OCR，或直接粘贴原文。")
    return blocks

