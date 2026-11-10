"""PDF 文本读取：保留页码标记，供过程解析与后续图片关联复用。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class PdfDocument:
    """一份 PDF 的文本结果。

    参数说明：
        path: PDF 文件路径。
        pages: 每页纯文本，下标 0 对应第 1 页。
        text: 带页码标记的全文，供领域层过程切分使用。
    """

    path: Path
    pages: tuple[str, ...]
    text: str


def read_pdf_document(pdf_path: Path) -> PdfDocument:
    """读取 PDF 每页文本并拼接为带页码标记的全文。

    参数说明：
        pdf_path: PDF 文件路径。
    返回：
        PdfDocument；文本为空时仍保留空页，避免页码错位。
    """
    path = Path(pdf_path)
    reader = PdfReader(str(path))
    pages = tuple((page.extract_text() or "").strip() for page in reader.pages)
    text = "\n".join(
        f"===== 第{page_no}页 =====\n{content}"
        for page_no, content in enumerate(pages, start=1)
    )
    return PdfDocument(path=path, pages=pages, text=text)
