"""PDF 图片版面提取：图组裁剪、个例定位与块关联。"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

import pdfplumber
import pypdfium2 as pdfium
from PIL import Image, ImageStat

from app.domain.models import ParsedCase

from .image_layout import (
    CaseStart,
    CaptionLine,
    ImageBox,
    case_index_for_position,
    caption_to_image_type,
    group_page_figures,
)


@dataclass(frozen=True)
class ExtractedFigure:
    """从 PDF 裁出的单个图件。

    参数说明：
        page_no: 来源页码。
        order: 页面内图件序号。
        image_type: 图片类型。
        caption: 图注文本。
        data: PNG 字节。
        width/height: 图片像素尺寸。
        case_index: 对应 ParsedCase 下标；月度总结图为 None。
        chunk_id: 关联文本块 ID。
    """

    page_no: int
    order: int
    image_type: str
    caption: str
    data: bytes
    width: int
    height: int
    case_index: int | None
    chunk_id: str | None


def extract_pdf_figures(
    pdf_path: Path,
    pages: tuple[str, ...],
    cases: list[ParsedCase],
) -> list[ExtractedFigure]:
    """从 PDF 页面裁出图件并绑定图注、个例和文本块。"""
    figures: list[ExtractedFigure] = []
    rendered_pdf = pdfium.PdfDocument(str(pdf_path))
    with pdfplumber.open(pdf_path) as layout_pdf:
        case_starts = _case_start_markers(layout_pdf, cases)
        for page_no, page in enumerate(layout_pdf.pages, start=1):
            captions = _extract_captions(page)
            groups = group_page_figures(_extract_image_boxes(page), captions)
            if not groups:
                continue
            rendered = rendered_pdf[page_no - 1].render(scale=2.5).to_pil().convert("RGB")
            scale_x = rendered.width / float(page.width)
            scale_y = rendered.height / float(page.height)
            for order, group in enumerate(groups, start=1):
                case_index = case_index_for_position(
                    case_starts,
                    page_no,
                    group.caption_top,
                )
                parsed_case = cases[case_index] if case_index is not None else None
                chunk_id = (
                    _best_chunk_id(parsed_case, pages[page_no - 1])
                    if parsed_case
                    else None
                )
                cropped = _crop_group(rendered, group.box, scale_x, scale_y)
                if _is_nearly_blank(cropped):
                    continue
                buffer = io.BytesIO()
                cropped.save(buffer, format="PNG")
                figures.append(
                    ExtractedFigure(
                        page_no=page_no,
                        order=order,
                        image_type=caption_to_image_type(group.caption),
                        caption=group.caption,
                        data=buffer.getvalue(),
                        width=cropped.width,
                        height=cropped.height,
                        case_index=case_index,
                        chunk_id=chunk_id,
                    )
                )
    return figures


def _extract_captions(page) -> list[CaptionLine]:
    """提取页面中以“图 N”开头的图注行。"""
    captions: list[CaptionLine] = []
    for line in page.extract_text_lines(strip=True) or []:
        text = str(line.get("text") or "").strip()
        if re.match(r"^图\s*\d+", text):
            captions.append(CaptionLine(float(line.get("top") or 0), text))
    return captions


def _extract_image_boxes(page) -> list[ImageBox]:
    """提取页面图片框。"""
    return [
        ImageBox(
            x0=float(image.get("x0") or 0),
            top=float(image.get("top") or 0),
            x1=float(image.get("x1") or 0),
            bottom=float(image.get("bottom") or 0),
        )
        for image in (page.images or [])
    ]


def _case_start_markers(layout_pdf, cases: list[ParsedCase]) -> list[CaseStart]:
    """提取每个个例标题在 PDF 中的页码与纵坐标。"""
    starts: list[CaseStart] = []
    for case_index, parsed_case in enumerate(cases):
        title = _normalize_text(parsed_case.case.title)
        found = False
        for page_no, page in enumerate(layout_pdf.pages, start=1):
            for line in page.extract_text_lines(strip=True) or []:
                if title and title in _normalize_text(str(line.get("text") or "")):
                    starts.append(
                        CaseStart(
                            page_no=page_no,
                            top=float(line.get("top") or 0),
                            case_index=case_index,
                        )
                    )
                    found = True
                    break
            if found:
                break
    return starts


def _best_chunk_id(parsed_case: ParsedCase, page_text: str) -> str | None:
    """用页面文本与块文本的字符片段重合度选择最相关块。"""
    chunks = [chunk for chunk in parsed_case.chunks if chunk.chunk_id]
    if not chunks:
        return None
    page_value = _normalize_text(page_text)
    page_ngrams = {
        page_value[index : index + 8]
        for index in range(max(0, len(page_value) - 7))
    }
    best = max(
        chunks,
        key=lambda chunk: len(
            page_ngrams
            & {
                _normalize_text(chunk.content)[index : index + 8]
                for index in range(max(0, len(_normalize_text(chunk.content)) - 7))
            }
        ),
    )
    return best.chunk_id


def _normalize_text(text: str) -> str:
    """移除空白，便于中文标题和片段比较。"""
    return re.sub(r"\s+", "", text or "")


def _crop_group(
    rendered: Image.Image,
    box: tuple[float, float, float, float],
    scale_x: float,
    scale_y: float,
) -> Image.Image:
    """把 PDF 图片框换算为渲染图像坐标并裁剪。"""
    padding = 5.0
    left = max(0, int((box[0] - padding) * scale_x))
    top = max(0, int((box[1] - padding) * scale_y))
    right = min(rendered.width, int((box[2] + padding) * scale_x))
    bottom = min(rendered.height, int((box[3] + padding) * scale_y))
    return rendered.crop((left, top, right, bottom))


def _is_nearly_blank(image: Image.Image) -> bool:
    """过滤白色占位图、透明蒙版和信息量极低的图片。"""
    if image.width < 80 or image.height < 60:
        return True
    sample = image.resize((64, 64)).convert("RGB")
    statistics = ImageStat.Stat(sample)
    pixels = (
        sample.get_flattened_data()
        if hasattr(sample, "get_flattened_data")
        else sample.getdata()
    )
    white_ratio = sum(
        1 for pixel in pixels if min(pixel) >= 250
    ) / (64 * 64)
    return white_ratio > 0.985 or max(statistics.stddev) < 2.0
