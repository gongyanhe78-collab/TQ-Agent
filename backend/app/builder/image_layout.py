"""PDF 图片版面：图片框分组、图注类型与灾种映射。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ImageBox:
    """PDF 页面上的图片框。

    参数说明：
        x0/top/x1/bottom: PDF 页面坐标系中的左、上、右、下边界。
    """

    x0: float
    top: float
    x1: float
    bottom: float


@dataclass(frozen=True)
class CaptionLine:
    """页面中的图注行。

    参数说明：
        top: 图注在页面上的上边界坐标。
        text: 图注文本。
    """

    top: float
    text: str


@dataclass(frozen=True)
class FigureGroup:
    """一组图片及其图注。

    参数说明：
        caption: 图注文本。
        box: 组内所有图片合并后的裁剪框 (x0, top, x1, bottom)。
        caption_top: 图注在页面上的上边界坐标。
    """

    caption: str
    box: tuple[float, float, float, float]
    caption_top: float


@dataclass(frozen=True)
class CaseStart:
    """个例标题在 PDF 中的起始位置。

    参数说明：
        page_no: 标题所在页码。
        top: 标题在页面上的上边界坐标。
        case_index: 对应 ParsedCase 下标。
    """

    page_no: int
    top: float
    case_index: int


def group_page_figures(
    images: list[ImageBox],
    captions: list[CaptionLine],
) -> list[FigureGroup]:
    """按图注位置把上方图片分组成完整图件。

    参数说明：
        images: 当前页所有图片框。
        captions: 当前页所有图注行。
    返回：
        每个图注对应一个 FigureGroup；没有图片的图注被跳过。
    """
    groups: list[FigureGroup] = []
    previous_caption_top = 0.0
    for caption in sorted(captions, key=lambda item: item.top):
        candidates = [
            image
            for image in images
            if previous_caption_top <= image.top < caption.top
            and image.bottom <= caption.top + 3.0
        ]
        if candidates:
            groups.append(
                FigureGroup(
                    caption=caption.text,
                    box=(
                        min(image.x0 for image in candidates),
                        min(image.top for image in candidates),
                        max(image.x1 for image in candidates),
                        max(image.bottom for image in candidates),
                    ),
                    caption_top=caption.top,
                )
            )
        previous_caption_top = caption.top
    return groups


def case_index_for_position(
    starts: list[CaseStart],
    page_no: int,
    top: float,
) -> int | None:
    """返回位置之前最近的个例；没有则返回 None（月度总结）。"""
    eligible = [
        item
        for item in starts
        if item.page_no < page_no
        or (item.page_no == page_no and item.top <= top + 1.0)
    ]
    if not eligible:
        return None
    return max(eligible, key=lambda item: (item.page_no, item.top)).case_index


def caption_to_image_type(caption: str) -> str:
    """根据图注关键词判断图片类型。"""
    text = caption or ""
    rules = (
        ("sounding", ("探空", "TlnP", "TInP", "温湿廓线")),
        ("radar", ("雷达", "回波", "反射率")),
        ("satellite", ("卫星", "云图", "红外", "可见光")),
        ("precipitation", ("降水", "雨量", "累计降水", "短时强降水")),
        ("synoptic", ("环流", "形势", "海平面气压", "位势高度")),
        ("wind", ("大风", "阵风", "风速", "极大风", "风场", "风廓线")),
        ("temperature", ("高温", "气温", "温度", "变温", "低温")),
        ("warning", ("预警", "风险")),
    )
    for image_type, keywords in rules:
        if any(keyword in text for keyword in keywords):
            return image_type
    return "synoptic"


def caption_to_disasters(
    caption: str,
    case_disasters: set[str],
    primary_disaster: str | None = None,
) -> list[str]:
    """把图注映射到该个例已有的灾种，避免产生新灾种。

    参数说明：
        caption: 图注文本。
        case_disasters: 该个例已有的标准灾种集合。
        primary_disaster: 主灾种；泛化证据图只挂主灾种。
    返回：
        图注对应的灾种列表；泛化图件回退到该个例全部灾种。
    """
    if not case_disasters:
        return []
    text = caption or ""
    fallback = [primary_disaster] if primary_disaster else list(case_disasters)
    if "降水" in text or "雨量" in text or "雨" in text:
        for name in ("暴雨", "大暴雨", "强降水", "雨雪", "降雪"):
            if name in case_disasters:
                return [name]
    if "风" in text:
        for name in ("雷暴大风", "大风"):
            if name in case_disasters:
                return [name]
    if "积雪" in text or "雪" in text:
        for name in ("暴雪", "降雪", "雨雪"):
            if name in case_disasters:
                return [name]
    if "温度" in text or "气温" in text or "变温" in text:
        for name in ("高温", "低温", "寒潮"):
            if name in case_disasters:
                return [name]
    if "寒潮" in text or "降温" in text:
        if "寒潮" in case_disasters:
            return ["寒潮"]
    for name in ("沙尘", "霜冻", "冰雹", "雾"):
        if name in text and name in case_disasters:
            return [name]
    if any(keyword in text for keyword in ("雷达", "卫星", "探空", "环流", "形势", "模式", "预报")):
        return fallback
    return fallback
