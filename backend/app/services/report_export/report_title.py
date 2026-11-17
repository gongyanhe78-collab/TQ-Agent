"""从原问题和可见回答提取稳定报告标题，不调用模型。"""

from __future__ import annotations

import re


def report_title(question: str, answer: str) -> str:
    """根据问题中的年份/月份与回答标题推导导出标题。

    参数说明：
        question: 用户原始问题。
        answer: 助手可见回答正文。
    返回：
        稳定标题；问题信息不足时回退到回答首标题或压缩问题文本。
    """
    years = list(dict.fromkeys(re.findall(r"(20\d{2})年", question)))
    months = [
        int(value)
        for value in re.findall(r"(?<!\d)(\d{1,2})月", question)
        if 1 <= int(value) <= 12
    ]
    if len(years) == 1 and len(months) >= 2:
        return f"{years[0]}年{months[0]}月至{months[-1]}月气象灾害分析报告"
    if len(years) == 1 and len(months) == 1:
        return f"{years[0]}年{months[0]}月气象灾害分析报告"
    if len(years) == 1:
        return f"{years[0]}年气象灾害分析报告"
    heading = re.search(r"^#{1,3}\s+(.+)$", answer, flags=re.MULTILINE)
    if heading:
        value = re.sub(r"[*_`#]", "", heading.group(1)).strip(" ：:。")
        if value:
            return value if value.endswith("报告") else f"{value}报告"
    compact = re.sub(r"[\s，。！？：；,.!?:;]+", "", question)
    return f"{compact[:24]}报告" if compact else "气象灾害分析报告"