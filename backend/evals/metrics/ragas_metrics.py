"""Ragas 客观回答指标：忠实度（faithfulness）与回答相关性（answer_relevancy）。

与纯本地指标不同，这两项依赖 LLM-as-Judge（复用 DashScope OpenAI 兼容端点），
因此作为「后处理增强指标」挂在真实评测完成后，不参与强门禁判定，避免
评判模型抖动造成回归误报；结果写入报告 summary（ragas_ 前缀），供人工与监控参考。

说明：
    ragas 0.2.15 的输入字段为 user_input / response / retrieved_contexts；
    faithfulness 衡量回答是否忠于检索上下文，answer_relevancy 衡量回答是否切题。
"""

from __future__ import annotations

import math
from typing import Any

from ..schemas.dataset import EvaluationCaseResult

# 汇总指标名（在报告中以 ragas_ 前缀输出）。
FAITHFULNESS_KEY = "ragas_faithfulness"
ANSWER_RELEVANCY_KEY = "ragas_answer_relevancy"
SAMPLE_COUNT_KEY = "ragas_sample_count"


def _mean_ignore_nan(values: list[float]) -> float:
    """计算均值并忽略 NaN 分数（个别样本评判超时不影响整体）。

    参数说明：
        values: Ragas 单样本分数列表（可能含 NaN）。
    返回：
        非 NaN 样本的均值；全部为 NaN 时返回 0.0。
    """
    cleaned = [float(value) for value in values if not math.isnan(float(value))]
    if not cleaned:
        return 0.0
    return round(sum(cleaned) / len(cleaned), 4)


class DashScopeEmbeddings:
    """基于 openai client 的 DashScope embedding，供 Ragas 作评判嵌入模型。

    参数说明：
        api_key: DashScope 兼容端点 API Key。
        base_url: DashScope 兼容端点地址（OpenAI 兼容 /v1）。
        model: 嵌入模型名（如 text-embedding-v4）。
    """

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """批量嵌入文档文本。

        参数说明：
            texts: 待嵌入文本列表。
        返回：
            每个文本的向量列表。
        """
        response = self._client.embeddings.create(
            model=self._model,
            input=[str(text) for text in texts],
        )
        return [item.embedding for item in response.data]

    def embed_query(self, text: str) -> list[float]:
        """嵌入单个查询文本。

        参数说明：
            text: 查询文本。
        返回：
            文本向量。
        """
        response = self._client.embeddings.create(
            model=self._model,
            input=[str(text)],
        )
        return response.data[0].embedding


def collect_ragas_samples(
    results: list[EvaluationCaseResult],
) -> list[dict[str, Any]]:
    """筛选适合 Ragas 评估的样例（有真实回答且有检索上下文的样例）。

    参数说明：
        results: 评测执行结果列表。
    返回：
        Ragas 数据集样例列表，每项含 user_input / response / retrieved_contexts；
        拒答或无结果的样例（无上下文支撑）自动跳过。
    """
    samples: list[dict[str, Any]] = []
    for item in results:
        answer = str(item.answer or "").strip()
        contexts = [c for c in item.contexts if str(c or "").strip()]
        if not answer or not contexts:
            continue
        if item.abstained or item.no_result:
            continue
        samples.append(
            {
                "user_input": item.question,
                "response": answer,
                "retrieved_contexts": contexts,
            }
        )
    return samples


def run_ragas_answer_metrics(
    results: list[EvaluationCaseResult],
    settings: Any,
) -> dict[str, float]:
    """用 Ragas 计算忠实度与回答相关性，返回平均分与样本数。

    参数说明：
        results: 评测执行结果列表。
        settings: 应用配置（需含 dashscope_api_key / dashscope_base_url /
            dashscope_chat_model），供构建评判 LLM。
    返回：
        {ragas_faithfulness, ragas_answer_relevancy, ragas_sample_count}；
        缺少依赖、无可用样例或评判调用失败时返回空字典（不阻塞评测）。
    """
    try:
        from langchain_core.embeddings import Embeddings  # noqa: F401 - 依赖可用性探测
        from langchain_openai import ChatOpenAI
        from openai import OpenAI  # noqa: F401 - 依赖可用性探测
        from ragas import EvaluationDataset, RunConfig, evaluate
        from ragas.embeddings.base import LangchainEmbeddingsWrapper
        from ragas.metrics import answer_relevancy, faithfulness
    except ImportError:
        return {}
    samples = collect_ragas_samples(results)
    if not samples:
        return {}
    dataset = EvaluationDataset.from_list(samples)
    judge = ChatOpenAI(
        api_key=settings.dashscope_api_key,
        base_url=settings.dashscope_base_url,
        model=settings.dashscope_chat_model,
        temperature=0,
    )
    # answer_relevancy 需要向量化，注入 DashScope embedding 作为评判嵌入模型；
    # 直接用 openai client 调用，绕开 langchain 对空文本回退 input="" 的兼容问题。
    embeddings = LangchainEmbeddingsWrapper(
        DashScopeEmbeddings(
            api_key=settings.dashscope_api_key,
            base_url=settings.dashscope_base_url,
            model=settings.dashscope_embedding_model,
        )
    )
    try:
        result = evaluate(
            dataset=dataset,
            metrics=[faithfulness, answer_relevancy],
            llm=judge,
            embeddings=embeddings,
            run_config=RunConfig(timeout=300, max_retries=3, max_workers=24),
        )
    except Exception:
        return {}
    scores = result.scores
    faithfulness_scores = [float(item.get("faithfulness", 0.0)) for item in scores]
    relevancy_scores = [float(item.get("answer_relevancy", 0.0)) for item in scores]
    evaluated_count = sum(
        1 for value in faithfulness_scores if not math.isnan(value)
    )
    return {
        FAITHFULNESS_KEY: _mean_ignore_nan(faithfulness_scores),
        ANSWER_RELEVANCY_KEY: _mean_ignore_nan(relevancy_scores),
        SAMPLE_COUNT_KEY: float(evaluated_count),
    }
