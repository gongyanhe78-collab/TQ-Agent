"""Deep Agents 按 request_id 分桶的 A/B 版本路由。"""

from __future__ import annotations

import threading
from typing import Any

from app.agents.harness.factory import build_production_agent
from app.core.config import Settings
from app.services.model_client.embedding import DashScopeEmbeddingClient
from app.services.model_client.rerank import DashScopeRerankClient
from app.services.vector.hybrid import MilvusHybridRetriever


class AbDeepAgentRouter:
    """按 request_id 分桶路由 A/B 版 Deep Agent（阶段7 A/B 运行时接入）。

    参数说明：
        agent_a: 容器启动时已构建的 A 版 agent（复用进程级单例，避免重复构建）。
        settings: 项目配置。
        chat_client: DashScopeChatClient。
        retriever/embedding_client/reranker: 进程级共享客户端。
        prompt_resolver: PromptRegistry，用于解析 A/B 版本与分桶。
        ab_name: 参与 A/B 的模板名（默认 supervisor.main）。
    说明：
        A 版直接复用传入的 agent_a（未启用 A/B 或未分到 B 桶时恒走 A）；
        B 版首次被分到 B 桶时懒构建并按 (ab_name, b_version) 缓存，
        避免 A/B 未启用时的额外开销；构建图本身无网络调用。
    """

    def __init__(
        self,
        *,
        agent_a: Any,
        settings: Settings,
        chat_client: Any,
        retriever: MilvusHybridRetriever | None = None,
        embedding_client: DashScopeEmbeddingClient | None = None,
        reranker: DashScopeRerankClient | None = None,
        prompt_resolver: Any | None = None,
        ab_name: str = "supervisor.main",
    ) -> None:
        """初始化 A/B 路由。

        参数说明：
            agent_a: A 版 agent 实例（进程级单例）。
            settings: 项目配置。
            chat_client: DashScopeChatClient。
            retriever/embedding_client/reranker: 进程级共享客户端。
            prompt_resolver: PromptRegistry。
            ab_name: 参与 A/B 的模板名。
        """
        self._agent_a = agent_a
        self._settings = settings
        self._chat_client = chat_client
        self._retriever = retriever
        self._embedding_client = embedding_client
        self._reranker = reranker
        self._prompt_resolver = prompt_resolver
        self._ab_name = ab_name
        self._agent_b_cache: dict[tuple[str, int], Any] = {}
        self._lock = threading.Lock()

    def get_agent(self, request_id: str) -> tuple[str, Any]:
        """按 request_id 分桶返回 (桶, agent)。

        参数说明：
            request_id: 请求贯穿 ID（稳定分桶键）。
        返回：
            ("A", A版agent) 或 ("B", B版agent)；未启用 A/B、分桶为 A、
            或 B 版缺失时恒返回 ("A", A版agent)。
        """
        template = None
        if self._prompt_resolver is not None:
            try:
                template = self._prompt_resolver.get_prompt_ab(self._ab_name, request_id)
            except Exception:  # noqa: BLE001 - 版本库异常回退 A 版
                template = None
        if template is None or template.get("ab_bucket") != "B":
            return "A", self._agent_a
        b_version = int(template.get("version") or 0)
        key = (self._ab_name, b_version)
        with self._lock:
            agent = self._agent_b_cache.get(key)
            if agent is None:
                agent = build_production_agent(
                    self._settings,
                    self._chat_client,
                    retriever=self._retriever,
                    embedding_client=self._embedding_client,
                    reranker=self._reranker,
                    system_prompt=str(template.get("content") or ""),
                )
                self._agent_b_cache[key] = agent
            return "B", agent
