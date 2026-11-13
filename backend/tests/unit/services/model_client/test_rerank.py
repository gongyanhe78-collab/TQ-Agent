"""DashScope rerank 客户端测试。"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.services.model_client.rerank import DashScopeRerankClient
from app.services.query.models import ChunkEvidence


class _Response:
    """模拟成功响应。"""

    status_code = 200
    text = ""

    @staticmethod
    def json():
        return {
            "output": {
                "results": [
                    {"index": 2, "relevance_score": 0.91},
                    {"index": 0, "relevance_score": 0.72},
                ]
            }
        }


class _Session:
    """记录 rerank 请求。"""

    def __init__(self):
        self.endpoint = ""
        self.payload = None
        self.headers = None
        self.timeout = None

    def post(self, endpoint, headers, json, timeout):
        self.endpoint = endpoint
        self.headers = headers
        self.payload = json
        self.timeout = timeout
        return _Response()


def _settings():
    """构造最小 rerank 配置。"""
    return SimpleNamespace(
        dashscope_api_key="test-key",
        dashscope_rerank_model="qwen3-rerank",
        dashscope_rerank_endpoint=(
            "https://dashscope.aliyuncs.com/api/v1/services/rerank/"
            "text-rerank/text-rerank"
        ),
        model_connect_timeout_seconds=10.0,
        model_read_timeout_seconds=30.0,
    )


def _chunks():
    """构造三个可重排的文本块。"""
    return [
        ChunkEvidence("c1", "case-1", "2025-01-01", "weather_facts", "块1", "内容1", 0.03),
        ChunkEvidence("c2", "case-1", "2025-01-01", "circulation", "块2", "内容2", 0.02),
        ChunkEvidence("c3", "case-1", "2025-01-01", "forecast", "块3", "内容3", 0.01),
    ]


class TestDashScopeRerankClient(unittest.TestCase):
    """重排序应按模型分数调整候选顺序。"""

    def test_reorders_hits_and_sends_expected_payload(self):
        """响应索引应映射回原始文本块，并保留 top_n 上限。"""
        session = _Session()
        client = DashScopeRerankClient(_settings(), session=session)

        result = client.rerank("环流形势如何？", _chunks(), top_n=2)

        self.assertEqual([item.chunk_id for item in result], ["c3", "c1"])
        self.assertEqual(session.payload["model"], "qwen3-rerank")
        self.assertEqual(session.payload["parameters"]["top_n"], 2)
        self.assertIn("标题：块1", session.payload["input"]["documents"][0])
        self.assertEqual(session.headers["Authorization"], "Bearer test-key")


if __name__ == "__main__":
    unittest.main()
