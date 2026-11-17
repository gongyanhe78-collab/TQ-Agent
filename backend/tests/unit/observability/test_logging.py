"""结构化日志脱敏测试。"""

from __future__ import annotations

import logging
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.observability.logging import JsonContextFormatter, sanitize_text


class LoggingSanitizeTest(unittest.TestCase):
    """日志不得泄露鉴权、API Key 或超长问题正文。"""

    def test_sanitize_secrets_and_truncate(self) -> None:
        """Authorization/API Key 应脱敏，长文本应截断。"""
        text = sanitize_text(
            "Authorization: Bearer abcdefg api_key=secret123 "
            + "问题" * 200
        )
        self.assertNotIn("abcdefg", text)
        self.assertNotIn("secret123", text)
        self.assertIn("[已脱敏]", text)
        self.assertLessEqual(len(text), 220)

    def test_json_formatter_contains_context_fields(self) -> None:
        """JSON 日志应包含 request_id 与脱敏后的 message。"""
        formatter = JsonContextFormatter()
        record = logging.LogRecord(
            "app.test",
            logging.INFO,
            __file__,
            1,
            "token=secret-value",
            args=(),
            exc_info=None,
        )
        rendered = formatter.format(record)
        self.assertIn('"request_id"', rendered)
        self.assertNotIn("secret-value", rendered)


if __name__ == "__main__":
    unittest.main()
