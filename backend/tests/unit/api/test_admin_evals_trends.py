# -*- coding: utf-8 -*-
"""管理员评测趋势接口测试：读库优先 / 库空回退文件 / 权限（SQLite + 假容器）。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from app.api.dependencies import get_services
from app.api.routes.admin import router as admin_router
from app.core.config import Settings
from app.db.base import Base
from app.repositories.eval_repository import save_report

_ADMIN = {"user_id": "admin-1", "username": "admin_demo", "role": "admin", "status": "active"}
_USER = {"user_id": "user-1", "username": "normal", "role": "user", "status": "active"}


class _FakeAuthService:
    """返回固定用户的假认证服务，供 AdminUserDep 依赖链使用。"""

    def __init__(self, user: dict | None) -> None:
        self._user = user

    def get_current_user(self, token: str) -> dict:
        """按令牌返回预设用户；未登录用户抛 InvalidCredentials。"""
        if self._user is None:
            from app.services.auth_service import InvalidCredentials
            raise InvalidCredentials("未登录")
        return self._user


class AdminEvalTrendsRoutesTestCase(unittest.TestCase):
    """评测趋势接口：读库优先、回退文件、权限控制。"""

    def setUp(self) -> None:
        """构造 SQLite 引擎与测试客户端。"""
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)

    def _client(self, user: dict, project_root: Path) -> TestClient:
        """构造带 admin 路由与假容器的测试客户端。"""
        settings = Settings.from_env()
        services = SimpleNamespace(
            settings=SimpleNamespace(project_root=project_root),
            auth_service=_FakeAuthService(user),
            engine=self.engine,
        )
        app = FastAPI()
        app.include_router(admin_router)
        app.dependency_overrides[get_services] = lambda: services
        return TestClient(app)

    def _headers(self) -> dict[str, str]:
        """携带 Bearer 令牌的请求头。"""
        return {"Authorization": "Bearer fake-token"}

    def test_requires_admin(self) -> None:
        """普通用户访问返回 403。"""
        with tempfile.TemporaryDirectory() as tmp:
            client = self._client(_USER, Path(tmp))
            response = client.get("/api/admin/evals/trends", headers=self._headers())
            self.assertEqual(response.status_code, 403)

    def test_reads_db_first(self) -> None:
        """库中有数据时优先返回库记录，字段结构兼容前端。"""
        save_report(
            self.engine,
            {
                "git_commit": "abc",
                "dataset_sha256": "sha",
                "dataset_version": "golden-v1",
                "started_at": "2026-12-16T00:00:00+00:00",
                "ended_at": "2026-12-16T00:10:00+00:00",
                "real_model": True,
                "summary": {"route_accuracy": 0.9, "case_hit_rate": 1.0},
                "results": [],
                "failures": [],
            },
            mode="golden",
            gate_passed=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            client = self._client(_ADMIN, Path(tmp))
            response = client.get("/api/admin/evals/trends", headers=self._headers())
            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["total"], 1)
            item = payload["items"][0]
            self.assertEqual(item["dataset_version"], "golden-v1")
            self.assertEqual(item["summary"]["route_accuracy"], 0.9)
            self.assertEqual(item["real_model"], True)
            self.assertEqual(item["failure_count"], 0)
            self.assertTrue(item["recorded_at"].endswith("+00:00"))

    def test_falls_back_to_files_when_db_empty(self) -> None:
        """库为空时回退读 docs/evals/trends/*.jsonl 文件。"""
        with tempfile.TemporaryDirectory() as tmp:
            trend_dir = Path(tmp) / "docs" / "evals" / "trends"
            trend_dir.mkdir(parents=True)
            (trend_dir / "real-evaluation-trends.jsonl").write_text(
                json.dumps(
                    {
                        "recorded_at": "2026-11-16T06:52:15.460777+00:00",
                        "dataset_version": "golden-v1",
                        "git_commit": "abc",
                        "real_model": False,
                        "summary": {"route_accuracy": 0.0},
                        "failure_count": 30,
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            client = self._client(_ADMIN, Path(tmp))
            response = client.get("/api/admin/evals/trends", headers=self._headers())
            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["total"], 1)
            self.assertEqual(payload["items"][0]["failure_count"], 30)

    def test_db_preferred_over_files(self) -> None:
        """库与文件都有数据时，以库为准。"""
        save_report(
            self.engine,
            {
                "git_commit": "db",
                "dataset_version": "golden-v1",
                "ended_at": "2026-12-16T00:10:00+00:00",
                "real_model": True,
                "summary": {"route_accuracy": 0.95},
                "results": [],
                "failures": [],
            },
            mode="golden",
        )
        with tempfile.TemporaryDirectory() as tmp:
            trend_dir = Path(tmp) / "docs" / "evals" / "trends"
            trend_dir.mkdir(parents=True)
            (trend_dir / "old.jsonl").write_text(
                json.dumps(
                    {
                        "recorded_at": "2026-11-16T06:52:15+00:00",
                        "dataset_version": "golden-v1",
                        "summary": {"route_accuracy": 0.1},
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            client = self._client(_ADMIN, Path(tmp))
            response = client.get("/api/admin/evals/trends", headers=self._headers())
            payload = response.json()
            self.assertEqual(payload["total"], 1)
            self.assertEqual(payload["items"][0]["git_commit"], "db")
            self.assertEqual(payload["items"][0]["summary"]["route_accuracy"], 0.95)


if __name__ == "__main__":
    unittest.main()