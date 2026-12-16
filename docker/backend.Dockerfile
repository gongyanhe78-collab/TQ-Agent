# 重建版后端运行时镜像（risk-master-rebuild 的 api / migrate 服务使用本镜像构建）。
# 基础镜像固定版本，统一由 compose.yaml 管理；不在容器外单独 docker run。
FROM public.ecr.aws/docker/library/python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PYTHONPATH=/app/backend \
    TZ=Asia/Shanghai

WORKDIR /app

# 先复制依赖清单，利用 Docker 层缓存避免依赖变更时重复安装。
COPY requirements.txt ./
# 国内网络直连 PyPI 不稳定（构建期曾 ReadTimeout），改用清华镜像源并放宽超时/重试。
RUN python -m pip install --no-cache-dir \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    --timeout 120 --retries 5 \
    -r requirements.txt

# 只复制运行期需要的目录：backend（含 app / migrations / alembic.ini）与 docker（迁移入口）。
COPY backend ./backend
COPY docker ./docker
# 阶段12：MCP server 配置（MCP_ENABLED=0 默认关闭时不读取，无影响）。
COPY config ./config
# 评测数据集（黄金评测 golden_v1.json + manifest，23KB）固化进镜像，
# 供 eval 服务容器内直接评测（版本与代码一致）；可用 EVAL_DATASET 挂载覆盖。
COPY DEV-DOC/eval_data ./eval_data

WORKDIR /app/backend

EXPOSE 8000

# 健康检查使用 Python 标准库，避免额外安装 curl。
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=5 \
    CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
