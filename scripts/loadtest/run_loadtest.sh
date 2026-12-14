#!/usr/bin/env bash
# 阶段11：一键压测（Linux/macOS）
# 用法：bash scripts/loadtest/run_loadtest.sh [-u 20] [-r 5] [-t 60]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

USERS=20; CONCURRENCY=5; SECONDS=60
USERS_ARG=""; CONCURRENCY_ARG=""; SECONDS_ARG=""
while getopts "u:r:t:" opt; do
  case "$opt" in
    u) USERS="$OPTARG"; USERS_ARG="1";;
    r) CONCURRENCY="$OPTARG"; CONCURRENCY_ARG="1";;
    t) SECONDS="$OPTARG"; SECONDS_ARG="1";;
  esac
done

if [ -f .env ]; then
  if [ -z "$USERS_ARG" ]; then USERS="${LOADTEST_USERS:-$USERS}"; fi
  if [ -z "$CONCURRENCY_ARG" ]; then CONCURRENCY="${LOADTEST_CONCURRENCY:-$CONCURRENCY}"; fi
  if [ -z "$SECONDS_ARG" ]; then SECONDS="${LOADTEST_RUN_SECONDS:-$SECONDS}"; fi
fi

docker compose ps api >/dev/null 2>&1 || { echo "api 容器未运行"; exit 1; }

mkdir -p .tmp/loadtest
echo "预注册 $USERS 个压测账号 ..."
for i in $(seq 1 "$USERS"); do
  name=$(printf "loadtest_%02d" "$i")
  curl -s -X POST http://localhost:8000/api/auth/register \
    -H "Content-Type: application/json" \
    -d "{\"username\":\"$name\",\"password\":\"Test@12345\"}" >/dev/null 2>&1 || true
done

echo "启动 locust：users=$USERS concurrency=$CONCURRENCY seconds=$SECONDS"
(
  # 后台采样 docker stats
  : > .tmp/loadtest/stats.csv
  ( for _ in $(seq 1 30); do
      docker stats --no-stream --format "{{.Name}},{{.CPUPerc}},{{.MemUsage}}" \
        risk-master-rebuild-api-1 risk-master-rebuild-postgres-1 risk-master-rebuild-milvus-1 2>/dev/null \
        | { while read -r line; do [ -n "$line" ] && echo "$(date +%H:%M:%S),$line"; done; }
      sleep 10
    done ) > .tmp/loadtest/stats.csv &
  STATS_PID=$!

  docker compose run --rm --no-deps -v "${PWD}:/app" api sh -c \
    "python -m pip install --quiet -i https://pypi.tuna.tsinghua.edu.cn/simple locust 2>&1 | tail -1; \
     cd /app && LOADTEST_USER_COUNT=$USERS locust -f scripts/loadtest/locustfile.py --host http://api:8000 \
     --headless -u $USERS -r $CONCURRENCY -t ${SECONDS}s \
     --csv .tmp/loadtest/result --html .tmp/loadtest/report.html 2>&1 | tee .tmp/loadtest/locust.log"
  EXIT=$?
  kill "$STATS_PID" 2>/dev/null || true
  exit $EXIT
)
