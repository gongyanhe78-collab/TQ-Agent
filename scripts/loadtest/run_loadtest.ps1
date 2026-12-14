# 阶段11：一键压测（Windows / PowerShell）
# 流程：读取 .env 压测参数 → 预注册测试账号 → docker compose run 容器装 locust 跑 headless
#       → 并行采样 docker stats → 汇总输出到 .tmp/loadtest/。
param(
    [int]$Users = 20,
    [int]$Concurrency = 5,
    [int]$Seconds = 60
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $root

# 1) 读取 .env 中的 LOADTEST_*（未指定时用默认值）
if (Test-Path ".env") {
    $envMap = @{}
    Get-Content ".env" | ForEach-Object {
        if ($_ -match '^([A-Z_]+)=(.*)$') { $envMap[$matches[1]] = $matches[2] }
    }
    if (-not $PSBoundParameters.ContainsKey("Users") -and $envMap.ContainsKey("LOADTEST_USERS")) { $Users = [int]$envMap["LOADTEST_USERS"] }
    if (-not $PSBoundParameters.ContainsKey("Concurrency") -and $envMap.ContainsKey("LOADTEST_CONCURRENCY")) { $Concurrency = [int]$envMap["LOADTEST_CONCURRENCY"] }
    if (-not $PSBoundParameters.ContainsKey("Seconds") -and $envMap.ContainsKey("LOADTEST_RUN_SECONDS")) { $Seconds = [int]$envMap["LOADTEST_RUN_SECONDS"] }
}

# 2) 检查 api 容器
docker compose ps api | Out-Null
if ($LASTEXITCODE -ne 0) { Write-Error "api 容器未运行，请先 docker compose up -d"; exit 1 }

# 3) 预注册测试账号 loadtest_01..loadtest_N（已存在返回 409，忽略）
Write-Host "预注册 $Users 个压测账号 ..."
for ($i = 1; $i -le $Users; $i++) {
    $name = "loadtest_{0:d2}" -f $i
    $body = @{ username = $name; password = "Test@12345" } | ConvertTo-Json
    try { Invoke-WebRequest -Uri "http://localhost:8000/api/auth/register" -Method POST `
        -ContentType "application/json" -Body $body -UseBasicParsing -TimeoutSec 10 | Out-Null } catch { }
}

# 4) 采样 docker stats（后台并行）
$statsFile = ".tmp/loadtest/stats.csv"
New-Item -ItemType Directory -Path ".tmp/loadtest" -Force | Out-Null
$job = Start-Job -ScriptBlock {
    param($statsFile, $root, $durationSec)
    Set-Location $root
    # 逐行追加写入，避免 job 被 Stop-Job 中断后采样数据丢失。
    Set-Content -LiteralPath $statsFile -Encoding utf8 -Value "time,container,cpu_percent,mem_usage"
    $end = (Get-Date).AddSeconds($durationSec + 30)
    while ((Get-Date) -lt $end) {
        $lines = docker stats --no-stream --format "{{.Name}},{{.CPUPerc}},{{.MemUsage}}" risk-master-rebuild-api-1 risk-master-rebuild-postgres-1 risk-master-rebuild-milvus-1 2>$null
        foreach ($line in $lines) {
            if ($line -and $line -notmatch '^CONTAINER') { Add-Content -LiteralPath $statsFile -Encoding utf8 -Value "$(Get-Date -Format 'HH:mm:ss'),$line" }
        }
        Start-Sleep -Seconds 10
    }
} -ArgumentList $statsFile, $root, $Seconds

# 5) 跑 locust headless（复用现有镜像，不建新镜像）
Write-Host "启动 locust：users=$Users concurrency=$Concurrency seconds=$Seconds"
docker compose run --rm --no-deps -v "${PWD}:/app" api sh -c (
    "python -m pip install --quiet -i https://pypi.tuna.tsinghua.edu.cn/simple locust 2>&1 | tail -1; " +
    "cd /app && mkdir -p .tmp/loadtest && " +
    "LOADTEST_USER_COUNT=$Users locust -f scripts/loadtest/locustfile.py --host http://api:8000 " +
    "--headless -u $Users -r $Concurrency -t ${Seconds}s " +
    "--csv .tmp/loadtest/result --html .tmp/loadtest/report.html 2>&1 | tee .tmp/loadtest/locust.log"
)
$locustExit = $LASTEXITCODE

# 6) 停止采样并汇总
Stop-Job $job -ErrorAction SilentlyContinue | Out-Null
Remove-Job $job -ErrorAction SilentlyContinue | Out-Null

Write-Host "=== 压测结束 exit=$locustExit ==="
if (Test-Path ".tmp/loadtest/result_stats.csv") {
    Get-Content ".tmp/loadtest/result_stats.csv" -Encoding utf8 | Select-Object -First 25
}
if (Test-Path ".tmp/loadtest/stats.csv") {
    Write-Host "=== 资源采样（api 容器）==="
    Import-Csv ".tmp/loadtest/stats.csv" | Where-Object { $_.container -eq "risk-master-rebuild-api-1" } | Select-Object -Last 6
}
exit $locustExit
