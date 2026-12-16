# 在 docker eval 容器内运行黄金评测 / 历史导入的便捷脚本（复用现有容器，不新建）。
# 用法：
#   .\scripts\run_eval_in_docker.ps1 -Offline -Gate          # 离线评测 + 门禁
#   .\scripts\run_eval_in_docker.ps1 -Gate -Tag 20261216     # 真实评测 + 门禁
#   .\scripts\run_eval_in_docker.ps1 -ImportHistory          # 导入历史趋势（需挂载 docs）
param(
    [switch]$ImportHistory,
    [switch]$Offline,
    [switch]$Gate,
    [string]$Dataset = "",
    [string]$CaseId = "",
    [string]$Category = "",
    [int]$MaxConcurrency = 4,
    [string]$Tag = ""
)
$ErrorActionPreference = "Stop"

$gitCommit = (& git rev-parse --short HEAD 2>$null)
if (-not $gitCommit) { $gitCommit = "unknown" }
$env:EVAL_GIT_COMMIT = $gitCommit

$cmdArgs = @()
if ($ImportHistory) { $cmdArgs += "--import-history" }
if ($Offline) { $cmdArgs += "--offline" }
if ($Gate) { $cmdArgs += "--gate" }
if ($Dataset) { $cmdArgs += "--dataset", $Dataset }
if ($CaseId) { $cmdArgs += "--case-id", $CaseId }
if ($Category) { $cmdArgs += "--category", $Category }
$cmdArgs += "--max-concurrency", "$MaxConcurrency"
if ($Tag) {
    $cmdArgs += "--output-json", "/app/var/evals/eval-report-$Tag.json"
    $cmdArgs += "--output-md", "/app/var/evals/eval-report-$Tag.md"
} else {
    $cmdArgs += "--output-json", "/app/var/evals/eval-report.json"
    $cmdArgs += "--output-md", "/app/var/evals/eval-report.md"
}

Write-Host "EVAL_GIT_COMMIT=$gitCommit"
Write-Host "docker compose run --profile eval --rm eval python -m evals.cli $cmdArgs"
docker compose run --profile eval --rm eval python -m evals.cli @cmdArgs
exit $LASTEXITCODE