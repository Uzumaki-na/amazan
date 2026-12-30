# Bring up the existing local GPU stack without replacing an index or model.
[CmdletBinding()]
param([int]$Port=8765, [string]$GraphCollection="", [ValidatePattern("^[a-zA-Z0-9_-]+$")][string]$CollectionName, [switch]$CheckOnly, [switch]$RequirePartners)
$ErrorActionPreference = "Stop"
Push-Location (Split-Path -Parent $PSScriptRoot)
$tunnel = $null
try {
    $python = (Resolve-Path ".venv-ml/Scripts/python.exe").Path
    & $python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name())"
    if ($LASTEXITCODE) { throw "Check the ML environment and GPU driver." }
    minikube status -p minikube | Out-Null
    if ($LASTEXITCODE) {
        minikube start -p minikube --driver=docker --gpus nvidia
        if ($LASTEXITCODE) { throw "Minikube failed to start." }
    }
    kubectl --context minikube -n amazan-infra wait --for=condition=Ready pod/qdrant-0 --timeout=150s
    if ($LASTEXITCODE) { throw "The existing Qdrant StatefulSet must be ready." }
    $autoSelect = -not $CollectionName -and -not $GraphCollection
    if (-not $CollectionName) { $CollectionName = "amazan-products" }
    function Get-LocalCollection {
        try {
            (Invoke-RestMethod "http://127.0.0.1:6333/collections/$CollectionName" -TimeoutSec 3).result
        } catch { $null }
    }
    $deadline = [DateTime]::UtcNow.AddSeconds(150)
    $collection = Get-LocalCollection
    while (-not $collection.points_count -and [DateTime]::UtcNow -lt $deadline) {
        # A ready pod can still be loading the HNSW segments. An early
        # port-forward can exit on the first refused connection.
        if (-not $collection -and (-not $tunnel -or $tunnel.HasExited)) {
            $tunnel = Start-Process kubectl -WindowStyle Hidden -PassThru -ArgumentList @(
                "--context", "minikube", "-n", "amazan-infra", "port-forward",
                "svc/qdrant", "6333:6333", "6334:6334"
            )
        }
        Start-Sleep -Seconds 1
        $collection = Get-LocalCollection
    }
    if ($autoSelect) {
        $aliases = (Invoke-RestMethod "http://127.0.0.1:6333/aliases" -TimeoutSec 10).result.aliases
        if ($aliases.alias_name -contains "amazan-live") {
            $CollectionName = "amazan-live"
            $collection = Get-LocalCollection
        }
    }
    if (-not $collection.points_count -or $collection.status -ne "green") {
        throw "Missing, empty or unhealthy Qdrant collection $CollectionName."
    }
    Write-Host "Using $CollectionName"
    Write-Host "$($collection.points_count) products, status $($collection.status)"
    $graph = "Data(amazan)/graph/neighbors-full.npz"
    $edges = "Data(amazan)/graph/bought-together-edges.parquet"
    if (-not (Test-Path $graph) -or (Get-Item $edges).LastWriteTimeUtc -gt (Get-Item $graph).LastWriteTimeUtc) {
        & $python -m offline.stages.neighbors --split full
        if ($LASTEXITCODE) { throw "Graph preparation failed." }
    }
    $env:QDRANT_URL = "http://127.0.0.1:6333"
    $env:QDRANT_COLLECTION = $CollectionName
    $env:QDRANT_GRAPH_COLLECTION = $GraphCollection
    $env:DEPLOYMENT_TIER = "k3s-gpu"
    $env:HF_HUB_OFFLINE = "1"
    if ($CheckOnly -or $RequirePartners) {
        $options = @()
        if ($RequirePartners) { $options += "--require-partners" }
        & $python -m api.check_local @options
        if ($LASTEXITCODE) { throw "API index check failed. Check gRPC and local artifacts." }
    }
    if (-not $CheckOnly) {
        # Tuned on the local Minikube node. Keep lookups and model calls independent.
        if (-not $env:QDRANT_MAX_SEARCHES) { $env:QDRANT_MAX_SEARCHES = "3" }
        & $python -m uvicorn api.main:app --host 127.0.0.1 --port $Port
        if ($LASTEXITCODE) { throw "API exited with code $LASTEXITCODE." }
    }
} finally {
    if ($tunnel -and -not $tunnel.HasExited) { $tunnel.Kill() }
    Pop-Location
}
