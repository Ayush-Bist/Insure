<#
.SYNOPSIS
  Step 3: run each microservice image as a container with plain `docker run` (no Compose),
  on a private network where containers reach each other by name (http://claims:8004).

.EXAMPLE
  .\scripts\docker_run.ps1 -User yourname          # start all 9; open http://127.0.0.1:8000
  .\scripts\docker_run.ps1 -User yourname -Stop    # stop and remove the containers (data volumes are kept)

  Images come from your machine, or are pulled from Docker Hub if missing.
  API keys are read from .env and passed only to the assistant and knowledge containers.
#>
param(
    [Parameter(Mandatory = $true)][string]$User,
    [string]$Tag = "1.0",
    [int]$Port = 8000,
    [switch]$Stop
)
# Docker writes progress to stderr; Windows PowerShell would treat that as an error under "Stop".
# Every docker call is checked with $LASTEXITCODE instead.
$ErrorActionPreference = "Continue"
$Net = "insureco-net"
$Prefix = "insureco-"
# Start order: a service starts after the services it calls.
$Ports = [ordered]@{ notification = 8006; customer = 8002; billing = 8005; policy = 8003; claims = 8004
                     auth = 8001; knowledge = 8008; assistant = 8007; gateway = 8000 }

if ($Stop) {
    foreach ($s in $Ports.Keys) { docker rm -f "$Prefix$s" 2>$null | Out-Null }
    Write-Host "Containers removed. Data volumes kept (docker volume ls --filter name=$Prefix)."
    return
}

# Settings from .env (never copied into an image).
$Settings = @{}
$EnvFile = Join-Path (Split-Path -Parent $PSScriptRoot) ".env"
if (Test-Path $EnvFile) {
    foreach ($line in Get-Content $EnvFile) {
        if ($line -match '^\s*([A-Z0-9_]+)\s*=\s*(.*)\s*$' -and $Matches[2]) { $Settings[$Matches[1]] = $Matches[2].Trim('"') }
    }
}
$Secret = if ($Settings.JWT_SECRET) { $Settings.JWT_SECRET } else { "dev-only-secret-change-me-in-production-0123456789" }
$Common = @("-e", "JWT_SECRET=$Secret")
foreach ($s in $Ports.Keys) { $Common += @("-e", "$($s.ToUpper())_URL=http://${s}:$($Ports[$s])") }
$Only = @{
    assistant = "ASSISTANT_PROVIDER", "GROQ_API_KEY", "GROQ_MODEL", "ANTHROPIC_API_KEY", "ASSISTANT_MODEL", "ASSISTANT_EFFORT",
                "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_API_VERSION", "AZURE_OPENAI_CHAT_DEPLOYMENT", "AZURE_OPENAI_REASONING"
    knowledge = "EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "VECTOR_STORE", "QDRANT_URL", "SEARCH_MODE", "BLOB_STORE",
                "AZURE_STORAGE_CONNECTION_STRING", "AZURE_STORAGE_CONTAINER", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY",
                "AZURE_OPENAI_API_VERSION", "AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "AZURE_OPENAI_EMBEDDING_DIMENSIONS"
    auth      = "ADMIN_EMAIL", "ADMIN_PASSWORD"
}

docker network inspect $Net 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) { docker network create $Net | Out-Null }

foreach ($s in $Ports.Keys) {
    $name = "$Prefix$s"
    docker rm -f $name 2>$null | Out-Null
    $runArgs = @("run", "-d", "--name", $name, "--network", $Net, "--network-alias", $s, "--restart", "unless-stopped",
              "-v", "$Prefix$s-data:/data") + $Common
    foreach ($key in $Only[$s]) { if ($Settings[$key]) { $runArgs += @("-e", "$key=$($Settings[$key])") } }
    if ($s -eq "assistant") { $runArgs += @("-e", "HTTP_TIMEOUT_SECONDS=30") }
    if ($s -eq "gateway") { $runArgs += @("-p", "${Port}:8000") }     # only the gateway is reachable from the host
    $runArgs += "$User/insureco-${s}:$Tag"
    Write-Host "start $name" -ForegroundColor Cyan
    docker @runArgs | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "could not start $name" }
    # Wait until the container reports healthy before starting the services that call it.
    for ($i = 0; $i -lt 90; $i++) {
        $state = docker inspect -f "{{.State.Health.Status}}" $name
        if ($state -eq "healthy") { break }
        Start-Sleep -Seconds 1
    }
    if ($state -ne "healthy") { throw "$name did not become healthy: docker logs $name" }
}
docker ps --filter "name=$Prefix" --format "table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}"
Write-Host "`nOpen http://127.0.0.1:$Port  (demo data: python scripts/seed_demo.py --gateway http://127.0.0.1:$Port)" -ForegroundColor Green
