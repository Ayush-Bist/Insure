<#
.SYNOPSIS
  Step 1 and 2: build one Docker image per microservice, and optionally push them to Docker Hub.

.EXAMPLE
  .\scripts\docker_images.ps1 -User yourname                  # build 9 images
  .\scripts\docker_images.ps1 -User yourname -Push            # build, then push to hub.docker.com
  .\scripts\docker_images.ps1 -User yourname -Only claims     # just one service

  Run `docker login` once before -Push. Images are named <User>/insureco-<service>:<Tag>,
  and also tagged :latest.
#>
param(
    [Parameter(Mandatory = $true)][string]$User,
    [string]$Tag = "1.0",
    [string[]]$Only = @(),
    [switch]$Push
)
# Docker writes progress to stderr; Windows PowerShell would treat that as an error under "Stop".
# Every docker call is checked with $LASTEXITCODE instead.
$ErrorActionPreference = "Continue"
$Services = "notification", "customer", "billing", "policy", "claims", "auth", "knowledge", "assistant", "gateway"
if ($Only.Count) { $Services = $Services | Where-Object { $Only -contains $_ } }
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

foreach ($s in $Services) {
    $image = "$User/insureco-${s}:$Tag"
    Write-Host "`n=== build $image" -ForegroundColor Cyan
    # Build context is the project root: every service needs the shared common/ package.
    docker build -f "services/$s/Dockerfile" -t $image -t "$User/insureco-${s}:latest" .
    if ($LASTEXITCODE -ne 0) { throw "build failed for $s" }
}

if ($Push) {
    foreach ($s in $Services) {
        foreach ($t in $Tag, "latest") {
            Write-Host "`n=== push $User/insureco-${s}:$t" -ForegroundColor Cyan
            docker push "$User/insureco-${s}:$t"
            if ($LASTEXITCODE -ne 0) { throw "push failed for $s (did you run 'docker login'?)" }
        }
    }
    Write-Host "`nPushed. See https://hub.docker.com/u/$User" -ForegroundColor Green
}

docker images --filter "reference=$User/insureco-*" --format "table {{.Repository}}\t{{.Tag}}\t{{.Size}}"
