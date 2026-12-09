$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RootDir

Write-Host "=== MY AI — Windows (16 GB RAM) Setup ===" -ForegroundColor Cyan

# 1. Pick Python 3.11+
$PyCmd = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    try {
        & py -3.11 --version | Out-Null
        $PyCmd = @("py", "-3.11")
    } catch {}
}
if (-not $PyCmd -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $PyCmd = @("python")
}
if (-not $PyCmd) {
    Write-Error "Python 3.11+ not found. Install Python 3.11+ from python.org and re-run."
}

# 2. Create .venv & install cross-platform runtime dependencies
$VenvDir = Join-Path $RootDir ".venv"
if (-not (Test-Path $VenvDir)) {
    Write-Host "1) Creating Python virtual environment (.venv)..."
    if ($PyCmd.Count -eq 2) {
        & $PyCmd[0] $PyCmd[1] -m venv $VenvDir
    } else {
        & $PyCmd[0] -m venv $VenvDir
    }
}

$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
Write-Host "2) Installing Python dependencies..."
& $VenvPy -m pip install --upgrade pip
& $VenvPy -m pip install "pypdf>=7.1.1" "python-docx>=1.2.0" "python-pptx>=1.0.2" "rich>=15.0.0" "pillow>=11.0.0" "xlsxwriter>=3.2.0"

# 3. Copy curated training seeds into training_data/
$TrainDataDir = Join-Path $RootDir "training_data"
New-Item -ItemType Directory -Force -Path $TrainDataDir | Out-Null
foreach ($SeedFile in @("curated_round2_extras.jsonl", "selfplay_verified.jsonl", "selfplay_24h.jsonl")) {
    $Src = Join-Path $RootDir "training_seeds\$SeedFile"
    $Dst = Join-Path $TrainDataDir $SeedFile
    if ((Test-Path $Src) -and -not (Test-Path $Dst)) {
        Copy-Item $Src $Dst
    }
}
Write-Host "3) Curated training seeds ready in $TrainDataDir"

# 4. Check Ollama availability
Write-Host ""
if (Get-Command ollama -ErrorAction SilentlyContinue) {
    Write-Host "Ollama detected! Recommended offline models for a 16 GB RAM Windows laptop:" -ForegroundColor Green
    Write-Host "  ollama pull qwen3:4b            # Fast, low hallucination, ~2.5 GB"
    Write-Host "  ollama pull qwen3:8b            # Higher accuracy (fits 16 GB RAM), ~5.2 GB"
    Write-Host "  ollama pull nomic-embed-text    # Local document embeddings"
    $Resp = Read-Host "Pull qwen3:4b and nomic-embed-text now? (y/N)"
    if ($Resp -match "^[Yy]$") {
        & ollama pull qwen3:4b
        & ollama pull nomic-embed-text
    }
} else {
    Write-Host "Ollama not found. Install Ollama for Windows (https://ollama.com/download/windows), then run:" -ForegroundColor Yellow
    Write-Host "  ollama pull qwen3:4b"
    Write-Host "  ollama pull nomic-embed-text"
}

Write-Host ""
Write-Host "=== Setup Complete ===" -ForegroundColor Cyan
Write-Host "Run MY AI CLI on Windows:"
Write-Host "  .\.venv\Scripts\python.exe cli.py --model qwen3:4b"
Write-Host ""
Write-Host "Platform Notes:" -ForegroundColor Yellow
Write-Host "  - Cross-platform on Windows: CLI chat, RAG, on-demand .docx/.pptx/.pdf/.xlsx editing, and Ollama local inference."
Write-Host "  - macOS-only components: Apple MLX LoRA scripts (train_lora.py, myai_mlx_worker.py), SwiftUI MY AI.app (native/), AppleScript automation, and UNIX-socket Blender bridge."
Write-Host "  - For LoRA fine-tuning on Windows (16 GB RAM), use PyTorch + PEFT/Unsloth on NVIDIA CUDA with the JSONL seeds in training_seeds/, then import the GGUF into Ollama."
