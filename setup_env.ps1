# Creates a Python 3.12 virtual environment with everything the GUI needs,
# including transformers from git main for Cohere Transcribe 2.0.
# Usage: .\setup_env.ps1 [-VenvDir <path>]   (default: .venv next to this script)
param([string]$VenvDir = (Join-Path $PSScriptRoot ".venv"))
$ErrorActionPreference = "Stop"

$torchIndex = "https://download.pytorch.org/whl/cu128"
$torchPackages = "torch==2.7.1", "torchaudio==2.7.1"

uv venv --python 3.12 $VenvDir
uv pip install --python $VenvDir @torchPackages --index-url $torchIndex
uv pip install --python $VenvDir -r (Join-Path $PSScriptRoot "requirements-cohere.txt")
# pyannote may replace torch with a CPU build; put the CUDA build back.
uv pip install --python $VenvDir @torchPackages --index-url $torchIndex --reinstall-package torch --reinstall-package torchaudio
