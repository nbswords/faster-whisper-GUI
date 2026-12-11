# Creates a Python 3.12 virtual environment with everything the GUI needs,
# including transformers from git main for Cohere Transcribe 2.0.
#
# Usage: .\setup_env.ps1 [-Torch cu128|cu126|cpu] [-VenvDir <path>]
#   -Torch   PyTorch build: cu128 for recent NVIDIA drivers (default),
#            cu126 for older drivers, cpu without an NVIDIA GPU.
#   -VenvDir where to create the environment (default: .venv next to this script)
param(
    [ValidateSet("cu128", "cu126", "cpu")]
    [string]$Torch = "cu128",
    [string]$VenvDir = (Join-Path $PSScriptRoot ".venv")
)
$ErrorActionPreference = "Stop"

$torchIndex = "https://download.pytorch.org/whl/$Torch"
$torchPackages = "torch==2.7.1", "torchaudio==2.7.1"

uv venv --python 3.12 $VenvDir
uv pip install --python $VenvDir @torchPackages --index-url $torchIndex
uv pip install --python $VenvDir -r (Join-Path $PSScriptRoot "requirements-cohere.txt")
# pyannote may replace torch with another build; put the chosen one back.
uv pip install --python $VenvDir @torchPackages --index-url $torchIndex --reinstall-package torch --reinstall-package torchaudio
