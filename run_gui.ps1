# Starts the GUI with the environment built by setup_env.ps1.
# Usage: .\run_gui.ps1 [-VenvDir <path>]
param([string]$VenvDir = (Join-Path $PSScriptRoot ".venv"))
Set-Location $PSScriptRoot
& (Join-Path $VenvDir "Scripts\python.exe") FasterWhisperGUI.py
