# Final V1 Strata server: Qwen4-35B-A3B ISTA IQ3_XXS + Q8 ngram + DFlash2 (q4-lite engine 0.1.94).
# Long-prompt profile (prefill 8192): ~79-103 prose / ~70-96 code tok/s, ~1.7-1.9k prefill,
# 2.6 s TTFT on 4.8k, ~6.5 GB VRAM, ~42.7 GB RAM, 9/10 quality. For short decode-heavy
# requests pass -Config config_strata_final_p4096.json (default prefill 4096).
# Usage: powershell -ExecutionPolicy Bypass -File work\scripts\serve_final_strata.ps1 [-Port 8080] [-Config <path>]
param([int]$Port = 8080, [string]$Config = "")
$root = Split-Path $PSScriptRoot -Parent
if (-not $Config) { $Config = Join-Path $root 'final_configs\config_strata_final_p8192.json' }
$term = Join-Path $root 'runtime\strata_src\Strata-main\terminal'
Push-Location $term
python serve/server.py --engine strata --config $Config --host 127.0.0.1 --port $Port --no-api-key
Pop-Location
