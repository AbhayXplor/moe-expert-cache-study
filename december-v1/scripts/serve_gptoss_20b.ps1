# Serve gpt-oss-20b MXFP4 (21B total, 3.6B active) with 12 expert layers on the GPU.
# Measured 32.6 tok/s prose / 35.2 tok/s long3k decode, 595 tok/s prefill, ~7.2 GB VRAM.
# EAGLE3 drafter is NOT used: acceptance is ~25% and it slows decoding by ~21-33%.
# Do not use -ot exps=CPU on this laptop (20.4 tok/s vs 32.6).
# Usage: powershell -ExecutionPolicy Bypass -File work\scripts\serve_gptoss_20b.ps1 [-Port 8080] [-NCpuMoe 12]
param([int]$Port = 8080, [int]$Ctx = 32768, [int]$NCpuMoe = 12)
$root = Split-Path $PSScriptRoot -Parent
$server = Join-Path $root 'runtime\b13689\llama-server.exe'
$model  = Join-Path $root 'models\gpt-oss-20b-MXFP4.gguf'
& $server `
  --model $model `
  --host 127.0.0.1 --port $Port `
  --jinja --offline `
  -ngl 999 -fa on -np 1 -b 2048 -ub 512 -c $Ctx -t 12 `
  --n-cpu-moe $NCpuMoe `
  --reasoning-effort low `
  --chat-template-kwargs '{"reasoning_effort":"low"}'
# Raise --reasoning-effort for hard prompts; gpt-oss is a reasoning model and "low" still thinks.
