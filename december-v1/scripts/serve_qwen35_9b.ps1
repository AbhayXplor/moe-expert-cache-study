# Serve Qwen3.5-9B Q4_K_M (dense hybrid, 262K ctx) - about 43 tok/s decode on RTX 4060 Laptop 8 GB.
# Usage: powershell -ExecutionPolicy Bypass -File work\scripts\serve_qwen35_9b.ps1 [-Port 8080]
param([int]$Port = 8080, [int]$Ctx = 32768)
$root = Split-Path $PSScriptRoot -Parent
$server = Join-Path $root 'runtime\b13689\llama-server.exe'
$model  = Join-Path $root 'models\Qwen3.5-9B-Q4_K_M.gguf'
& $server `
  --model $model `
  --host 127.0.0.1 --port $Port `
  --jinja --offline `
  -ngl 999 -fa on -np 1 -b 2048 -ub 512 -c $Ctx `
  -ctk q8_0 -ctv q8_0 `
  --chat-template-kwargs '{"enable_thinking":false}'
