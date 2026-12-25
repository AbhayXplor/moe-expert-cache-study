# Serve Inkling-2-Mini UD-Q4_K_XL (26.4B total / 3.4B active, looped MoE, 17.6 GB file)
# with all experts on CPU + GPU MoE cache (3072 MiB) + CPU-share 0.90.
# Measured 27.7 tok/s prose / 24.8 long3k, prefill ~160 tok/s, 6.2 GB VRAM, RAM ~44.5 GB.
# Optional DSpark drafter: add -md dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark
#   --spec-draft-n-max 2 -ngld 99 -> 29.5 tok/s prose but +1.5 GB VRAM (7.7 GB total).
# The model always thinks; reasoning_effort "none" only shortens it. Use max_tokens >= 1024.
# Usage: powershell -ExecutionPolicy Bypass -File work\scripts\serve_inkling_2_mini.ps1 [-Port 8080] [-Ctx 32768]
param([int]$Port = 8080, [int]$Ctx = 32768, [int]$CacheMib = 3072, [double]$Share = 0.90)
$root = Split-Path $PSScriptRoot -Parent
$server = Join-Path $root 'runtime\b13689\llama-server.exe'
$model  = Join-Path $root 'models\Inkling-2-Mini-UD-Q4_K_XL.gguf'
& $server `
  --model $model `
  --host 127.0.0.1 --port $Port `
  --jinja --offline `
  -ngl 999 -fa on -np 1 -b 2048 -ub 512 -c $Ctx -t 10 `
  -cmoe -ctk q8_0 -ctv q8_0 `
  --moe-cache-mib $CacheMib --moe-cache-cpu-share $Share `
  --chat-template-kwargs '{"reasoning_effort":"none"}'
