# Serve Qwen4-35B-A3B UD-Q3_K_XL on 8 GB VRAM using the new llama.cpp hybrid MoE cache:
# host experts mmap'd/pinned by -lm auto (default), GPU cache for hot experts, CPU-share
# misses in parallel, built-in MTP speculation, q8_0 KV, Engram table on CPU.
# Measured ~45 tok/s prose decode / 20-45 tok/s long-context decode on RTX 4060 Laptop 8 GB
# (i7-13620H, 64 GB DDR5). Do NOT use -lm none on a 64 GB machine with browser RAM in use:
# pinned host experts push total RAM over 55 GB and the watchdog/kernel kills the run.
# Usage: powershell -ExecutionPolicy Bypass -File work\scripts\serve_qwen4_35b.ps1 [-Port 8080] [-CacheMib 3072] [-Share 0.90] [-Threads 8]
param([int]$Port = 8080, [int]$Ctx = 32768, [int]$CacheMib = 3072, [double]$Share = 0.90, [int]$Threads = 8)
$root = Split-Path $PSScriptRoot -Parent
$server = Join-Path $root 'runtime\b13689\llama-server.exe'
$model  = Join-Path $root 'models\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf'
& $server `
  --model $model `
  --host 127.0.0.1 --port $Port `
  --jinja --offline `
  -ngl 999 -fa on -np 1 -b 2048 -ub 512 -c $Ctx -t $Threads `
  -ot 'exps=CPU,per_layer_token_embd=CPU' `
  -ctk q8_0 -ctv q8_0 `
  --moe-cache-mib $CacheMib --moe-cache-cpu-share $Share `
  --spec-type draft-mtp --spec-draft-n-max 2 `
  --chat-template-kwargs '{"enable_thinking":false,"reasoning_effort":"off"}'
# First requests are slower while the GPU expert cache warms up (about 300 tokens).
