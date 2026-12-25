# Final V1 Gemma server: Gemma 4 26B-A4B QAT UD-Q4_K_XL + MTP drafter on the Unsloth b13656 build.
# Measured (clean window, RTX 4060 Laptop 8 GB): 78-84 prose / 79-84 code tok/s,
# long3k prefill ~1072-1077 tok/s (+122% vs mainline b13689), 6.27-6.40 GB VRAM,
# ~39.5 GB RAM, 9/10 quality. Cache >4864 MiB gave no further gain on this build.
# Usage: powershell -ExecutionPolicy Bypass -File work\scripts\serve_final_gemma26.ps1 [-Port 8080] [-Ctx 16384] [-CacheMib 4864] [-Share 0.90]
param([int]$Port = 8080, [int]$Ctx = 16384, [int]$CacheMib = 4864, [double]$Share = 0.90)
$root = Split-Path $PSScriptRoot -Parent
$server  = Join-Path $root 'runtime\unsloth_b13656\llama-server.exe'
$model   = Join-Path $root 'models\gemma4_26b\gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf'
$drafter = Join-Path $root 'models\gemma4_26b\mtp-gemma-4-26B-A4B-it-Q4_0.gguf'
# Disable thinking by default (equivalent to chat_template_kwargs in the request body).
$env:LLAMA_ARG_CHAT_TEMPLATE_KWARGS = '{"enable_thinking":false}'
& $server `
  --model $model `
  --host 127.0.0.1 --port $Port `
  --jinja --offline `
  -ngl 999 -fa on -np 1 -b 2048 -ub 512 -c $Ctx -t 8 `
  -ot 'exps=CPU' `
  -ctk q8_0 -ctv q8_0 `
  --moe-cache-mib $CacheMib --moe-cache-cpu-share $Share `
  -md $drafter --spec-type draft-mtp --spec-draft-n-max 4
