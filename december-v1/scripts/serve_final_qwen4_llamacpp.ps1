# Final V1 Qwen4 llama.cpp server: Qwen4 UD-Q3_K_XL + MTP n2 on the Unsloth b13656 build.
# The Unsloth build roughly doubles long-prompt prefill vs mainline b13689 (809.7 vs 380-383 tok/s
# paired) and uses slightly less VRAM at load. For the fastest Qwen4 engine use Strata
# (serve_final_strata.ps1). Decode here is ~45-58 tok/s prose in clean windows.
# Usage: powershell -ExecutionPolicy Bypass -File work\scripts\serve_final_qwen4_llamacpp.ps1 [-Port 8080] [-Ctx 32768] [-CacheMib 3072] [-Share 0.90]
param([int]$Port = 8080, [int]$Ctx = 32768, [int]$CacheMib = 3072, [double]$Share = 0.90)
$root = Split-Path $PSScriptRoot -Parent
$server = Join-Path $root 'runtime\unsloth_b13656\llama-server.exe'
$model  = Join-Path $root 'models\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf'
# Disable thinking by default (equivalent to chat_template_kwargs in the request body).
$env:LLAMA_ARG_CHAT_TEMPLATE_KWARGS = '{"enable_thinking":false,"reasoning_effort":"off"}'
& $server `
  --model $model `
  --host 127.0.0.1 --port $Port `
  --jinja --offline `
  -ngl 999 -fa on -np 1 -b 2048 -ub 512 -c $Ctx -t 8 `
  -ot 'exps=CPU,per_layer_token_embd=CPU' `
  -ctk q8_0 -ctv q8_0 `
  --moe-cache-mib $CacheMib --moe-cache-cpu-share $Share `
  --spec-type draft-mtp --spec-draft-n-max 2
