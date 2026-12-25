# Serve Ternary Bonsai 2.5 27B PTQ1_0 (5.93 GB ternary, built-in MTP) with the PrismML llama.cpp fork.
# Use 16K or 32K context with q8_0 KV; -b 512 -ub 128 -np 1 keeps VRAM around 6-6.8 GB on 8 GB cards.
# Usage: powershell -ExecutionPolicy Bypass -File work\scripts\serve_bonsai_27b.ps1 [-Port 8080] [-Ctx 16384]
param([int]$Port = 8080, [int]$Ctx = 16384)
$root = Split-Path $PSScriptRoot -Parent
$server = Join-Path $root 'runtime\bonsai\llama-server.exe'
$model  = Join-Path $root 'models\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf'
& $server `
  --model $model `
  --host 127.0.0.1 --port $Port `
  --jinja --offline `
  -ngl 99 -fa on -np 1 -b 512 -ub 128 -t 10 -c $Ctx `
  -ctk q8_0 -ctv q8_0 `
  --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0.1
# The model thinks by default (reasoning effort xhigh). For fast non-thinking chat, send:
#   "chat_template_kwargs": {"enable_thinking": false} in the request body, or use --reasoning off.
