# Serve Gemma 4 12B QAT UD-Q4_K_XL with its MTP drafter (about 2.2x decode rate).
# Usage: powershell -ExecutionPolicy Bypass -File work\scripts\serve_gemma4_12b.ps1 [-Port 8080]
param([int]$Port = 8080, [int]$Ctx = 32768)
$root = Split-Path $PSScriptRoot -Parent
$server  = Join-Path $root 'runtime\b13689\llama-server.exe'
$model   = Join-Path $root 'models\gemma-4-12B-it-qat-UD-Q4_K_XL.gguf'
$drafter = Join-Path $root 'models\mtp-gemma-4-12B-it.gguf'
& $server `
  --model $model `
  --host 127.0.0.1 --port $Port `
  --jinja --offline `
  -ngl 999 -fa on -np 1 -b 2048 -ub 512 -c $Ctx `
  -ctk q8_0 -ctv q8_0 `
  -md $drafter --spec-type draft-mtp --spec-draft-n-max 4 `
  --chat-template-kwargs '{"enable_thinking":false}'
