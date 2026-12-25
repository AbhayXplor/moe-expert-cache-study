# Reproduce V1

This directory holds the December V1 research artifacts. Raw JSON and logs are preserved as
historical evidence; paths inside configs/arms are absolute for the original machine
(`C:/Users/abhay/Downloads/llm-inference/work`). Update paths if you relocate the tree.

## Final local setup (retained on the study laptop in `work/`)

Run the startup scripts from `work\scripts\` (they resolve models/runtime relative to `work\`):

```powershell
powershell -ExecutionPolicy Bypass -File work\scripts\serve_final_strata.ps1 -Port 8111
powershell -ExecutionPolicy Bypass -File work\scripts\serve_final_gemma26.ps1 -Port 8112
powershell -ExecutionPolicy Bypass -File work\scripts\serve_final_qwen4_llamacpp.ps1 -Port 8113
```

- Strata: `final_configs/config_strata_final_p8192.json` (long prompts) or
  `config_strata_final_p4096.json` (short decode-heavy). Request body:
  `"reasoning_effort": "off"`. First load ~21–26 s, then warm ~0.7 s; first ~300 tokens warm
  the expert cache.
- Gemma 26B Unsloth: `arms_final_gemma26_unsloth.json`; thinking off via
  `chat_template_kwargs: {"enable_thinking": false}` (script sets env
  `LLAMA_ARG_CHAT_TEMPLATE_KWARGS`).
- Qwen4 llama.cpp Unsloth fallback: `arms_final_qwen4_llamacpp_unsloth.json`; thinking off and
  `reasoning_effort: "off"` via env `LLAMA_ARG_CHAT_TEMPLATE_KWARGS`.

Retained files: `models/ista_qwen4_iq3xxs/` (trunk, pack, profile, ngram, dflash2),
`models/Qwen4-35B-A3B-UD-Q3_K_XL-*.gguf`, `models/gemma4_26b/` (main + MTP),
`runtime/strata_q4lite_0194/`, `runtime/unsloth_b13656/`, `runtime/strata_src/`.

## Benchmarks

From `work/` (or a directory laid out like it):

```
python scripts/audit_numbers.py bench/runs/p3_engine_ab.json
python scripts/final_tables.py bench/runs/<tag>.json
python scripts/bench_strata.py --arms final_configs/arms_final_strata.json --sequence strata_final --tag check_strata --prompts prose,code,long3k,long8k --max-tokens 128 --ttft
python scripts/run_clean.py --arms final_configs/arms_final_gemma26_unsloth.json --sequence gemma26_unsloth --tag check_gemma --prompts prose,code,long3k --max-tokens 128 --retries 2 --server runtime/unsloth_b13656/llama-server.exe
python scripts/run_clean.py --arms final_configs/arms_final_qwen4_llamacpp_unsloth.json --sequence qwen4_unsloth --tag check_qwen4 --prompts prose,code,long3k --max-tokens 128 --retries 2 --server runtime/unsloth_b13656/llama-server.exe
```

`run_clean.py` requires a clean GPU window (idle VRAM <= 250 MiB, no Ollama runner) and retries
contaminated attempts. `bench.py` supports per-arm `server`/`env`/`no_ngl`.

## Quality suite

```
python scripts/quality.py --models final_configs/arms_final_gemma26_unsloth.json --tag check_quality --warmup 320
python scripts/quality_strata.py --config final_configs/config_strata_final_p8192.json --tag check_quality_strata --warmup 320
```

## History

The exact Phase I/II/III engines and models removed during cleanup (`b11537`, `b13689`,
Strata 0.1.93, Unsloth zip, Bonsai fork, extra models) can be re-downloaded from sources listed
in `research/CURRENT_RESEARCH_LANDSCAPE.md`; archived configs/logs remain in this directory.
The 10-test quality suite, prompts, metrics and all raw results are documented in
`RESEARCH_HANDOFF.md`.
