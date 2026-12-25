# Final V1 configurations

These files freeze the best configurations found across Phases I–III. Paths inside the
JSON files are absolute paths for this machine (`C:/Users/abhay/Downloads/llm-inference/work`).
Earlier `work/bench/arms_*.json`, `work/phase2/strata/*`, `work/phase3/strata/*` remain intact.

| File | Engine / model | Notes |
|---|---|---|
| `config_strata_final_p8192.json` | Strata q4-lite 0.1.94, ISTA Qwen4 IQ3_XXS + Q8 ngram + DFlash2 selq4 | Best for long prompts: prefill 8192, TTFT 2.63 s, prefill 1.7–1.9k, decode 79–103 prose / 70–96 code, ~6.5 GB VRAM, 9/10 quality |
| `config_strata_final_p4096.json` | Same, default prefill 4096 | Phase II default; slightly faster decode in some windows, prefill 1574–1606 |
| `arms_final_strata.json` | `bench_strata.py` arm for the p8192 config | `--prompts prose,code,long3k,long8k --ttft` |
| `arms_final_gemma26_unsloth.json` | Unsloth b13656 + Gemma 4 26B-A4B QAT + MTP4, cache 4864, share 0.90 | Best llama.cpp general model: 78–84 decode, long3k prefill ~1075, 6.27–6.40 GB VRAM, 9/10 quality |
| `arms_final_qwen4_llamacpp_unsloth.json` | Unsloth b13656 + Qwen4 UD-Q3_K_XL + MTP2, cache 3072, share 0.90 | llama.cpp Qwen4 fallback: prefill 810 (2.1x mainline), decode ~45–58 |

Run them with `work/scripts/serve_final_strata.ps1`, `serve_final_gemma26.ps1` and
`serve_final_qwen4_llamacpp.ps1`, or with the benchmark harnesses:

```
cd work
python scripts/bench_strata.py --arms final_configs/arms_final_strata.json --sequence strata_final --tag check_strata --prompts prose,code,long3k,long8k --max-tokens 128 --ttft
python scripts/run_clean.py --arms final_configs/arms_final_gemma26_unsloth.json --sequence gemma26_unsloth --tag check_gemma --prompts prose,code,long3k --max-tokens 128 --retries 2 --server runtime/b13689/llama-server.exe
```

Request settings used in all benchmarks: temperature 0 (greedy), `reasoning_effort: "off"`
for Qwen4/ISTA, `chat_template_kwargs: {"enable_thinking": false}` for Gemma.
