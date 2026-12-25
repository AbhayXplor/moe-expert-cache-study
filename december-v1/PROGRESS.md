# Research Progress — Continuation of MoE Expert-Cache Study (Dec 24, 2026)

Workspace: `C:\Users\abhay\Downloads\llm-inference\work`
Hardware: i7-13620H (10C/16T), RTX 4060 Laptop 8 GB (8189 MiB, CUDA 12.7 driver, sm_89), 64 GB DDR5, Windows 11.

## Ground rules
- Everything lives under `work/`. Model files in `work/models`, runtimes in `work/runtime`, scripts in `work/scripts`, raw results in `work/bench/runs` (JSON), logs in `work/logs`.
- Never delete or uninstall user files/software.
- Watchdogs: `bench.py` kills a server above 55 GB total RAM (GB units); VRAM must be idle (<=250 MiB, no Ollama runners) before an arm.
- Another task on the laptop (`prediction-engine`, `mg_tracka*.py`, Ollama) periodically uses 2-7 GB VRAM and much CPU. `run_clean.py` waits for a clean window and retries contaminated arms. Do not kill it; wait.
- External command timeouts can end a tool turn; run long jobs with `process_type: BACKGROUND` and poll logs.

## Runtimes installed
| Runtime | Build | Notes |
|---|---|---|
| main llama.cpp `work/runtime/b13689` | b13689, v1.2.0-dev, commit 3eb48dc7e, CUDA 12.4 Windows | Current mainline: in-graph MoE cache lookup, `--moe-cache-cpu-share`, `--moe-cache-fit`, `-lm auto`, MTP/DFlash/DFlash2/EAGLE3/DSpark, Inkling2 looped support + #33130 dedup (in b13370+) |
| old llama.cpp `work/runtime/b11537` | b11537, Oct 2026, CUDA 12.4 | Replicates the previous paper's runtime (no `--moe-cache-cpu-share`) |
| PrismML fork `work/runtime/bonsai` | prism-b12389-d9963a7, Dec 22, 2026 | Required for PTQ1_0 ternary and built-in MTP of Bonsai 2.5 |

## Models downloaded (`work/models`)
| Model | File | Size |
|---|---|---|
| Qwen3.5-9B Q4_K_M | `Qwen3.5-9B-Q4_K_M.gguf` | 5.3 GiB |
| Gemma 4 12B QAT UD-Q4_K_XL + MTP drafter | `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf`, `mtp-gemma-4-12B-it.gguf` | 6.3 GiB + 242 MiB |
| Qwen4-35B-A3B UD-Q3_K_XL + MTP + DFlash | `Qwen4-35B-A3B-UD-Q3_K_XL-0000{1,2}-of-00002.gguf`, `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` | 19+11 GiB, 230 MiB |
| Qwen3.6-35B-A3B UD-Q4_K_M | `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` | 20.6 GiB |
| Ternary Bonsai 2.5 27B PTQ1_0 + MTP | `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` | 5.8 GiB |
| gpt-oss-20b MXFP4 + EAGLE3 drafter | `gpt-oss-20b-MXFP4.gguf`, `eagle3-gpt-oss-20b-Q8_0.gguf` | 11.3 GiB + 879 MiB |
| Inkling-2-Mini UD-Q4_K_XL + DSpark drafter | `Inkling-2-Mini-UD-Q4_K_XL.gguf`, `dspark-Inkling-2-Mini-Q8_0.gguf` | 17.6 GB + 504 MB (downloaded Dec 24) |

## Completed results (clean, verified JSON in `bench/runs/`)
- **Qwen4-35B-A3B** (`qwen4_clean_merged.json`, `qwen4_auto_merged.json`): best config `-t 8 -lm auto -ot exps=CPU,per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0 --moe-cache-mib 3072 --moe-cache-cpu-share 0.90 --spec-type draft-mtp --spec-draft-n-max 2 -b 2048 -ub 512 -c 32768`, warmup 320: ~45 tok/s prose, ~20-45 tok/s long3k (15-token generation, noisy), prefill ~350 tok/s, 6.6 GB VRAM. Cache 3072 covers 18.5% of expert bytes and still beats all-CPU baseline (~25 tok/s); CPU-share 0.9 adds +35-45% over share 0. MTP hurts without cache (7.9 vs 25 baseline). Old 1/3 coverage rule falsified on new runtime. Pinned `-lm none` blocked by RAM (killed at 55.0-55.1 GB total with desktop load).
- **Qwen4 quality rerun**: pending (`quality_qwen4.json`; first run failed with empty outputs/CUDA OOM, needs rerun with warmup and clean window).
- **Dense v2** (`dense_v2_merged.json`): Qwen3.5-9B 41.3 tok/s prose/41 long3k (ub512=4096, ub4096 doubles short-prompt prefill 208->330 at +830 MiB VRAM); Gemma4 base 31.5-31.8; Gemma4 MTP4 69.2-69.4 prose/69-71 long3k at 7.85 GB (accept 59%); MTP6 worse (64.7); q8KV MTP4 67.4 at 7.47 GB. Earlier base long3k "collapse" did not reproduce cleanly.
- **Bonsai 2.5 27B** (`bonsai_merged.json`): base 33.4-33.7, MTP3 preset 54.5-54.8 prose (~56% accept) at 7.2-7.3 GB 16K; 32K 7.95 GB; earlier manual 62.7 tok/s without p-min suggests preset p-min 0.1 may hurt.
- **gpt-oss-20b** (`gptoss_merged.json`): CPU experts 20.4; ncmoe12 32.6 prose/35.2 long3k at 7.2 GB; EAGLE3 n-max4 hurts (accept 25%, -21..-33%); ncmoe16/q8kv pending.
- **Quality suite** (`quality_clean.json`, 10 tests greedy): gemma4 9/10 (math train wrong), qwen35 7/10 (math, logic, topk-tie wrong), bonsai 9/10 (math wrong), gptoss 10/10, qwen4 pending.
- **Research landscape** updated with Dec 22-24 PRs (#35512 shared-expert/cache overlap +1.3%, #35740 DFlash2 graph reuse +3.2-3.6%, #35646 ClassLRU loop weighting, #33248 host tier, #35724 fit fix), looped-MoE dedup #33130 merged, community 8 GB data (LowVRAMLab fit flags, MAJOR//minor ub2048+share, Travellerr0x DFlash2 79-82 tok/s), Inkling-2-Mini + femto-mini 1.0.

## Completed after the main chain (Dec 24 late session)
- `run_all_remaining.py` completed all 4 suites: dense_v2, bonsai, gptoss (ncmoe16 needed 4 attempts due to external Ollama tenant), qwen36 old/new replication.
- `run_after_remaining.py` completed: `qwen4_extras` (ub1024/2048, t6, DFlash2 n4/n2, no-op-offload, base repeat; q4_mtppmin row was a name typo), `qwen4_long` (prose, long8k, TTFT), `quality_qwen4` (9/10 clean rerun).
- Inkling-2-Mini sweep mostly done (`inkling_scheduler.out`): base 27.7/24.8, share0 11.8/10.6, cache2304 25.4/22.5, cache4096 25.0/22.5, t8 23.1/25.0, DSpark2 29.5/33.9 (7.7 GB), DSpark3 24.4/33.4. Base repeat was aborted twice by external Ollama runner; the `run_inkling_followup.py` job was stopped at 23:30 to leave the GPU free for the user (no followup arms completed).

## Optional follow-ups (often blocked by external tenant)
- `arms_followup.json`: gptoss_ncmoe10, gptoss EAGLE3 n2/n1, bonsai mtp nopmin n3/n4, q4_mtppmin. Run with `python scripts/run_inkling_followup.py` or a run_clean call if GPU is quiet.
- Not run: `-lv 4` cache hit-rate logging, Qwen4 DFlash2 on code prompt, Qwen4 ub4096 + cache 2560, Qwen3.6 share sweep, Bonsai DFlash tree, femto-mini 1.0 (needs femto fork).
- Scripts fixed this session: `bench.py` now accepts per-arm `server` path and resolves relative `--server`; `quality.py` has `--only`, `--warmup`, and stores request errors; `run_remaining.sh` obsolete (bash chain unreliable), use Python runners (`run_all_remaining.py`, `run_after_remaining.py`, `run_inkling_followup.py`).

## How to resume
1. Check background processes and logs: `logs/run_all_remaining.out`, `logs/run_after_remaining.out`, `logs/qwen4_extras_scheduler.out`, `logs/quality_qwen4.out`. Check `nvidia-smi --query-gpu=memory.used` and `ollama ps`.
2. Finish any queued arms sequentially via `run_clean.py --arms ... --sequence ... --tag ... --prompts prose,long3k --max-tokens 128 --server <abs path to runtime/b13689/llama-server.exe>` in background.
3. Run Inkling smoke manually or add `arms_inkling.json` to a clean run_clean call.
4. Summarize with `python scripts/final_tables.py [merged.json ...]`.
5. Write final deliverable `work/REPORT.md` (tables, ranked shortlist, per-budget recommendations, follow-up directions), update `EXPERIMENT_LOG.md`, finalize startup scripts (`serve_*.ps1`), then final answer.

## Phase II — exploratory R&D completed (Dec 25, 2026)

Plan: `work/PHASE2_PLAN.md`. Full report: `work/PHASE2_REPORT.md`. Log: `work/EXPERIMENT_LOG.md`
(Phase II section). Raw JSON: `work/bench/runs/phase2_*.json`. Phase I artifacts untouched.

Results (clean windows, greedy, prompts prose/code/long3k/long8k):
- **H1 Strata q4-lite 0.1.93 + ISTA Qwen4 IQ3_XXS + DFlash2 (main win).**
  Quiet-window: prose ~79-103, code ~70-96 tok/s; long3k prefill 1706-1725, long8k prefill
  2265; TTFT long3k 2.63-3.03 s; 9/10 quality (logic_boxes only); VRAM ~6.5 GB, RAM ~42.7 GB.
  Correction: config `args --spec 2` is ignored unless `user_args` pins it (engine defaults to
  `--spec 6 --draft-conf 0.35`, which is best; forced spec 2 / conf 0.5-0.8 gives 42-44 tok/s).
  `--prefill 8192` raises prefills ~+8-14% (`config_ista_df2_s2_p8192.json`). Decode is
  CPU-load sensitive (busy window gave 54-58 tok/s default); prefill gain is stable.
  Beats Phase I Qwen4 llama.cpp (53.7 prose, 377-434 prefill, 12.94 s TTFT).
- **H5 Gemma 4 26B-A4B QAT + MTP4 (capability win).** cache 3072: 58-61 prose / 68 code
  (VRAM 5595); c4096 67-75 / 60-74 (6609); c4864 68.9 / 71.9 (7379); c5120 74-80 prose,
  69-78 code, long3k 51-54, prefill ~490 (7633, tight); 9/10 quality (math_train only).
- **H3** Qwen4 ub1024: +50% prefill, decode neutral; ub2048: +95% prefill, -22% decode.
- **H6** ISTA IQ3_XXS on llama.cpp (with `--ple` Q8 ngram = ISTA "shard 2"): 36.9 prose,
  20.6 long3k, 403 prefill, VRAM 6015, RAM 41.9, 9/10 quality; saves 0.65 GB VRAM / 4.4 GB RAM
  vs Unsloth Q3_K_XL but slower decode -> use ISTA with Strata.
- **H8** Qwen4 MTP n2 confirmed best (57.6/56.0 prose); n1/n3/n4 worse. No `--spec-draft-p-min`
  in b13689.
- **H2** share 0.95 / hybrid ncmoe+cache: no repeatable gain, +0.8-1.3 GB VRAM (negative).
- **H4** Unsloth b13656 fork: decode within noise of b13689; auto cache only works without
  `-ot` and `-ngl` override; long3k prefill ~810-830 vs ~377 (needs matched repeat).
- **H7** pruning/router skew: blocked (no compiler/requantization tool).
- **Contamination note:** one H3 baseline repeat was spoiled by an external process with no
  Ollama runner (RAM 51 GB, prose 0.0); `run_clean` cannot detect all tenants.

## Phase III — final experimental phase of V1 completed (Dec 25, 2026)

Reports: `work/PHASE3_REPORT.md` (Phase III), `work/V1_REPORT.md` (consolidated V1). Log:
`work/EXPERIMENT_LOG.md` (Phase III section). Raw JSON: `work/bench/runs/p3_*.json`.
Phase I/II artifacts preserved untouched.

- **P3-H1 Strata 0.1.94 vs 0.1.93 ABBA (`p3_engine_ab.json`)**: no clear difference on
  q4-lite 8 GB (0.1.94 prose 93.1 vs 87.6 mean, code 91.6 vs 97.3, long3k 73.2 vs 62.6,
  prefill 1823 vs 1854, TTFT 2.57 vs 2.60 s); logs show identical 2286-2287-slot cache
  placement. 0.1.94 kept for options; 0.1.93 remains fallback.
- **P3-H2 Strata flags (`p3_strata_flags.json`, `p3_strata_flags2.json`)**: no reliable win.
  Negative: `--pool-workers 9` (70.4 prose vs 89-90), `STRATA_L3_PF=1` (56.9/47.8/25.4,
  -40% decode), `--short-read 0 --prefill-head-alias` (prefill 1296 vs 1821, TTFT 3.74 s,
  +490 MiB). Neutral: per-layer cache, PLE mmap, spec 4, pool-affinity auto, route prior 1.5,
  adapt fetch 0.25, CPU IQ exact. Head-alias alone fails to load. Keep Phase II defaults.
- **P3-H3 Gemma 26B mainline vs Unsloth (`p3_gemma*_merged.json`, `p3_gemma_unsloth2_merged.json`)**:
  Unsloth b13656 is the winner. cache 4864: 77.9-78.0 prose / 83.3-83.7 code / 52.3-56.0
  long3k, long3k prefill **1072-1077 (+122% vs mainline 483-485)**, VRAM **6269-6395
  (-1.1 GB)**. Mainline best cache 5376: 77.2/79.1/56.9 at 7891-7901 MiB (tight);
  mainline ub1024 prefill 767 (+58%). Unsloth ub1024 prefill 1156, decode -7%. Cache is
  honored up to 4864 (cache 0: 23.5 prose, VRAM 2653; cache 3072: 72.5, VRAM 5761-5871);
  >4864 no VRAM/speed change. Final quality on Unsloth: **9/10** (math_train only).
- **P3-H4 Unsloth matched Qwen4 (`p3_qwen_unsloth_merged.json`)**: long3k prefill **809.7
  vs 380.0/382.5 (2.13x)**, prose prefill 56.9 vs 47.4/50.6, decode similar; confirms the
  Unsloth fork prefill lead for llama.cpp.
- **P3-H5 NemoChonk 95B-A7B**: not run; IQ2_XXS 28.14 GB + MTP 3.53 GB + desktop ~27 GB
  exceeds the 55 GB watchdog; 6.7B active on CPU. Documented as future work.
- **Final configs/scripts**: `work/final_configs/` (config_strata_final_p8192/p4096.json,
  arms_final_gemma26_unsloth.json, arms_final_qwen4_llamacpp_unsloth.json, arms_final_strata.json,
  README.md); `work/scripts/serve_final_{strata,gemma26,qwen4_llamacpp}.ps1`.
- **Final quality**: Gemma 26B Unsloth final config **9/10** (`p3_quality_gemma_unsloth.json`,
  math_train fails); Strata 0.1.94 final p8192 **9/10** (`p3_quality_strata_final.json`,
  logic_boxes fails, load 21.67 s).
- **V1 closed.** Remaining directions (NemoChonk 95B, newer llama.cpp/Unsloth builds,
  compiler-level pruning, long-context/agentic quality, streaming/prompt cache) are in
  `work/V1_REPORT.md` section 7; no further V1 experiments scheduled.
