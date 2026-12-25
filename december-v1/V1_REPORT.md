# V1 consolidated report: consumer 8 GB laptop LLM inference (Phases I–III)

Date: 2026-12-25. Final report of V1, covering Phase I (`work/REPORT.md`), Phase II
(`work/PHASE2_REPORT.md`) and Phase III (`work/PHASE3_REPORT.md`). All measured values are
from this laptop (`i7-13620H` 6P+4E AVX2, 64 GB DDR5, RTX 4060 Laptop 8 GB / 8188 MiB,
driver 566.14 CUDA 12.7 sm_89, Windows 11) in clean GPU windows (`nvidia-smi` idle VRAM
<= 250 MiB, no Ollama runner), greedy decoding (temperature 0), with a 55 GB RAM watchdog.
Prompts: `prose` (71 in, 128 out), `code` (76 in, 128 out), `long3k` (4,838 in, 15 out),
`long8k` (12,838 in, 15 out). Raw JSON: `work/bench/runs/`. Logs: `work/logs/`.
Earlier results and files are preserved unchanged.

## 1. Best configurations at the end of V1

| Use case | Configuration | Decode (prose/code) | Prefill (long3k/long8k) | TTFT 4.8k | VRAM / RAM | Quality |
|---|---|---|---:|---:|---:|---:|---|
| **Fastest Qwen-family, long prompts** | **Strata q4-lite 0.1.94 + ISTA Qwen4 IQ3_XXS + Q8 ngram + DFlash2 selq4** (`final_configs/config_strata_final_p8192.json`) | 79–103 / 70–96 tok/s | 1706–1910 / 2266–2367 tok/s | 2.54–2.64 s | ~6.5 GB / ~42.7 GB | 9/10 |
| **Best capability on 8 GB, general chat/code** | **Unsloth b13656 build + Gemma 4 26B-A4B QAT UD-Q4_K_XL + MTP4** (`final_configs/arms_final_gemma26_unsloth.json`) | 78–84 / 79–84 tok/s | 1072–1077 / n/a (prefill ~1.1k) | ~4.5 s est. | 6.27–6.40 GB / ~39.5 GB | 9/10 |
| Qwen4 on llama.cpp (if Strata not used) | **Unsloth b13656 build** + Qwen4 UD-Q3_K_XL, cache 3072, share 0.90, MTP n2 (`final_configs/arms_final_qwen4_llamacpp_unsloth.json`) | ~45–58 / n/a | **810** (vs 380 mainline) | ~6–7 s | 6.47–6.79 GB / ~43 GB | 9/10 |
| Qwen3.6-35B-A3B (mainline) | b13689, cache 4096, share 0.85, q8 KV | 38–43 / – | 258 | – | 7.0 GB | (Phase I: 9/10 for Qwen4; Qwen3.6 not in suite) |
| Dense fast / low disk | Gemma 4 12B QAT UD-Q4_K_XL + MTP4, q8 KV | ~67–69 / – | 1216 | – | 7.47–7.85 GB | 9/10 |
| Small footprint/CPU-friendly | Qwen3.5-9B Q4_K_M, ub512 | ~41 / – | 1.6–1.8k | – | 6.2 GB | 7/10 |
| Reasoning/tools | gpt-oss-20b MXFP4, `--n-cpu-moe 12` | 32.6 / – | 595 | – | 7.2 GB | 10/10 |
| Ternary 27B | Bonsai 2.5 27B PTQ1_0 + MTP3 (16K) | ~55 / – | 540 | – | 7.2–7.3 GB | 9/10 |

Exact startup commands:
- Strata (long prompts): from `work/runtime/strata_src/Strata-main/terminal`:
  `python serve/server.py --engine strata --config <work>/final_configs/config_strata_final_p8192.json --host 127.0.0.1 --port 8080 --no-api-key`.
  For short decode-heavy prompts use `final_configs/config_strata_final_p4096.json` (default
  `--prefill 4096`; same 6.5 GB). Request body: `"reasoning_effort": "off"`. First load
  ~21–26 s (weights; 21.67 s on the final quality run), then warm ~0.7 s; first ~300 tokens
  warm the expert cache.
- Gemma 26B (Unsloth build): `runtime/unsloth_b13656/llama-server.exe --model
  models/gemma4_26b/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf -fa on -np 1 -b 2048 -ub 512 -t 8
  -ot exps=CPU -ctk q8_0 -ctv q8_0 --moe-cache-mib 4864 --moe-cache-cpu-share 0.90 -md
  models/gemma4_26b/mtp-gemma-4-26B-A4B-it-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 4
  -c 16384 --jinja --offline --host 127.0.0.1 --port 8080` (assuming `-ngl 999`); body
  `chat_template_kwargs: {"enable_thinking": false}`. Note the cache request above 4864 MiB
  did not enlarge VRAM; 4864 is the effective best point.
- Ready-to-use scripts: `work/scripts/serve_final_strata.ps1`, `serve_final_gemma26.ps1`,
  `serve_final_qwen4_llamacpp.ps1` (created in Phase III); older Phase I scripts remain.

## 2. Phase I — baseline (previous study continuation, b13689)

- **Qwen4-35B-A3B UD-Q3_K_XL** with hybrid MoE cache + CPU share + MTP2 + t8: **53.7 and
  51.4 tok/s prose**, 38.9–42.8 long3k, prefill 368–372, 6.67 GB VRAM, 9/10 quality. ub1024:
  prefill 541 (+47%), decode 51.4; ub2048: prefill 712, decode 45.4. long8k prefill 436,
  TTFT long3k 12.94 s.
- **CPU-share is the key runtime feature**: Qwen3.6 old runtime cache 2048 hurt (-43%);
  b13689 cache 3072 without share still hurt (20.7 vs 31.7); with share 0.85 it gave 38–43
  tok/s (+34% over new base, +52% over old base). This falsified the old "~1/3 coverage"
  rule for the new runtime.
- **Gemma 4 12B QAT + MTP4**: 69 tok/s (2.2x over base), 7.85 GB; q8 KV 67.4 at 7.47 GB.
- **Bonsai 2.5 27B PTQ1_0 + MTP3**: 54.6 tok/s, 7.2–7.3 GB at 16K; 32K 7.95 GB (tight).
- **gpt-oss-20b MXFP4 ncmoe12**: 32.6 tok/s, 10/10 quality; EAGLE3 hurt (25% acceptance).
- **Inkling-2-Mini UD-Q4_K_XL**: 27.7 tok/s (29.5 DSpark n2), ~162 prefill, 6.2 GB; share
  gives ~2.3x; always thinks.
- **Quality**: gpt-oss 10/10; Qwen4 9/10; Gemma4 12B 9/10; Bonsai 9/10; Qwen3.5 7/10.
- **Blocked**: pinned `-lm none` exceeded 55 GB RAM; DFlash2 Q4_K_M drafter hurt on prose.

## 3. Phase II — exploratory R&D

- **H1 Strata q4-lite 0.1.93 + ISTA Qwen4 IQ3_XXS (15.54 GB trunk + 21.76 GB Q8 ngram) +
  DFlash2 selq4 pack**: main win. Quiet window: prose **88.7**, code **69.9**, long3k 47.6
  (prefill 1706), long8k 50.7 (prefill 2265), TTFT **2.64 s**, VRAM 6.49–6.53 GB, RAM 42.6 GB,
  9/10 quality. Paired2: default p4096 prose 91.7/102.6, code 90.3/91.5, long3k 47.7/67.6,
  prefill 1578/1606, TTFT 2.90/3.03 s; p8192 prose 79.4/85.5, code 70.4/96.4, long3k 50.7/55.2,
  prefill 1725/1706, TTFT 2.63 s. Busy-CPU paired window gave 54–58 prose (decode is CPU-load
  sensitive); prefill gain from `--prefill 8192` is stable (+8–14%).
  Correction: config `args --spec 2` is ignored unless `user_args` pins it; engine defaults to
  `--spec 6 --draft-conf 0.35` (best). Forced spec 2 / conf 0.5–0.8 gave 42–44 tok/s. The
  earlier 79.1 "s2" value was variance. `STRATA_ADAPT_EVICT_SYNC=0` gave no gain.
- **H2 llama.cpp share/hybrid placement (Qwen4)**: negative. Share 0.95 49.8 vs ref mean 48.0;
  hybrid `--n-cpu-moe 38/37/36` + smaller cache 43.9–46.9 (one 57.7 outlier), +0.8–1.3 GB VRAM.
- **H3 Prefill ubatch**: ub1024 +50% prefill (566 vs 377), decode neutral; ub2048 +95%
  prefill but -22% decode and +770 MiB.
- **H4 Unsloth b13656 (Qwen4, initial unmatched)**: decode within noise; prefill hint
  ~810–832 vs ~377; auto cache rejected with `-ot`/`-ngl 999`, works without them (cache 2430
  MiB, 56.4 prose).
- **H5 Gemma 4 26B-A4B QAT + MTP4**: capability win. cache 3072: 58–61 prose / 68 code
  (5.59 GB); c4096: 67–75 / 60–74 (6.61 GB); c4864: 68.9 / 71.9 (7.38 GB); c5120: 74–80
  prose, 69–78 code, long3k 51–54, prefill ~490 (7.63 GB, ~555 MiB free); 9/10 quality (only
  math_train fails, logic_boxes and tool_call pass). nmax5 helped code only; share 0.95 no gain.
- **H6 ISTA IQ3_XXS on llama.cpp**: "shard 2" is the shared Q8 ngram table, loaded with `--ple`.
  36.9 prose, 20.6 long3k, 403 prefill, 6015 MiB VRAM, 41.9 GB RAM, 9/10 quality; saves ~0.65 GB
  VRAM and ~4.4 GB RAM vs Unsloth Q3_K_XL but slower decode -> use ISTA with Strata.
- **H7 pruning/router skew**: blocked (no compiler/CUDA toolkit; moe-scalpel needs BF16/F16 +
  requantization).
- **H8 Qwen4 MTP n-max**: n2 best (57.6 and 56.0 prose), n1 46.7, n3 51.6, n4 48.4; no
  `--spec-draft-p-min` in b13689. Draft length must be tuned per model (Gemma 26B n=4).

## 4. Phase III — final experimental phase

- **P3-H1 Strata engine 0.1.94 vs 0.1.93 (ABBA)**: no clear change on q4-lite 8 GB. 0.1.94
  means: prose 93.1 vs 87.6, code 91.6 vs 97.3, long3k 73.2 vs 62.6, long8k 62.0 vs 68.1,
  prefill 1823 vs 1854, TTFT 2.57 vs 2.60 s. Logs show identical placement (2286–2287 slots,
  same profile prefill, same 6 pool workers and prefill CPU-share rule); the release's
  "smarter expert-cache placement" does not change this path. Use either; 0.1.94 adds options.
- **P3-H2 Strata optional settings (0.1.94)**: negative overall.
  - baseline (2 runs): prose 89.1/90.3, code 89.7/70.6, long3k 67.0/49.2, prefill 1866/1811,
    TTFT 2.636/2.694 s, VRAM 6495 MiB.
  - `--expert-cache-per-layer`: 97.8/86.3/53.3, prefill 1815, VRAM 6399 (96 MiB less), no gain.
  - `--ple-io mmap`: 90.1/86.4/54.2, prefill 1829, TTFT 2.692 — neutral.
  - `--spec 4`: 89.9/98.9/49.7, prefill 1837, TTFT 2.599 — mixed.
  - `--pool-workers 9`: 70.4/74.9/46.2 — clearly worse. `--pool-affinity auto`: 97.8/84.1/41.0
    — no clear gain. Keep explicit `--pool-workers 6`.
  - `--prefill-head-alias` alone fails to load ("needs `--short-read 0`").
  - Round 2 (bracketed by base repeats: prose 98.6/91.2, code 90.7/98.1, long3k 41.7/47.9,
    prefill 1796/1846, TTFT 2.64/2.65 s; base mean 94.9/94.4/44.8, prefill 1821):
    `STRATA_L3_PF=1` 56.9/47.8/25.4, prefill 1709, TTFT 2.816 s — **strong regression**;
    `STRATA_ROUTE_PRIOR=1.5` 91.2/86.3/65.9, prefill 1817, TTFT 2.677 s, VRAM 6471 — neutral;
    `STRATA_ADAPT_FETCH=1 --pcie-frac 0.25` 95.2/89.6/59.7, prefill 1841, TTFT 2.621 s — neutral;
    `--short-read 0 --prefill-head-alias` 91.3/85.7/41.2, prefill **1296**, TTFT 3.744 s,
    VRAM 6989–7011 — **worse** (loads now, but full-precision head I/O costs ~30% prefill
    and 490 MiB); `STRATA_CPU_IQ_ALL_EXACT1=1` 95.6/87.2/48.2, prefill 1831, TTFT 2.650 s —
    neutral. No switch gave a repeatable win over the Phase II defaults
    (`bench/runs/p3_strata_flags2.json`).
- **P3-H3 Gemma 26B frontier**: 
  - mainline b13689 cache 4864 (2 runs): 73.3/81.2/60.1 and 71.1/74.6/59.3, prefill long3k
    485/483, VRAM 7379–7389.
  - mainline `-ub 1024`: 73.0/75.2/57.3, prefill **767** (+58%), VRAM 7475–7499.
  - mainline cache 5120: 74.5/74.8/56.5, prefill 501, VRAM 7633; cache 5376: 77.2/79.1/56.9,
    prefill 502, VRAM 7891–7901 (tight, ~290 MiB free).
  - **Unsloth b13656 cache 4864 (2 runs)**: 77.9/83.3/52.3 and 78.0/83.7/56.0, prefill long3k
    **1076.5 / 1072.1 (+122%)**, VRAM **6269–6395 (-1.1 GB)**, draft accept 86/157, 92/133.
    ub1024: prefill 1156 (+7%), decode 72.4/71.7/49.9. Cache 5632/6144/6656: same VRAM
    (6269–6395), decode 77.5/72.0/68.5, no gain -> effective ceiling at 4864. Cache 0:
    VRAM 2653–2663, warmup 28.5, prose 23.5 / code 32.5 / long3k 37.6 (prefill long3k 347);
    cache 3072: VRAM 5761–5871, 72.5/77.2/49.2 (prefill 1030). The flag is honored up to
    4864 and the cache is the main decode lever. Logs show `MoE cache: n_batch = 4096 for layer-major prompts` and KV layer
    sharing (layers 0–3 share KV with 28–29). Short-prompt prefill is lower on Unsloth (58 vs
    72) — layer-major path helps long prompts.
- **P3-H4 Unsloth fork matched on Qwen4 (b13689 ×2 vs b13656)**: long3k prefill **809.7 vs
  380.0/382.5 = 2.13x**; prose prefill 56.9 vs 47.4/50.6; prose decode 45.1 vs 44.5/48.0;
  long3k decode 33.1 vs 37.9/40.5 (15-token sample); VRAM 6471–6793 vs 6651–6665. Confirms the
  Unsloth b13656 build is the right llama.cpp engine for both Qwen4 and Gemma 26B.
- **P3-H5 Mistral 5 NemoChonk Nano 95B-A7B**: assessed, not run. IQ2_XXS 28.14 GB + MTP 3.53 GB
  + desktop ~27.2 GB baseline ≈ 59–62 GB > 55 GB watchdog; 6.7B active parameters on CPU would
  likely be single-digit tok/s. Strata 0.2.42 ships `strata-nemochonk` 0.1.94 and native
  `.strata` 38–51 GB tiers; recorded as future work for >=96 GB RAM or 16 GB VRAM.

## 5. Quality suite (10 deterministic tests, greedy, thinking off)

| Configuration | Score | Failures | Raw JSON |
|---|---:|---|---|
| Strata 0.1.93 + ISTA IQ3_XXS + DFlash2 (Phase II) | **9/10** | logic_boxes | `phase2_quality_strata_df2_s2.json` |
| Gemma 4 26B-A4B QAT + MTP4, mainline b13689 (Phase II) | **9/10** | math_train | `phase2_quality_gemma26.json` |
| ISTA IQ3_XXS on llama.cpp b13689 (Phase II) | **9/10** | logic_boxes | `phase2_quality_ista_llamacpp.json` |
| Unsloth b13656 Gemma 26B final config (Phase III) | **9/10** | math_train | `p3_quality_gemma_unsloth.json` |
| Strata 0.1.94 final p8192 config (Phase III) | **9/10** | logic_boxes | `p3_quality_strata_final.json` |
| gpt-oss-20b MXFP4 (Phase I) | 10/10 | none | `quality_clean.json` |
| Qwen4 UD-Q3_K_XL on llama.cpp (Phase I) | 9/10 | logic_boxes | `quality_qwen4.json` |
| Gemma 4 12B QAT (Phase I) | 9/10 | math_train | `quality_clean.json` |
| Bonsai 2.5 27B PTQ1_0 (Phase I) | 9/10 | math_train | `quality_clean.json` |
| Qwen3.5-9B (Phase I) | 7/10 | math_train, logic_boxes, code_topk | `quality_clean.json` |

Tests: train arithmetic, logic boxes, executed Python top-k and interval merge, strict JSON,
exact instruction, needle retrieval, bat-and-ball, TCP/IP, tool call. Small suite: use as a
capability indicator, not proof.

## 6. Negative and unexpected results (all phases)

1. Strata `args --spec 2` ignored without `user_args`; forced spec 2/conf 0.5–0.8 is slower.
2. Strata engine 0.1.94 gave no measurable change on this 8 GB path; all optional flags tested
   (per-layer cache, PLE mmap, spec 4/8, pool 9/auto, L3 prefetch, route prior, adapt fetch,
   CPU IQ exact, head alias) gave no repeatable win; pool-workers 9 (-22% prose), L3 prefetch
   (-40% decode) and `--short-read 0 --prefill-head-alias` (-29% prefill, +490 MiB) were worse.
3. llama.cpp hybrid placement (share 0.95, `--n-cpu-moe 36/37/38` + shrunk cache) gave no
   repeatable Qwen4 decode gain and used +0.8–1.3 GB VRAM.
4. Qwen4 ub2048: +95% prefill but -22% decode; ub1024 is the better trade-off on mainline.
5. Unsloth auto cache (`--moe-cache-mib auto`) is rejected with `-ot` and aborts with
   `-ngl 999`; with `-ot` kept it ran at 21–24 tok/s. Use fixed cache with `-ot` or drop both.
6. Unsloth fork cache requests >4864 MiB on Gemma 26B did not enlarge VRAM or speed.
7. Unsloth fork short-prompt prefill is lower than mainline (58 vs 72 tok/s).
8. DFlash2 in llama.cpp (Q4_K_M drafter) lost to MTP on prose (31–47% acceptance); EAGLE3 on
   gpt-oss also lost (25% acceptance); speculative decode must match model and workload.
9. Pinned `-lm none` Qwen4 exceeded the 55 GB RAM ceiling; blocked on this machine.
10. Mistral 5 NemoChonk 95B not run (RAM/speed feasibility).
11. External `prediction-engine` Ollama job caused earlier contamination; `run_clean` handles
    Ollama/matrix jobs but cannot see every external process (one H3 repeat spoiled).
12. `moe-scalpel` pruning not viable without compiler/BF16 requantization.

## 7. Remaining promising directions (documented, not run in V1)

1. **Mistral 5 NemoChonk Nano 95B-A7B** via `strata-nemochonk` 0.1.94 (IQ2_XXS 28.14 GB or
   IQ2_S/Native `.strata` 38 GB) on a 96 GB+ RAM or 16 GB+ VRAM machine; quality ~98–100%
   of base for IQ2_S+ and loss on agentic tasks for IQ2 builds.
2. **Newer llama.cpp / Unsloth builds** after b13656/b13709 (DFlash2 graph reuse, QSA/sparse
   attention changes, PR #35512 shared-expert overlap, #35646 ClassLRU, #33248 disk tier);
   recheck against Unsloth prefill lead.
3. **Pruning/router-aware compression** with compiler/CUDA toolkit (moe-scalpel, REAP-style)
   and imatrix-based expert skew profiling; combine with Strata cache placement.
4. **Larger cache/VRAM frontier**: 16 GB GPU (or hybrid peer GPU) would allow full expert
   residency and change Qwen4/Gemma trade-offs; measure new Unsloth/Strata auto placement.
5. **Long-context quality benchmarking** beyond the 10-task suite (needle at 16K–64K,
   code-agent tasks, repeated seeds) for Gemma 26B and Strata Qwen4.
6. **Streaming/latency tuning** for multi-turn agent workflows (`--prompt-cache`, suffix
   drafting, `--spec-long-ctx`, concurrency) and evaluation of prompt-cache behavior.

## 8. Artifacts and reproduction

- Reports: `work/REPORT.md` (Phase I), `work/PHASE2_REPORT.md` (Phase II),
  `work/PHASE3_REPORT.md` (Phase III), this file, `work/EXPERIMENT_LOG.md` (chronological,
  all phases), `work/PROGRESS.md` (state/resume), `work/PHASE3_PLAN.md`.
- Research notes: `work/research/CURRENT_RESEARCH_LANDSCAPE.md`, `work/research/paper_fulltext.txt`.
- Final configs/arms: `work/final_configs/` (`config_strata_final_p8192.json`,
  `config_strata_final_p4096.json`, `arms_final_gemma26_unsloth.json`,
  `arms_final_qwen4_llamacpp_unsloth.json`, `arms_final_strata.json`).
- Startup scripts: `work/scripts/serve_final_strata.ps1`, `serve_final_gemma26.ps1`,
  `serve_final_qwen4_llamacpp.ps1`; older `serve_*.ps1` for other models remain.
- Harness/scripts: `work/scripts/bench.py` (per-arm `server`/`env`/`no_ngl`), `bench_strata.py`,
  `run_clean.py` (clean-window scheduler), `quality.py`, `quality_strata.py`, `final_tables.py`.
- Raw runs: `work/bench/runs/phase2_*.json` and `p3_*.json`; Phase I JSONs unchanged.
- Runtimes: `work/runtime/b13689` (mainline), `runtime/unsloth_b13656` (Unsloth fork,
  recommended llama.cpp engine), `runtime/strata_q4lite` (0.1.93), `runtime/strata_q4lite_0194`
  (0.1.94), `runtime/b11537` (old), `runtime/bonsai` (PrismML fork).
- Models: `work/models/` (ISTA IQ3_XXS + ngram + Strata pack + DFlash2; Gemma 26B + MTP;
  Qwen4 UD-Q3_K_XL; etc.; see `PROGRESS.md`).

Reproduction examples (from `work/`):
- Strata final: `python scripts/bench_strata.py --arms final_configs/arms_final_strata.json
  --sequence strata_final --tag check_strata --prompts prose,code,long3k,long8k --max-tokens 128 --ttft`
  (or start `serve/server.py` as above; config JSON contains absolute paths for this machine).
- Gemma 26B final: `python scripts/run_clean.py --arms final_configs/arms_final_gemma26_unsloth.json
  --sequence gemma26_unsloth --tag check_gemma --prompts prose,code,long3k --max-tokens 128
  --retries 2 --server runtime/b13689/llama-server.exe` (per-arm `server` selects Unsloth).
- Quality: `python scripts/quality.py --models final_configs/arms_final_gemma26_unsloth.json
  --tag check_quality --warmup 320` and `python scripts/quality_strata.py --config
  final_configs/config_strata_final_p8192.json --tag check_quality_strata --warmup 320`.
- One-line summary of any merged JSON: `python scripts/final_tables.py bench/runs/<tag>.json`.

## 9. Limitations

- Single machine, single driver; CPU-load variance affects decode (e.g. same Strata config
  measured 45–103 tok/s in different hours); prefill and TTFT are stable.
- long3k/long8k decode uses 15 generated tokens; treat as indicative.
- Quality suite is small (10 deterministic tests); both final configs scored 9/10 on the
  final engines/builds (Gemma fails math_train, Strata fails logic_boxes).
- No compiler/CUDA toolkit: no custom kernels, no modified llama.cpp/Strata builds, no pruning.
- 8 GB VRAM limit means caches (2–5 GB) hold only part of expert weights; top speeds depend
  on warm caches and CPU share.
- V1 ends with this phase; the directions above are documented for future work, not tested.
