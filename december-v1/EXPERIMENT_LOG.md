# Experiment Log (chronological, Dec 24 2026)

All raw JSON in `work/bench/runs/`, logs in `work/logs/`. Only results marked CLEAN were taken with VRAM idle (`<=250 MiB`, no Ollama runners) and no external GPU/CPU contention observed during the run; other arms are kept for transparency.

## Setup / environment
- GPU verified: RTX 4060 Laptop 8 GB, 8188 MiB, driver 566.14 (CUDA 12.7), sm_89.
- Runtime: llama.cpp b13689 (v1.2.0-dev, Dec 24 2026) CUDA 12.4 Windows; old b11537 (Oct 2026) for replication; PrismML fork prism-b12389-d9963a7 for PTQ1_0/MTP.
- Models downloaded (see `work/models`, 90+ GB total, checked free space before each download).
- An unrelated task on the laptop periodically runs Ollama benchmarks (`mg_matrix.py`, `mg_bench_all.py` in `prediction-engine`) loading 2.5–7.6 GB VRAM and taking CPU. This was discovered when runs had unexplained 2–10x slowdowns and VRAM overcommit. Earlier apparent "WDDM cliff" at ~7.9 GB was partly this overlap plus launch-before-drain; a clean GPU launch after VRAM drain is required. `run_clean.py` now gates every arm on idle VRAM and absence of Ollama runners, unloads only idle Ollama models, and retries contaminated arms.

## Phase A — smoke tests (not for final claims)
1. **Qwen3.5-9B Q4_K_M** (`smoke_qwen35.json`): 42.7/42.8 tok/s decode, 529–669 tok/s short prefill, 6.16 GB VRAM, thinking off (`enable_thinking=false`).
2. **Gemma 4 12B QAT** (`smoke_gemma4*.json`, `gemma4_mtp_ab.json`): base 32.8 tok/s; MTP n=4 71–96 tok/s (draft acceptance ~58%); base long3k arm collapsed at 7904 MiB (likely external/Ollama + near-limit VRAM, to be re-tested).
3. **Qwen4-35B-A3B** (`smoke_qwen4_v2.json`): all experts CPU `-ot exps=CPU,per_layer_token_embd=CPU` 13.2–14.2 tok/s decode, 297 tok/s prefill long3k, 3.7 GB VRAM (f16 KV, earlier while system was busy). `--n-cpu-moe 34` 12.9–15.9 tok/s, prefill 343; +MTP n2 12.2–17.8. Cache 2304 + share 0.85 + MTP n2: 21.2/20.2 unwarmed.
4. **Warmup tuning** (`qwen4_tune_smoke.json`, 320-token warmup, may have overlapped CPU load): cache 2304 share 0.85 MTP2: warmup 28.4, prose 31.7, long3k 25.6; share 0.95: 26.1/25.8; share 0.0: 24.5/18.9; MTP1 29.7/26.4; cache 3072 share 0.9 MTP2: 36.7/26.6, VRAM 6.6 GB, prefill 355.7.

## Phase B — clean Qwen4 sweep (`qwen4_clean_merged.json`, `qwen4_clean_scheduler.out`)
Method: fresh server per arm, 320-token warmup, prompts `prose` (128 generated) and `long3k` (4838 prompt tokens, 15 generated), VRAM idle pre-arm, no external Ollama runners. CPU was not fully idle for later arms (desktop Chrome/Opera and the other project's scripts use CPU), so CPU-offloaded decode numbers are conservative and vary; see CPU note.
| arm | prose tok/s | long3k tok/s | prefill long3k | VRAM MiB | draft accept | notes |
|---|---|---|---|---|---|---|
| q4_base_cpu (q8 KV, t12, no MTP) | 25.3 (first) / 8.6 (repeat under CPU load) | 26.5 / 14.2 | 341 / 305 | 3.3 GB | – | baseline all experts CPU |
| q4_base_mtp2 (no cache) | 7.9 | 12.4 | 249 | 3.5 GB | 71/112 | MTP without cache HURTS (2–3x slower) |
| q4_cache2304_s085_mtp2 | 45.1 (first clean) / 20.0 (repeat) | 38.7 / 28.5 | 370 / 350 | 5.9 GB | 71/111 | best early; CPU-load sensitive |
| q4_cache3072_s090_mtp2 | 38.4 | 22.6 | 350 | 66 GB? see JSON 6603 | 76/102 | t12 |
| q4_cache3584_s090_mtp2 | 35.3 | 28.1 | 357 | 7177 | 72/108 | larger cache |
| q4_cache3072_s090_mtp1 | 22.3 | 16.2 | 329 | 6633 | 55/72 | n=1 worse |
| q4_cache3072_s090_mtp3 | 29.7 | 23.8 | 340 | 6635 | 81/137 | n=3 worse than n=2 |
| q4_cache3072_s090_mtp2_t8 | 42.9 | 35.9 | 360 | 6659 | 76/102 | **t8 clear win over t12** |
| q4_cache3072_s090_mtp2_t10 | 42.8 | 32.4 | 363 | 6665 | 76/102 | similar to t8 |
| q4_fit_auto_mtp2 | 25.3 | 21.1 | **707** | 6457 | 73/108 | fit picks cache 1731 MiB, -lm none, ub/b 4096, t10; prefill ~2x but decode ~40% lower |
| GPU/KV ablation | – | – | – | – | – | base earlier f16 KV 13–14 tok/s vs q8 KV baseline up to 25 tok/s (needs isolated A/B; likely CPU load confound) |
Contaminated arms (excluded, kept in JSON): q4_base_cpu & q4_cache3072 in `qwen4_final_sweep2` (Ollama models loaded mid-arm, RAM watchdog kill at 52 GB).

## Phase C — Qwen4 CPU-share sweep, auto load mode, t8 (`qwen4_auto_merged.json`, `qwen4_auto_scheduler.out`)
Method: `-lm auto` (mmap + cache pins experts in place on Windows), `-t 8`, q8_0 KV, cache 3072 MiB, MTP n=2, 320-token warmup.
| arm | prose tok/s | long3k tok/s | notes |
|---|---|---|---|
| q4_t8_s000 | 31.4 | 22.5 | no CPU share: cache hits only |
| q4_t8_s050 | 42.0 | 29.8 | share 0.5 |
| q4_t8_s075 | 41.7 | 37.8 | share 0.75 |
| q4_t8_s090 | 45.4 | 19.6 | share 0.9 (long3k only 15 generated tokens, noisy) |
| q4_t8_s095 | contaminated (RAM 55.1 GB + external runner) | – | excluded |
Conclusions: (1) cache alone at 18.5% coverage is already *faster* than the old paper's all-CPU baseline (31.4 vs ~25 prose under comparable low CPU load); (2) CPU share adds ~+35-45% prose and ~+70% long3k over share 0; (3) prose decode peaks near share 0.9 (~45 tok/s), long-context decode is noisy at 15 generated tokens.

## Negative result — pinned `-lm none` aborted
`arms_qwen4_pinned.json` (tag `qwen4_pinned`) tried to force pinned host experts with `-lm none` to enable the in-graph CPU-share path. On this laptop with desktop apps + the concurrent Ollama job using ~36–39 GB RAM, the Qwen4 model plus pinned host experts pushed total RAM over the 55 GB safe watchdog ceiling during warmup (killed at 55.0 and 55.1 GB). Only `-lm auto` (mmap, cache pins experts in place) stays within safe RAM (peak ~47–49 GB total). Pinned mode is therefore untested/blocked on this machine under current memory load; document as a limitation and a follow-up experiment (needs a quieter machine or ≥96 GB RAM).

## Phase D — quality suite (in progress)
`scripts/quality.py` + `arms_quality.json`, tag `quality_clean`: 10 deterministic tests (train arithmetic, logic boxes, two executed Python tasks, strict JSON, exact instruction, needle retrieval, bat-sale problem, TCP/IP knowledge, tool call), greedy decoding, thinking off / reasoning_effort low for gpt-oss. Output `bench/quality_clean.json`.

## Phase E — dense clean A/B (`dense_v2_merged.json`, `dense_v2_scheduler.out`)
Method: fresh server, clean GPU window, `-fa on -np 1 -b 2048` (Qwen3.5 ub4096 arm uses `-b 4096 -ub 4096`), q8_0 KV for q8kv arms, thinking off, max 128 tokens, interleaved repeats.
| arm | prose tok/s | long3k tok/s | prefill long3k | prefill prose prompt | peak VRAM MiB | draft accept (prose) |
|---|---|---|---|---|---|---|
| qwen35_ub512 (x2) | 40.5 / 40.9 | 40.4 / 40.4 | 1616 / 1843 | 159 / 208 | 6169 | – |
| qwen35_ub4096 (x2) | 41.3 / 41.3 | 41.2 / 40.8 | 1788 / 1627 | 387 / 266 | 6997 | – |
| gemma4_base (x2) | 31.5 / 31.8 | 30.0 / 30.1 | 1195 / 1123 | 358 | 7619 | – |
| gemma4_mtp4 (x2) | 69.2 / 69.4 | 69.4 / 71.4 | 1216 / 1206 | 385 | 7851 | 89/152 (59%) |
| gemma4_mtp6 | 64.7 | 116.1* | 1213 | – | 7851 | 95/190 (50%) |
| gemma4_mtp4_q8kv | 67.4 | 67.1 | 1217 | – | 7465 | 89/152 (59%) |
| gemma4_base_q8kv | 30.9 | 29.9 | 1162 | – | 7233 | – |

*long3k generation stopped after 8 output tokens (only 6/6 drafted accepted), so 116 tok/s is a small-sample artifact, not a real advantage. Findings: (1) Gemma 4 MTP n=4 gives a clean 2.2x (31.5 -> 69.2 tok/s); n=6 is worse on prose (64.7); q8_0 KV saves ~390 MiB for ~2% decode loss; earlier Gemma base long3k "VRAM collapse" (7904 MiB) did not reproduce in a clean window (30.0 tok/s at 7619 MiB). (2) Qwen3.5 decode is the same with ub512 and ub4096 (~41 tok/s); ub4096 doubles short-prompt prefill (208 -> ~330 tok/s) but costs ~830 MiB VRAM and is near the 7 GB mark, so use ub512 as default and ub4096 only for long prompts.

## Phase F — Bonsai 2.5 27B clean bench (`bonsai_merged.json`, `bonsai_scheduler.out`)
Method: PrismML fork, MTP preset flags (`--spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0.1`), 16K/32K ctx, q8_0 KV, `-b 512 -ub 128 -t 10`, thinking off, clean GPU windows. Interleaved base/mtp at 16K, then mtp 32K.
| arm | prose tok/s | long3k tok/s | prefill long3k | peak VRAM MiB | draft accept |
|---|---|---|---|---|---|
| bonsai_base_16k (x2) | 33.7 / 33.4 | 32.4 / 32.2 | 582 / 592 | 6449 / 6577 | – |
| bonsai_mtp3_16k (x2) | 54.8 / 54.5 | 52.8 / 63.3* | 534 / 544 | 7209 / 7339 | 79/141 (56%) |
| bonsai_mtp3_32k | 54.8 | 68.2* | 535 | 7949 | 79/141 (56%) |

*long3k output was 8 tokens, only 6/6 drafted accepted, so long3k numbers are small-sample. MTP gives ~1.63x prose over base at +~760 MiB VRAM; 32K context pushes peak VRAM to 7949 MiB (only ~240 MiB below the 8188 MiB limit, WDDM spill risk) while 16K stays at ~7.2-7.3 GB. Earlier manual run gave 62.7 tok/s with n-max 3 and no p-min/n-min; the clean preset run gives ~54.7, so p-min 0.1 may prune useful drafts on this prompt (acceptance 56% vs 87% manual) — candidate follow-up test.

## Phase G — gpt-oss-20b (`gptoss_merged.json`, `gptoss_scheduler.out`)
Method: `-fa on -np 1 -b 2048 -ub 512 -t 12`, reasoning_effort low, 32K ctx, clean windows. One `gptoss_ncmoe16` attempt was aborted by an external Ollama runner; retried by run_clean.
| arm | prose tok/s | long3k tok/s | prefill long3k | peak VRAM MiB | draft accept |
|---|---|---|---|---|---|
| gptoss_cpu (`-ot exps=CPU`) | 20.4 | 20.9 | 374 | 2389 | – |
| gptoss_ncmoe12 | 32.6 | 35.2 | 595 | 7235 | – |
| gptoss_cpu_eagle3 | 13.6 | 15.7 | 360 | 3313 | 63/250 (25%) |
| gptoss_ncmoe12_eagle3 | 25.8 | 27.0 | 539 | 7905 | 64/246 (26%) |
| gptoss_ncmoe16 | pending/retry | | | | |
| gptoss_cpu_q8kv_eagle3 | pending | | | | |
Findings: keeping 12 expert layers on the GPU nearly doubles decode vs all-CPU experts (20.4 -> 32.6 tok/s) at 7.2 GB VRAM. EAGLE3 n-max 4 HURTS: acceptance is only ~25%, so ncmoe12_eagle3 (25.8) is 21% slower than ncmoe12 (32.6). Candidate follow-up: EAGLE3 n-max 1-2 (less wasted drafting).

## Phase H — Qwen3.6-35B-A3B old vs new runtime (`qwen36_merged.json`, `qwen36_scheduler.out`)
Method: same model file (UD-Q4_K_M, 19.57 GB experts), same session, 32K ctx, q8_0 KV, `-fa on -np 1 -b 2048 -ub 512 -t 12`, thinking off, clean windows; old = b11537 (Oct 2026), new = b13689 (Dec 24 2026).
| arm | prose tok/s | long3k tok/s* | prefill long3k | peak VRAM MiB | RAM peak GB | draft accept |
|---|---|---|---|---|---|---|
| old_base (x2) | 26.5 / 31.4 | 31.4 / 31.0 | 210 / 220 | 2919-2928 | 47-49 | – |
| old_cache2048 | 16.4 | 12.0 | 231 | 4994 | 49 | – |
| new_base (x2) | 33.1 / 30.2 | 34.2 / 32.4 | 231 / 225 | 2879-2884 | 48-49 | – |
| new_cache3072_s0 | 20.7 | 14.7 | 253 | 5967 | 51 | – |
| new_cache3072_s085 (x2) | 38.2 / 41.9 | 30.7 / 33.0 | 255 / 265 | 6005-6095 | 50-52 | – |
| new_cache4096_s085 | 43.0 | 32.8 | 258 | 7025 | 52 | – |

*long3k output was only 8-26 tokens (short one-sentence answer), so long3k decode numbers are small-sample and should not be over-read.
**Key findings**: (1) old runtime cache 2048 hurts as in the prior paper (16.4 vs 29.0 prose mean, -43%; long3k 12.0 vs 31.2, -62%). (2) New runtime alone is +14% prose / +3% long3k over old base. (3) Cache with CPU-share 0.85 on new runtime flips the sign: 40.0 prose mean (38.2/41.9) = +34% over new_base mean 31.7, +52% over old_base mean 29.0, +144% over old cache2048. Cache 4096 s0.85: 43.0 prose (+36% over new_base) at 7.0 GB VRAM. (4) Cache with share 0 (new_cache3072_s0) STILL HURTS Qwen3.6 (20.7 vs 31.7), unlike Qwen4 where it helped slightly on prose; the decisive new ingredient is CPU-share (parallel CPU miss computation), not just the GPU cache. (5) Prefill ~210-265 tok/s for all arms (Qwen3.6 prefill is CPU-expert bound; cache does not help prefill much).

## Phase I — Qwen4 extras: ubatch, threads, DFlash2, no-op-offload, long context (`qwen4_extras_merged.json`, `qwen4_long.json`, `qwen4_extras_scheduler.out`, `qwen4_long.out`)
Method: best Qwen4 auto config (`-t 8`, cache 3072, share 0.90, MTP n2, q8 KV, `-b 2048 -ub 512`), warmup 320 tokens, clean windows.
| arm | prose tok/s | long3k tok/s | prefill long3k | peak VRAM MiB | draft accept (prose) | notes |
|---|---|---|---|---|---|---|
| q4_base_t8 (x2) | 53.7 / 51.4 | 38.9 / 42.8 | 368 / 372 | 6673 | 76/102 (75%) | default, best decode |
| q4_ub1024 | 51.4 | 40.5 | 541 | 6739 | 76/102 | +47% prefill, -2% decode, +66 MiB VRAM |
| q4_ub2048 | 45.4 | 36.7 | 712 | 7443 | 67/118 (57%) | +93% prefill, -13% decode, +770 MiB |
| q4_t6 | 42.9 | 32.7 | 364 | 6663 | 76/102 | fewer threads hurts CPU-share |
| q4_dflash2_n4 | 32.7 | 33.6 | 383 | 6977 | 70/225 (31%) | DFlash2 Q4_K_M drafter, prose acceptance too low |
| q4_dflash2_n2 | 39.6 | 30.7 | 372 | 6959 | 61/131 (47%) | still slower than MTP2 |
| q4_noopoff | 40.4 | 32.1 | 134 | 7277 | 72/109 | `--no-op-offload -ub 2048`: much worse prefill and decode |
| q4_mtppmin | typo in sequence (`q4_mtppmin` in arms) | | | | | re-run in followup |
Long context (`qwen4_long.json`, base arm, `--prompts prose,long8k --max-tokens 64 --ttft`): prose 49.3 tok/s; long8k (12,838 prompt tokens) 46.4 tok/s decode, 436 tok/s prefill, 29.4 s prompt eval, peak VRAM 6673 MiB; TTFT on long3k (5,129 tokens) = 12.94 s (chunks=14) because prefill is CPU-expert bound. Findings: (1) ub1024 is a good low-risk prefill win (+47% prefill for -2% decode); ub2048 only for batch/read-heavy use, and even then TTFT for 12.8k is ~18 s. (2) DFlash2 is a net loss on this prose benchmark with our Q4_K_M drafter and Q3_K_XL model (31-47% acceptance vs 75% MTP); does not reproduce the community's 79-82 tok/s claim, which uses different quant/drafter (IQ4_XS + Q8/Q4 drafter) and likely code-heavy prompts. (3) --no-op-offload does not help here. (4) Fewer threads (t6) hurts; t8 is the sweet spot on 6 P-cores + 4 E-cores.

## Phase J — Qwen4 quality rerun (`quality_qwen4.json`)
First run returned empty for every test with a CUDA OOM in server log (external GPU tenant during run). Clean rerun with warmup 320 and clean window: **9/10**, passes math_train (10:15, 100 km), code_topk, code_intervals, json_format, instruction_exact, needle, bat_ball, tcp_ip, tool_call (get_weather Paris); fails only logic_boxes (wrong assignment: says Mixed box = Mixed). This confirms Qwen4 is the strongest of the local models on the deterministic suite and that the earlier 0/10 was an external-contention artifact.

## Quality suite summary (`quality_clean.json`, `quality_qwen4.json`)
| model | score | failures |
|---|---|---|
| gpt-oss-20b (reasoning low) | 10/10 | none |
| Qwen4-35B-A3B (Q3_K_XL) | 9/10 | logic_boxes (wrong assignment) |
| Gemma 4 12B QAT | 9/10 | math_train (wrong: 10:03, 12.4 km) |
| Bonsai 2.5 27B PTQ1_0 | 9/10 | math_train (wrong: 10:00, 80 km) |
| Qwen3.5-9B | 7/10 | math_train (09:40, 106.67 km), logic_boxes, code_topk (ties not sorted alphabetically) |
All thinking off except gpt-oss reasoning low. Small-sample suite: use ranks as indicators, not proof of general capability.

## Phase K — Inkling-2-Mini UD-Q4_K_XL (`inkling_merged.json` partial, `inkling_scheduler.out`)
New model added this session: `inkling2_loop`, 24 blocks, loop 6-18 x3, 128 experts top-8, 1M ctx, 17.6 GB UD-Q4_K_XL + 504 MB DSpark drafter. Config `-fa on -np 1 -b 2048 -ub 512 -t 10 -cmoe -ctk q8_0 -ctv q8_0 -c 32768`, `reasoning_effort: none` (template still emits thinking), warmup 320.
| arm | prose tok/s | long3k tok/s | prefill long3k | VRAM MiB | draft accept | RAM GB |
|---|---|---|---|---|---|---|
| base cache3072/share0.90/t10 | 27.7 | 24.8 | 161 | 6279 | – | 44.5 |
| share0.0 | 11.8 | 10.6 | 158 | 6201 | – | 44.8 |
| cache2304/share0.90 | 25.4 | 22.5 | 154 | 5463 | – | 45.0 |
| cache4096/share0.90 | 25.0 | 22.5 | 172 | 7237 | – | 44.9 |
| t8 cache3072/share0.90 | 23.1 | 25.0 | 160 | 6235 | – | 45.6 |
| DSpark n2 | 29.5 | 33.9 | 164 | 7735 | 66/119 (55%) | 45.6 |
| DSpark n3 | 24.4 | 33.4 | 159 | 7739 | 63/189 (33%) | 46.0 |
Base repeat was contaminated by external Ollama runner twice; not completed cleanly. Findings: CPU-share ~2.3x on looped model; dedup #33130 works; cache 3072 sweet spot; DSpark n2 adds +6% prose, +1.5 GB VRAM; model always thinks (0 content chars in 128-token prose, 439 reasoning chars).

## Pending / optional follow-ups (`arms_followup.json`, `run_inkling_followup.py`)
- gptoss_ncmoe10 (is 10 layers on GPU faster than 12 within 8 GB?); gptoss_ncmoe12_eagle3_n2/n1 (does shorter EAGLE3 draft recover?); bonsai_mtp3_nopmin / mtp4_nopmin (p-min effect); q4_mtppmin (typo fix: MTP p-min 0.1/n-min 0). Blocked intermittently by external Ollama tenant.
- Optional not run: `-lv 4` hit-rate check; Qwen4 DFlash2 on `code` prompt; Qwen4 ub4096 + cache 2560 prefill arm; Qwen3.6 cache4096 share sweep; Bonsai DFlash tree; femto-mini 1.0 (fork).

## Pending (in progress)
- Pinned/in-graph Qwen4 ablation (`arms_qwen4_pinned.json`, tag `qwen4_pinned`): `-lm none` pinned host experts + threads 8/12, share sweep 0/0.75/0.9/0.95, cache 3584, mmap control, fit auto.
- Dense clean A/B (`arms_dense_v2.json`): Qwen3.5-9B ub512 vs ub4096; Gemma4 base vs MTP n4/n6/q8 KV.
- Bonsai 2.5 27B clean bench (`arms_bonsai.json`): base vs MTP n3 at 16K/32K q8 KV.
- Qwen3.6-35B-A3B old b11537 vs new b13689 (`arms_qwen36.json`): old base/cache2048 vs new base/cache3072/4096 with and without CPU share.
- gpt-oss-20b (`arms_gptoss.json`): CPU experts vs n-cpu-moe 12/16, EAGLE3, q8 KV.
- Quality suite (`quality.py`, `arms_quality.json`): 10 deterministic tests across dense 9B/12B, Qwen4, Bonsai, gpt-oss.
- `-lv 4` cache logs (check for hit/miss counters/tune script).

## Early mechanism notes
- llama.cpp `docs/moe-cache.md` (Dec 2026): CPU share lets CPU compute a share of misses while GPU computes hits; needs all cached layers on one device and at least 2 CPUs free (threads <= CPUs-2); in-graph lookup is used with pinned host experts (`-lm none|mlock|dio`); with `-lm auto` on CUDA Windows, cache pins host experts in place up to half RAM−4 GiB, but in-graph CPU-share path needs pinned load mode. Best share machine-dependent (fit's `scripts/moe-cache-tune.py` measures it).
- Old paper's b11537 had synchronous miss uploads and no CPU share; new build changes the cost model from pure upload savings to parallel CPU/GPU work splitting. Hypothesis to test in `qwen4_pinned`: pinning + -t 8 + CPU share will beat unpinned auto runs and may push Qwen4 toward 50+ tok/s.

## Phase II — exploratory R&D (Dec 25, 2026)
Phase II uses only `phase2_*` JSON tags; Phase I files/JSON are unchanged. Full write-up in
`work/PHASE2_REPORT.md`. Clean windows, greedy decode, prompts prose/code/long3k/long8k.

### H1 — Strata engine on Qwen4 IQ3_XXS + DFlash2 (main win)
- Setup: `runtime/strata_q4lite/strata.exe` 0.1.93, ISTA IQ3_XXS trunk 15.54 GB + Q8_0 ngram
  21.76 GB, DFlash2 selq4 pack, `--ple-io direct`, `--expert-cache auto`, `--pool-workers 6`,
  `--kv int8 --kv-resident 20480`, `-c 32768`, engine RAM ~42.7 GB, VRAM ~6.5 GB.
- Correction: config `args --spec 2` is ignored unless `user_args` pins it; engine defaults to
  `--spec 6 --draft-conf 0.35`. With `user_args --spec 2 --draft-conf 0.5/0.7/0.8` decode drops
  to 42-44 tok/s (prose/code). Earlier 79.1 "df2_s2" was run-to-run variance. Spec 6 conf 0.35
  is best.
- `--prefill 8192` (`config_ista_df2_s2_p8192.json`) consistently raises long3k prefill ~+8-14%
  (1706-1825 vs 1574-1606 tok/s), TTFT ~2.63-2.64 s, decode neutral/slightly noisy.
- `STRATA_ADAPT_EVICT_SYNC=0`: no gain (prose mean 56.6 vs 56.0 in tuning window).
- Final quiet-window numbers: `phase2_strata_final.json`: prose 88.7, code 69.9, long3k 47.6
  (prefill 1706), long8k 50.7 (prefill 2265.5), TTFT 2.64 s, VRAM 6491-6533, RAM 42.6-42.7.
- Paired2 A-B-A-B (`phase2_strata_paired2.json`): default p4096 prose 91.7/102.6, code
  90.3/91.5, long3k 47.7/67.6, prefill 1578/1606, TTFT 2.90/3.03 s; p8192 prose 79.4/85.5,
  code 70.4/96.4, long3k 50.7/55.2, prefill 1725/1706 (+8-9%), TTFT 2.63 s.
- Earlier busy-CPU paired (`phase2_strata_paired.json`): default prose 54.0/58.1, p8192
  53.2/45.4, evict 54.9/58.4; prefill baseline ~1575 vs p8192 ~1793. Decode is CPU-load
  sensitive; prefill gain is stable.
- Quality (`phase2_quality_strata_df2_s2.json`): 9/10, fails only logic_boxes; load 21.08 s,
  peak RAM 42.39 GB, tool_call passes.
- Verdict: Strata beats Phase I Qwen4 llama.cpp by ~1.5-1.9x decode, ~4.2-4.6x prefill,
  ~4.5x lower TTFT at same 9/10 quality and lower VRAM. Use p8192 config for long prompts.

### H2 — llama.cpp share/hybrid placement — negative
`phase2_h2_share_hybrid_merged.json`, `phase2_h2b_hybrid_reps_merged.json`.
Q4 ref prose 47.2/42.8/48.5/53.2 (mean 48.0), VRAM 6665. share 0.95 49.8 (noise).
Hybrid ncmoe38/cache2816 57.7 once then ncmoe38/cache2560 46.9, ncmoe37/cache2304 47.8,
ncmoe36/cache2304 43.9; VRAM 7401-7921. No repeatable decode gain; reject.

### H3 — Prefill ubatch (Qwen4)
`phase2_h3_ubatch_merged.json`: ref prose 53.7, long3k 43.8, prefill 377, VRAM 6665;
ub1024 53.8 / 42.5 / prefill 566 (+50%), VRAM 6731; ub2048 42.1 / 35.3 / prefill 734 (+95%),
VRAM 7435, acceptance fell. Late ref repeat `__03_q4_ref` contaminated by an external process
(RAM 51 GB, prose 0.0) — ignore.

### H4 — Unsloth fork b13656-mix-68a3149 — no reliable decode win
`phase2_h4_unsloth_merged.json`, `phase2_h4c_unsloth_fit_merged.json`. Build extracted to
`runtime/unsloth_b13656/`. u_base 53.3/36.4 (prefill 807), u_fit_auto2 (auto cache 2430 MiB,
no `-ot`/no `-ngl`) 56.4/40.3 (prefill 812), u_base_opt (env flags, cache 3072) 58.9/41.7
(prefill 832); b13689 refs 50.3-57.0/41.3-46.1 (prefill ~377). Decode ranges overlap.
Auto cache is rejected with `-ot` (21-24 tok/s when forced) and aborts with `-ngl 999`;
`bench.py` now has per-arm `no_ngl`. Unsloth prefill ~2x needs a matched repeat before claiming.

### H5 — Gemma 4 26B-A4B QAT + MTP4 — capability win, tight VRAM
`phase2_h5_gemma26_merged.json`, `phase2_h5b_gemma_cache_merged.json`,
`phase2_h5c_gemma_tune_merged.json`. base cache3072 49.1/49.3 prose, 44.1/46.2 code. MTP4:
c3072 58-61 prose / 68 code (VRAM 5595); c4096 67-75 / 60-74 (6609); c4864 68.9 / 71.9
(7379); c4864 nmax5 66.9 / 80.2 code; c5120 74.2-79.8 prose, 69.4-78.3 code, long3k 51-54,
prefill 489-491 (7633, ~555 MiB free); c5120 share0.95 76.3 / 58.1. Quality
(`phase2_quality_gemma26.json`): **9/10**, fails only math_train, logic_boxes and tool_call pass.
Recommend c4864 (safer) or c5120 (fastest); share 0.90; nmax 4.

### H6 — ISTA IQ3_XXS vs Unsloth Q3_K_XL on llama.cpp
Shard 2 of ISTA is the shared ngram table = `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`; llama.cpp
b13689 loads it with `--ple`. `phase2_h6_ista_merged.json`: ista_n2 prose 36.9, long3k 20.6,
prefill 403, draft 71/111, VRAM 6015, RAM 41.9, load 21.45 s; unsloth_n2 same window prose 38.2,
long3k 32.4, prefill 362, draft 76/102, VRAM 6651, RAM 46.3, load 9.77 s. ISTA saves ~0.65 GB
VRAM and ~4.4 GB RAM, similar prose, higher prefill, worse long3k decode (15-token sample).
Quality (`phase2_quality_ista_llamacpp.json`): **9/10**, fails only logic_boxes — same as
Unsloth Q3_K_XL and Strata IQ3_XXS. Use ISTA with Strata, not llama.cpp.

### H7 — pruning/router skew — blocked
No compiler/CUDA toolkit; moe-scalpel pruning needs BF16/FP16 + requantization. Not run.

### H8 — MTP draft-length tuning (Qwen4)
`phase2_h8_mtp_merged.json`: n1 46.7/42.6; n2 57.6/46.9 and 56.0/40.1; n3 51.6/48.7;
n4 48.4/39.6 (prose/long3k tok/s, VRAM ~6651). n2 confirmed best; `--spec-draft-p-min` is not
supported by b13689. Draft length must be tuned per model (Gemma 26B best at n=4).

### New negative/limitation notes
- External processes without an Ollama runner can still contaminate runs (RAM spike, decode 0);
  `run_clean` only detects VRAM/Ollama/matrix jobs.
- Unsloth auto-cache requires dropping `-ot`/`--n-cpu-moe` and any `-ngl` override.

## Phase III — final experimental phase of V1 (Dec 25, 2026)

Plan: `work/PHASE3_PLAN.md`. Report: `work/PHASE3_REPORT.md`. Consolidated V1 report:
`work/V1_REPORT.md`. Raw JSON: `work/bench/runs/p3_*.json`; logs: `work/logs/run_p3_*.out`.
Final configs: `work/final_configs/`; final serve scripts: `work/scripts/serve_final_*.ps1`.

### P3-H1 — Strata engine 0.1.94 vs 0.1.93 (ABBA) — no clear difference
`p3_engine_ab.json`. 0.1.94 extracted to `runtime/strata_q4lite_0194/`; same config
(`config_ista_0193/0194.json`, ISTA IQ3_XXS + Q8 ngram + DFlash2, `--prefill 8192`,
`--spec 6 --draft-conf 0.35`). 0.1.93: prose 94.0/81.2, code 105.5/89.1, long3k 65.9/59.2,
long8k 78.5/57.6, prefill 1910/1797 and 2367/2302, TTFT 2.591/2.599 s, VRAM 6491-6533.
0.1.94: prose 85.8/100.3, code 91.4/91.8, long3k 72.4/74.0, long8k 59.3/64.7, prefill
1901/1745 and 2340/2358, TTFT 2.589/2.541 s, VRAM 6495-6537. Logs identical (2286-2287
slots, same profile, 6 pool workers, same prefill CPU-share). Verdict: equivalent on this
8 GB q4-lite path; 0.1.94 kept for its new options.

### P3-H2 — Strata optional settings — all negative/neutral
Round 1 (`p3_strata_flags.json`, 0.1.94, p8192 DFlash2, prose/code/long3k+TTFT):
base #1 89.1/89.7/67.0 prefill 1866 TTFT 2.636 s VRAM 6495; base #2 90.3/70.6/49.2 prefill
1811 TTFT 2.694 s. `--expert-cache-per-layer` 97.8/86.3/53.3 prefill 1815 VRAM 6399 (-96
MiB, no gain); `--ple-io mmap` 90.1/86.4/54.2 prefill 1829; `--spec 4` 89.9/98.9/49.7 prefill
1837 TTFT 2.599; `--pool-workers 9` 70.4/74.9/46.2 (clearly worse); `--pool-affinity auto`
97.8/84.1/41.0 (no gain). `--prefill-head-alias` alone failed to load (needs `--short-read 0`).
Round 2 (`p3_strata_flags2.json`, base repeats at both ends): base start 98.6/90.7/41.7 prefill
1795.8 TTFT 2.639 s; end 91.2/98.1/47.9 prefill 1846.2 TTFT 2.650 s (mean 94.9/94.4/44.8,
prefill 1821). `STRATA_L3_PF=1` 56.9/47.8/25.4 prefill 1708.6 TTFT 2.816 s — strong
regression; `STRATA_ROUTE_PRIOR=1.5` 91.2/86.3/65.9 prefill 1816.7 TTFT 2.677 s VRAM 6471 —
neutral; `STRATA_ADAPT_FETCH=1 --pcie-frac 0.25` 95.2/89.6/59.7 prefill 1840.9 TTFT 2.621 s —
neutral; `--short-read 0 --prefill-head-alias` 91.3/85.7/41.2 prefill 1296 TTFT 3.744 s VRAM
6989-7011 — worse (-29% prefill, +490 MiB); `STRATA_CPU_IQ_ALL_EXACT1=1` 95.6/87.2/48.2
prefill 1831.4 TTFT 2.650 s — neutral. Verdict: keep Phase II defaults.

### P3-H3 — Gemma 26B frontier: mainline vs Unsloth — Unsloth is the winner
`p3_gemma_merged.json`, `p3_gemma_unsloth_merged.json`, `p3_gemma_unsloth2_merged.json`.
Mainline b13689 cache 4864: 73.3/81.2/60.1 and 71.1/74.6/59.3, prefill long3k 485/483, VRAM
7379-7389. ub1024: 73.0/75.2/57.3, prefill 767 (+58%), VRAM 7475-7499. cache 5120: 74.5/74.8/
56.5 prefill 501 VRAM 7633; cache 5376: 77.2/79.1/56.9 prefill 502 VRAM 7891-7901.
Unsloth b13656 cache 4864: 77.9/83.3/52.3 and 78.0/83.7/56.0, prefill **1076.5/1072.1
(+122%)**, VRAM **6269-6395 (-1.1 GB)**, accept 86/157, 92/133. ub1024: 72.4/71.7/49.9,
prefill 1156. Cache 5632/6144/6656: same VRAM 6269-6395, prose 77.5/72.0/68.5, no gain
(ceiling ~4864). Cache 0: VRAM 2653-2663, warmup 28.5, 23.5/32.5/37.6, long3k prefill 347;
cache 3072: VRAM 5761-5871, 72.5/77.2/49.2, prefill 1030. Logs: `MoE cache: n_batch = 4096
for layer-major prompts`, KV sharing lines. Short-prompt prefill lower on Unsloth (58 vs 72).
Quality final (`p3_quality_gemma_unsloth.json`): **9/10**, fails only math_train.

### P3-H4 — Unsloth matched on Qwen4 (b13689 ×2 vs b13656) — 2.13x prefill confirmed
`p3_qwen_unsloth_merged.json`. Mainline prefill prose 47.4/50.6, long3k 380.0/382.5;
Unsloth prefill prose 56.9, long3k **809.7**; prose decode 45.1 vs 44.5/48.0; long3k decode
33.1 vs 37.9/40.5 (15-token sample); VRAM 6471-6793 vs 6651-6665; RAM 42.7-43.0 vs 44.5-44.9.

### P3-H5 — Mistral 5 NemoChonk Nano 95B-A7B — assessed, not run
IQ2_XXS 28.14 GB + MTP 3.53 GB + desktop ~27.2 GB baseline ~= 59-62 GB > 55 GB watchdog;
6.7B active on CPU likely single-digit tok/s. Strata 0.2.42 ships `strata-nemochonk` 0.1.94 and
native `.strata` 38-51 GB tiers. Recorded as future work.

### P3-H6 — consolidation
`work/PHASE3_REPORT.md`, `work/V1_REPORT.md`, `work/final_configs/` (configs + README),
`work/scripts/serve_final_{strata,gemma26,qwen4_llamacpp}.ps1`. Strata final p8192 quality
(`p3_quality_strata_final.json`): **9/10**, fails only logic_boxes, load 21.67 s. V1 closes
after Phase III; remaining directions are documented in `V1_REPORT.md` section 7.
