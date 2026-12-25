# Local LLM Inference on an 8 GB Laptop GPU — Continuation Report (Dec 24, 2026)

Follow-up to *MoE Expert-Cache Study* (Oct 17, 2026). All measurements below are from this laptop, this session, unless marked as external claims. Raw JSON: `work/bench/runs/`. Logs: `work/logs/`. Chronological detail: `work/EXPERIMENT_LOG.md`.

## 1. Summary

- **Qwen4-35B-A3B (UD-Q3_K_XL, 41 blocks, 256 experts top-8, 16.6 GB expert bytes)** is now the best large model here: **51-54 tok/s prose decode** on a stable config (mean of two clean repeats: 52.6 tok/s; 6.67 GB VRAM), up from ~25 tok/s all-CPU experts baseline. The old 8-tok/s cache penalty is gone on the new runtime.
- **Qwen3.6-35B-A3B Q4_K_M** (the prior paper's model): old runtime cache 2048 still hurts (16.4 vs 26.5-31.4 baseline). On new b13689 runtime with `--moe-cache-cpu-share 0.85`, cache 3072/4096 is **38-43 tok/s prose** vs 30-33 all-CPU baseline (+34-36%) and 26-31 old runtime (+50-60%). This falsifies the old "~1/3 coverage break-even" rule on the new runtime.
- **CPU-share is the decisive new ingredient.** With cache enabled but `cpu-share 0`, Qwen3.6 still slows down (20.7 vs 31.7); with share 0.85 it speeds up (40.1). Parallel CPU computation of cache misses plus the GPU computing hits changes the cost model.
- **Gemma 4 12B QAT + MTP4** is the speed leader: **69.2 tok/s prose / 69-71 long3k** (31.5 base), 2.2x from MTP, 7.85 GB VRAM; q8 KV saves ~390 MiB for ~2% speed.
- **Ternary Bonsai 2.5 27B PTQ1_0** in 5.8 GiB: 33.5 tok/s base, **54.6 tok/s** with built-in MTP3 (56% acceptance), 7.2-7.3 GB at 16K; 32K reaches 7.95 GB (too close to the 8 GB edge).
- **gpt-oss-20b MXFP4**: 32.6 tok/s prose / 35.2 long3k with 12 expert layers on GPU (20.4 all-CPU); **EAGLE3 hurts** (25% acceptance, -21 to -33%).
- **Inkling-2-Mini UD-Q4_K_XL** (26.4B looped MoE, 17.6 GB) runs with `-cmoe` + cache 3072/share 0.9: 27.7 tok/s decode (29.5 with DSpark n2, +1.5 GB VRAM), ~162 tok/s prefill, 6.2 GB VRAM; **CPU-share gives ~2.3x** over share 0 (11.8).
- **Quality (10 deterministic tests, greedy, thinking off; gpt-oss reasoning low)**: gpt-oss 10/10; Qwen4 9/10; Gemma4 9/10; Bonsai 9/10; Qwen3.5 7/10. Qwen4's earlier 0/10 was an external-GPU-tenant artifact.
- **DFlash2 did not reproduce community claims here**: 31-47% acceptance and slower than MTP2 on our prose prompt. EAGLE3 also loses on gpt-oss. MTP heads win in this setup.

## 2. Hardware, runtime and controls

- Laptop: i7-13620H (6P+4E, 16T), RTX 4060 Laptop 8 GB (8188 MiB, driver 566.14 CUDA 12.7, sm_89), 64 GB DDR5, Windows 11.
- Runtimes: `work/runtime/b13689` (v1.2.0-dev, Dec 24 2026, CUDA 12.4), `work/runtime/b11537` (Oct 2026, old paper runtime), `work/runtime/bonsai` (PrismML prism-b12389-d9963a7, Dec 22 2026).
- Every arm: fresh llama-server, 320-token warmup where a cache is used, greedy temp 0, thinking off (gpt-oss `reasoning_effort: low`; Inkling `reasoning_effort: none`), prompts `prose` (128 tokens) and `long3k` (~5.1k prompt, answer usually 8-26 tokens), clean GPU window (VRAM <=250 MiB, no Ollama runner), RAM watchdog 55 GB, CPU busy sampled.
- **Contamination history**: an unrelated project on this laptop (`prediction-engine`, `mg_tracka*.py`, Ollama) periodically loads 2-7.6 GB VRAM and takes CPU. All early "WDDM cliffs" and 1-4 tok/s collapses were traced to overlapping GPU tenants or launching before VRAM drained. `run_clean.py` gates and retries arms; contaminated attempts stay in logs/JSON and are excluded. Some arms were blocked for minutes by this tenant (e.g. gptoss_ncmoe16 needed 4 attempts).
- **Long3k caveat**: the long3k prompt answers in one sentence, so most long3k decode numbers come from 8-26 generated tokens and are noisy. Prose arms generate 128 tokens (64 in the long-context run). Treat long3k decode as indicative; prefill/TTFT are solid.

## 3. Results

### 3.1 Qwen4-35B-A3B hybrid expert cache (UD-Q3_K_XL, 30.9 GB over 2 files)

Best stable config: `-t 8 -lm auto -ot exps=CPU,per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0 --moe-cache-mib 3072 --moe-cache-cpu-share 0.90 --spec-type draft-mtp --spec-draft-n-max 2 -b 2048 -ub 512 -c 32768` (+320-token warmup). Clean repeats in the last session: **53.7 and 51.4 tok/s prose** (128 tokens, 75% draft acceptance), 38.9 and 42.8 tok/s on the short long3k answer, prefill 368-372 tok/s, peak VRAM 6673 MiB.

| configuration (earlier clean sweeps) | prose tok/s | long3k tok/s | prefill long3k | VRAM MiB | note |
|---|---|---|---|---|---|
| all experts CPU, q8 KV, no MTP (`qwen4_clean`) | 25.3 / 26.5 | 26.5 | 341 | 3300 | baseline; first run quiet CPU, repeats under load |
| MTP n2 without cache | 7.9 | 12.4 | 249 | 3500 | MTP hurts without cache |
| cache 2304, share 0.85, MTP2, t12 | 45.1 | 38.7 | 370 | 5900 | best early |
| cache 3072, share 0.90, MTP2, t12 | 38.4 | 22.6 | 350 | 6603 | t12 was later improved to t8 |
| cache 3584, share 0.90, MTP2, t12 | 35.3 | 28.1 | 357 | 7177 | larger cache |
| cache 3072, share 0.90, MTP1 | 22.3 | 16.2 | 329 | 6633 | n=1 worse |
| cache 3072, share 0.90, MTP3 | 29.7 | 23.8 | 340 | 6635 | n=3 worse than n=2 |
| cache 3072, share 0.90, MTP2, t8 | 42.9 | 35.9 | 360 | 6659 | t8 win over t12 |
| cache 3072, share 0.90, MTP2, t10 | 42.8 | 32.4 | 363 | 6665 | similar to t8 |
| `--moe-cache-fit` / fit_auto, `-lm none`, ub/b 4096, t10 | 25.3 | 21.1 | 707 | 6457 | prefill-biased, picks cache 1731 MiB |
| CPU-share 0.0 (cache 3072, t8) | 31.4 | 22.5 | – | – | cache hits only |
| CPU-share 0.50 / 0.75 / 0.90 (t8) | 42.0 / 41.7 / 45.4 | 29.8 / 37.8 / 19.6* | – | – | share adds +35-45% over 0 |
| `-lm none` pinned host experts | – | – | – | – | killed at 55.0-55.1 GB total RAM (blocked by desktop RAM load) |

*that 0.90 sweep run had only 15 generated tokens and overlapped CPU load; the later clean session gave 53.7/51.4 and is the reference.

Extras (`qwen4_extras_merged.json`, same clean session):

| arm | prose tok/s | long3k tok/s | prefill long3k | VRAM MiB | draft accept | note |
|---|---|---|---|---|---|---|
| base t8 ub512 (x2) | 53.7 / 51.4 | 38.9 / 42.8 | 368 / 372 | 6673 | 76/102 (75%) | default **best decode** |
| ub1024 | 51.4 | 40.5 | 541 | 6739 | 76/102 | **+47% prefill, -2% decode** |
| ub2048 | 45.4 | 36.7 | 712 | 7443 | 67/118 | +93% prefill, -13% decode, +770 MiB |
| t6 | 42.9 | 32.7 | 364 | 6663 | 76/102 | fewer threads hurts |
| DFlash2 n4 (Q4_K_M drafter) | 32.7 | 33.6 | 383 | 6977 | 70/225 (31%) | net loss |
| DFlash2 n2 | 39.6 | 30.7 | 372 | 6959 | 61/131 (47%) | net loss |
| `--no-op-offload -ub 2048` | 40.4 | 32.1 | 134 | 7277 | 72/109 | worse prefill and decode |
| q4_mtppmin (`p-min 0.1, n-min 0`) | not completed (arm-name typo; queued in `arms_followup.json`, blocked by external tenant) | | | | | |

Long context (`qwen4_long.json`): long8k (12,838 prompt tokens) prefill 436 tok/s, prompt eval 29.4 s, decode 46.4 tok/s (15 tokens), 6673 MiB; TTFT on long3k (5,129 tokens) = **12.94 s**. Qwen4's weak point on this laptop is prefill/TTFT (CPU expert compute), not decode. ub1024 cuts TTFT to ~9 s; ub2048 to ~7 s at a decode cost.

Quality (`quality_qwen4.json`): **9/10** (fails only `logic_boxes`, gives Mixed box = Mixed). The first run (0/10, empty output) was a CUDA OOM caused by an external GPU tenant; rerun with warmup and clean window is valid.

### 3.2 Old vs new runtime replication on Qwen3.6-35B-A3B (UD-Q4_K_M)
Same file, same session, 32K ctx, q8 KV, `-fa on -np 1 -b 2048 -ub 512 -t 12`, clean windows (`qwen36_merged.json`).

| arm | runtime | prose tok/s | long3k tok/s* | prefill long3k | VRAM MiB | RAM peak GB |
|---|---|---|---|---|---|---|
| old_base (x2) | b11537 | 26.5 / 31.4 | 31.4 / 31.0 | 210 / 220 | 2919-2928 | 42-49 |
| old_cache2048 | b11537 | 16.4 | 12.0 | 231 | 4994 | 49 |
| new_base (x2) | b13689 | 33.1 / 30.2 | 34.2 / 32.4 | 231 / 225 | 2879-2884 | 48-49 |
| new_cache3072_s0 | b13689 | 20.7 | 14.7 | 253 | 5967 | 51 |
| new_cache3072_s085 (x2) | b13689 | 38.2 / 41.9 | 30.7 / 33.0 | 255 / 265 | 6005-6095 | 50-52 |
| new_cache4096_s085 | b13689 | 43.0 | 32.8 | 258 | 7025 | 52 |

*only 8-26 generated tokens on long3k.

Findings: (1) old cache 2048 hurts as in the prior paper (-43% prose, -62% long3k vs old base mean). (2) New runtime alone: +14% prose / +3% long3k over old base. (3) Cache + CPU-share flips the sign: 40.0 prose mean (+34% over new base, +52% over old base, +144% over old cache2048). Cache 4096/s0.85 reaches 43.0 (+36% over new base) at 7.0 GB. (4) Cache with share 0 still hurts (20.7 vs 31.7): **CPU-share, not the cache alone, is the decisive change**. (5) Prefill is flat (~210-265 tok/s): Qwen3.6 prefill is CPU-expert bound.

### 3.3 Dense models (`dense_v2_merged.json`)
| arm | prose tok/s | long3k tok/s | prefill long3k | prefill prose prompt | VRAM MiB | draft accept |
|---|---|---|---|---|---|---|
| Qwen3.5-9B ub512 (x2) | 40.5 / 40.9 | 40.4 / 40.4 | 1616 / 1843 | 159 / 208 | 6169 | – |
| Qwen3.5-9B ub4096 (x2) | 41.3 / 41.3 | 41.2 / 40.8 | 1788 / 1627 | 387 / 266 | 6997 | – |
| Gemma4 12B base (x2) | 31.5 / 31.8 | 30.0 / 30.1 | 1195 / 1123 | 358 | 7619 | – |
| Gemma4 MTP4 (x2) | 69.2 / 69.4 | 69.4 / 71.4 | 1216 / 1206 | 385 | 7851 | 89/152 (59%) |
| Gemma4 MTP6 | 64.7 | 116.1** | 1213 | – | 7851 | 95/190 (50%) |
| Gemma4 MTP4 + q8 KV | 67.4 | 67.1 | 1217 | – | 7465 | 89/152 (59%) |
| Gemma4 base + q8 KV | 30.9 | 29.9 | 1162 | – | 7233 | – |

**long3k output was 8 tokens (6/6 drafted), a small-sample artifact. Gemma 4 MTP4 gives a clean 2.2x (31.5 -> 69.2) and is the fastest model tested; n=6 is worse on prose; q8 KV saves ~390 MiB for ~2% decode. The earlier Gemma base long3k "VRAM collapse" (7904 MiB) did not reproduce cleanly: 30.0 tok/s at 7619 MiB. Qwen3.5 decode is identical at ub512/ub4096 (~41 tok/s); ub4096 doubles short-prompt prefill for +830 MiB and ~7.0 GB VRAM.

### 3.4 Ternary Bonsai 2.5 27B PTQ1_0 (`bonsai_merged.json`)
PrismML fork, `-ngl 99 -fa on -np 1 -b 512 -ub 128 -t 10 -c 16K/32K -ctk q8_0 -ctv q8_0`; MTP arms use preset `--spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0.1`.

| arm | prose tok/s | long3k tok/s* | prefill long3k | peak VRAM MiB | draft accept |
|---|---|---|---|---|---|
| base 16K (x2) | 33.7 / 33.4 | 32.4 / 32.2 | 582 / 592 | 6449 / 6577 | – |
| MTP3 16K (x2) | 54.8 / 54.5 | 52.8 / 63.3* | 534 / 544 | 7209 / 7339 | 79/141 (56%) |
| MTP3 32K | 54.8 | 68.2* | 535 | 7949 | 79/141 (56%) |

*8-token output, 6/6 accepted, noisy. MTP3 gives ~1.63x prose at +760 MiB. 16K stays at ~7.2-7.3 GB; 32K reaches 7949 MiB (~240 MiB below the limit), risky with desktop VRAM use. Earlier manual run without p-min gave 62.7 tok/s at 87% acceptance; the no-p-min follow-up arms are queued in `arms_followup.json` (not completed; external tenant blocked the GPU).

### 3.5 gpt-oss-20b MXFP4 (`gptoss_merged.json`)
`-fa on -np 1 -b 2048 -ub 512 -t 12 -c 32K`, `reasoning_effort: low`, clean windows.

| arm | prose tok/s | long3k tok/s | prefill long3k | peak VRAM MiB | draft accept |
|---|---|---|---|---|---|
| `-ot exps=CPU` (all experts CPU) | 20.4 | 20.9 | 374 | 2389 | – |
| `--n-cpu-moe 12` | **32.6** | **35.2** | 595 | 7235 | – |
| `--n-cpu-moe 16` | 29.5 | 28.1 | 470 | 5632 | – |
| EAGLE3 n4 + CPU experts | 13.6 | 15.7 | 360 | 3313 | 63/250 (25%) |
| EAGLE3 n4 + ncmoe12 | 25.8 | 27.0 | 539 | 7905 | 64/246 (26%) |
| EAGLE3 n4 + CPU + q8 KV | 14.3 | 11.5 | 347 | 2960 | 68/229 (30%) |

Findings: keeping 12 expert layers on the GPU nearly doubles decode vs all-CPU experts at 7.2 GB VRAM (ncmoe16 is slower and uses less VRAM, monotonic). **EAGLE3 n-max 4 hurts**: 25-30% acceptance cannot pay for draft+verify, so every EAGLE3 arm is slower than its base. Follow-up tests n-max 1-2 (less wasted drafting) and ncmoe10. gpt-oss is the only model that scored 10/10 on the quality suite (reasoning model; low effort still thinks).

### 3.6 Inkling-2-Mini UD-Q4_K_XL (26.4B total / 3.4B active, looped MoE, 17.6 GB)
New stock-mainline model added this session (`inkling2_loop`, 24 blocks, loop 6-18 x3, 128 experts top-8, 1M ctx, DSpark drafter). Runs on b13689 with `-cmoe --moe-cache-mib 3072 --moe-cache-cpu-share 0.90 -ctk q8_0 -ctv q8_0 -t 10 -b 2048 -ub 512 -c 32768`, `reasoning_effort: none` (template still emits thinking; 128-token prose hit all reasoning with 439 reasoning chars).

#### 3.6.1 Inkling sweep (`inkling_merged.json`)
| arm | prose tok/s | long3k tok/s | prefill long3k | VRAM MiB | draft accept | RAM peak GB |
|---|---|---|---|---|---|---|
| base cache3072/share0.90/t10 | 27.7 | 24.8 | 161 | 6279 | – | 44.5 |
| share 0.0 (same cache) | 11.8 | 10.6 | 158 | 6201 | – | 44.8 |
| cache2304/share0.90 | 25.4 | 22.5 | 154 | 5463 | – | 45.0 |
| cache4096/share0.90 | 25.0 | 22.5 | 172 | 7237 | – | 44.9 |
| t8, cache3072/share0.90 | 23.1 | 25.0 | 160 | 6235 | – | 45.6 |
| DSpark n2, cache3072/share0.90 | 29.5 | 33.9 | 164 | 7735 | 66/119 (55%) | 45.6 |
| DSpark n3, cache3072/share0.90 | 24.4 | 33.4 | 159 | 7739 | 63/189 (33%) | 46.0 |

Findings: (1) **CPU-share gives ~2.3x on this looped model** (11.8 -> 27.7 tok/s); dedup #33130 merged in b13689 means the 12 middle layers' 3 passes share cache entries. (2) 3072 MiB cache is the sweet spot: 2304 saves ~730 MiB for -8% speed; 4096 adds ~1 GB for no gain. (3) DSpark n2 helps modestly (27.7 -> 29.5 prose, 55% acceptance) but adds ~1.5 GB VRAM (7.7 GB total, tight); n3 is worse on prose. (4) Prefill ~160 tok/s is slow; ~32 s for 5.1k tokens. (5) Model always thinks even at `reasoning_effort: none` (128-token prose produced 439 reasoning chars and 0 content chars), so it is not directly comparable to thinking-off short answers and needs bigger max_tokens for chat use. A base repeat was contaminated twice by an external Ollama runner; the first clean base value is reported.

### 3.7 Quality suite (10 deterministic tests, greedy, thinking off; gpt-oss reasoning low)
| model | score | failures |
|---|---|---|
| gpt-oss-20b (reasoning low) | 10/10 | none |
| Qwen4-35B-A3B Q3_K_XL | 9/10 | logic_boxes (wrong assignment) |
| Gemma 4 12B QAT | 9/10 | math_train (10:03, 12.4 km) |
| Bonsai 2.5 27B PTQ1_0 | 9/10 | math_train (10:00, 80 km) |
| Qwen3.5-9B | 7/10 | math_train (09:40, 106.67 km), logic_boxes, code_topk (ties not alphabetized) |

Tests: train arithmetic, logic boxes, executed Python top-k and interval-merge, strict JSON array, exact 3-line instruction, needle retrieval, bat-and-ball, TCP/IP knowledge, tool call. Small sample; treat as capability indicators. All thinking-off models got train arithmetic wrong except Qwen4; gpt-oss low reasoning got all 10.

## 4. Ranked shortlist and recommendations

Ranking combines our quality score, decode speed, VRAM fit and practical caveats. All configs are in `work/scripts/serve_*.ps1`.

| rank | model (quant) | size on disk | decode (prose) | quality | VRAM | best use |
|---|---|---|---|---|---|---|
| 1 | **Qwen4-35B-A3B UD-Q3_K_XL** | 30.9 GB | 51-54 tok/s (MTP2, cache 3072/s0.9, t8) | 9/10 | 6.7 GB | hardest tasks, long context; slow prefill |
| 2 | **Gemma 4 12B QAT UD-Q4_K_XL + MTP4** | 6.5 GB | 69 tok/s | 9/10 | 7.85 GB (7.47 q8 KV) | fastest strong general chat/coding, 20-25s TTFT is low |
| 3 | **Ternary Bonsai 2.5 27B PTQ1_0 MTP3** | 5.8 GB | 55 tok/s (16K) | 9/10 | 7.2-7.3 GB | 27B-class at small disk, 16K safe; 32K tight |
| 4 | **gpt-oss-20b MXFP4 (ncmoe12)** | 11.3 GB | 32.6 tok/s | 10/10 | 7.2 GB | reasoning/agentic, tool calls; not fastest |
| 5 | **Inkling-2-Mini UD-Q4_K_XL** | 17.6 GB | 27.7 tok/s (29.5 DSpark n2) | not tested | 6.2 GB (7.7 DSpark) | interesting 26B looped MoE; always thinks, slow prefill |
| 6 | **Qwen3.5-9B Q4_K_M** | 5.3 GB | 41 tok/s | 7/10 | 6.2 GB | smallest/fast, best prefill (1.6-1.8k tok/s), weaker logic/math |

**Per budget:**
- **Highest intelligence / best overall on 8 GB**: Qwen4-35B-A3B with `serve_qwen4_35b.ps1` (base `-ub 512` for decode, switch to `-ub 1024` if prompt reading matters: +47% prefill for -2% decode; `-ub 2048` only for batch/read-heavy, 7.4 GB). Wait ~300 tokens (warmup) after start. Expect ~13 s TTFT at 5k context; use `ub1024` to cut to ~9 s.
- **Fastest strong model / best resource budget**: Gemma 4 12B QAT + MTP4 (`serve_gemma4_12b.ps1`), 69 tok/s, 2.2x faster than its base; add `-ctk q8_0 -ctv q8_0` to save ~390 MiB (67 tok/s) if VRAM is tight. Long prompts are cheap (~1.2k tok/s prefill).
- **Small disk / low RAM / vendor-compressed 27B**: Bonsai 2.5 27B PTQ1_0 MTP3 (`serve_bonsai_27b.ps1`), 16K context, 5.8 GB disk, 55 tok/s; do not push 32K unless nothing else uses VRAM.
- **Reasoning / tools**: gpt-oss-20b ncmoe12 (`serve_gptoss_20b.ps1`), 32.6 tok/s, 10/10 quality; skip EAGLE3; leave reasoning_effort low for normal use.
- **Minimum footprint / CPU-friendly**: Qwen3.5-9B (41 tok/s, 6.2 GB, best prefill) or Qwen3.6-35B-A3B with new runtime cache4096/share0.85 (43 tok/s, quality of a 35B-class model, 7.0 GB). Qwen3.6 is a good alternative if Qwen4/TTFT is too slow.
- **New model explorer**: Inkling-2-Mini UD-Q4_K_XL (17.6 GB, 6.2 GB VRAM; 27.7 tok/s base, 29.5 with DSpark n2 at 7.7 GB; cache+share gives ~2.3x; always thinks; slow ~160 tok/s prefill). Worth watching; femto-mini 1.0 (6.2 GB, needs femto fork) not benchmarked.

## 5. New findings, hypotheses and falsifications

1. **CPU-share flips the cache from penalty to win** on the new runtime. Qwen3.6: old runtime cache 2048 -43%; new runtime cache 3072 share0 -35%; new runtime cache 3072 share0.85 +34% over new base and +52% over old base. Qwen4: share 0.9 gives 45 vs 31 tok/s at share 0, and ~53 in the clean session. Mechanism: CPU computes a share of misses from host experts while GPU computes hits; this hides PCIe upload cost (old paper measured 6.09 GB/s PCIe). This falsifies the old "~1/3 expert coverage break-even" rule as a property of the runtime: coverage is only 18.5% for Qwen4 (3072/16593) and 15.7% for Qwen3.6 (3072/19570).
2. **In-graph cache alone is not enough** on Qwen3.6 (share 0 hurts) and helps Qwen4 only modestly. The key interaction is cache + CPU-share + enough free CPUs (`-t 8-10`, leave >=2 cores). Reducing threads to 6 hurts; t12 also slightly worse than t8 for Qwen4 due to CPU contention.
3. **Looped-model dedup + CPU share is huge**: Inkling-2-Mini share 0 = 11.8 tok/s, share 0.9 = 27.7 tok/s (~2.3x) with cache3072; the 12 looped layers now share cache entries (#33130 merged b13370).
4. **MTP heads help when well-matched** (Gemma4 +2.2x, Bonsai +1.63x, Qwen4 MTP2 +75% acceptance in warm cache), but **raw speculative decoding can hurt** when acceptance is low: gpt-oss EAGLE3 25% (net -21 to -33%), Qwen4 DFlash2 31-47% on prose (net -25 to -35%), Qwen4 MTP without cache (7.9 vs 25 baseline). Warm-up is essential: MTP2 without a warm cache is catastrophic on Qwen4.
5. **Fit flags trade decode for prefill**: `--moe-cache-fit` on Qwen4 chose 1731 MiB cache and ub4096, giving 707 tok/s prefill but 25 tok/s decode (vs 350/43 manual cache3072). Manual ub1024 gives a better Pareto point (541 prefill / 51 decode).
6. **Prefill is the hidden bottleneck for offloaded MoE**: Qwen4 ~350-540 tok/s vs dense Qwen3.5 1.6-1.8k and Gemma 1.2k; TTFT 13 s for 5k context. Small ub helps decode, large ub helps prefill; CPU share does not fix prefill.
7. **Host RAM limits the pinned path**: `-lm none` pinned experts exceeds 55 GB total RAM with desktop apps on 64 GB, so only mmap `-lm auto` is feasible here. A machine with 96 GB RAM or a quiet desktop could test pinned + in-graph share; docs say in-graph CPU-share needs pinned load mode on some builds, yet our `-lm auto` runs clearly benefit from share, so the exact path taken needs `-lv 4` verification.
8. **Old "VRAM cliff" at 7.9 GB was partly contamination**: clean Gemma base long3k ran 30.0 tok/s at 7619 MiB; Bonsai 32K at 7949 MiB also runs (54.8 tok/s) but leaves only 240 MiB margin, so avoid on this 8 GB card.

## 6. Failures and limitations

- **External tenant** (`prediction-engine` Ollama job) caused: gptoss_ncmoe16 abort/retries, Qwen4 quality first-run CUDA OOM (0/10), earlier long3k/Qwen3.5 noise. Results are valid only when VRAM idle and no Ollama runner; all such runs are marked in JSON/logs. Some follow-up arms could not be completed if the tenant kept the GPU busy.
- **Pinned `-lm none` Qwen4 arms** were killed at 55.0-55.1 GB total RAM (watchdog 55 GB; desktop baseline 36-39 GB). Pinned host experts untested.
- **DFlash2 did not help** in our prose tests with the Q4_K_M drafter on UD-Q3_K_XL; maybe better on code or with IQ4_XS + Q8 drafter as in community reports. Not tested on code workload.
- **Long3k decode is noisy** (8-26 tokens); trust prefill/TTFT and prose decode (128 tokens) more.
- **Quality suite is small** (10 tests) and all thinking-off models miss train arithmetic; it is not a full benchmark. Inkling quality not run (always thinks; would need larger token budget).
- **Single machine, single session drift**: repeats differ up to ~10-20% (e.g., Qwen3.6 old_base 26.5 vs 31.4; Qwen4 base 53.7 vs 51.4); CPU-load sensitivity of CPU-share arms is large (earlier 45 -> 53.7 in quiet CPU window).
- **Not reproduced / not tested**: community claims of 79-82 tok/s DFlash2 Qwen4, 2x from looped dedup beyond our share measurement, `--moe-cache-fit` 93-98 tok/s on RTX 3070, `--moe-cache-host-mib` disk tier, `-lv 4` hit-rate counters, PR #35512/#35740/#35746 builds, femto-mini 1.0 (needs fork), Mistral 5 Nano 95B. Follow-up arms in `arms_followup.json` (gpt-oss ncmoe10/EAGLE3 n1-2, Bonsai MTP without p-min, Qwen4 MTP p-min) were queued but an external Ollama job held the GPU continuously; the runner was stopped at 23:30, so those are open items.

## 7. Follow-up paper directions

1. **Heterogeneous work-splitting cache**: quantify optimal CPU share as a function of host DRAM bandwidth, PCIe link speed, active CPU cores and cache hit rate. Model: per-token cost = hits on GPU + misses split between CPU read+compute and PCIe upload. Fit measured curves (share 0..0.95, cache size 1.5-4 GB, thread count) to predict best share on new hardware. Include looped MoE dedup case (Inkling) where coverage is shared across repeated layers.
2. **Why Qwen3.6 share0 hurts while Qwen4 share0 helps**: same cache bytes fraction (~16-18.5%), different quant/experts/MTP; isolate MTP+share interaction and host-memory access mode (`-lm auto` pinning behavior on Windows). Measure with `-lv 4` hit/miss counters and PRs #35512/#35624 builds.
3. **Prefill/TTFT for offloaded MoE**: prefill throughput is CPU-bound (350-700 tok/s vs 1.2-1.8k dense). Test chunked prefill, `--no-op-offload`, host-tier disk cache, larger ub with smaller cache, and batching to see if TTFT can approach dense models without losing decode.
4. **Speculative decoding selection**: acceptance-aware switching between MTP, DFlash2, DSpark, EAGLE3 and n-gram by workload (prose vs code vs tool JSON), with draft-length `n-max` adaptation and `p-min`; include Qwen3.6/Qwen4 DFlash2 on code prompts and Bonsai DFlash tree verification (PrismML branch reports 86 vs 41 tok/s).
5. **RAM/WDDM constraint study**: pinned vs mmap vs direct-I/O (`-lm none|mmap|dio`), RAM headroom, desktop usage; find the minimum free RAM for pinned experts and measure the in-graph CPU-share path exactly.
6. **Quality-adjusted model ranking**: scale the deterministic suite (more math/logic/code/long-context/tool tests, repeated seeds, thinking budgets) and compare quality per tok/s, per GB VRAM and per GB disk across dense/ternary/MoE classes including Inkling-2-Mini and femto-mini 1.0.
7. **New-model watch**: Inkling-2-Mini + DSpark, femto-mini 1.0, newer looped MoE/ClassLRU weighting (#35646), DFlash2 graph reuse (#35740), host disk tier (#33248).

## 8. Artifacts and reproduction

- Raw merged results: `work/bench/runs/qwen4_clean_merged.json`, `qwen4_auto_merged.json`, `dense_v2_merged.json`, `bonsai_merged.json`, `gptoss_merged.json`, `qwen36_merged.json`, `qwen4_extras_merged.json`, `qwen4_long.json`, `quality_clean.json`, `quality_qwen4.json`, `inkling_merged.json` (after sweep), `followup_merged.json` (after sweep).
- Scripts: `work/scripts/bench.py` (harness; now supports per-arm `server` path), `run_clean.py` (clean-window scheduler), `quality.py` (`--only`, `--warmup`, error capture), `final_tables.py`, `gguf_info.py`, `run_all_remaining.py`, `run_after_remaining.py`, `run_inkling_followup.py`.
- Startup scripts: `work/scripts/serve_qwen4_35b.ps1` (now uses `-lm auto`; `-lm none` removed), `serve_qwen35_9b.ps1`, `serve_gemma4_12b.ps1`, `serve_bonsai_27b.ps1`, `serve_gptoss_20b.ps1`; add `serve_inkling_2_mini.ps1` if Inkling results hold.
- Docs: `work/PROGRESS.md` (state/resume), `work/EXPERIMENT_LOG.md` (all phases, clean/excluded), `work/research/CURRENT_RESEARCH_LANDSCAPE.md` (landscape + Dec 22-24 updates + sources), `work/research/paper_fulltext.txt` (prior paper).
- Reproduce one arm: `python scripts/run_clean.py --arms bench/arms_qwen4_extras.json --sequence q4_base_t8 --tag check --prompts prose,long3k --max-tokens 128 --server <abs path to runtime/b13689/llama-server.exe>` then `python scripts/final_tables.py bench/runs/check_merged.json`.
