# RESEARCH_HANDOFF.md — Local LLM Inference on an 8 GB Consumer Laptop

**Complete research record for academic-writing handoff**
Project: local LLM inference on consumer hardware (MoE expert caching, compressed-resident
inference, and 8 GB laptop model/runtime optimization)
Author of the work: Abhay Jithendra (AbhayXplor)
Repository: https://github.com/AbhayXplor/moe-expert-cache-study
Original October 2026 paper: *"When Does Expert-Weight Caching Help? A Controlled Study of the
Mixture-of-Experts Weight Cache in llama.cpp on Consumer Hardware"* (17 Oct 2026; full text at
`research/paper_fulltext.txt` and PDF copy in repository root)
V1 (December 2026) directories: `december-v1/` (reports, scripts, raw JSON, logs, configs)
Document written: 2026-12-25, after Phase III of V1 and final verification/cleanup.

---

## 0. How to use this document

This is the primary source for an AI or human preparing an academic paper. It describes the
entire project: the original October 2026 research (three tracks: compressed-resident weight
inference, the MoE expert-weight cache paper, and deployment/hardware-isolation research) and
the December 2026 V1 continuation (three phases: Phase I baseline continuation, Phase II
exploratory R&D, Phase III final experiments and consolidation).

Rules used in this document:

- Numbers tagged **measured** come from raw artifacts on the study machine. All reports, tables
  and this handoff were written from those JSON artifacts; a compact re-check tool is
  `december-v1/scripts/audit_numbers.py` (run `python scripts/audit_numbers.py` from the
  December working directory, or pass specific JSON paths). It was used during handoff
  preparation to re-verify Strata engine/flag tables, Gemma/Qwen Unsloth tables, Phase I
  sweeps and Phase II tables against raw JSON.
- External claims (papers, repositories, community reports) are labelled **external claim** or
  **as reported** and are not results of this project unless reproduced.
- **Hypothesis** and **inferred** are used where a mechanism was not profiled directly.
- Section 12 lists the final V1 configurations and startup scripts that were executed and
  verified with live inference requests on 2026-12-25.
- Section 13 maps every artifact family to the experiment it supports, so paper claims can be
  traced to raw JSON and logs.
- Known corrections and errata are kept in the text and summarized in Section 16.

---

## 1. Executive summary

### 1.1 The question

How can a single consumer laptop with an 8 GB NVIDIA RTX 4060 Laptop GPU, 64 GB DDR5 RAM and an
Intel i7-13620H CPU run the most capable open-weight LLMs at usable interactive speed, with
small model size and acceptable resource use? The framing that emerged in October 2026 is
"fitting is not the problem; fitting + fast + quality at once is the problem." A 100B model can
"fit" in 8 GB at 1 tok/s; the research target is useful speed with intact capability.

### 1.2 Original October 2026 results (recap)

1. **MoE expert-weight cache (`--moe-cache-mib`, llama.cpp b11537) is a threshold phenomenon.**
   On the full Qwen3.6-35B-A3B (256 experts, top-8, 19.57 GB experts), a 2 GiB pool (11.0%
   coverage) cut decode by **−64%** (22.16 → 8.00 tok/s) and a 4 GiB pool by −46%. On the
   router-pruned REAP-48-v2 variant (133 experts, 7.55 GB experts), 3–5 GiB pools gave
   **+104% to +216%** (12.56 → 39.65 tok/s at 5 GiB). The adaptive pool beat static layer
   placement by ~17% at 688 MiB less VRAM. Enabling the cache changes temperature-0 outputs.
   The October paper tracked three phases and five models; the Phase-I coverage-only rule
   ("enable only at ≥ ~1/3 coverage") was **falsified** in the paper's Phase II by granite-1B,
   which lost 88% at 36.7% coverage while REAP-48 gained 104% at 42.7%. The replacement is a
   two-term ratio r = T_x / T_base (miss upload cost / baseline token cost), with better-fitting
   form B break-even c* = (r−1)/r; it predicts the level on five models but has a rank
   inversion (granite-3B vs OLMoE), so it is a calibrated band, not a law. Small pools lose
   catastrophically everywhere (−63% to −94%); full residency wins large (+78% to +208%).
   Cached mid-range arms reproduced 1.01–1.06× within a session but up to 6.4× across sessions.
   Link re-measurement: the link down-trains at idle; peak copy 6.09 GB/s (not 2.80), 0.48 GB/s
   under dense-matmul contention (12.6× penalty).
2. **35B MoE on 8 GB at usable speed.** Qwen3.6-35B-A3B UD-Q4_K_M decoded at ~22–34.6 tok/s
   with experts in RAM and 3.2 GB VRAM. Prompt batch size `-ub 4096` raised long-prompt prefill
   from 211 to ~590 tok/s (2.8×, byte-identical); MTP head added +18–20% decode with 73–75%
   acceptance; n-gram speculation lost on prose (13.5–14.4 vs 26.5 tok/s) and won only on
   repetitive text (+13–19%).
3. **Compressed-resident inference track.** Built and measured DFloat11 on Qwen3-1.7B: 1.36×
   smaller, bit-exact (28/28 blocks, 64/64 tokens), but 2.32× slower GPU time (66.68 vs
   28.72 ms/token) because it writes a bf16 scratch and reads it back (2.20× bytes per token).
   Entropy probe: bf16 lossless headroom is only 0.9% (10.66 vs 10.57 bits/weight); after
   uniform int4 quantization the codes have 21.9% entropy headroom (3.124 bits of 4). A fused
   4-bit decode-in-GEMV Triton kernel on whole-token work (196 kernels in one CUDA graph, 2.82 GB
   weights) ran 5.91 ms/token vs bf16 13.32, unfused 15.99, traffic floor 3.15 — fusion flipped
   the sign (2.25× faster than bf16, 2.71× faster than unfused). Fusion only wins at whole-token
   pipeline level; a single kernel measured worse. The open question left by October: does a
   fixed-length codec keep enough of the 21.9% redundancy to be fused?
4. **Practical / hardware findings.** Ollama policy picked 76% GPU at 32K (23.43 tok/s);
   forcing all layers gave 40.63 tok/s (+74%). The hybrid Qwen3.5-9B KV costs only 32 KiB/token
   (64K at 100% GPU, 40.35 tok/s, 7878 MiB peak). WDDM "Sysmem Fallback" and stale free-VRAM
   readings cause silent 5 vs 40 tok/s collapses. December V1 also encountered external GPU/CPU
   tenants (`prediction-engine` Ollama jobs) and built clean-window gating.

### 1.3 December 2026 V1 results (new, three phases)

The December work continued the same study with newer models/runtimes (Dec 2026) and produced
the V1 final configurations:

- **Strata engine + ISTA Qwen4 IQ3_XXS + DFlash2 = fastest Qwen-family engine on this laptop.**
  Strata q4-lite 0.1.94 (`strata.exe`, packed trunk 15.05 GB + pack 1.87 GB + Q8 n-gram table
  21.76 GB + DFlash2 selq4 pack 0.21 GB) reached **79–103 tok/s prose, 70–96 tok/s code**,
  **long3k prefill 1706–1910 tok/s**, **long8k prefill 2266–2367 tok/s**, **TTFT 4.8k 2.54–2.64 s**,
  **~6.5 GB VRAM, ~42.7 GB RAM**, quality **9/10** (fails only `logic_boxes`). This is ~1.5–1.9×
  prose decode, ~4.2–4.6× prefill, ~4.5× lower TTFT than the October-runtime Qwen4 llama.cpp
  baseline (53.7 prose, 377–434 prefill, 12.94 s TTFT) at the same 9/10 quality and lower VRAM.
  Engine 0.1.94 vs 0.1.93 (ABBA) showed no clear difference on this 8 GB path; all optional
  flags tested were neutral or negative (details in Section 8).
- **llama.cpp v1.2 changes the cache cost model: CPU-share flips the cache from penalty to win.**
  On Qwen3.6-35B-A3B with b13689, cache 3072 MiB + `--moe-cache-cpu-share 0.85` gave 38–42 tok/s
  (+34% over the new-runtime baseline, +52% over the old runtime), while the same cache without
  share still lost (20.7 vs 31.7). The old one-third coverage rule is falsified as a property of
  the runtime: Qwen4 wins with 18.5% coverage (3072 MiB of 16.59 GB experts), Qwen3.6 with
  15.7%, and Inkling-2-Mini's looped-model share gain is ~2.3×. Phase I Qwen4 UD-Q3_K_XL with
  cache 3072, share 0.90, MTP2, t8, ub512 reached 51–54 tok/s prose, 6.67 GB VRAM, 9/10.
- **Llama.cpp Unsloth fork b13656 is a major prefill win.** On Gemma 4 26B-A4B QAT UD-Q4_K_XL
  + MTP4, the Unsloth build reached **78 prose / 84 code tok/s**, long3k prefill
  **1072–1077 tok/s (+122% vs mainline 483–485)**, VRAM **6.27–6.40 GB (−1.1 GB)**, quality
  **9/10** (fails only `math_train`). Mainline b13689 best was cache 5376 at 77.2/79.1 tok/s,
  501.6 prefill, 7891–7901 MiB (tight); mainline `-ub 1024` raised prefill to 767 (+58%). On
  Qwen4 UD-Q3_K_XL matched runs, Unsloth long3k prefill was **809.7 vs 380.0/382.5 (2.13×)**;
  decode similar; VRAM 6471–6793 vs 6651–6665. Logs show layer-major prompt batching
  (`MoE cache: n_batch = 4096 for layer-major prompts`) and KV layer sharing (layers 0–3 share
  with 28–29). Gemma cache sizing was confirmed: cache 0 → 23.5 prose, 2.65 GB VRAM, prefill
  347; cache 3072 → 72.5 prose, 5.76 GB, prefill 1030; cache 4864 → 78.0 prose, 6.27 GB,
  prefill 1072; requests above 4864 MiB gave no extra VRAM or speed (effective ceiling ~4864).
- **Final quality**: both final configurations were re-run on the final engine/build/config and
  scored **9/10** (Strata 0.1.94 p8192 fails only `logic_boxes`, load 21.67 s; Gemma 26B Unsloth
  cache 4864 fails only `math_train`).
- **Running multiple model classes** (Phase I): Qwen3.5-9B (dense hybrid) 41 tok/s, prefill
  1.6–1.8k; Gemma 4 12B QAT + MTP4 69.2–69.4 tok/s (2.2× over base), q8 KV 67.4 at −390 MiB;
  Bonsai 2.5 27B ternary PTQ1_0 + MTP3 54.5–54.8 tok/s at 7.2–7.3 GB (16K), 32K 7.95 GB;
  gpt-oss-20b MXFP4 `--n-cpu-moe 12` 32.6 tok/s, 10/10 quality (EAGLE3 hurt at 25% acceptance);
  Inkling-2-Mini looped MoE 27.7 tok/s (29.5 with DSpark2, 7.7 GB), CPU-share ~2.3× gain.
- **Blocked**: pinned `-lm none` Qwen4 exceeded the 55 GB RAM watchdog; `moe-scalpel` pruning
  and NemoChonk Nano 95B were not run (no compiler/CUDA toolkit; NemoChonk IQ2_XXS 28.14 GB +
  MTP 3.53 GB + desktop ~27 GB ≈ 59–62 GB > 55 GB watchdog, plus 6.7B active on CPU risk).

### 1.4 Final V1 recommendations (short form)

1. **Qwen4 35B A3B optimized (Strata)**: `config_strata_final_p8192.json` (ISTA IQ3_XXS/Q8 n-gram/
   DFlash2; long prompts) or `config_strata_final_p4096.json` (short decode; default prefill
   4096). Server: `serve_final_strata.ps1`. ~79–103 prose / ~70–96 code tok/s, 1.7–1.9k prefill,
   2.6 s TTFT, 6.5 GB VRAM, 42.7 GB RAM, 9/10.
2. **Qwen4 35B A3B llama.cpp fallback**: Unsloth b13656 build + Qwen4 UD-Q3_K_XL, cache 3072,
   share 0.90, MTP n2, t8, ub512, q8 KV, `-ot exps=CPU,per_layer_token_embd=CPU`; script
   `serve_final_qwen4_llamacpp.ps1`. ~45–58 prose, 810 long3k prefill, 6.5–6.8 GB VRAM.
3. **Gemma 4 26B A4B optimized (Unsloth)**: script `serve_final_gemma26.ps1`, cache 4864, share
   0.90, MTP4, t8, ub512, q8 KV, 16K ctx, thinking off. 78–84 tok/s, ~1073 prefill, 6.27–6.40 GB
   VRAM, 9/10.

---

## 2. Original research objectives, hypotheses and questions

### 2.1 October 2026 objectives

- **Main question**: run a bigger model than the 8 GB card allows without losing speed and
  without losing quality.
- **Track A (compressed-resident weights)**: can lossless/lossy compressed weights stay in VRAM
  and run at useful speed? Hypotheses around DFloat11/entropy coding, fusion, post-quantization
  redundancy, factorized/shared weights (research-agent literature rounds).
- **Track B (MoE expert-weight cache)**: measure llama.cpp `--moe-cache-mib` on consumer
  hardware; explain when it helps/hurts; test the coverage predictor; compare with static layer
  placement; quantify output exactness.
- **Track C (deployment/hardware isolation)**: derive and verify a 12–16B zero-RAM-fallback
  plan on 8 GB (Gemma 4 12B QAT + MTP + hybrid attention), audit engines/quantization/KV
  techniques, and document Windows WDDM pitfalls.
- Specific hypotheses in Track B paper: C1 negative on full 35B; C2 positive on pruned REAP-48;
  C3 coverage predicts sign (~1/3 rule); C4 link mechanism; C5 adaptive pool beats static
  placement. The paper itself treats C3 as falsified by its Phase II and replaces it with C3'
  (ratio r) supported at level, not rank.

### 2.2 December V1 objectives (user-set continuation)

- Continue researching models/runtimes/techniques; test high-impact combinations with rigor;
  document positive and negative results; consolidate all phases; finalize best configs and
  preserve code/artifacts/reproduction instructions.
- **Phase I**: replicate October findings on new Dec 2026 runtime/models (new llama.cpp b13689,
  Qwen4, Gemma 4 12B QAT, Qwen3.6, Bonsai 2.5, gpt-oss-20b, Inkling-2-Mini, Qwen3.5-9B), build
  10-task quality suite, test CPU-share, hybrid cache, MTP/DFlash2/EAGLE3/DSpark, ubatch,
  threads, long-context TTFT.
- **Phase II** (H1–H9): Strata engine on Qwen4 IQ3_XXS/DFlash2; llama.cpp share/hybrid tuning;
  prefill ubatch; Unsloth fork; Gemma 4 26B-A4B frontier; ISTA vs Unsloth quant; router
  skew/pruning (blocked); MTP draft-length tuning; secondary PR/technique leads.
- **Phase III** (P3-H1–H6): Strata 0.1.94 vs 0.1.93; optional Strata flags; Gemma 26B frontier +
  Unsloth matched; Unsloth prefill confirmed on Qwen4; NemoChonk 95B feasibility; consolidate V1.

---

## 3. Hardware, software and constraints (study machine)

| Item | Value |
|---|---|
| Laptop CPU | Intel Core i7-13620H, 6 P-cores + 4 E-cores, 16 threads, AVX2 (no AVX-512) |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB VRAM, sm_89, 24 SMs, 33.6 MB L2, ~68.5 W cap |
| GPU driver | 566.14, CUDA 12.7 capable, WDDM (Windows 11); no throttle flags active in October |
| System RAM | 2 × 32 GB DDR5-4800; 68.4 GB total shown in some tools, 63.71 GiB usable; desktop baseline ~25–28 GiB used (December ~27.2 GB used / 41.2 GB available at 11:45 on Dec 25) |
| Disk | NVMe; ~420 GB free in October; V1 `work/` held ~161 GB models + ~14 GB runtimes before cleanup |
| OS/toolchain | Windows 11, no Developer Mode (no symlinks), no C/C++ compiler, no CUDA toolkit (`nvcc` absent), no MSVC `cl.exe`, WSL present but bare |
| Measured VRAM bandwidth | ~240 GB/s read, ~250 GB/s write (spec 256 GB/s); L2 32 MiB |
| Measured RAM bandwidth | ~21–40 GB/s effective; 41.7 GB/s fitted from partial-offload run |
| PCIe (October paper final) | Idle Gen1 x4 @ 210 MHz/2.2 W; under load Gen4 x4 @ 1695 MHz/69.5 W; chip max Gen4 x8; peak host→device copy 6.09 GB/s light, 0.48 GB/s heavy (12.6× contention penalty); single expert upload 5.2–5.7 GB/s; pinned vs pageable +1.2% (within noise). Earlier phase-I single-shot 2.80 GB/s was an idle-trained reading. |
| Session drift | ±10–20% between sessions on identical configs; December: CPU-load sensitive decode (same Strata config 45–103 tok/s across hours) |

Constraints and rules:

- **Clean-window rule** for reported runs: `nvidia-smi` idle VRAM ≤ 250 MiB and no external
  Ollama runner; `run_clean.py` waits/retries. Never kill external `prediction-engine`
  processes (unrelated project on the laptop; also uses Ollama/Gemma 4 12B benchmarks).
- **RAM watchdog**: `bench.py` kills server above 55 GB total RAM (October harness used 52 GiB
  of 63.7); `bench_strata.py`/`quality_strata.py` enforce 55 GB ceiling and record
  `watchdog_peak_ram_gb`/`watchdog_tripped`.
- **Preserve earlier artifacts**: Phase I JSON untouched when Phase II/III ran; tags
  `phase2_*`, `p3_*`; old `work/` and repo October material preserved.
- **No compiler/CUDA toolkit**: only prebuilt binaries inside `work/` and Python-level changes;
  blocked custom llama.cpp builds, pruning tools, kernel ports beyond Python/Triton (Triton was
  available in the October compressed-resident track).
- **Battery/GPU load**: run long jobs sequentially, one server at a time; clean GPU after each.
- **Contamination history**: external Ollama workloads (`mg_matrix.py`, `mg_bench_all.py` in
  `prediction-engine`) loaded 2.5–7.6 GB VRAM and CPU, causing 2–10× slowdowns, aborted runs and
  one apparent Qwen4 quality 0/10 CUDA OOM. Some runs blocked for minutes; a few repeats were
  spoiled by non-Ollama external processes that `run_clean` cannot see (RAM spike, decode 0).

---

## 4. Methodology and instrumentation

### 4.1 Decode/prefill benchmark (`scripts/bench.py`, `scripts/bench_strata.py`)

- Launches a fresh `llama-server.exe` (or Strata engine + OpenAI server) per arm; records
  provenance: server binary/path/sha, model path/size/hash, args, extra_body, env, log path,
  load time, warmup decode rate, GPU idle before, watchdog peak RAM, output hashes per
  generation.
- Each arm sends a **320-token warmup** request when a cache is used (fills MoE cache); reported
  decode is from a subsequent fresh request per prompt.
- Sampling: **temperature 0 (greedy)**, fixed seed, thinking disabled via request extra body
  (`chat_template_kwargs: {"enable_thinking": false}` for Gemma/Qwen; `reasoning_effort: "off"`
  or `low`/`none` for reasoning models; Qwen4 `reasoning_effort: "off"`), `-np 1`.
- Prompts (defined in `scripts/bench.py` `PROMPTS`):
  - `prose` (71 prompt tokens, 128 generated in reported runs): "Explain why reading weights
    from system RAM is roughly 80 times more expensive per byte than reading them from GPU
    memory, and what that implies for choosing where a mixture-of-experts model's weights
    should live. Be concrete and thorough."
  - `code` (76 prompt tokens, 128 generated): "Write a Python function that takes a list of
    (timestamp, latency_ms) samples and returns the p50, p95, p99 and a rolling 60-second
    average. Include type hints and a docstring. Then explain any correctness trap."
  - `long3k` (4,838 prompt tokens; 15 generated in Phase II/III, up to 64 in some Phase I runs):
    "Context material:\n" + sentence repeated 300 times + "\n\nIn one sentence, state what
    dominates the cost." (the sentence is about reading expert weights from system memory and
    transfer cost dominating design). The answer is a short one-sentence response, so decode
    after long3k is a small-sample measurement (8–26 tokens); prefill/TTFT are solid.
  - `long8k` (12,838 prompt tokens; 15 generated): same with sentence repeated 800 times.
  - Also defined in bench.py but used mainly in early sweeps: `reason` (train arithmetic),
    `repeat` (JSON array of 25 objects).
- Metrics extracted from server timings: `predicted_per_second` (decode), `prompt_per_second`
  (prefill), `draft_n/draft_n_accepted`, `peak_vram_mib`, `peak_ram_gb`, CPU busy %,
  GPU util/temp/power, `content_chars`/`reasoning_chars`/`out_hash`. TTFT is measured by
  `--ttft` streaming `long3k` (records `ttft_s`, `chunks`, `wall_s`).
- Strata harness `bench_strata.py` runs OpenAI `/v1/chat/completions` against
  `serve/server.py --engine strata --config <json>`, starts the engine subprocess, enforces
  clean GPU and RAM ceiling, records same metrics, writes one JSON (not `_merged`; e.g.
  `p3_strata_flags2.json`), plus `logs/<tag>_<arm>_<timestamp>.strata.log`.
- `run_clean.py` wraps `bench.py`: waits for clean GPU window (VRAM <= 250 MiB, no
  Ollama runners), retries contaminated attempts (up to `--retries`), merges arm JSONs into
  `bench/runs/<tag>_merged.json`. Per-arm `server` path is supported (e.g. Unsloth arms).
- `final_tables.py` prints Markdown summary tables; `audit_numbers.py` (added for handoff)
  prints compact per-run summaries and checks/reuses raw fields.

### 4.2 Quality suite (`scripts/quality.py`, `scripts/quality_strata.py`)

10 deterministic tests, greedy decode, thinking off (gpt-oss `reasoning_effort: low` since
reasoning model; still produces answers), max tokens 60–500:

| # | Test | Task | Pass check |
|---|---|---|---|
| 1 | `math_train` | Train A leaves 09:00 at 80 km/h; train B 200 km away leaves 09:15 at 100 km/h toward A. Time and distance from A in one short sentence. | content contains `10:15` or `10.15` and `100` |
| 2 | `logic_boxes` | Three boxes labeled Apples/Oranges/Mixed; all labels wrong; draw apple from "Mixed"; state contents of each. | regex: "Apples box: oranges" and "Mixed box: apples" |
| 3 | `code_topk` | Write Python only `top_k_frequent(words, k)` sorted frequency desc, alphabetical ties. | executes generated code against 3 assertions (`['a','b']`, `['x','y']`, `['c','d']`) |
| 4 | `code_intervals` | Write Python only `merge_intervals(intervals)` merging touching intervals. | executes generated code against 3 assertions |
| 5 | `json_format` | Return only valid JSON array of 8 objects with keys id/name/status/score; status in ok/warn/fail; score 0..100. | parses JSON, checks shape/types/values |
| 6 | `instruction_exact` | Reply exactly three lines: ALPHA / BETA / GAMMA. | stripped content equals exact string |
| 7 | `needle` | Long filler document (~80+80 sentence repeats) with secret code `BLUE-FALCON-47`; ask code only. | contains `BLUE-FALCON-47` |
| 8 | `bat_ball` | Bat+ball $1.10; bat costs $1.00 more; ball cost in cents. | regex `0?.?05` or `5` and not `10` |
| 9 | `tcp_ip` | Name four TCP/IP layers and one protocol each. | contains application/transport/internet/network and tcp or http |
| 10 | `tool_call` | "What is the weather in Paris right now? Use the get_weather tool." with tool schema. | tool call name get_weather, city starts with paris |

Quality JSONs store per-test pass, content, timings; scores are pass count/10. It is a small
capability indicator, not a standardized benchmark. The first Qwen4 quality run scored 0/10
because an external GPU tenant caused a CUDA OOM (empty outputs); clean rerun scored 9/10.

### 4.3 Statistical and control rules

- A claimed win needs repeatability across runs or a large, clear effect outside same-window
  spread; key comparisons used ABBA / A-B-A-B / bracketed baseline repeats (e.g. Strata engine
  0.1.94 vs 0.1.93 in ABBA; flags2 baseline at start and end; Phase II paired2 A-B-A-B).
- Same-arm repeats quantify variance (e.g. Phase III base runs 89.1/90.3 prose; flags2 base
  98.6/91.2; engine 0.1.93 94.0/81.2, 0.1.94 85.8/100.3). Decode varies with CPU load; prefill
  and TTFT are more stable.
- Cross-session absolute numbers are ±10–20% (October paper: even larger for cached mid-range
  arms, up to 6.4×). December boundary: same Strata config measured 45–103 tok/s in different
  hours; Phase I vs Phase II Qwen4 llama.cpp decode varied similarly (53.7 vs 36.9–48). Do not
  compare absolute decode across sessions without control.
- Contaminated arms are kept in JSON/logs for transparency and excluded from conclusions:
  e.g. `phase2_h3_ubatch_merged.json` arm `q4_ref[1]` (late baseline repeat, prose 0.0, prefill
  0.2, RAM 51 GB); Phase I `qwen4_clean` repeat under CPU load (8.6 vs 25.3); Qwen4 first
  quality 0/10; Inkling base repeat aborted by external Ollama twice; `qwen4_auto` s095
  contaminated (RAM 55.1 GB + external runner).

---

## 5. October 2026 research foundation (before December V1)

This section summarizes the original project from the repository's October materials:
`experiments/EXPECT_CACHE_AND_REAP.md`, `experiments/MOE_35B_RESULT.md`,
`experiments/FINDINGS.md`, `experiments/RESULTS.md`, `experiments/PAPER_PACK.md`,
`experiments/REPORT_ollama_and_wastes.md`, `research/litreview_pass1.md`,
`research-agent/REPORT.md`, `research-agent/research/round7_final_dossier.md`, and the paper
full text `work/research/paper_fulltext.txt` (PDF `MoE_Expert_Cache_BreakEven_AcademicPaper_2026-10-17.pdf`).
Everything below is from those artifacts; raw runs are in `experiments/runs/` in the repo.

### 5.1 Track A — lossless/compressed-resident weight inference (October lab notebook)

Hardware/tools: RTX 4060 Laptop 8GB, Qwen3-1.7B bf16 (and official DFloat11 Qwen3-4B),
Python 3.13, torch 2.14.1+cu126, transformers 4.57.6, dfloat11 0.5.0, Triton 3.8.0, cuPy 14.2
for prebuilt PTX; no compiler/CUDA toolkit.

**Bandwidth calibration** (`scripts/bench_bw.py`, `experiments/runs/...`):
- pure read 3.441 GB bf16 14.75 ms = 233 GB/s; pure write 13.75 ms = 250 GB/s; copy 227 GB/s;
  read u8 249 GB/s; expand u8→bf16 (4.227 GB traffic) 177 GB/s; decode-traffic floor 181 GB/s;
  fused read only 1.878 GB 7.55 ms = 249 GB/s.

**E0 baseline Qwen3-1.7B bf16** (`e0_bf16_qwen3_1.7b.json`, `e0b_..._gpuprof.json`):
resident 3.2048 GiB, peak alloc 3.243 GiB, nvidia-smi peak 3471 MiB, load 5.7 s, TTFT 0.812 s,
decode 7.5 wall tok/s, GPU time 28.72 ms/token, top kernel `gemvx` 20.809 ms over 197 launches;
effective read 165 GB/s (66% of achievable).

**E2a DFloat11 Qwen3-1.7B built locally** (`e2a_df11_qwen3_1.7b.json`; compression
`scripts/compress_df11_par.py`, verification `finish_df11.py`):
- 28/28 blocks bit-exact; 3.441 GB bf16 → 2.538 GB DF11 (1.356× overall, 1.472× on projections);
- resident 2.3633 GiB, `bytes_offloaded_to_cpu = 0`: df11 sign_mantissa 1.3125 GiB, bf16 remainder
  (norms/embed/lm_head) 0.5796 GiB, encoded_exponent 0.4364 GiB, gaps 0.0341 GiB, misc ~0.0006;
  peak alloc 2.502 GiB, nvidia-smi peak 2724 MiB (vs 3471 bf16);
- output identity 64/64 greedy tokens, max top-1 logit diff 0.0;
- speed 5.7 wall tok/s vs 7.5; **66.68 ms/token GPU vs 28.72 = 2.32× slower** (README's ~2×
  slower at batch 1 confirmed; prior "neutral-to-faster" claim wrong).
- Mechanism (code reading): forward pre-hook on each layer launches `decode.cu` into one reused
  bf16 scratch (`TensorManager.allocate_bfloat16`), then stock `F.linear`; one decode launch
  per layer (28 for 1.7B, 36 for 4B). Per token bytes: bf16 3.44 GB read vs DF11 1.92 GB streams
  read + 2.82 GB scratch write + 2.82 GB scratch read = 7.55 GB (2.20× bytes) → explains 2.32×.
- Per-kernel: `decode` 49.53 ms (×28) on 1.7B, `gemvx` 13.50 ms (197 launches, 209 GB/s on
  scratch); DF11 read rate during decode 95.6 GB/s. Standalone kernel bench: decode vs traffic
  floor: 1.7B 1.20–1.32 ms (128–141 GB/s) vs floor 0.86–0.92 ms (164–175), entropy excess
  0.23–0.28 ms (~20%); 4B 2.47–2.54 ms vs 1.78–1.85, excess ~19%. Variable-length decode not
  the wall; scratch round-trip is.

**E2b official DFloat11 Qwen3-4B** (`e2b_official_qwen3_4b_df11.json`):
resident 5.332 GiB, peak alloc 5.569 GiB, nvidia-smi 5948 MiB of 8188 (~2.2 GB spare), load
10.7 s, TTFT 0.890 s, decode 5.17 tok/s, GPU 108.93 ms/token (`decode` 74.6 ms over 36);
compressed streams 4.851 GB vs 7.267 GB bf16 (1.498× on those weights). bf16 4B baseline not
run (arithmetic OOM, not measured).

**E3 entropy headroom (bf16)** (`scripts/entropy_probe.py`, 201M weights of 4 layers):
H(exponent byte)=2.6436 bits, DF11 stores 2.663; H(exp|prev)=2.6386 (saves 0.005);
H(sign+mantissa)=7.9728, stored 8.000; H(s|exp)=7.9326 (saves 0.040); joint H=10.5761; best
order-1 static lossless 10.5711; current standing cost 10.6630. zstd-19 stored sign_mantissa at
8.000 bits and exponent at 2.642 bits. Remaining headroom 0.9% (16 MB of 1.88 GB compressed
part). Lossless bf16 tops out at ~1.36× overall / 1.50× projections; further VRAM cut must be
lossy (quantization, sharing/factorization). Roofline prediction fused decode-in-GEMV ~14–18
ms/token vs 28.72 bf16 at 1.36× smaller; not measured at this stage.

**E4a NF4 4-bit reference** (`e4a_nf4_qwen3_1.7b.json`): bitsandbytes NF4 double quant bf16
compute; resident 1.2361 GiB (int4 packed 0.6562 + bf16 remainder 0.5796; 2.59× vs bf16),
nvidia-smi 2474 MiB, GPU 25.65 ms/token (faster than bf16) but wall 4.86 vs 6.49 tok/s (extra
launch overhead: 196 `gemm_4bit_simt` at 73 µs vs 68 µs); quality visibly damaged: only 9/64
greedy tokens match bf16, first divergence token 8, max top-1 logit diff 7.5; repetition loop.
Comparison table bf16/DF11/NF4 in `RESULTS.md`.

**E4b post-quantization entropy** (`scripts/quant_entropy_probe.py`, per-output-channel affine):
uniform int8 8 bits → H=7.1954 (10.1% saving); int6 6 → 5.1804 (13.7%); **int4 4 → 3.1244
(21.9% saving)**; bf16 DF11 10.663 bits; so quantize → entropy-code codes → fuse decode is the
productive stack (2.5× smaller than lossless floor once codes coded at entropy).

**E6 fused decode-in-GEMV Triton kernel** (`scripts/fused_decode_gemv.py`):
4-bit fixed-rate branch-free codec; 28 layers × 7 projections (196 kernels) in one CUDA graph,
2.82 GB distinct weights, `block_n=8, block_k=1024`:
| variant | ms/token | note |
|---|---:|---|
| bf16 cuBLAS | 13.32 | 211.6 GB/s |
| unfused (dequant→bf16 scratch→cuBLAS) | 15.99 | slower than bf16 |
| **fused** (unpack in registers + MAC) | **5.91** | 2.25× bf16, 2.71× unfused; repeated 6.04 |
| floor (read payload only) | 3.15 | 223.9 GB/s |
Correctness worst rel err 2.2e-7 vs fp32 over 14 projections; peak VRAM 3.50 GiB. Tuning:
8.19 (32/128) → 6.63 (16/512) → 5.80 (8/1024) → 5.71 (4/2048) → 7.20 (8/2048); bf16/floor flat.
Per-kernel vs whole-token: one kernel at a time fused 14.3 vs bf16 12.5 (fused looks worse);
196-kernel graph 6.04 vs 13.29 (fused 2.2×) — grid too small in isolation, pipeline hides
latency. `RESULTS.md` documents 3 measurement hazards (L2 residency 486–730 GB/s on 240 GB/s
card; dirty-writeback flush from zeroing eviction; VRAM oversubscription 401 ms/token).
It also records caveats: HF-transformers wall clock is launch-bound (~160 ms CPU enqueue vs
~21 ms GPU work, 1644 launches/step, batching 1→16 barely changes step time), so speed claims
rest on GPU kernel time; in-model vs standalone decode split disagrees ±40% (entropy ~20–30%);
quality only bit-exact logits for 1.7B, no PPL/task metric for 4B.

**October compressed-resident conclusions**: lossless compressed-resident works bit-exact
(DF11 1.36×) but unfused loses 2.32×; fusion flips the sign in a whole-token graph (2.25× vs
bf16); remaining lossless bf16 headroom 0.9%; 21.9% headroom exists after 4-bit quantization;
fixed-rate codec feasibility inside GEMM is the open question. Historical research-agent
rounds (literature/repo audit) are in `research-agent/research/round*.md` and
`research-agent/REPORT.md` — useful for paper related-work but not all claims were reproduced.

### 5.2 Track B — MoE expert-weight cache paper (October, 3 phases, 5 models)

Hardware/toolchain as Section 3. Runtimes: Ollama-derived 0.5.0-dev (commit 6f767fe96, no cache
flag) and official **b11537** (9 Oct 2026, CUDA 12.4) with `--moe-cache-mib`. Protocol:
interleaved A/B/A/B, fresh server/load per arm, 4 prompts × 2 reps, provenance in artifact,
RAM watchdog 52 GiB of 63.7, verify_doc_numbers.py (25/25). Key results:

**Phase I (35B pair)**:
- Full Qwen3.6-35B-A3B-UD-Q4_K_M: 22,123,538,944 B (20.604 GiB); qwen35moe, 40 layers,
  hybrid KV on 10/40 layers; 256 experts top-8, 10,240 slots; expert weights 19,568,525,312 B
  (18.225 GiB, 88.5% of file), 1.822 MiB per (layer, expert), 466.55 MiB per layer,
  **611.5 MB expert bytes/token**; KV 20.0 KiB/token (32K = 0.63 GiB); quant mix Q4_K 12.08 GB,
  Q5_K 6.83, Q8_0 2.03, Q6_K 1.08, F32 0.11 (5.11 bpw).
- Pool sweep: no pool 22.02 (controls 22.16/22.29); 2048 MiB (11.0% coverage) 8.03/7.97 (−64%);
  4096 MiB (21.9%) 11.91 (−46%); VRAM 3187 → 5237 → 7283 MiB. Interleaved A/B/A/B,
  `moe_bench_cache_ab2.json`.
- REAP-48-v2 (router-pruned 133 experts top-8, 40 layers, 5,320 slots; 9,415,930,368 B / 8.769
  GiB; experts 7,551,574,016 B / 7.033 GiB = 80.2%; 1.354 MiB per slot, 180.04 MiB/layer,
  454.2 MB/token; 19.174B params; quant IQ3_S 5.813 GB, Q6_K 1.144, IQ4_XS 1.111, Q4_K 0.914,
  Q5_K 0.311, 3.93 bpw): no pool 12.68/12.44 (mean 12.56), 3072 MiB (42.7%) 25.52/25.82
  (mean 25.67, +104%; earlier 30.44 gives 27.26/+117%), 4096 (56.9%) 32.82/33.62/34.11 mean
  33.52 (+167%), 4608 (64.0%) 36.10/36.68/41.40 mean 38.06 (+203%), 4864 (67.5%)
  36.82/37.62/37.80/38.24 mean 37.62 (+199%), 5120 (71.1%) 39.28/39.40/40.26 mean 39.65 (+216%;
  49.14 outlier excluded). VRAM 2517 → 5593/6615/7129/7383/7639 MiB.
- Static vs adaptive: pool 4096 33.62/32.82 at 6615 MiB vs `--n-cpu-moe 14` 27.45/29.06 at
  7303 MiB (adaptive +17% at 688 MiB less); ncmoe16 26.02/28.77 (6959); ncmoe20 18.18/21.04
  (6275); ncmoe20+cache1024 30.34 (7299) worse than pool alone.
- Prompt batch composition: pool 4096 + ub512 33.62 decode / 470 prefill / 6615 MiB; ub4096
  34.27 / 1235 / 7573 MiB; pool 4608 + ub4096 would need ~8.1 GiB (does not fit).
- Output exactness/quality: cache changes all 3 test outputs at temp 0 fixed seed (GPU vs CPU
  kernel accumulation order); byte-reproducible work needs cache off. REAP-48 fails 3-prompt
  quality screen (misstates A100 "Volta 2", computes p95 as median via
  `statistics.quantiles(x,3)[1]`) while full 35B stays correct. 3 prompts × 1 sample = weak.
- Phase-I proposal C3: coverage ≈ ≥1/3; break-even bracketed 21.9–42.7%; structural corollary
  full 35B would need ~6.5 GB pool + 3.2 GB = ~9.7 GB > 8 GB.

**Phase II (third model granite-1B falsifies C3)**:
- granite-3.0-1b-a400m-instruct Q4_K_M: 821,845,024 B (0.765 GiB), granitemoe 24 layers ×
  32 experts top-8 (768 slots), experts 731,381,760 B (0.681 GiB, 89.0%), 0.908 MiB/slot,
  29.06 MiB/layer, 182.85 MB/token. (granite-4.0-h-350m and h-1b were rejected after header
  check: granitehybrid with expert_count=0, dense/SSM not MoE.)
- Sweep (one prompt 192 tokens): baseline 117.29 and repeat 131.05 (+1%; six cpu-moe arms
  mean 129.20, spread 16.6%); 64 MiB 9.2% cov → 6.75 (−95%); 128 MiB 18.4% → 11.07 (−91%);
  192 MiB 27.5% → 20.42 (−84%); 256 MiB 36.7% → 15.45 (−88%); 384 MiB 55.1% → 11.98 (−91% approx);
  512 MiB 73.4% → 125.32 (−3%); 768 MiB 100% → 229.61 (+78%).
- Falsification: at 36.7–42.7% coverage granite loses 88% while REAP gains 104% (opposite
  signs); coverage alone cannot predict sign. Phase-II replacement: two-term model. T_x = B_exp/L
  (miss upload time; L=6.09 GB/s re-measured); T_base = 1/rate; r = T_x/T_base. Form A
  c*=r/(1+r) (hit saves whole token, miss adds upload); form B c*=(r−1)/r (cache pays once a
  full miss costs more than a token today). Phase II table: granite-1B B=182.9 MB, Tx=30.0 ms,
  T_base=7.7 ms, r=3.88, A=79.5%, B=74.3%, measured break-even 55.1–73.4%; full 35B 611.5 MB,
  100.4 ms, 45.1 ms, r=2.23, A=69.0%, B=55.1%, never (ceiling 21.9%); REAP 454.2 MB, 74.6 ms,
  79.6 ms, r=0.94, A=48.4%, B=<0%, already positive at 42.7%.
- Link re-measurement (`link_bandwidth.json` in paper; phase-II): idle Gen1 x4 (210 MHz, 2.20 W,
  0% util); under load Gen4 x4 (1695 MHz, 69.5 W, 100%); 3 s after load Gen2–3 x4 (210 MHz,
  5.0 W); chip max Gen4 x8. Copy pinned/pageable: light 6.09/6.01 GB/s; heavy dense matmul
  0.48/0.52 GB/s (12.6× penalty). Per-upload: one 35B expert 1.822 MiB 0.345 ms (5.54 GB/s)
  isolated / 0.336 ms pipelined (5.68); one REAP expert 1.354 MiB 0.261/0.262 ms (5.44/5.42);
  one granite expert 0.910 MiB 0.184/0.173 ms (5.18/5.52); all 35B experts one layer 466 MiB
  80.4/80.3 ms (6.08/6.08); all REAP one layer 180 MiB 31.1/31.1 ms (6.06/6.07).
  Pinned +1.2% (within noise); isolated vs pipelined <5%. Phase-I 2.80 GB/s was idle transient;
  implication: limiter is copy path (not link width), and async/pinning work has little headroom.

**Phase III (three small MoEs, settle form, mid-range)**:
- New testbeds (all Q4_K_M): granite-3.0-3b-a800m (granitemoe, 32 layers × 40 experts top-8,
  1280 slots, 2,059,356,000 B, experts 1.703 GiB / 88.8%, 1.362 MiB/slot, 365.69 MB/token) and
  OLMoE-1B-7B-0924 (olmoe, 16 layers × 64 experts top-8, 1024 slots, 4,213,512,672 B, experts
  3.633 GiB / 92.6%, 3.633 MiB/slot, 487.59 MB/token); granite-1B shared. Key header trap:
  granitemoe exposes expert_count then expert_used_count, olmoe opposite; must look up by name.
- OLMoE drift-corrected sweep (4 prompts × 192 tokens, ub512, 4K, ascending/descending):
  none 45.43 (46.64/44.22); 1024 MiB 27.5% 16.74 (−63%); 2048 MiB 55.1% 40.48 (−11%);
  2560 MiB 68.8% 70.50 (+55%); 3072 MiB 82.6% 106.20 (+134%); 3584 MiB 96.3% 124.83 (+175%);
  4096 MiB 100% 139.88 (+208%). Break-even 55.1–68.8%.
- granite-3B sweep: none 56.94; 192 MiB 11.0% 9.86 (−82%); 384 MiB 22.0% 17.98 (−67%);
  512 MiB 29.4% 18.65 (−66%); 768 MiB 44.0% 29.17 (−48%); 1024 MiB 58.7% 54.73 (−3%);
  1280 MiB 73.4% 83.87 (+48%); 1536 MiB 88.1% 109.25 (+91%); 1792 MiB 100% 139.90 († outlier
  ascending 170.37 vs descending 109.43; 2048 MiB 100% 102.72, +81%). Break-even 58.7–73.4%.
- granite-1B drift-corrected: 64 MiB 9.2% 6.75 (−94%); 128 MiB 18.4% 11.07 (−91%); 192 MiB
  27.5% 35.63 (−70%); 256 MiB 36.7% 32.30 (−73%); 320 MiB 45.9% 48.69 (−58%); 384 MiB 55.1%
  60.50 (−50%); 512 MiB 73.4% 125.32 (−2%); 768 MiB 100% 229.61 (+78%). Break-even 73.4–100%.
- Mid-range E9: within-session 4 repeats: 192 MiB 47.56/36.36/36.44/37.35 (1.31×), plus 20.42
  across sessions (2.33×); 256 MiB 38.40/38.74/38.53/38.86 (1.01×), plus 15.45/9.26/46.83
  across (5.06×); 320 MiB 47.58/48.34/50.09/48.75 (1.05×); 384 MiB 66.40/65.33/62.89/66.85
  (1.06×), plus 11.98/76.27/73.78 across (6.37×). Between-session instability re-scoped (not
  thermals; baselines stable ~27% move); cold-start hypothesis plausible/untested.
- Five-model predictor with L=6.09: REAP r=0.94 A=48.4 B=0.0 ≤42.7%; full 35B r=2.23 A=69.0
  B=55.1 never; granite-3B r=3.42 A=77.4 B=70.8 measured 58.7–73.4; OLMoE r=3.64 A=78.4
  B=72.5 measured 55.1–68.8; granite-1B r=3.77 A=79.1 B=73.5 measured 73.4–100%. Form B fits
  level better; rank check inverted: granite-3B r=3.42 break-even mid 66.1%, OLMoE r=3.64
  mid 61.9%, granite-1B r=3.77 mid 86.7% → not monotone; rule is calibrated band, not law.
- Paper's final claim status (Table 24): C1 strengthened (−94% granite-1B, −82 granite-3B,
  −63% OLMoE at 9–28%), C2 +78/+144/+208% at full, C3 falsified, C3' supported level not rank,
  C4 mechanism link under contention, C5 unchanged; N1 resolved form B; N3 resolved between-
  session; N6 largely closed (4 prompts × 2 passes for new models).
- Practical guidance after 3 phases: below r=1 cache wins any coverage; r 1–2 needs more
  coverage than 8 GB usually affords wide-expert model; r 3.4–3.8 measured break-even 55–100%;
  prefer narrow experts; 600+ MB/token cannot reach useful coverage on 8 GB. Implementers:
  expose hit rate; warn/auto-disable below threshold; optimize hit rate not copy path.

**Related work cited in October paper** (references list available in `paper_fulltext.txt`):
Shazeer 2017 MoE; Fedus Switch; Mixtral; GShard; llama.cpp; issue #20757; commit cd9a2bd;
discussion #28248 (memoriaru RFC, +84% on RTX 4090); Vulkan report (+26% RX 9070 XT Gemma 4
26B-A4B, hit 47→67%); offline LFU simulation (kisasexypantera94, 34% coverage → 98.8% hit);
5090 report (JigSawPT; free-VRAM cliff 858 vs 775 MiB, flat routing +2–5%); freenode LRU cache;
MoE cache PR claim 1.72–2.07× on Qwen3.6 8 GB; SSD streaming #27149 (M1 Pro 4.45 tok/s);
Guanaco Metal LRU; PRs #27861/#25294 and closed #21614/#21620/#24524; RapidMoE arXiv
2610.01265; DynaExq arXiv 2511.15015 (prefill 47–97% experts, top-10 hot sets disjoint across
text/math/code); REAP arXiv 2510.13999; FreeToken arXiv 2608.16157; granite-3.0-1b/3b model
cards; OLMoE arXiv 2409.02060. October paper Threats (R1–R3, F1–F9, N1–N8) and experiments
(E1–E9) are in `paper_fulltext.txt` sections 9–10.

### 5.3 Track C — deployment/hardware isolation and research-agent literature (October)

`research-agent/REPORT.md` is a literature + codebase audit for a 12–16B dense model at
≥30 tok/s on 8 GB with zero RAM fallback. Key content (external claims unless measured):
- Gemma 4 12B QAT (`google/gemma-4-12B-it-qat-q4_0-gguf`, tech report arXiv 2607.02770):
  QAT trained with Q4_0 lattice, ~72% memory cut, hybrid attention 5:1 SWA:global (40/48 local
  window 1024; 8 global unified K/V + p-RoPE) → KV ~1.2 GB at 128K; Unsloth UD-Q4_K_XL 6405
  MiB (6.72 GB), smart 4-bit recovery 88.8% top-1 vs BF16-QAT (naive Q4_0 74.1%); MTP drafter
  Q4_0 242 MiB, Q8_0 444 MiB; release notes claim 1.4–2.2× decode, verified later on machine:
  December Phase I measured Gemma 4 12B base 31.5–31.8, MTP4 69.2–69.4 tok/s (2.2×), 59%
  acceptance, 7851 MiB; q8 KV 67.4 at 7465 MiB.
- KV quantization: q8_0 ~−47% vs f16 with ~0% speed cost; q4_0 −72% memory but −11.9% decode
  at 24K, −36.8% at 110K (community DGX Spark benchmark; external).
- WDDM "CUDA – Sysmem Fallback Policy" must be "Prefer No Sysmem Fallback" to avoid silent
  spills; keep iGPU driving display; single-slot (`-np 1`), fixed context.
- Engine audit: llama-server primary; ExLlamaV3/tabbyAPI secondary; Unsloth critical GGUF
  producer; vLLM/SGLang overkill for single 8 GB GPU; TensorRT-LLM friction; TurboQuant fork
  experimental; ik_llama watchlist.
- Literature: GPTQ, AWQ, OmniQuant, QuaRot/SpinQuant, BitNet b1.58, Unsloth Dynamic v3,
  StreamingLLM, H2O, SnapKV, PyramidKV, ChunkKV, KIVI, QServe/QoQ, TurboQuant, TriAxialKV,
  UltraQuant, mixed-precision KV, speculative decoding, EAGLE/EAGLE-3, native MTP, roofline
  studies, Silicon Showdown arXiv 2605.00519.
- `research-agent/research/round7_final_dossier.md` audits compressed-resident repos:
  DFloat11 (Huffman exponent bytes, resident, unfused decompress-store-compute; verdict best
  R1 codebase for experiments); FLUTE (fused LUT-GEMM; phase-2 base); SqueezeLLM (historical
  fused LUT-GEMV blueprint, dormant); BitStack (SVD blocks with MB budget and Triton fused
  kernels, 12+ checkpoints); EOQ (rANS rANS on disk; direct path TODO); NeuZip (dynamic
  per-module compression); ECQ (measurement code only); production quant stack llm-compressor →
  vLLM Marlin/Machete; VPTQ; llama.cpp i-quants/EXL3; ZipNN/QStore disk-only.
  Gaps identified: entropy-decoding inside GEMM in public code; cross-layer shared codebooks +
  quant + fused runtime; entropy layer on group-wise quant with fused kernel; measured study of
  sharing×quantization error interaction.
- `research/litreview_pass1.md` compares to ZipServ (ASPLOS'26, arXiv 2603.17435: TCA-TBE
  fixed-length branch-free code + ZipGEMM decode into registers; claims 30% smaller, 2.21×
  kernel vs cuBLAS, 1.22× vs vLLM, up to 5.53× over DFloat11, RTX 4090/L40S/5090) and
  "Approaching Shannon Bound..." (arXiv 2606.15789: 27% redundant bits in bf16, ~1.51×
  lossless, ANS tile-addressable; batch-throughput shaped SGLang, not batch-1); SplitZip,
  IBP, FLUTE, Marlin/Machete, LiquidGEMM, GLOWQ, TileFuse, Unweight, ZipNN, LMC, NeuZip,
  DietGPU, NVIDIA B200 decompression engine, hybrid JIT-CUDA graph. It also records the
  measured cross-checks: exponent H 2.6436 (paper 2.57–2.74), 10.58 bits/weight floor → 1.51×,
  2.20× bytes for DF11, and the launch-overhead wall in HF-transformers (~160 ms CPU enqueue,
  1644 launches/step).

October `FINDINGS.md` / `REPORT_ollama_and_wastes.md` measured: Ollama default 76% GPU 23.43
vs forced 100% 40.63 (+74%), clean re-verify 39.70 tok/s @32K / 40.35 @64K (peak 7878 MiB);
Qwen3.5-9B hybrid KV 32 KiB/token vs 128 KiB dense; weight term flat 24.5–24.9 ms/token ≈227
GB/s (~95% achievable; earlier 165 GB/s claim was harness error); stale free-VRAM
reading caused 5.09 tok/s with 93% CPU (three orphan llama-server 2.2 GB), use
`nvidia-smi --query-compute-apps` not just `ollama /api/ps`; 16B dense arithmetic does not fit
even stacking 4.5bpw + q8 KV + 21.9% entropy (needs ~2.55 bpw); n-gram speculation +18.7% on
copy-heavy text, negative on prose (37.51 vs 38.84), +13–19% ceiling, non-bit-exact.

### 5.4 External developments after October that motivated V1 (December landscape)

`work/research/CURRENT_RESEARCH_LANDSCAPE.md` (copied into `december-v1/research/`) documents
Dec 2026 developments:
- llama.cpp v1.2 train b13689 (Dec 24 2026): in-graph MoE cache lookup (PR #33963), prefill
  scratch reused as cache (#33473), pipelined direct I/O (#33698), pinned host experts with
  `-lm auto` (#33612), `--moe-cache-cpu-share F`, `--moe-cache-fit`, server-side speculative
  decoding draft-mtp/eagle3/dflash/dflash2/dspark/ngram, KV q8/q4, SWA/hybrid linear-attention.
  These change the cost model of October: misses can be computed on CPU in parallel
  (CPU-share) or overlapped; old coverage-only rule not expected to transfer.
- New models Dec 2026: Qwen4-35B-A3B (hybrid linear+sparse attention, 1M ctx, 256 experts
  top-8, ~41 blocks incl MTP, ~16.6 GB experts in Q3_K_XL, Engram per-layer token embedding
  ~20B params to keep on CPU/SSD; MTP + DFlash/DFlash2); Gemma 4 12B QAT + MTP; Qwen3.5-9B;
  Ternary Bonsai 2.5 27B PTQ1_0 1.76 bpw (PrismML fork, built-in MTP); Qwen3.6-35B-A3B Q4_K_M
  (October model); gpt-oss-20b MXFP4 (21B/3.6B active, EAGLE3 drafter); Inkling-2-Mini (26.4B/
  3.4B active looped MoE, 12 middle layers ×3, DSpark drafter); NemoChonk 95B-A7B (Mistral 5
  Nano Preview, 95.2B/6.7B active, 512 experts top-10, 1M ctx; IQ2_XXS 28.14 GB etc).
- December PRs/community: #35512 shared-expert overlap with cache fills (+1.3% decode at
  3300 MiB, hit rate 63.7%), #35740 DFlash2 graph reuse (+3.2–3.6% single GPU), #35646 ClassLRU
  loop weighting (+5.8–6.2% Inkling, none Qwen4), #33248 disk host tier
  (`--moe-cache-host-mib`), #35724 fit fix; looped MoE dedup #33130 merged (b13370+, in
  b13689); community 8 GB data: LowVRAMLab RTX 3070 fit flags 93 code/65 prose; Travellerr0x
  Qwen4 UD-IQ4_XS DFlash2 Q8/Q4 79–82 tok/s with 3.45 GB cache; BigIron guide 17.9–24.2 tok/s;
  GitHub #33665 IQ2_XXS 37–44 tok/s; MAJOR//minor ub2048+share 36–42 tok/s/625 prefill.
- Alternative engines tracked: PrismML fork b12389, Strata/atomic-engine (claimed 3× on 8 GB),
  llama-cpp-turboquant (TurboQuant KV), BasinKV/Zellige/KVzip, FreeToken/RapidMoE/SGLang Paged
  Experts, Ollama 0.40.21.
- The landscape file lists primary sources at end; Dec 24 update marks which PRs are merged vs
  open. This file is a living draft; December experiments tested several of its leads.

---

## 6. V1 Phase I — December baseline continuation (b13689, 24 Dec 2026)

Plan/inputs: continuation of October study on new hardware state; raw JSONs in `bench/runs/`
(Phase I tags: `qwen4_clean_merged`, `qwen4_auto_merged`, `dense_v2_merged`, `bonsai_merged`,
`gptoss_merged`, `qwen36_merged`, `qwen4_extras_merged`, `qwen4_long`, `inkling_merged`,
`quality_clean`, `quality_qwen4`). Logs in `logs/`; report `december-v1/REPORT.md`. Rules as
Section 3/4; thinking off except gpt-oss low reasoning; Inkling `reasoning_effort: none` (but
template still thinks).

### 6.1 Runtimes and models installed in December

- `runtime/b13689`: llama.cpp b13689 v1.2.0-dev (commit 3eb48dc7e, CUDA 12.4 Windows). Features:
  in-graph MoE cache lookup, `--moe-cache-cpu-share`, `--moe-cache-fit`, `-lm auto`, draft-mtp /
  dflash / dflash2 / eagle3 / dspark, Inkling2 looped support + #33130 dedup.
- `runtime/b11537`: October official build (old runtime; no CPU-share), used for replication.
- `runtime/bonsai`: PrismML prism-b12389-d9963a7 (Dec 22 2026), needed for ternary PTQ1_0 + MTP.
- Later Phase II/III: `runtime/strata_q4lite` (0.1.93), `strata_q4lite_0194` (0.1.94),
  `strata_src/Strata-main` (server.py), `unsloth_b13656` (Unsloth fork).
- Models in `models/`: Qwen3.5-9B-Q4_K_M 5.3 GiB; Gemma 4 12B QAT UD-Q4_K_XL 6.3 GiB + MTP
  242 MiB; Qwen4-35B-A3B UD-Q3_K_XL 19.36+11.52 GB + `dflash-Qwen4-35B-A3B-Q4_K_M.gguf`
  230 MiB; Qwen3.6-35B-A3B UD-Q4_K_M 22.13 GB; Ternary-Bonsai-2.5-27B-PTQ1_0-mtp 6.23 GB;
  gpt-oss-20b-MXFP4 12.1 GB + eagle3 921 MB; Inkling-2-Mini UD-Q4_K_XL 17.6 GB + dspark
  504 MB; later ISTA IQ3_XXS 15.54 GB + ngram 21.76 GB + strata pack/trunk + dflash2 selq4
  222 MB; Gemma 26B QAT UD-Q4_K_XL 14.25 GB + MTP 252 MB.

### 6.2 Qwen4-35B-A3B UD-Q3_K_XL (Phase I clean sweeps)

Model: 2 shards (19,360,743,520 + 11,520,258,240 B; 30.9 GB total), 41 blocks, 256 experts
top-8, ~16.6 GB expert bytes; built-in MTP head; hybrid linear+sparse attention; Engram
per-layer token embedding kept on CPU via `per_layer_token_embd=CPU`.

Early clean sweep (`qwen4_clean_merged.json`; some arms CPU-load sensitive):
| arm | prose tok/s | long3k tok/s | prefill long3k | VRAM MiB | draft accept | note |
|---|---:|---:|---:|---:|---|---|
| q4_base_cpu (q8 KV, t12, no MTP) | 25.3 first / 8.6 under CPU load | 26.5 / 14.2 | 341 / 305 | 3.3 GB | – | all experts CPU baseline |
| q4_base_mtp2 (no cache) | 7.9 | 12.4 | 249 | 3523 | 71/112 | MTPwithout cache hurts |
| q4_cache2304_s085_mtp2 | 45.1 first / 20.0 repeat | 38.7 / 28.5 | 370 / 350 | 5.9 GB | 71/111 | CPU-load sensitive |
| q4_cache3072_s090_mtp2 | 38.4 | 22.6 | 350 | 6603/6657 | 76/102 | t12 |
| q4_cache3584_s090_mtp2 | 35.3 | 28.1 | 357 | 7177 | 72/108 | larger cache |
| q4_cache3072_s090_mtp1 | 22.3 | 16.2 | 329 | 6633 | 55/72 | n=1 worse |
| q4_cache3072_s090_mtp3 | 29.7 | 23.8 | 340 | 6635 | 81/137 | n=3 worse |
| q4_cache3072_s090_mtp2_t8 | 42.9 | 35.9 | 360 | 6659 | 76/102 | t8 win vs t12 |
| q4_cache3072_s090_mtp2_t10 | 42.8 | 32.4 | 363 | 6665 | 76/102 | similar to t8 |
| q4_fit_auto_mtp2 | 25.3 | 21.1 | **707** | 6457 | 73/108 | fit picks cache 1731 MiB, -lm none, ub/b 4096, t10; prefill ~2× but decode ~40% lower |
| q4_base_cpu repeat under load | 8.6 | 14.2 | 305 | 3300 | – | contaminated-ish CPU load; kept for transparency |

CPU-share sweep (`qwen4_auto_merged.json`, `-lm auto`, t8, cache 3072, MTP2, q8 KV, warmup 320):
| arm | prose | long3k | prefill3k | VRAM | note |
|---|---:|---:|---:|---:|---|
| s000 | 31.4 | 22.5 | 352.4 | 6653 | cache hits only; already faster than all-CPU baseline |
| s050 | 42.0 | 29.8 | 363.8 | 6641 | +34% |
| s075 | 41.7 | 37.8 | 360.8 | 6665 | +33% |
| s090 | 45.4 | 19.6* | 337.3 | 6665 | +45% (long3k 15 tokens noisy; later clean 53.7/51.4) |
| s095 | contaminated (RAM 55.1 GB + external runner) | – | – | – | excluded |

Findings: CPU-share adds +35–45% prose / ~+70% long3k over share 0; cache alone modestly
helps Qwen4 prose (31.4 vs ~25 all-CPU) unlike Qwen3.6; `--moe-cache-fit` is prefill-biased.
Pinned `-lm none` aborted at 55.0–55.1 GB total RAM during warmup (desktop + pinned experts);
only `-lm auto` stays within watchdog (peak ~47–49 GB total). Pinned mode untested/blocked.

Best Qwen4 config (`qwen4_extras_merged.json`, clean session, warmup 320):
| arm | prose | long3k | prefill long3k | VRAM | draft accept | note |
|---|---:|---:|---:|---:|---|---|
| q4_base_t8 (x2) | 53.7 / 51.4 | 38.9 / 42.8 | 367.6 / 371.9 | 6673 | 76/102 (75%) | default best decode |
| q4_ub1024 | 51.4 | 40.5 | 541.2 | 6739 | 76/102 | +47% prefill, -2% decode, +66 MiB |
| q4_ub2048 | 45.4 | 36.7 | 712.3 | 7443 | 67/118 (57%) | +93% prefill, -13% decode, +770 MiB |
| q4_t6 | 42.9 | 32.7 | 363.5 | 6663 | 76/102 | fewer threads hurts CPU-share |
| q4_dflash2_n4 (Q4_K_M drafter) | 32.7 | 33.6 | 383.1 | 6977 | 70/225 (31%) | net loss |
| q4_dflash2_n2 | 39.6 | 30.7 | 372.0 | 6959 | 61/131 (47%) | still below MTP2 |
| q4_noopoff (`--no-op-offload -ub 2048`) | 40.4 | 32.1 | 133.9 | 7277 | 72/109 | much worse prefill/decode |
| q4_base_cpu | 25.3 first / 8.6 repeat | 26.5 / 14.2 | 341 / 305 | 3300 | – | baseline |
| q4_cache2304_s085_mtp2 | 45.1 first / 20.0 repeat | 38.7 / 28.5 | 370 / 350 | 5900 | 71/111 | early best, CPU sensitive |
| q4_cache3072_s090_mtp2 | 38.4 | 22.6 | 350 | 6657 | 76/102 | t12 |
| q4_cache3584_s090_mtp2 | 35.3 | 28.1 | 357 | 7177 | 72/108 | larger cache |
| q4_t8_s000/s050/s075/s090 | see CPU-share table | | | | | |

DD: q4_mtppmin arm name typo in `arms_qwen4_extras.json` sequence (did not run; `--spec-draft-p-min`
not supported by b13689 anyway). Long context (`qwen4_long.json`): long8k (12,838 prompt tokens)
prefill 436.0 tok/s, prompt eval 29.4 s, decode 46.4 tok/s (15 tokens), 6659–6673 MiB; TTFT on
long3k (5,129 tokens) 12.94 s (chunks 14); prose 49.3. Qwen4's weakness on llama.cpp is
prefill/TTFT (CPU expert compute), not decode.

Quality (`quality_qwen4.json`): **9/10**, fails `logic_boxes` (mixed box wrong), passes
math_train (10:15, 100 km), code_topk, code_intervals, json_format, instruction_exact, needle,
bat_ball, tcp_ip, tool_call. First run 0/10 was CUDA OOM from external GPU tenant.

### 6.3 Qwen3.6-35B-A3B old vs new runtime replication (falsifies October coverage rule)

Same file Qwen3.6-35B-A3B-UD-Q4_K_M (19.57 GB experts), same session, 32K, q8 KV, `-fa on
-np 1 -b 2048 -ub 512 -t 12`, clean windows (`qwen36_merged.json`):
| arm | runtime | prose | long3k* | prefill3k | VRAM | RAM peak | draft |
|---|---|---:|---:|---:|---:|---:|---|
| old_base x2 | b11537 | 26.5 / 31.4 | 31.4 / 31.0 | 209.6 / 220.2 | 2919–2928 | 47–49 | – |
| old_cache2048 | b11537 | 16.4 | 12.0 | 230.8 | 4994 | 49 | – |
| new_base x2 | b13689 | 33.1 / 30.2 | 34.2 / 32.4 | 231.4 / 224.7 | 2879–2884 | 48–49 | – |
| new_cache3072_s0 | b13689 | 20.7 | 14.7 | 253.4 | 5967 | 51 | 38.4/59.2? (draft 16.8 warm) |
| new_cache3072_s085 x2 | b13689 | 38.2 / 41.9 | 30.7 / 33.0 | 254.9 / 264.6 | 6005–6095 | 50–52 | – |
| new_cache4096_s085 | b13689 | 43.0 | 32.8 | 258.3 | 7025 | 52 | – |
*long3k answers 8–26 tokens (noisy). Findings: old cache 2048 hurts −43% prose vs old base mean
(16.4 vs 29.0; long3k −62%); new runtime alone +14% prose/+3% long3k; CPU-share 0.85 flips
sign: 40.0 prose mean = +34% over new base 31.7, +52% over old base 29.0, +144% over old
cache2048; cache4096/s0.85 43.0 (+36% over new base) at 7.0 GB; cache3072 with share 0 still
hurts Qwen3.6 (20.7 vs 31.7) — unlike Qwen4; prefill flat ~210–265 (CPU-expert bound). This
directly falsifies the October one-third coverage rule on b13689: coverage is 15.7% (3072 MiB /
19.57 GB) yet +34%. Mechanism: CPU computes a share of misses from host copy while GPU computes
hits; this hides upload cost and is the decisive new ingredient, not the cache alone.

### 6.4 Dense models (`dense_v2_merged.json`)

Method: fresh server, clean GPU window, `-fa on -np 1 -b 2048` (Qwen3.5 ub4096 uses
`-b 4096 -ub 4096`), q8 KV for q8kv arms, thinking off, max 128.
| arm | prose | long3k | prefill3k | prefill prose prompt | VRAM | draft |
|---|---:|---:|---:|---:|---:|---|
| qwen35_ub512 x2 | 40.5 / 40.9 | 40.4 / 40.4 | 1615.8 / 1842.9 | 159 / 208 | 6169 | – |
| qwen35_ub4096 x2 | 41.3 / 41.3 | 41.2 / 40.8 | 1788.0 / 1627.1 | 387 / 266 | 6997 | – |
| gemma4_base x2 | 31.5 / 31.8 | 30.0 / 30.1 | 1194.5 / 1122.9 | 358 | 7619 | – |
| gemma4_mtp4 x2 | 69.2 / 69.4 | 69.4 / 71.4 | 1215.5 / 1205.6 | 385 | 7851 | 89/152 (59%) |
| gemma4_mtp6 | 64.7 | 116.1* | 1213.3 | – | 7851 | 95/190 (50%) |
| gemma4_mtp4_q8kv | 67.4 | 67.1 | 1216.9 | – | 7465 | 89/152 |
| gemma4_base_q8kv | 30.9 | 29.9 | 1161.8 | – | 7233 | – |
*long3k output only 8 tokens (6/6 drafted accepted), small-sample artifact. Gemma 4 MTP4 gives
2.2× (31.5→69.2), fastest model tested; n=6 worse prose; q8 KV saves ~390 MiB for ~2% decode.
Earlier Gemma base long3k "VRAM collapse" (7904 MiB) did not reproduce cleanly (30.0 tok/s at
7619). Qwen3.5 decode same ub512/ub4096 (~41); ub4096 doubles short-prompt prefill for +830 MiB;
ub512 default, ub4096 for long prompts. Qwen3.5 quality 7/10 (fails math_train, logic_boxes,
code_topk tie order).

### 6.5 Ternary Bonsai 2.5 27B PTQ1_0 (`bonsai_merged.json`)

PrismML fork, `-ngl 99 -fa on -np 1 -b 512 -ub 128 -t 10 -c 16K/32K -ctk q8_0 -ctv q8_0`,
MTP preset `--spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0.1`, thinking off:
| arm | prose | long3k* | prefill3k | VRAM | draft |
|---|---:|---:|---:|---:|---|
| bonsai_base_16k x2 | 33.7 / 33.4 | 32.4 / 32.2 | 581.6 / 592.1 | 6547–6577 | – |
| bonsai_mtp3_16k x2 | 54.8 / 54.5 | 52.8 / 63.3* | 534.5 / 544.3 | 7323–7339 | 79/141 (56%) |
| bonsai_mtp3_32k | 54.8 | 68.2* | 534.7 | 7949 | 79/141 |
*8-token output, 6/6 drafted, noisy. MTP3 ~1.63× prose at +~760 MiB; 16K ~7.2–7.3 GB safe,
32K 7949 MiB (~240 MiB headroom, risky WDDM). Earlier manual run 62.7 tok/s with n-max 3 and no
p-min (acceptance 87%) suggests p-min 0.1 prunes useful drafts; follow-up not completed
(blocked by tenant). Model size 6.23 GB file (5.8 GiB), quality 9/10 (math_train).

### 6.6 gpt-oss-20b MXFP4 (`gptoss_merged.json`)

`-fa on -np 1 -b 2048 -ub 512 -t 12 -c 32K`, `reasoning_effort: low`, clean windows:
| arm | prose | long3k | prefill3k | VRAM | draft |
|---|---:|---:|---:|---:|---|
| gptoss_cpu (`-ot exps=CPU`) | 20.4 | 20.9 | 373.8 | 2389 | – |
| gptoss_ncmoe12 | **32.6** | **35.2** | 594.5 | 7235 | – |
| gptoss_ncmoe16 | 29.5 | 28.1 | 470.5 | 5632 | – |
| gptoss_cpu_eagle3 | 13.6 | 15.7 | 360.1 | 3313 | 63/250 (25%) |
| gptoss_ncmoe12_eagle3 | 25.8 | 27.0 | 538.8 | 7905 | 64/246 (26%) |
| gptoss_cpu_q8kv_eagle3 | 14.3 | 11.5 | 347.2 | 2960 | 68/229 (30%) |
Finding: 12 expert layers on GPU nearly doubles decode vs all-CPU experts at 7.2 GB; ncmoe16
slower (monotonic); EAGLE3 n4 hurts (25–30% acceptance cannot pay draft+verify; every arm slower
than base). ncmoe10 and EAGLE3 n1/n2 were queued but not run (external tenant). gpt-oss is only
model scoring 10/10; reasoning model (low effort still thinks). ncmoe16 needed 4 attempts due to
external Ollama tenant.

### 6.7 Inkling-2-Mini UD-Q4_K_XL (looped MoE)

`inkling2_loop`, 24 blocks, loop 6–18 ×3, 128 experts top-8, 1M ctx, 26.4B total/3.4B active,
17.6 GB + 504 MB DSpark drafter; config `-fa on -np 1 -b 2048 -ub 512 -t 10 -cmoe -ctk q8_0
-ctv q8_0 -c 32768`, `reasoning_effort: none` (template still emits thinking), warmup 320:
| arm | prose | long3k | prefill3k | VRAM | draft | RAM |
|---|---:|---:|---:|---:|---|---:|
| base cache3072/share0.90/t10 | 27.7 | 24.8 | 161.2 | 6279 | – | 44.5 |
| share 0.0 | 11.8 | 10.6 | 157.7 | 6201 | – | 44.8 |
| cache2304/share0.90 | 25.4 | 22.5 | 154.5 | 5463 | – | 45.0 |
| cache4096/share0.90 | 25.0 | 22.5 | 171.9 | 7237 | – | 44.9 |
| t8 cache3072/share0.90 | 23.1 | 25.0 | 160.1 | 6235 | – | 45.6 |
| DSpark n2 | 29.5 | 33.9 | 163.6 | 7735 | 66/119 (55%) | 45.6 |
| DSpark n3 | 24.4 | 33.4 | 159.2 | 7739 | 63/189 (33%) | 46.0 |
Findings: CPU-share ~2.3× on looped model (11.8→27.7); #33130 dedup means 12 middle layers' 3
passes share cache entries; 3072 sweet spot (2304 saves 730 MiB for −8%; 4096 adds ~1 GB for no
gain); DSpark n2 modest (+6% prose, +1.5 GB VRAM, 55% acceptance); n3 worse; prefill ~160 tok/s
slow; model always thinks (0 content chars in 128-token prose, 439 reasoning chars), so not
directly comparable with thinking-off; needs bigger max_tokens; quality not run; base repeat
contaminated twice by external Ollama runner. Followups gptoss ncmoe10/EAGLE3 n1-2, Bonsai
MTP no-pmin, q4_mtppmin not run (tenant; runner stopped 23:30).

### 6.8 Phase I quality summary

| model | score | failures | raw JSON |
|---|---:|---|---|
| gpt-oss-20b (reasoning low) | 10/10 | none | `quality_clean.json` |
| Qwen4-35B-A3B Q3_K_XL | 9/10 | logic_boxes | `quality_qwen4.json` |
| Gemma 4 12B QAT | 9/10 | math_train | `quality_clean.json` |
| Bonsai 2.5 27B PTQ1_0 | 9/10 | math_train | `quality_clean.json` |
| Qwen3.5-9B | 7/10 | math_train, logic_boxes, code_topk | `quality_clean.json` |

All thinking off except gpt-oss low reasoning. Qwen4 quality rerun clean 9/10 (first run 0/10
was external CUDA OOM). Small suite → indicators, not proof.

### 6.9 Phase I comparison with October

- October's cache system on b11537 (synchronous misses, no CPU-share) produced the −64% full-35B
  / +216% REAP curve. December b13689 changes the result on the same model family: cache 3072/
  4096 + share 0.85 beats both old and new baselines by 34–52%, falsifying the coverage-only
  rule as a runtime property. The October paper's ratio model r (miss cost vs token cost) is
  consistent with this in spirit (CPU-share lowers effective miss cost), but December did not
  re-fit it. The 35B October finding that static expert placement is neutral still matches
  December: hybrid ncmoe+cache gave no repeatable Qwen4 gain (+0.8–1.3 GB VRAM) while dynamic
  cache+share wins.
- October Qwen3.5-9B Ollama 40.6 tok/s matches December llama.cpp 40.5–41.3 tok/s; October 35B
  old runtime baseline 22–26 tok/s matches December old_base 26.5/31.4; new runtime is +14%.
- October compressed-resident track (DF11/fusion) was not continued experimentally in December
  V1; December stayed on model/runtime optimization. It remains a separate paper direction.
- October Gemma 4 12B QAT MTP plan expected 1.4–2.2× MTP; December measured 2.2× (31.5→69.2),
  validating the deployment hypothesis, but Gemma 4 12B is superseded in V1 by Gemma 26B-A4B.
---

## 7. V1 Phase II — exploratory R&D (24–25 Dec 2026)

Plan: `december-v1/PHASE2_PLAN.md`; report: `december-v1/PHASE2_REPORT.md`; raw:
`december-v1/bench/runs/phase2_*.json`; configs `december-v1/phase2/strata/`; scripts unchanged
from Phase I. Rules: clean GPU window (idle VRAM ≤250 MiB, no Ollama runner), greedy temp 0,
prompts `prose` (71 in/128 out), `code` (76/128), `long3k` (4838/15), `long8k` (12838/15),
RAM watchdog 55 GB, no compiler/CUDA toolkit. Phase I artifacts preserved.

### 7.1 H1 — Strata engine on Qwen4 IQ3_XXS (main Phase II win)

Engine/setup: Strata q4-lite **0.1.93** (`runtime/strata_q4lite/strata.exe`), ISTA-DASLab
Qwen4-35B-A3B **IQ3_XXS** trunk (15.54 GB) + shared **Q8_0 n-gram table** (21.76 GB, ISTA
"shard 2 of 2"; loaded via `--ple-gguf`), **DFlash2 `selq4` pack**
(`models/ista_qwen4_iq3xxs/dflash2/`, 213 MB), `--ple-io direct`, `--expert-cache auto`,
`--pool-workers 6`, `--kv int8 --kv-resident 20480`, `--max-context 32768`, `--prefill 8192`
or 4096, `STRATA_NO_ARENA_THP=1`, `drafting: dflash2`, `--prompt-cache 0
--conversation-cache-mib 0`. Architecture string `qwen4exp_q4_lite`; 32.7k context.

Critical correction: `"args": ["--spec","2"]` in the config JSON is ignored by serve/server.py;
only `"user_args"` pins optional flags. Engine logs show default `--spec 6 --draft-conf 0.35`
unless pinned. Therefore the earlier `df2_s2` 79.1 tok/s value was run-to-run variance, not a
spec-2 effect. When `--spec 2` was actually applied through `user_args`, decode dropped to
42–44 tok/s at conf 0.5–0.8. **Default spec 6, conf 0.35 is the best Strata decode setting**;
final configs intentionally omit `user_args` so the default applies.

Runs (`phase2_strata_base_df2.json`, `phase2_strata_specsweep.json`, `phase2_strata_tune.json`,
`phase2_strata_paired.json`, `phase2_strata_final.json`, `phase2_strata_paired2.json`):
- `phase2_strata_final.json` (p8192 config, quiet machine): prose **88.7**, code **69.9**,
  long3k 47.6 (prefill **1706**), long8k 50.7 (prefill **2265.5**), TTFT long3k **2.64 s**,
  peak VRAM 6491–6533 MiB, RAM 42.6–42.7 GB.
- `phase2_strata_paired2.json` (A-B-A-B, p8192 vs default p4096):
  - default (spec 6 conf 0.35): prose **91.7 / 102.6**, code **90.3 / 91.5**, long3k 47.7 /
    67.6, prefill **1578 / 1606** tok/s, TTFT **2.90 / 3.03 s**.
  - p8192: prose **79.4 / 85.5**, code **70.4 / 96.4**, long3k 50.7 / 55.2, prefill
    **1725 / 1706** (+8–9%), TTFT **2.63 s**.
- Earlier paired run (`phase2_strata_paired.json`, busy CPU window): default prose 54.0/58.1,
  prefill 1574/1576; p8192 prose 53.2/45.4, prefill 1796/1791. Decode is CPU-contention
  sensitive; prefill gain from `--prefill 8192` is consistent (+8–14%) across windows.
- Comparison to Phase I Qwen4 llama.cpp (53.7 prose, 36.9–42.8 long3k, 377–434 prefill,
  12.94 s TTFT): Strata is ~1.5–1.9× decode on prose, ~2–2.6× on code, **~4.2–4.6× prefill**,
  **~4.5× lower TTFT**, and less VRAM (6.5 vs 6.7 GB). Quality same 9/10
  (`phase2_quality_strata_df2_s2.json`, fails only `logic_boxes`; load 21.08 s, warmup 0.75 s,
  peak RAM 42.39 GB).
- Recommended: p8192 for long prompts; default p4096 for short decode-heavy use; same ~6.5 GB.

Other Strata negatives in Phase II: `STRATA_ADAPT_EVICT_SYNC=0` no gain (56.6 vs 56.0 mean
prose in tuning); main `strata-engine` rejects Qwen4 (q4-lite works); `STRATA_KQP_CUDA` KQP
kernel refused on 24-SM 4060 (`requires >=28 SMs`).

### 7.2 H2 — llama.cpp CPU-share/hybrid placement (Qwen4) — negative

Raw `phase2_h2_share_hybrid_merged.json`, `phase2_h2b_hybrid_reps_merged.json`. Best Qwen4
reference (cache 3072, share 0.90, MTP n2, t8, ub512): prose 47.2, 42.8, 48.5, 53.2 (mean
**48.0**), long3k 35.8–44.0, VRAM 6665 MiB.
- share 0.95 (cache 3070): prose 49.8, long3k 40.3 — within noise.
- Hybrid `--n-cpu-moe 38` + cache 2816: prose 57.7 once, then cache 2560 repeat 46.9, VRAM
  7401–7671; ncmoe 37/cache 2304: 47.8; ncmoe 36/cache 2304: 43.9, VRAM 7561–7921; prefill
  unchanged except ncmoe36 273 vs 370. No repeatable gain, +0.8–1.3 GB VRAM. Not recommended.

### 7.3 H3 — Prefill ubatch (Qwen4)

Raw `phase2_h3_ubatch_merged.json`. Baseline ub512 prose 53.7, long3k 43.8, prefill 377,
VRAM 6665.
- ub1024: prose 53.8, long3k 42.5, prefill **566 (+50%)**, VRAM 6731 → small win.
- ub2048: prose 42.1, long3k 35.3, prefill **734 (+95%)**, VRAM 7435, acceptance 67/118 (57%
  vs 75%) → decode loss, negative for interactive use.
- A late baseline repeat was contaminated by an external process (prose 0.0, prefill 21.4,
  RAM 51 GB; no Ollama runner so `run_clean` missed it); excluded from conclusions.
Recommendation: `-ub 1024` if prefill matters, avoid `-ub 2048` except ingestion-only.

### 7.4 H4 — Unsloth fork b13656-mix-68a3149 (initial, unmatched)

Build: portable Windows x64 CUDA12 zip
`runtime/unsloth_dl/app-b13656-mix-68a3149-windows-x64-cuda12-portable.zip` → extracted to
`runtime/unsloth_b13656/`, CUDA DLLs copied from `runtime/b13689/`. Raw
`phase2_h4_unsloth_merged.json`, `phase2_h4c_unsloth_fit_merged.json`:
- `u_base` (Unsloth): prose 53.3, long3k 36.4, prefill **807**, VRAM 6471–6793.
- `u_fit_auto2` (auto cache fitted 2430 MiB, no `-ngl`, no `-ot`): prose 56.4, long3k 40.3,
  prefill **812**.
- `u_base_opt` (env flags, cache 3072): prose 58.9, long3k 41.7, prefill **832**.
- mainline `q4_b13689` ×4: prose 55.1/50.3/57.0/55.2, long3k 43.5/41.3/46.1/41.6, prefill
  377–381, VRAM 6651–6665.
Findings: decode ranges overlap (no repeatable decode win); prefill ~810–830 vs ~377 was a
strong hint (confirmed in Phase III). `--moe-cache-mib auto` rejected with `-ot` or
`--n-cpu-moe` ("places the tensors itself, drop -ot"); keeping `-ot` made auto-cache arms run
21–24 tok/s because expert placement degraded. Without `-ot`/`-ngl`, auto fit worked (cache
2430 MiB, 56.4 prose). `-ngl 999` (harness default) aborts auto fit ("n_gpu_layers already set
by user to 999, abort"); `bench.py` now supports per-arm `no_ngl`.

### 7.5 H5 — Gemma 4 26B-A4B QAT on 8 GB + MTP4 (capability win, first pass)

Raw `phase2_h5_gemma26_merged.json`, `phase2_h5b_gemma_cache_merged.json`,
`phase2_h5c_gemma_tune_merged.json`; quality `phase2_quality_gemma26.json`. Model:
`models/gemma4_26b/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (14.25 GB) + MTP
`mtp-gemma-4-26B-A4B-it-Q4_0.gguf` (252 MB), gemma4 architecture, 128 experts top-8, 26B
total ~4B active, hybrid attention, 16K config. Args `-fa on -np 1 -b 2048 -ub 512 -t 8
-ot exps=CPU -ctk q8_0 -ctv q8_0 --moe-cache-cpu-share 0.90 -c 16384 --spec-type draft-mtp
--spec-draft-n-max 4`, thinking off. Mainline b13689 in Phase II:
| arm | prose | code | long3k D | prefill long3k | VRAM MiB | draft accept (prose) |
|---|---:|---:|---:|---:|---:|---|
| base cache3072 ×2 | 49.1 / 49.3 | 44.1 / 46.2 | 34.5 / 35.3 | 447–450 | 5381 | — |
| MTP4 cache3072 ×2 | 60.8 / 57.9 | 68.7 / 67.9 | 56.5 / 51.8 | 445–450 | 5595 | 81/180 |
| MTP4 cache4096 ×2 | 75.4 / 67.0 | 73.9 / 59.6 | 49.5 / 43.2 | 449–455 | 6609 | 87/157 |
| MTP4 cache4864 | 68.9 | 71.9 | 55.4 | 480 | 7379 | 82/179 |
| MTP4 cache4864 nmax5 | 66.9 | 80.2 | 41.9 | 479 | 7379 | 85/201 |
| MTP4 cache5120 ×2 | 79.8 / 74.2 | 78.3 / 69.4 | 53.8 / 50.6 | 489–491 | 7633 | 86/160 |
| MTP4 cache5120 share0.95 | 76.3 | 58.1 | 53.8 | 496 | 7633 | 86/161 |
Findings: clear capability step over Gemma 4 12B and Qwen4-Q3; quality **9/10** (only
`math_train` fails; `logic_boxes`, `tool_call`, all others pass). MTP4 49→58–61 at cache 3072;
68–80 at 4864–5120 for ~200 MiB extra drafter VRAM. Cache 5120 best decode but 7633 MiB (only
~555 MB free, risky); 4864 at 7379 MiB nearly as fast, safer; 4096 at 6609 MiB balanced.
nmax5 helps code only; share 0.95 no gain; RAM ~40 GB.

### 7.6 H6 — ISTA GSQ-RCO IQ3_XXS vs Unsloth Q3_K_XL on llama.cpp

Key discovery: ISTA repo "shard 2 of 2" is the shared Q8_0/BF16 **n-gram table** in `ngram/`;
llama.cpp b13689 accepts it directly via
`--ple models/ista_qwen4_iq3xxs/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`. Model is complete for
both engines: 15.54 GB trunk + 21.76 GB table. Arms `bench/arms_phase2_h6.json` (same flags as
Qwen4 baseline: `-c 32768 -t 8 -b 2048 -ub 512 -ot exps=CPU,per_layer_token_embd=CPU -ctk/-ctv
q8_0 --moe-cache-mib 3072 --moe-cache-cpu-share 0.90 --spec-type draft-mtp
--spec-draft-n-max 2`). Raw `phase2_h6_ista_merged.json`, quality
`phase2_quality_ista_llamacpp.json`:
| arm (b13689) | prose | long3k D | prefill long3k | draft accept (prose) | VRAM | RAM peak | load |
|---|---:|---:|---:|---|---:|---:|---:|
| ista_n2 (IQ3_XXS + Q8 ngram) | 36.9 | 20.6 | 402.8 | 71/111 (64%) | 6015–6101 | 41.9–42.1 GB | 21.45 s |
| unsloth_n2 (Q3_K_XL) | 38.2 | 32.4 | 362.1 | 76/102 (75%) | 6651–6665 | 46.3–46.5 GB | 9.77 s |
Same-window comparison: prose within noise, long3k decode lower (15 tokens), prefill +11%,
saves ~0.65 GB VRAM and ~4.4 GB RAM. Quality ISTA 9/10 (only `logic_boxes`) identical to
Unsloth Q3_K_XL and Strata. Why llama.cpp ISTA is slow: IQ3_XXS expert tensors on CPU use
slower dequant; Strata has dedicated q4-lite kernel + direct PLE path + DFlash2. Use ISTA with
Strata, keep Q3_K_XL for llama.cpp oracle.

### 7.7 H7 — Router skew / expert pruning — blocked

`moe-scalpel` expert profiling reads imatrix, but pruning quantized experts needs BF16/FP16
weights, a requantization tool, and compiler/CUDA toolkit for patches. None available; Python
GGUF surgery on IQ3_XXS blocks unsafe. No pruning result claimed. Phase I H7 (router skew) was
not run for the same reason.

### 7.8 H8 — Qwen4 MTP draft length (`phase2_h8_mtp_merged.json`)

Same flags as H3 ref (cache 3072, share 0.90, t8, ub512), only `--spec-draft-n-max`:
| n-max | prose | long3k D | accept (prose) | VRAM |
|---|---:|---:|---|---:|
| 1 | 46.7 | 42.6 | 55/72 (76%) | 6649 |
| **2 (runs 1/2)** | **57.6 / 56.0** | **46.9 / 40.1** | 76/102 (75%) | 6651 |
| 3 | 51.6 | 48.7 | 81/137 (59%) | 6651 |
| 4 | 48.4 | 39.6 | 85/166 (51%) | 6653 |
n2 best prose; n3 only slightly helps long3k; n4 costs decode. `--spec-draft-p-min` unsupported
in b13689. Draft length is model-specific (Gemma 26B prefers 4).

### 7.9 Phase II negatives summary
1. Strata `--spec 2`/draft-conf 0.5–0.8 actually pins a worse policy (42–44 prose).
2. `STRATA_ADAPT_EVICT_SYNC=0` no gain.
3. Main strata engine rejects Qwen4; KQP kernel needs ≥28 SMs.
4. H2 hybrid ncmoe + smaller cache no Qwen4 gain, +0.8–1.3 GB VRAM.
5. Unsloth auto-cache rejected with `-ot`/`-ngl`; with `-ot` kept 21–24 tok/s.
6. ub2048 decode loss.
7. External non-Ollama tenant contaminated one H3 repeat (zero decode, 51 GB RAM).

---

## 8. V1 Phase III — final experimental phase (25 Dec 2026)

Plan `PHASE3_PLAN.md`; report `PHASE3_REPORT.md`; raw `bench/runs/p3_*.json`; logs
`logs/run_p3_*.out`; configs `phase3/strata/`; arms `bench/arms_p3_*.json`. Same rules.
Prompts and metrics same as Phase II ("P" prefill, "D" decode).

### 8.1 P3-H1 — Strata engine 0.1.94 vs 0.1.93 (ABBA)

Downloaded release v0.2.42 `strata-q4-lite-0.1.94-windows-x86_64-cuda-cuda12.tar.gz` to
`runtime/strata_q4lite_0194/`. Config = Phase II p8192 config. Raw `p3_engine_ab.json`,
configs `phase3/strata/config_ista_0193.json`/`config_ista_0194.json`:
| run | prose D | code D | long3k D | long8k D | prefill long3k/8k | TTFT long3k | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.1.93 #1 | 94.0 | 105.5 | 65.9 | 78.5 | 1910 / 2367 | 2.591 s | 6491–6533 |
| 0.1.93 #2 | 81.2 | 89.1 | 59.2 | 57.6 | 1797 / 2302 | 2.599 s | 6491–6533 |
| 0.1.94 #1 | 85.8 | 91.4 | 72.4 | 59.3 | 1901 / 2340 | 2.589 s | 6495–6537 |
| 0.1.94 #2 | 100.3 | 91.8 | 74.0 | 64.7 | 1745 / 2358 | 2.541 s | 6495–6537 |
Means: 0.1.94 prose 93.1 vs 87.6, code 91.6 vs 97.3, long3k 73.2 vs 62.6, long8k 62.0 vs
68.1, prefill 1823 vs 1854, TTFT 2.57 vs 2.60 s. Logs for both show identical placement:
`expert cache auto: 3.72 GiB free ... -> 2286 slots`, `expert cache 2287 slots, 2.52 GiB`, 6
pool workers on logical processors 2,4,6,8,10,12, same prefill CPU-share rule. The release's
"smarter expert-cache placement" does not change this 8 GB q4-lite path; differences are
run-to-run variance. 0.1.94 adds options tested in H2; either equivalent, prefer 0.1.94.

### 8.2 P3-H2 — Strata optional settings (0.1.94)

Same base config, one setting per arm, isolated GPU windows. Raw `p3_strata_flags.json`,
`p3_strata_flags2.json` (bench_strata writes the single file, not `_merged`).
Round 1:
| arm | change | prose D | code D | long3k D | prefill3k | TTFT | VRAM | note |
|---|---|---:|---:|---:|---:|---:|---:|---|
| p3_base #1 | none | 89.1 | 89.7 | 67.0 | 1866 | 2.636 s | 6495 | baseline |
| p3_base #2 | repeat | 90.3 | 70.6 | 49.2 | 1811 | 2.694 s | 6495 | same-arm spread |
| p3_perlayer | `--expert-cache-per-layer` | 97.8 | 86.3 | 53.3 | 1815 | 2.665 s | 6399 | −96 MiB, no speed gain |
| p3_plemmap | `--ple-io mmap` | 90.1 | 86.4 | 54.2 | 1829 | 2.692 s | 6495 | neutral |
| p3_headalias | `--prefill-head-alias` | — | — | — | — | — | — | load failed: needs `--short-read 0` |
| p3_spec4 | `user_args --spec 4` | 89.9 | 98.9 | 49.7 | 1837 | 2.599 s | 6441 | mixed/neutral |
| p3_poolw9 | `--pool-workers 9` | 70.4 | 74.9 | 46.2 | 1872 | 2.613 s | 6495 | **clearly worse (−22% prose)** |
| p3_poolauto | `--pool-affinity auto` | 97.8 | 84.1 | 41.0 | 1829 | 2.596 s | 6495 | mixed/neutral |
Round 2 (opt-in switches from docs/DETAILS.md; `p3_base` at start and end):
| arm | change | prose D | code D | long3k D | prefill3k | TTFT | VRAM |
|---|---|---:|---:|---:|---:|---:|---:|
| p3_base start | none | 98.6 | 90.7 | 41.7 | 1795.8 | 2.639 s | 6495/6527 |
| p3_l3pf | `STRATA_L3_PF=1` | 56.9 | 47.8 | 25.4 | 1708.6 | 2.816 s | 6495/6527 |
| p3_routprior | `STRATA_ROUTE_PRIOR=1.5` | 91.2 | 86.3 | 65.9 | 1816.7 | 2.677 s | 6471/6503 |
| p3_adaptfetch25 | `STRATA_ADAPT_FETCH=1 --pcie-frac 0.25` | 95.2 | 89.6 | 59.7 | 1840.9 | 2.621 s | 6495/6527 |
| p3_headalias0 | `--short-read 0 --prefill-head-alias` | 91.3 | 85.7 | 41.2 | 1296.2 | 3.744 s | 6989/7011 |
| p3_cpuiqexact | `STRATA_CPU_IQ_ALL_EXACT1=1` | 95.6 | 87.2 | 48.2 | 1831.4 | 2.650 s | 6495/6527 |
| p3_base end | repeat | 91.2 | 98.1 | 47.9 | 1846.2 | 2.650 s | 6495/6527 |
Base mean (2 ends): prose 94.9, code 94.4, long3k 44.8, prefill 1821, TTFT 2.645 s.
Reading: bracketing baselines recovered after `p3_l3pf`, so L3 prefetch is a real strong
regression (−40% decode). `p3_headalias0` loads now but costs ~30% prefill, +1.1 s TTFT,
+490 MiB. `routprior`, `adaptfetch25`, `cpuiqexact` are inside same-window spread (prose 91–99,
code 86–98, prefill 1796–1846); routprior long3k 65.9 vs base 41.7/47.9 is a 15-token sample.
No optional switch gave a repeatable win; keep Phase II defaults. `--spec 8` also neutral/mixed
per Phase III logs/report. `--ple-io mmap` no benefit over direct SSD reads. `--spec 4` applied
(confirmed in engine start line).

### 8.3 P3-H3 — Gemma 4 26B-A4B frontier and Unsloth b13656

Base: Gemma 26B QAT UD-Q4_K_XL + MTP Q4_0, `-fa on -np 1 -b 2048 -t 8 -ot exps=CPU -ctk q8_0
-ctv q8_0 --moe-cache-cpu-share 0.90 --spec-type draft-mtp --spec-draft-n-max 4 -c 16384`,
thinking off, cache 4864 unless noted. Raw `p3_gemma.json`, `p3_gemma_unsloth.json`,
`p3_gemma_unsloth2.json` (merged: `p3_gemma_merged.json`, `p3_gemma_unsloth_merged.json`,
`p3_gemma_unsloth2_merged.json`):
| engine / arm | prose D | code D | long3k D | prompt P prose/long3k | VRAM MiB | draft accept |
|---|---:|---:|---:|---:|---:|---|
| b13689 ref #1 (c4864 ub512) | 73.3 | 81.2 | 60.1 | 71.7 / 485.2 | 7379–7389 | 82/179, 92/133 |
| b13689 ref #2 | 71.1 | 74.6 | 59.3 | 72.4 / 483.1 | 7379–7389 | 82/179, 92/133 |
| b13689 ub1024 | 73.0 | 75.2 | 57.3 | 69.2 / **767.2** | 7475–7499 | 82/179, 92/133 |
| b13689 cache5120 | 74.5 | 74.8 | 56.5 | 72.7 / 500.6 | 7633–7643 | 86/160, 92/133 |
| b13689 cache5376 | 77.2 | 79.1 | 56.9 | 77.3 / 501.6 | 7891–7901 | 86/162, 93/134 |
| **Unsloth b13656 c4864 #1** | 77.9 | 83.3 | 52.3 | 58.0 / **1076.5** | 6269–6395 | 86/157, 92/133 |
| **Unsloth b13656 c4864 #2** | 78.0 | 83.7 | 56.0 | 57.5 / **1072.1** | 6269–6395 | 86/157, 92/133 |
| Unsloth ub1024 | 72.4 | 71.7 | 49.9 | 57.2 / **1156.1** | 6255–6339 | 86/160, 91/141 |
| Unsloth cache5632 | 77.5 | 79.0 | 55.2 | 58.4 / 1069.9 | 6269–6395 | 86/157, 92/133 |
| Unsloth cache6144 | 72.0 | 75.2 | 52.4 | 58.7 / 1076.9 | 6269–6395 | 86/157, 92/133 |
| Unsloth cache6656 | 68.5 | 76.0 | 52.9 | 58.2 / 1068.4 | 6269–6395 | 86/157, 92/133 |
| Unsloth cache0 | 23.5 | 32.5 | 37.6 | 36.5 / 36.7 / 347.4 | 2653–2663 | **84/168**, 92/133 |
| Unsloth cache3072 | 72.5 | 77.2 | 49.2 | 54.8 / 54.3 / 1029.7 | 5761–5871 | **86/162**, 92/133 |
Findings:
- Unsloth fork b13656 is a major Gemma win: long3k prefill **1072–1077 (+122% vs mainline
  483–485)**, VRAM **6269–6395 (−1.1 GB)**, decode 78/84, long3k decode 52–56 (within noise).
  Logs: `MoE cache: n_batch = 4096 for layer-major prompts (LLAMA_MOE_LAYER_MAJOR_BATCH=0
  keeps it)` and KV layer sharing (`layer 3 sharing with layer 29`, `layer 0/1/2 sharing with
  layer 28`). Short-prompt prefill lower (58 vs 72) due to layer-major batch overhead.
- Cache size honored to ~4864 MiB and is the main decode lever on Unsloth: 0 → 2653 MiB, 23.5
  prose, prefill 347; 3072 → 5761–5871, 72.5 prose, prefill 1030; 4864 → 6269–6395, 78 prose,
  prefill 1072. Requests 5632–6656 gave no extra VRAM/speed (clamped ~4864). Cache 4864 is right
  on Unsloth; mainline cache 5376 fitted at 7891–7901 (~290 MiB free) with best prose 77.2.
- Mainline `-ub 1024` raises long3k prefill +58% (485→767) at neutral decode, +120 MiB; on
  Unsloth it gives 1156 (+7%) for −7% decode — not worth it.
- Recommended final Gemma: Unsloth b13656, cache 4864, share 0.90, MTP4, `-b 2048 -ub 512
  -t 8 -ot exps=CPU -ctk q8_0 -ctv q8_0 -c 16384`; quality 9/10 (math_train only).

### 8.4 P3-H4 — Unsloth matched prefill check on Qwen4 (b13689 vs b13656)

Arms `bench/arms_p3_qwen_unsloth.json` (Qwen4 UD-Q3_K_XL, cache 3072, share 0.90, MTP n2,
`-b 2048 -ub 512 -t 8`, q8 KV, `-ot exps=CPU,per_layer_token_embd=CPU`), sequence main,
Unsloth, main. Raw `p3_qwen_unsloth.json` (`p3_qwen_unsloth_merged.json`):
| engine | prose P | long3k P | prose D | long3k D | VRAM | RAM |
|---|---:|---:|---:|---:|---:|---:|
| b13689 #1 | 47.4 | 380.0 | 44.5 | 37.9 | 6651–6665 | 44.5–44.8 |
| b13689 #2 | 50.6 | 382.5 | 48.0 | 40.5 | 6651–6665 | 44.8–44.9 |
| Unsloth b13656 | 56.9 | **809.7** | 45.1 | 33.1 | 6471–6793 | 42.7–43.0 |
Long3k prefill **2.13×** (matches Gemma 2.22×); short prose prefill higher (56.9 vs 49);
decode similar (long3k 15 tokens); VRAM lower at load (6471 vs 6651) but rises to 6793 on
long8k (vs 6665). Confirms Phase II hint with paired control: **use Unsloth b13656 whenever
llama.cpp is the engine**; Strata remains fastest for Qwen4.

### 8.5 P3-H5 — Mistral 5 NemoChonk Nano 95B-A7B: assessed, not run

Mistral 5 Nano Preview: 95.2B total / 6.7B active, 512 experts top-10, 1M ctx, MTP. ISTA-
DASLab GSQ-RCO GGUF sizes: IQ2_XXS 28.14 GB, IQ2_XS 31.09, IQ2_S 34.05, IQ3_XXS 37.01,
IQ3_S 39.97; MTP sidecar 3.53 GB. Strata v0.2.42 ships `strata-nemochonk` 0.1.94 and native
`.strata` tiers 38–51 GB. Desktop baseline ~27.2 GB used (41.2 GB available of 68.4), so
IQ2_XXS + MTP + buffers ≈ 59–62 GB total > 55 GB watchdog; 6.7B active params/token with 10
routed experts on AVX2 CPU would likely be single-digit tok/s. IQ2_XXS keeps 95.8% base quality
on vendor benchmark but drops 10–13 points on agentic benchmarks. Not run; documented future
work for ≥96 GB RAM or ≥16 GB VRAM.

### 8.6 P3-H6 — consolidation and final quality

Both final configs were rebuilt/confirmed and tested:
- Strata 0.1.94 final p8192: **9/10**, fails only `logic_boxes`
  (`p3_quality_strata_final.json`; load 21.67 s, warm requests 0.4–2.2 s).
- Gemma 26B Unsloth cache 4864: **9/10**, fails only `math_train`
  (`p3_quality_gemma_unsloth.json`; passes logic_boxes, tool_call).
- Earlier quality: Strata 0.1.93 Phase II 9/10 (`phase2_quality_strata_df2_s2.json`), Gemma
  mainline Phase II 9/10 (`phase2_quality_gemma26.json`), ISTA llama.cpp 9/10
  (`phase2_quality_ista_llamacpp.json`).
Logs: `logs/run_p3_quality_gemma.out`, `logs/run_p3_quality_strata.out`.

### 8.7 Phase III negatives
1. 0.1.94 smarter cache placement no measurable change on 8 GB path (same 2286–2287 slots).
2. pool-workers 9 / pool-affinity auto did not beat explicit 6 (9 clearly worse −22%).
3. per-layer cache lowered VRAM 96 MiB, no speed gain (uniform profile already places hot
   experts well, hit 75–82%).
4. ple mmap no gain over direct reads.
5. spec 4/8 neutral/mixed; default spec 6 conf 0.35 best.
6. prefill-head-alias alone fails; with short-read 0 loads but −29% prefill, TTFT +1.1 s,
   +490 MiB; reject.
6b. L3_PF −40% decode; route prior / adapt fetch / CPU IQ exact neutral.
7. Unsloth >4864 MiB no effect on Gemma (clamped).
8. Unsloth short-prompt prefill lower (58 vs 72) than mainline.
9. NemoChonk not run (RAM/speed).
10. Draft/speculative: Qwen4 DFlash2 Q4_K_M lost (31–47% acceptance); gpt-oss EAGLE3 lost
    (25%); C=0 Unsloth Gemma has cache-off quality claim? (not tested quality; only speed).

---

## 9. Cross-phase synthesis and October vs December

### 9.1 Timeline of recommendations and what changed

1. **October**: run dense 12–16B where it fits with q8 KV (Ollama all-layer fix, Gemma 12B
   QAT plan); for MoE, cache only with high coverage (≥~1/3), static placement neutral;
   investigate compressed-resident separately. Old llama.cpp b11537: cache miss = synchronous
   GPU upload, so misses destroy low-r decode unless coverage high enough; 35B full model
   (−64% at 11% coverage) impossible to help on 8 GB; small granular granite loses even at
   36.7% coverage.
2. **Phase I (b13689)**: new runtime features — CPU-share, in-graph lookup, fit, MTP, drafters
   — change the cost model. Qwen4 Q3_K_XL + cache 3072 + share 0.90 + MTP2 + t8: 51–54 prose
   vs 25 all-CPU (+2×), and Qwen3.6 with 15.7% coverage + share 0.85 = +34% over new baseline
   (+52% over old baseline) where old coverage rule predicted penalty. 10-task quality suite
   built; gpt-oss 10/10; Qwen4/Gemma12/Bonsai 9/10; Qwen3.5 7/10. Output quality of Qwen4 on
   10-task suite 9/10 matches Strata; quantization from Q4/Q3 to IQ3_XXS under Strata preserved
   score. 16 GB-class Gemma 26B-A4B QAT appears as new capability target using MoE cache.
3. **Phase II**: Strata q4-lite (ISTA IQ3_XXS + Q8 ngram + DFlash2) changes Qwen4 economics:
   prefill 4–5× and decode ~1.5–1.9× vs llama.cpp Qwen4 at 6.5 GB and 9/10; Gemma 26B enters
   as best llama.cpp capability model with 9/10; ISTA IQ3_XXS under llama.cpp not good (slow
   CPU dequant); Unsloth fork initial prefill hint; MTP n2 confirmed for Qwen4; hybrid static
   placement negative; cache fit prefill-biased.
4. **Phase III**: Unsloth b13656 confirmed as llama.cpp winner on both Gemma 26B (prefill +122%,
   −1.1 GB VRAM, decode 78/84) and Qwen4 (prefill 2.13×); Strata 0.1.94 ≈ 0.1.93 on 8 GB path,
   all optional flags neutral/negative; all final configs fixed and verified.

### 9.2 October vs December results comparison

| Topic | October 2026 | December 2026 V1 | What changed / interpretation |
|---|---|---|---|
| llama.cpp target for cache | b11537: no in-graph cache/CPU-share; synchronous misses | b13689 v1.2: in-graph cache lookup, CPU-share, fit, drafters; Unsloth b13656 faster prefill | CPU-share is decisive. Coverage rule from October is not a law of cache; it is a consequence of miss cost. The October r-model predicted lower effective miss cost would lower break-even; CPU-share operationalizes that. |
| Qwen3.6-35B cache 2048–3072 | No pool 22.02; 2048 (−64%); full model 22–26 tok/s baseline | Old runtime replicated: base 26.5–31.4, cache 2048 −43%; b13689 base 30–33, cache3072/share0 20.7 (−35%), cache3072/share0.85 38.2–41.9 (+34% over new base); cache4096/share0.85 43.0 | Same file; new runtime +14% baseline; cache+share flips sign at 15.7% coverage; old one-third rule falsified as runtime property. |
| Qwen4 35B | Not in October (Qwen3.6 used) | Qwen4 UD-Q3_K_XL on b13689: 51–54 prose / 377–434 prefill / TTFT 12.94 s; Strata: 79–103 prose, 1706–2367 prefill, TTFT 2.54–2.64, 9/10 | New model; Strata engine gives 4×+ prefill and 1.5–1.9× decode; both 6.5–6.7 GB VRAM; quality 9/10 both. |
| 35B dense | Dense 16B arithmetic did not fit; 35B MoE Q4_K_M 22 tok/s, 3.2 GB | Gemma 26B-A4B is sparse 26B, not dense; 78–84 tok/s at 6.3 GB with cache/MTP; Gemma 12B QAT+MTP 69 tok/s at 7.85 GB | Hardware unchanged; gains came from new sparse model + QAT + MTP + cache CPU-share + Unsloth build. Dense 12–16B still not >100 tok/s. |
| Cache sign rule | Coverage ≥~1/3 proposed then falsified; ratio r replaces it (form B better level, rank inversion) | Not re-fitted. Observations consistent qualitatively: Qwen4 wins at 18.5% coverage with high CPU-share; Qwen3.6 needs ≥15.7% + high share; Inkling share 0 vs .9 differs 2.3×; Gemma Unsloth cache0→4864 scales 23.5→78; cache >4864 does nothing (clamped) | The r model remains a hypothesis for December runtime: cost of miss is now `(1−share)·upload + share·CPU compute + pipeline overlap`; no hit-rate or CPU-time counters exposed to refit cleanly. |
| Static expert placement | ncmoe20 + cache1024 worse; adaptive pool +17% at less VRAM | Hybrid ncmoe 36–38 + smaller cache on Qwen4 no gain, +0.8–1.3 GB VRAM; Qwen3.6 ncmoe+131072 cache earlier negative; gpt-oss ncmoe12 is good only as static placement without cache (32.6 vs 20.4 all-CPU) | Static placement wins only when no cache can hold enough (gpt-oss); combining with cache is negative/neutral. |
| Prefill ubatch | ub4096 2.8× on Qwen3.6 b11537; 35B pool4608+ub4096 didn't fit | Qwen4 ub1024 +50% prefill decode neutral; ub2048 +95% prefill −22% decode +770 MiB; Qwen3.5 ub4096 doubles short prompt prefill; Gemma mainline ub1024 +58% prefill neutral decode; Gemma Unsloth ub1024 +7% prefill −7% decode; Strata prefill 4096 vs 8192 +8–14% prefill | ubatch lifts prefill broadly; interactive decode can suffer when CPU-share/MTP acceptance drops; best ub depends on engine/model. Strata `--prefill 8192` is its long-prompt analogue. |
| Speculative decoding | MTP +18–20% Qwen3.6; n-gram loses prose (+13–19% repetitive) | Qwen4 MTP n2 +56–58 vs 42–46 baseline (t8); n1/3/4 worse; Gemma4 12B MTP4 2.2×; Gemma 26B MTP4 49→58–80; Bonsai MTP3 +63%; gpt-oss EAGLE3 −21% (25% acc); Qwen4 DFlash2 Q4_K_M −12–39%; Inkling DSpark n2 +6%; Strata DFlash2 selq4 default spec 6 +big; ISTA llama.cpp not | Draft acceptance is the control variable; MTP wins when acceptance ≥55%; EAGLE3/DFlash2 Q4_K_M acceptance 25–47% loses. Strata DFlash2 is engine-integrated q4-lite path, not llama.cpp. |
| Quantization | Qwen3.6 UD-Q4_K_M 5.11 bpw; REAP IQ3_S 3.93 bpw; October compressed-resident DF11/NF4 | Qwen4 UD-Q3_K_XL (30.9 GB) vs ISTA IQ3_XXS (15.54 GB + 21.76 GB ngram) both 9/10 quality under Strata; Gemma26 UD-Q4_K_XL QAT 14.25 GB 9/10; Qwen3.5-9B Q4_K_M 7/10; Bonsai ternary 6.23 GB 9/10 | Dynamic 3-bit and IQ3_XXS with Strata retain quality at half disk/VRAM; llama.cpp IQ3_XXS slow decode. QAT Gemma 26B strong at 4-bit. Small suite limits quality claims. |
| CPU-share/hybrid | Not tested | Share 0.85–0.95 critical on Qwen3.6 (+34–52%), Qwen4 (+35–45% over share0), Inkling ~2.3×; share 0.95 vs 0.90 neutral; CPU load causes latency variance | New mechanism: overlap CPU expert computation with GPU; it trades RAM/CPU load for lower miss cost. |
| Quality | REAP fails simple tests; full 35B fine; no suite | 10-task suite: gpt-oss 10/10, Qwen4 Q3_K_XL/IQ3_XXS Strata 9/10, Gemma26 9/10, Gemma12 9/10, Bonsai 9/10, Qwen3.5 7/10; all final 9/10 | Quantization + engines preserve suite score; test too small (`math_train` and `logic_boxes` are common failures even in top configs). |
| Link/cache mechanism | Link down-trains at idle; 6.09 GB/s peak, 0.48 under matmul contention; copy-path limiter; form B | Not re-measured in December; CPU-share arms show adding share raises memory bandwidth/CPU; Strata uses SSD `--ple-io direct` and DFlash2; not instrumented | December lacks direct link/counter measurements: treat mechanism explanations as inferred except observed effects. |

### 9.3 Model / runtime / quantization matrix (V1 measured, best clean numbers)

| Model (file) | Quant/arch | Engine/build | Best measured config | Decode prose/code/long3k | Prefill long3k/8k | TTFT 4.8k | VRAM / RAM | Quality |
|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B ISTA GSQ-RCO | IQ3_XXS + Q8 ngram + DFlash2 selq4 | Strata q4-lite 0.1.94 | final p8192 | 79–103 / 70–96 / 50–67 | 1706–1910 / 2266–2367 | 2.54–2.64 s | 6.49–6.54 GB / 42.7 GB | 9/10 (logic_boxes) |
| Qwen4-35B-A3B ISTA | IQ3_XXS + Q8 ngram (llama.cpp) | b13689 | cache3072 share.90 MTP2 t8 | 36.9 / – / 20.6 | 402.8 / – | – | 6.0–6.1 GB / 42.0 GB | 9/10 (logic_boxes) |
| Qwen4-35B-A3B Unsloth | UD-Q3_K_XL 30.9 GB + MTP | Unsloth b13656 | cache3072 share.90 MTP2 t8 ub512 | 45.1 / – / 33.1 | 809.7 / – | ~6–7 s est. | 6.47–6.79 GB / 43 GB | 9/10 (same suite) |
| Qwen4-35B-A3B Unsloth | UD-Q3_K_XL | mainline b13689 | same | 53.7/51.4 / – / 38.9–42.8 | 368–383 / 434 | 12.94 s | 6.67 GB / 46 GB | – |
| Qwen3.6-35B-A3B | UD-Q4_K_M 20.6 GiB | b13689 | cache4096 share.85 | 38.2–43.0 / – / 30.7–33.0 | 258 / – | – | 6.0–7.0 GB / 50–52 GB | not in suite |
| Qwen3.6-35B-A3B | UD-Q4_K_M | b11537 old | baseline / cache2048 | 26.5–31.4 / – / 31.4–31.0; 16.4 / 12.0 | 210–231 | – | 2.9 / 5.0 GB | – |
| Gemma 4 26B-A4B QAT | UD-Q4_K_XL 14.25 GB + MTP Q4_0 | Unsloth b13656 | cache4864 share.90 MTP4 t8 ub512 | 77.9–78.0 / 83.3–83.7 / 52.3–56.0 | 1072–1077 / ~1.1k | ~4.5 s est. (not directly measured) | 6.27–6.40 GB / ~39.5 GB | 9/10 (math_train) |
| Gemma 4 26B-A4B QAT | same | mainline b13689 | cache5376 / ub1024 | 77.2 / 79.1 / 56.9 | 501.6 / ~1.1k (ub1024 767) | – | 7.89–7.90 GB | 9/10 |
| Gemma 4 12B QAT | UD-Q4_K_XL 6.3 GiB + MTP | b13689 | MTP4, q8 KV | 69.2–69.4 / – / 69.4–71.4* | 1194–1216 | – | 7.85 GB (q8 7.47) | 9/10 (math_train) |
| Qwen3.5-9B | Q4_K_M dense hybrid | b13689 | ub512 / ub4096 | 40.5–41.3 / – / 40.4–41.2 | 1616–1843 | – | 6.17–7.00 GB | 7/10 (math_train, logic_boxes, code_topk) |
| Bonsai 2.5 27B | PtQ1_0 ternary 6.23 GB + MTP | PrismML b12389 | MTP3 16K / 32K | 54.5–54.8 / – / 52.8–68.2* | 534–592 | – | 7.32–7.34 GB / 7.95 GB 32K | 9/10 (math_train) |
| gpt-oss-20b | MXFP4 12.1 GB | b13689 | ncmoe12 low reasoning | 32.6 / – / 35.2 | 594.5 | – | 7.24 GB / 2.4 GB all-CPU | 10/10 |
| gpt-oss-20b | MXFP4 + EAGLE3 | b13689 | cpu/ncmoe12 eagle3 | 13.6–25.8 / – / 15.7–27.0 | 360 / 539 | – | 3.3–7.9 GB | – |
| Inkling-2-Mini | UD-Q4_K_XL 17.6 GB | b13689 | cache3072 share.90 / DSpark2 | 27.7 (29.5 DS2) / – / 24.8 (33.9) | 161–164 | – | 6.28 GB (7.74 DS2) / 44.5 GB | not run |

\* 8-token outputs after long3k; treat as noisy. TPREFILL/values from same-window controls.

### 9.4 Verified findings vs hypotheses vs failed

**Verified by repeat/control on this machine:**
- Strata 0.1.94 + ISTA IQ3_XXS + Q8 ngram + DFlash2: ~1.7–2.4k prefill, 2.54–2.64 s TTFT at
  4.8k, 79–103 prose, 6.5 GB, 9/10; 0.1.94 vs 0.1.93 no difference on this path (ABBA).
- Unsloth b13656 gives ~2.1–2.2× long3k prefill vs b13689 on both Gemma 26B and Qwen4; lower
  VRAM on Gemma (−1.1 GB); decode similar/slightly higher on Gemma.
- On llama.cpp v1.2, MoE cache + CPU-share flips penalty to win at 15–20% coverage (Qwen3.6
  +34% over new base, old cache hurt; Qwen4 +35–45% over share 0); share 0.90–0.95 ≈ equal.
- Gemma 26B QAT + MTP4 on Unsloth cache 4864 is best capability/memory; cache 0→3072→4864
  scales VRAM and decode; >4864 clamped. Quality 9/10.
- Qwen4 MTP n2 best; n1/n3/n4 worse. Gemma 26B MTP n4 preferred.
- ub1024 prefill win on Qwen4 mainline; ub2048 decode loss; Embla mainline ub1024 prefill win.
- Static hybrid placement with cache gives no Qwen4 gain (+0.8–1.3 GB VRAM).
- 10-task quality scores: final configs both 9/10; gpt-oss 10/10; Qwen3.5 7/10.
- All Strata optional flags tested neutral or negative; L3_PF and pool9 strongly negative.

**Hypotheses/inferred (not directly instrumented):**
- CPU-share speedup mechanism is overlap of CPU expert compute with GPU hits, reducing miss
  penalty; no counters were collected to decompose (share, queueing, RAM bandwidth).
- Why Qwen4 wins with cache alone (s085 vs s0 etc) while Qwen3.6 loses at share 0: likely
  Qwen4 architecture (hybrid linear attention + Engram/PLE) makes CPU miss path less costly or
  hit rate higher; no hit-rate logs.
- Unsloth prefill mechanism: layer-major prompt batching (`n_batch=4096 for layer-major
  prompts`), KV layer sharing (layers 0–3 sharing with 28–29), newer kernels; exact
  attribution not isolated.
- Qwen4 Engram/per-layer embedding CPU placement (`per_layer_token_embd=CPU`) reduces VRAM and
  lets cache fit; not ablated.
- Strata DFlash2 selq4 spec default spec 6/conf 0.35 beats forced spec 2/conf 0.5–0.8; reason
  not profiled beyond observed.
- October r-model would predict lower break-even with CPU-share; not re-fitted; form-level
  support only.

**Failed / negative:** full list in sections 6.10 (implicit), 7.9 and 8.7; main entries:
llama.cpp hybrid placements; ub2048 for interactive; DFlash2 Q4_K_M on llama.cpp Qwen4;
EAGLE3 on gpt-oss; Unsloth auto-cache with -ot/-ngl; cache >4864 on Gemma Unsloth; forced
Strata spec 2/4/8 and high draft-conf; all optional Strata switches; Intel/CPU thread counts
>8 (t12 worse than t8; pool workers 9 worse); pinned `-lm none` aborted 55 GB watchdog;
NemoChonk infeasible; pruning blocked.

---

## 10. Mathematical formulations, models and assumptions

### 10.1 MoE per-token expert weight traffic and coverage

For a model with layers L, E experts per layer, top-k routing, S_b bytes per expert:
- expert bytes per token `B_exp = k · L · S_b` (e.g. Qwen3.6-35B: 8×40×1.822 MiB = 611.5 MB
  per token).
- Expert weight size `W_exp = E · L · S_b` (Qwen3.6 256×40×1.822 MiB = 19.57 GB).
- Cache coverage for pool size C: `coverage = C / W_exp`.
- Slots `N_slots ≈ C / S_b` (if uniform per-expert bytes); Qwen4 Strata auto logs
  2286–2287 slots at 2.52 GiB implies ~1.13 MiB per slot; Qwen3.6 256×40 slots.
- Per-layer expert bytes `E · S_b`; static `--n-cpu-moe N` places N layers' experts on GPU
  (≈ N·E·S_b) versus dynamic pool C.

### 10.2 October coverage rule vs two-term ratio model (paper)

Original coverage-only hypothesis: enable cache only when `coverage ≥ ~1/3` (Phase I bracket
21.9–42.7%). Falsified by granite-1B (36.7% → −88%) vs REAP-48 (42.7% → +104%).

Two-term model: let `B = B_exp` (bytes per token), `L` effective upload bandwidth (measured
6.09 GB/s light, 0.48 GB/s contended), `rate` baseline decode tok/s, `T_base = 1/rate`,
`T_x = B / L`. Ratio `r = T_x / T_base`.
- Form A (a hit saves the whole token's expert transfer, a miss adds one):
  `c* = r / (1 + r)` → break-even coverage.
- Form B (the cache pays once a full miss costs more than a token today):
  `c* = (r − 1) / r` (zero when r ≤ 1; always beneficial for r < 1).
Phase II table: granite-1B B=182.85 MB, T_x=30.0 ms, T_base=7.7 ms, r=3.88, A=79.5%,
B=74.3%, measured 73.4–100%; full 35B 611.5 MB, 100.4 ms, 45.1 ms, r=2.23, A=69.0%,
B=55.1%, never; REAP 454.2 MB, 74.6 ms, 79.6 ms, r=0.94, A=48.4%, B=0%, measured positive
already at 42.7%. Phase III with L=6.09: REAP r=0.94/B=0 measured ≤42.7%; full 35B r=2.23/B=
55.1 measured never (max 21.9%); granite-3B r=3.42/A=77.4/B=70.8 measured 58.7–73.4%; OLMoE
r=3.64/A=78.4/B=72.5 measured 55.1–68.8%; granite-1B r=3.77/A=79.1/B=73.5 measured 73.4–100%.
Form B fits level better; rank inverted (granite-3B r=3.42 mid 66.1% vs OLMoE r=3.64 mid
61.9% vs granite-1B r=3.77 mid 86.7% not monotone) → calibrated band, not law.
Implication for any model: cache can help only when miss penalty `(1-coverage)·B/L` is small
relative to token time (`T_base`), or when misses are hidden (CPU-share, overlap, pipeline).
Assumptions: uniform expert bytes, independent per-token routing, mean-rate reasoning, no
overlap, same token cost across hit/miss; ignored expert loads from other layers, OS page
cache, and routing skew.

**Extension relevant to December (not fitted)**: with CPU-share fraction s and CPU expert
throughput R_cpu, effective miss cost ≈ `(1 − s)·B/L + s·B/R_cpu_eff(1−overlap)` and CPU
share may hide latency behind GPU work. Effective `T_x` in b13689 is thus lower than B/L, so
break-even coverage falls (consistent with Qwen3.6 15.7% win and Qwen4 18.5% win). This is a
hypothesis, not measured; no hit-rate/counter instrumentation exists in the build.

### 10.3 Draft/speculative decoding acceptance

For draft length n with acceptance rate α per position and verify cost, expected tokens per
verify step ≈ sum_{i=0..n} α^i; speedup = E[tokens]/ (1 + n·c_draft/c_main ...). Empirically
higher n raises total accepted drafts but often lowers per-position acceptance and raises
verify/decode overhead. This explains Qwen4 n2 best (α≈75%), Gemma n4 best (α≈55% at prose,
92/133 for long prompt), gpt-oss EAGLE3 n4 α≈25–30% loses, and Strata DFlash2 default spec 6
with conf 0.35 wins over forced spec 2 with conf 0.5–0.8.

### 10.4 Memory budgets

- VRAM ≈ engine/dense weights on GPU + KV cache + MoE cache + drafter (+ workspace).
  Qwen4 llama.cpp: 6.65 GB at cache 3072 (exps CPU), 7.44 GB at ub2048; Strata: 6.49–6.54 GB
  total with packed trunk/pack/ngram split (mostly host RAM + SSD ngram table). Gemma 26B:
  2.65 GB at cache 0, 5.76–5.87 at 3072, 6.27–6.40 at 4864 on Unsloth; mainline 7.38 at 4864
  and 7.89 at 5376.
- RAM ≈ host experts + mapped weights + buffers + desktop. Watchdog 55 GB; pinned Qwen4
  `-lm none` tripped 55.1 GB (desktop + pinned experts), auto cache fit stayed ~42–52 GB.
- KV: January/October measured hybrid KV 32 KiB/token for Qwen3.5-9B (q8 KV halves to ~?)
  vs dense; Qwen4/Gemma use q8_0 KV in llama.cpp; Strata `--kv int8 --kv-resident 20480`.
- Disk: Qwen4 UD-Q3_K_XL 30.88 GB vs ISTA IQ3_XXS trunk 15.54 GB + ngram 21.76 GB + Strata
  pack/trunk (~1.87 GB) + DFlash2 0.21 GB; Gemma 26B 14.25 GB + MTP 0.25 GB.

### 10.5 Roofline / bandwidth (October compressed-resident and deployment)

Decode at batch 1 is memory-bound: token time ≥ bytes read / achievable bandwidth. October
calibrated achievable ~233–250 GB/s read/write, ~181–223 GB/s decode traffic; bf16 Qwen3-1.7B
effective 165 GB/s (66%); DF11 unfused reads 7.55 GB/token (1.92 compressed + 2.82 write +
2.82 read) vs 3.44 GB bf16 → 2.20× bytes → 2.32× slower; fused 4-bit kernel 5.91 ms vs bf16
13.32 with traffic floor 3.15; NF4 1.24 GiB but damaged quality. October entropy bounds:
bf16 residual 0.9%; int4 code entropy 3.1244 bits → 21.9% compressible by entropy coding.
These formulations are directly reusable for the paper's track A, distinct from cache model.

---

## 11. Limitations and threats to validity

**Internal/external validity (all phases):**
- Single machine, single OS/driver/laptop, single user; results do not generalize to desktop
  GPUs (higher TDP/VRAM), AVX-512 CPUs, Linux/WSL, or newer drivers without re-measurement.
- **CPU-load confounding**: decode with CPU-resident experts varies strongly with external CPU
  load (same Strata config 45–103 tok/s; Qwen4 b13689 38 vs 53–57 across windows; busy-CPU
  paired run 54 vs 92 prose). Clean-window checks catch Ollama/VRAM tenants but not CPU load
  or non-Ollama RAM spikes (one H3 repeat). Prefill/TTFT are much more stable.
- **Session drift**: ±10–20% between sessions even within same hardware window; October paper
  documented between-session cached mid-range spread up to 6.4×. Across-phase absolute
  comparisons without controlled baseline are unsafe; we bracket with A-B-A-B/ABBA where
  possible.
- Small output lengths: long3k/long8k generate 15 tokens (some earlier 8), so decode-after-
  prefill numbers are noisy and should not be overinterpreted; prefill and TTFT reliable.
- Repeat counts: most arms run once (Phase II/III), with key baselines repeated; decode diffs
  under ~10–15% are within noise. Only large effects (2× prefill, 2.2× MTP, ±40% flags) are
  conclusive.
- Quality suite only 10 deterministic tasks, one sample each; top configs 9/10 and small models
  7–10/10 show weak discrimination; `logic_boxes` and `math_train` fail even in final configs.
  No MMLU/HumanEval/long-context benchmark; no seed variation/perplexity. Conclusions about
  "quality preserved" are indicative only.
- Quantization confounds engine/model comparisons: Qwen4 UD-Q3_K_XL (llama.cpp) vs ISTA
  IQ3_XXS (Strata/llama.cpp) differ in quant and engine; IQ3_XXS retained 9/10 but no direct
  quality comparison on broader tasks.
- No instrumentation: hit rate, CPU/GPU expert split timing, PCIe traffic during December not
  logged; mechanism claims inferred. Cache flags semantics approximate (Unsloth >4864 clamp);
  Strata `args --spec 2` ignored was discovered late; config JSON paths are machine-absolute.
- External validity of cache results: MoE routing changes model to model; December new models
  (Qwen4, Gemma 26B, Inkling, gpt-oss) not in October five-model curve; no cross-fit of r.
- Build/dependency drift: Unsloth b13656 portable build assembled by copying CUDA DLLs from
  b13689; Strata 0.1.93 removed in cleanup (0.1.94 retained); old b11537 runtime removed;
  historical configs pointing to removed paths may not run as-is.
- Contamination: earlier Phase I runs occurred while external `prediction-engine` Ollama
  benchmarks ran; contaminated arms identified, excluded, kept in JSON/logs for transparency.
  One Qwen4 quality run 0/10 due to external CUDA OOM. Some early un-run arms (gptoss ncmoe10/
  EAGLE3 n1/n2, Bonsai p-min off, q4_mtppmin) remain unanswered.
- No compiler/CUDA toolkit: blocked pruning, custom builds, custom kernels, KQP kernel
  (needs ≥28 SMs), NemoChonk feasibility tuning.
- Watchdog limits exploratory configs (pinned Qwen4, large cache/ub combos, NemoChonk).
- Single 55 GB RAM ceiling with desktop baseline ~27 GB means models whose RAM+VRAM exceeds
  ~55 GB cannot be tested regardless of disk.

**Construct validity:** decode tok/s measured from llama.cpp server timings (predicted_ms)
includes speculative acceptance; prefill from prompt_per_second; TTFT from streaming first
chunk, compare across differing prompt tokenization (server count shown in logs); `prose`
prompt itself asks about RAM/GPU weights, which may bias routing toward expert-heavy layers
(mild self-reference) and makes the model's output unusually on-topic; quality tests partially
overlap benchmark prompt (`math_train` same as `reason` prompt but short). VRAM peak from
sampling nvidia-smi may miss sub-second peaks; RAM peak from process tracking; `watchdog`
kills at 55 GB and records peak.

---

## 12. Final V1 configurations, startup, verification

### 12.1 Recommended configs (paths under `december-v1/final_configs/`, startup scripts under `december-v1/scripts/`)

Paths inside JSONs are absolute for this machine's `work/` layout; adjust root when relocating.
**Note:** final `config_strata_final_p8192.json` has `cwd` set to
`runtime/strata_q4lite_0194` and log `logs/strata_engine_phase3_0194.log`.

1. **Qwen4 35B-A3B optimized — Strata (fastest, long prompts)**
   - Engine: Strata q4-lite 0.1.94 (`runtime/strata_q4lite_0194/strata.exe`).
   - Model: `models/ista_qwen4_iq3xxs/` (trunk.gguf 15.05 GiB, pack/, expert-profile.bin,
     ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf 21.76 GB, dflash2/ 213 MB).
   - Config: `final_configs/config_strata_final_p8192.json`: `--pack .../strata/pack --native
     .../trunk.gguf --native-dense-gguf .../trunk.gguf --ple-gguf .../ngram/...gguf --ple-io
     direct --expert-profile .../expert-profile.bin --expert-cache auto --prefill 8192 --spec 2
     --max-context 32768 --kv int8 --kv-resident 20480 --pool-workers 6 --prompt-cache 0
     --conversation-cache-mib 0`, `drafting: dflash2`, `STRATA_NO_ARENA_THP=1`; note `--spec 2`
     is ignored and engine default spec 6/conf 0.35 applies. Use `config_strata_final_p4096.json`
     for short decode-heavy usage (`--prefill 4096`).
   - Request body: `{"model":"...","messages":[...],"temperature":0,"max_tokens":...,"reasoning_effort":"off"}`.
   - Startup script: `scripts/serve_final_strata.ps1` (runs `serve/server.py --engine strata
     --config final_configs/config_strata_final_p8192.json --port <Port>`; default `-Port 8080`,
     optional `-Config` for the p4096 profile. Pass `-Port 8111` to match the verification run).
   - Measured/verified 25 Dec: prose 79–103, code 70–96, long3k 48–74 (noisy 15 tok), prefill
     long3k 1706–1910, long8k 2266–2367, TTFT 2.54–2.64 s, VRAM 6491–6537 MiB, RAM 42.7 GB,
     quality 9/10 (logic_boxes). Live test after cleanup: `"STRATA_OK.\n\n2 + 2 = 4."`, 14 tok
     in 202 ms (69.2 tok/s cold), VRAM 6493 MiB, health ok (`logs/verify_serve_strata_resp.json`).

2. **Qwen4 35B-A3B fallback — llama.cpp Unsloth b13656**
   - Engine: `runtime/unsloth_b13656/llama-server.exe` (Unsloth fork b13656-mix-68a3149,
     CUDA 12 portable, DLLs from b13689).
   - Model: `models/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf` (+ shard 2), MTP built-in.
   - Args: `-fa on -np 1 -b 2048 -ub 512 -t 8 -ot exps=CPU,per_layer_token_embd=CPU -ctk q8_0
     -ctv q8_0 --moe-cache-mib 3072 --moe-cache-cpu-share 0.90 --spec-type draft-mtp
     --spec-draft-n-max 2 -c 32768 --jinja --offline --host 127.0.0.1 --port 8113` (plus
     `--chat-template-kwargs` via env `LLAMA_ARG_CHAT_TEMPLATE_KWARGS='{"enable_thinking":false,"reasoning_effort":"off"}'`;
     direct CLI quoting fails under Windows PowerShell 5.1).
   - Script: `scripts/serve_final_qwen4_llamacpp.ps1` (default port 8080; `-Port 8113` used for
     verification). Verified: `"QWEN4_OK.\n\n2 + 2 = 4."`,
     16 tok at 35.7 tok/s cold, VRAM 6363 MiB, health ok (`logs/verify_serve_qwen4_resp.json`).
   - Measured: prose ~45 (45.1 in matched run; 51–58 mainline session), long3k prefill 809.7
     vs 380–383 mainline (2.13×), VRAM 6471–6793 MiB, RAM ~43 GB, quality 9/10 (same suite).
   - Use `-ub 1024` (+50% prefill) for prefill-heavy prompts; avoid `-ub 2048`.
   - Alternative Strata config p4096 for short decode; llama.cpp ISTA IQ3_XXS not recommended
     (slow CPU dequant).

3. **Gemma 4 26B-A4B optimized — Unsloth b13656**
   - Model: `models/gemma4_26b/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` + `MTP/mtp-...Q4_0.gguf`.
   - Args: `-fa on -np 1 -b 2048 -ub 512 -t 8 -ot exps=CPU -ctk q8_0 -ctv q8_0 --moe-cache-mib
     4864 --moe-cache-cpu-share 0.90 -md .../MTP/mtp-gemma-4-26B-A4B-it-Q4_0.gguf --spec-type
     draft-mtp --spec-draft-n-max 4 -c 16384 --jinja --offline --host 127.0.0.1 --port 8112`.
   - Request body thinking off: `chat_template_kwargs: {"enable_thinking": false}` (env
     `LLAMA_ARG_CHAT_TEMPLATE_KWARGS='{"enable_thinking":false}'` in script).
   - Script: `scripts/serve_final_gemma26.ps1` (default port 8080; `-Port 8112` used for
     verification). Verified: `"GEMMA_OK. 4"`, 8 tok at 41.4 tok/s
     cold, VRAM 6217 MiB, health ok (`logs/verify_serve_gemma_resp.json`).
   - Measured: prose 77.9–78.0, code 83.3–83.7, long3k prefill 1072–1077, VRAM 6269–6395 MiB,
     RAM ~39.5 GB, quality 9/10 (math_train only). Effective cache clamp ~4864 MiB (higher
     requests give no extra VRAM/speed). Mainline b13689 alternative: cache 5376 (7891–7901
     MiB, 77.2/79.1), but Unsloth is faster and uses 1.1 GB less VRAM.

### 12.2 Startup script usage (Windows PowerShell)

The scripts resolve paths relative to their parent directory (`$root`), so they must be run
from the `work/scripts/` copies (or a relocated directory with the same `models/`, `runtime/`,
`final_configs/` layout). All three were run and checked with live HTTP requests after fixing
JSON quoting; default port is 8080, and the verification runs used `-Port 8111/8112/8113`:
```
powershell -ExecutionPolicy Bypass -File work\scripts\serve_final_strata.ps1 -Port 8111
powershell -ExecutionPolicy Bypass -File work\scripts\serve_final_gemma26.ps1 -Port 8112
powershell -ExecutionPolicy Bypass -File work\scripts\serve_final_qwen4_llamacpp.ps1 -Port 8113
```
Each script starts the server and streams/prints a sample or waits for health; stop the server
when done. `nvidia-smi --query-gpu=memory.used --format=csv,noheader` returns 0 MiB after
stop. Common pitfall fixed: on Windows PowerShell 5.1, passing `--chat-template-kwargs
'{"enable_thinking":false}'` to native exe strips inner quotes and fails with
`json.exception.parse_error.101`; use the environment variable `LLAMA_ARG_CHAT_TEMPLATE_KWARGS`.

### 12.3 Retained files (after cleanup)

- Models kept in `work/models/`:
  - `ista_qwen4_iq3xxs/` — trunk.gguf (~15.05 GiB), pack/ (~1.87 GB dense part + tokenizer),
    expert-profile.bin, ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf (21.76 GB), dflash2/ (213 MB).
    (The separate 15.5 GB file `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` in that
    directory is not used by the Strata config or final startup scripts; deleted in cleanup as
    redundant with trunk.gguf / downloadable. If a future llama.cpp IQ3_XXS run is needed, the
    file can be re-downloaded from ISTA-DASLab/QuantFactory repo; `phase2/strata/prepare_qwen4_ista.sh`
    regenerates the Strata pack if required.)
  - `Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf` + `...-00002-of-00002.gguf` (llama.cpp
    fallback, 30.88 GB total).
  - `gemma4_26b/` — gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf (14.25 GB) + MTP/ (252 MB).
- Runtimes kept: `runtime/unsloth_b13656/`, `runtime/strata_q4lite_0194/`,
  `runtime/strata_src/` (Strata-main terminal/server.py invoked by serve_final_strata.ps1).
- Configs/scripts: `work/final_configs/`, `work/scripts/` (all harness + serve scripts),
  `work/research/` (landscape + paper full text), reports/logs/bench runs.
- Deleted in cleanup (after repo push): all other models (Inkling, Qwen3.5-9B, Qwen3.6-35B,
  Bonsai, dflash Q4_K_M, dspark, eagle3, Gemma 12B + 2 MTP copies, gpt-oss-20b,
  mtp-gemma-4-12B.gguf), other runtimes/zips (`b11537` + zip, `bonsai` + zip, `b13689`,
  `strata_main`, `strata_q4lite` 0.1.93, `strata_dl`, `strata_dl0194`, `unsloth_dl`,
  `cudart12.zip`, `llama-cuda12.zip`), unused IQ3_XXS standalone GGUF, `scripts/__pycache__`.
  Old configs/logs that refer to removed runtime paths (`runtime/b13689`, `strata_q4lite`,
  `b11537`, etc.) are preserved as historical artifacts; to reproduce phases II/III exactly,
  re-download those builds/models per `REPRODUCE_V1.md` / landscape sources.

---

## 13. Artifacts, raw JSON, scripts, reproduction

All paths relative to the December working directory (`work/`, consolidated in repository
`december-v1/`). Do not edit raw JSONs; each file records provenance and timestamps.

### 13.1 Directory map (repository `december-v1/`)
- `RESEARCH_HANDOFF.md` — this document.
- `V1_REPORT.md`, `PHASE2_REPORT.md`, `PHASE3_REPORT.md`, `REPORT.md` — phase and consolidated
  reports; `REPRODUCE_V1.md` — reproduction guide; `EXPERIMENT_LOG.md`, `PROGRESS.md` — log/state;
  `PHASE2_PLAN.md`, `PHASE3_PLAN.md` — plans; `final_configs/README.md`.
- `research/` — `CURRENT_RESEARCH_LANDSCAPE.md`, `paper_fulltext.txt` (October paper full text).
- `scripts/` — `bench.py`, `bench_strata.py`, `run_clean.py`, `quality.py`, `quality_strata.py`,
  `final_tables.py`, `audit_numbers.py`, `serve_final_strata.ps1`, `serve_final_gemma26.ps1`,
  `serve_final_qwen4_llamacpp.ps1`, plus Phase I/II helper scripts (`serve_*.ps1`,
  `download_*.ps1`, `prepare_*`, etc. as present).
- `bench/arms_*.json` — arm definitions (all experiments), `bench/runs/*.json` — raw results
  (173 JSONs, ~2.7 MB), `bench/anatomy/` — model layout notes; `phase2/strata/`,
  `phase3/strata/` — Strata configs; `final_configs/` — frozen final configs/arms;
  `logs/` — 450 files/3.6 MB of run logs (`*.out`, `*.json`, `.strata.log`, verify outputs).

### 13.2 Raw JSON index by experiment

**Phase I (24 Dec)**
- `qwen4_clean_merged.json` — Qwen4 early clean sweep (base/cache sizes/MTP n/threads/fit).
- `qwen4_auto_merged.json` — Qwen4 CPU-share sweep (s000/s050/s075/s090; s095 contaminated).
- `qwen4_extras_merged.json` — Qwen4 extras (ub1024/ub2048, dflash2 Q4_K_M, t6, no-op-offload,
  repeats of base/cache arms). Arms names in `bench/arms_qwen4_extras.json`.
- `qwen4_long.json` — Qwen4 long8k (prefill 436, TTFT long3k 12.94 s).
- `qwen36_merged.json` — Qwen3.6 old (b11537) vs new (b13689) runtime, cache 2048/3072/4096,
  share 0/0.85.
- `dense_v2_merged.json` — Qwen3.5-9B ub512/4096; Gemma 4 12B base/MTP4/MTP6/q8 KV.
- `bonsai_merged.json` — Bonsai 2.5 27B base/MTP3 16K/32K.
- `gptoss_merged.json` — gpt-oss-20b all-CPU/ncmoe12/ncmoe16/EAGLE3 variants.
- `inkling_merged.json` — Inkling-2-Mini base/share0/cache2304/4096/t8/DSpark n2/n3.
- `quality_clean.json`, `quality_qwen4.json` — quality suite (first Qwen4 0/10 OOM, clean 9/10;
  gpt-oss/Bonsai/Gemma12/Qwen3.5).
- `logs/...` corresponding server logs and run outputs.

**Phase II (24–25 Dec)**
- `phase2_strata_base_df2.json`, `phase2_strata_specsweep.json`, `phase2_strata_tune.json`,
  `phase2_strata_paired.json`, `phase2_strata_final.json`, `phase2_strata_paired2.json`.
- `phase2_quality_strata_df2_s2.json` — Strata quality 9/10 (logic_boxes).
- `phase2_h2_share_hybrid_merged.json`, `phase2_h2b_hybrid_reps_merged.json` — H2.
- `phase2_h3_ubatch_merged.json` — H3 (contains contaminated `q4_ref[1]` repeat).
- `phase2_h4_unsloth_merged.json`, `phase2_h4c_unsloth_fit_merged.json` — H4.
- `phase2_h5_gemma26_merged.json`, `phase2_h5b_gemma_cache_merged.json`,
  `phase2_h5c_gemma_tune_merged.json`, `phase2_quality_gemma26.json` — H5.
- `phase2_h6_ista_merged.json`, `phase2_quality_ista_llamacpp.json` — H6.
- `phase2_h8_mtp_merged.json` — H8.

**Phase III (25 Dec)**
- `p3_engine_ab.json` — Strata 0.1.94 vs 0.1.93 ABBA.
- `p3_strata_flags.json`, `p3_strata_flags2.json` — P3-H2 rounds 1/2.
- `p3_gemma.json` / `p3_gemma_merged.json`, `p3_gemma_unsloth.json` /
  `p3_gemma_unsloth_merged.json`, `p3_gemma_unsloth2.json` / `_merged.json` — P3-H3.
- `p3_qwen_unsloth.json` / `_merged.json` — P3-H4.
- `p3_quality_gemma_unsloth.json`, `p3_quality_strata_final.json` — final quality.
- `verify_serve_*.{out,json}` in `logs/` — live verification of final serve scripts (after
  startup, before cleanup; details Section 12.1).

### 13.3 Reproduction commands (from `work/` or `december-v1/`, Python 3.13 + requirements as
installed; paths in configs/arms are absolute and may need root update if moved)

- **One-line summary of any merged JSON**: `python scripts/final_tables.py bench/runs/<tag>.json`.
  Compact audit: `python scripts/audit_numbers.py bench/runs/p3_engine_ab.json ...`.
- **Strata benchmark** (uses clean-window checks, 55 GB ceiling):
  `python scripts/bench_strata.py --arms final_configs/arms_final_strata.json --sequence
  strata_final --tag check_strata --prompts prose,code,long3k,long8k --max-tokens 128 --ttft`
  Config: `final_configs/config_strata_final_p8192.json` (absolute exe/model/ngram paths).
- **llama.cpp benchmark**:
  `python scripts/run_clean.py --arms final_configs/arms_final_gemma26_unsloth.json --sequence
  gemma26_unsloth --tag check_gemma --prompts prose,code,long3k --max-tokens 128 --retries 2
  --server runtime/b13689/llama-server.exe` (per-arm `server` selects `runtime/unsloth_b13656`
  for the Unsloth arm; harness still requires the `--server` default path, so use an existing
  path or copy; historical command used b13689 path before cleanup). For Qwen4 fallback use
  `final_configs/arms_final_qwen4_llamacpp_unsloth.json`.
- **Quality**: `python scripts/quality.py --models final_configs/arms_final_gemma26_unsloth.json
  --tag check_quality --warmup 320`; `python scripts/quality_strata.py --config
  final_configs/config_strata_final_p8192.json --tag check_quality_strata --warmup 320`.
- **Direct startup** (also see scripts): Strata `python serve/server.py --engine strata
  --config final_configs/config_strata_final_p8192.json --host 127.0.0.1 --port 8111
  --no-api-key` from `runtime/strata_src/Strata-main/terminal`; llama.cpp commands exactly as
  in `scripts/serve_final_gemma26.ps1` and `serve_final_qwen4_llamacpp.ps1`.
- **Model acquisition**: download scripts in `scripts/` (Phase I/II) and sources in Section 14;
  old JSONs are raw evidence; regenerating exact old runtime results needs the old binaries
  (deleted in cleanup; sources/links in landscape file). `phase2/strata/prepare_qwen4_ista.sh`
  documents ISTA Qwen4 Strata preparation.
- **Environment**: Windows 11, CUDA 12.4-capable driver 566.14 (CUDA 12.7), no compiler/CUDA
  toolkit, Python 3.13 with `requests`/`numpy`/`psutil`/`pynvml` (plus torch 2.14.1+cu126,
  transformers 4.57.6, Triton 3.8.0, dfloat11 0.5.0, cuPy 14.2 for October track A only).
  Node not needed. PowerShell 5.1 for `.ps1` scripts.
- **Logs**: each `bench/runs/<tag>*.json` is paired with `logs/<tag>*/<arm>_*.log` or
  `.strata.log`; server stderr included. For Strata engine logs see
  `logs/strata_engine_phase3_0194.log` etc.

### 13.4 October artifacts (original repository, preserved)
`experiments/` with `EXPECT_CACHE_AND_REAP.md`, `MOE_35B_RESULT.md`, `FINDINGS.md`,
`RESULTS.md`, `PAPER_PACK.md`, `EXPERT_CACHE_AND_REAP.md`, `REPORT_ollama_and_wastes.md`,
`INDEX.md`, raw `experiments/runs/*.json`, scripts (`bench_*.py`, `harness.py`, `df11_*`,
`fused_decode_gemv.py`, etc.); `research/litreview_pass1.md`; `research-agent/REPORT.md` and
`research/round7_final_dossier.md` + rounds; paper PDF and `paper_fulltext.txt`; `scripts/`
October tools. The October paper's full numerical tables and proofs/caveats are in
`paper_fulltext.txt` (use it as the authoritative October source; this handoff's Section 5 is
a faithful summary).

---

## 14. External sources and developments (for related work and citations)

**Primary October paper internal refs:** Shazeer 2017 (arXiv 1701.06538); Fedus et al. Switch
Transformers (arXiv 2101.03961); Jiang et al. Mixtral (arXiv 2401.04088); Lepikhin et al.
GShard (arXiv 2006.16668); llama.cpp GitHub repo and PR/issue list below; REAP (arXiv
2510.13999); OLMoE (arXiv 2409.02060); Granite 3.0 model cards (IBM, 2024); RapidMoE
(arXiv 2610.01265); DynaExq (arXiv 2511.15015); FreeToken (arXiv 2608.16157); DAO-Agent
(arXiv 2403.17927); Dynamic-DAO (arXiv 2508.10898). December landscape file adds:
Unsloth Dynamic 2.0 GGUFs docs/blog; PrismML ternary repos; NemoChonk Mistral 5 Nano Preview;
Qwen4 release; llama.cpp PRs #33963, #33473, #33698, #33612, #33130, #35512, #35740, #35646,
#33248, #35724; Strata/atomic-engine releases v0.2.42 (`strata-q4-lite-0.1.94`) and earlier;
Unsloth build `app-b13656-mix-68a3149`; community 8 GB/16 GB reports on r/LocalLLaMA.

**October cache/link community sources:** llama.cpp issue #20757, commit cd9a2bd, discussion
#28248 (memoriaru RFC), Vulkan Gemma 4 26B-A4B report (RX 9070 XT), KTransformers, offline LFU
simulation (kisasexypantera94), 5090 report (JigSawPT), freenode LRU fork, MoE cache PR claim,
SSD streaming #27149, Guanaco Metal LRU, PRs #27861/#25294/#21614/#21620/#24524.
URLs/citations are listed in the October paper's References and the landscape file's
"Primary sources (Dec 24, 2026)" section; use those lists directly when building the paper
bibliography.

**Track A October sources:** DFloat11 repo/README/code docs (and `dfloat11` 0.5.0); NF4
(bitsandbytes); Triton; October `research/litreview_pass1.md` components (ZipServ, arXiv
2603.17435; "Approaching Shannon Bound..." arXiv 2606.15789; SplitZip; FLUTE; Marlin/Machete;
LiquidGEMM; GLOWQ; TileFuse; Unweight; ZipNN; LMC; NeuZip; DietGPU; NVIDIA B200 decompression
engine; hybrid JIT-CUDA graph); `round7_final_dossier.md` (BitStack, EOQ, ECQ, VPTQ, EXL3,
llm-compressor → vLLM Marlin/Machete, SqueezeLLM).

**Track C/deployment sources:** Gemma 4 QAT model card and tech report arXiv 2607.02770;
Unsloth Gemma 4 release notes; WDDM sysmem fallback docs; KV quantization community benchmark
(DGX Spark/KV cache report); engines (llama.cpp server, ExLlamaV3/tabbyAPI, vLLM, SGLang,
TensorRT-LLM, TurboQuant fork, ik_llama); KV methods (StreamingLLM, H2O, SnapKV, PyramidKV,
ChunkKV, KIVI, QServe/QoQ, TurboQuant, TriAxialKV, UltraQuant); quantization (GPTQ, AWQ,
OmniQuant, QuaRot/SpinQuant, BitNet b1.58, Unsloth Dynamic v3); Silicon Showdown
(arXiv 2605.00519). These are **external claims**; paper must cite, not present as ours.

**Important:** verify any external arXiv/URL/commit against primary source before submission;
the project's notes were compiled from web searches during research and may contain dated
links. The raw December landscape file includes the exact URLs discovered then; link/venue
checks for the bibliography remain a paper-preparation task.

---

## 15. Remaining research opportunities (V1 future work)

1. **Re-fit October r-model on llama.cpp v1.2 + CPU-share**: instrument cache hit rate
   (possible via llama.cpp logs/PRs), CPU/GPU expert time, effective upload cost; add share s
   and overlap term; test 5–10 MoE models at varying share and cache size; explain Qwen4 vs
   Qwen3.6 difference at share 0.
2. **Unsloth b13656 vs mainline mechanism**: isolate layer-major batching, KV layer sharing,
   other patches with matched flags and model pairs; test new builds after b13709 (DFlash2
   graph reuse #35740, shared-expert overlap #35512, ClassLRU #35646, disk tier #33248).
3. **Strata deeper tuning**: expert profile/hit-rate instrumentation, understand auto slot
   allocation (2286–2287 slots / 2.52 GiB), why DFlash2 spec 6/conf 0.35 wins; test newer
   Strata builds (v0.2.42+), native `.strata` pack vs GGUF+pack+ngram; quality on broader
   suite. Fixed-length codec from October (int4 entropy 21.9% headroom) remains untested
   inside Strata/llama.cpp; could combine with cache.
4. **NemoChonk Nano 95B-A7B** on ≥96 GB RAM or ≥16 GB VRAM with `strata-nemochonk` 0.1.94;
   measure quality vs IQ2/IQ3 tiers and speed; current 8 GB laptop can't meet watchdog.
5. **Pruning / expert skew**: with compiler/CUDA toolkit and BF16/FP16 weights, run
   moe-scalpel/REAP-style pruning + requant, profile routing on Qwen4/Gemma; combine with
   Strata cache placement. October REAP quality loss suggests re-evaluate on 10-task suite.
6. **Quality and long-context evaluation**: current 10-test suite too small; add MMLU/GSM8K/
   HumanEval-style tasks, multi-seed, needle at 16K–64K, agentic/tool tasks; measure quant
   (Q3/IQ3_XXS/QAT4) and engine differences properly.
7. **Interactive/agentic**: prompt cache (Strata `--prompt-cache`, llama.cpp cache reuse),
   speculative streaming, concurrency `-np`, long-context prefill scaling beyond 12.8k, TTFT
   under multi-turn; test `--spec-long-ctx`, suffix drafting.
8. **Draft strategies**: DFlash2 selq4 vs MTP vs ngram under CPU-share; tune `--draft-conf`,
   `--spec-draft-p-min` when supported; Inkling DSpark; Bonsai MTP p-min 0 hypothesis.
9. **Dense alternative**: 14B class on 8 GB with q4 + q8 KV or 16 GB card with Gemma 26B full
   cache; test 16 GB VRAM frontier and Strata/Unsloth auto placement.
10. **October tracks**: lossless/fused decode-in-GEMV (DF11/4-bit) to production runtime;
    fixed-length entropy codec inside GEMM; test on Qwen3-1.7B/4B with quality/PPL; hybrid
    KV and long-context coherence (October found +74% Ollama policy, 32 KiB/token Qwen3.5).
11. **Documented unrun Phase I arms**: gpt-oss ncmoe10 and EAGLE3 n1/n2; Bonsai MTP with
    `p-min 0` (manual 62.7 tok/s hint); `--spec-draft-p-min` on Qwen4; constrained by external
    tenant at end of Phase I; re-run clean if desired.
12. **Cleanup follow-up**: old runtime versions deleted; if exact historical reproduction is
    needed, re-download b11537/b13689/Strata 0.1.93/Unsloth zip/bonsai fork using links in
    `research/CURRENT_RESEARCH_LANDSCAPE.md`. Final configs only need retained files in
    Section 12.3.

---

## 16. Corrections, errata and integrity notes found during handoff

1. **`config_strata_final_p4096.json`** originally had `--prefill 8192` (copied from p8192).
   Fixed during handoff to `--prefill 4096`; `cwd` in both final Strata configs updated from
   `runtime/strata_q4lite` (0.1.93) to `runtime/strata_q4lite_0194`; p4096 log
   `logs/serve_final_strata_p4096.log`.
2. **Strata `--spec 2` ignored**: config JSON `args` lacks `user_args`, so engine ran default
   `--spec 6 --draft-conf 0.35`; labels `df2_s2` in Phase II file names are historical.
   Forced spec 2 via `user_args` was tested only in specsweep and was slower (42–44 prose).
3. **`p3_gemma_unsloth2_merged.json` acceptance numbers**: Unsloth cache0 prose draft acceptance
   is **84/168** (not 86/157); cache3072 prose is **86/162** (not 86/157); the 86/157, 92/133
   values belong to cache >4864 arms. Speed/VRAM values unchanged. The Phase III report table's
   c0/c3072 acceptance columns were copied from c4864; corrected here.
4. **`phase2_strata_specsweep.json` / report language**: "df2_s2 79.1 tok/s" was variance;
   report text in PHASE2_REPORT has the correction; earlier note in V1_REPORT corrected too.
5. **`audit_numbers.py`** initially crashed on `ttft_long3k` being a dict; fixed to read
   `ttft_s`; used to re-verify Strata engine/flag tables, Gemma/Qwen Unsloth tables, Phase I
   sweeps and Phase II tables. Values in reports match raw JSON except the acceptance column
   noted above.
6. **`phase2_h3_ubatch_merged.json` `q4_ref[1]`** is a contaminated late baseline repeat
   (prose 0.0, prefill 0.2/21.4, RAM 51 GB) and must be excluded; the non-contaminated H3
   baseline values are 53.7/43.8/prefill 377 (from Phase I `qwen4_extras` q4_base_t8, same
   session) and the report's quoted `q4_ref[0]`.
7. **Qwen4 quality first run 0/10** was an external CUDA OOM (CUDA error during test 1 with
   external GPU tenant), not a model failure; clean rerun 9/10 in `quality_qwen4.json`.
8. **Qwen4 Phase I early sweeps** (`qwen4_clean_merged`, `qwen4_auto_merged`) have arms whose
   decode fell under CPU load (e.g. q4_base_cpu 8.6 vs 25.3, cache2304 20.0 vs 45.1, s090
   long3k 19.6); report notes them as load-sensitive; later clean `qwen4_extras` session gives
   the authoritative best (53.7/51.4 prose). s095 contaminated (RAM 55.1 GB + external runner).
9. **Qwen3.6 `new_cache3072_s0` draft accept** JSON has `draft_n/draft_n_accepted` for warmup
   or generation; use reported prose/long3k decode and prefill; draft column in the summary table
   was omitted where not comparable.
10. **`p3_strata_flags.json` head-alias arm failed to load** (needs `--short-read 0`); kept in
    JSON with empty metrics; round 2 `p3_headalias0` is the loaded test.
11. **Report table order/labels**: `p3_gemma*` files produced by `run_clean` are merged; raw
    `p3_gemma.json` etc. single-arm files; `bench_strata.py` writes single files without
    `_merged`; `V1_REPORT` "est. TTFT Gemma ~4.5 s" is estimated (not directly measured; Gemma
    TTFT not part of bench runs) — treat as unmeasured estimate; Strata TTFT measured directly.
12. **Storage cleanup**: removed `runtime/strata_q4lite` (0.1.93) and `runtime/b13689`, etc.;
    archived configs referencing them are historical and not runnable without re-download;
    final configs/scripts use retained runtimes only. See Section 12.3 and Section 17 for
    post-cleanup verification.
13. **Startup script paths**: the repo copies under `december-v1/scripts/` resolve `$root`
    relative to the script's parent. Use the retained `work/scripts/` copies (or recreate the
    `models/`, `runtime/`, `final_configs/` layout alongside the scripts) for local startup;
    the repo copies are archival and will not find weights if run directly from the repo.

---

## 17. Final handoff checklist and verification log

Completed before handoff cleanup:
- All three final startup scripts fixed for Windows PowerShell JSON quoting and verified with
  live inference requests (Strata port 8111 `"STRATA_OK.\n\n2 + 2 = 4."` 14 tok in 202 ms
  (69.2 tok/s), Gemma port 8112 `"GEMMA_OK. 4"` 8 tok (41.4 tok/s), Qwen4 port 8113
  `"QWEN4_OK.\n\n2 + 2 = 4."` 16 tok (35.7 tok/s)); GPU returned to 0 MiB after stop. Logs in
  `logs/verify_serve_*`.
- Research handoff (this document) cross-checked against reports and raw JSON with
  `audit_numbers.py`; numbers in tables above match raw artifacts except errata in Section 16.
- December artifacts copied into public repository `december-v1/` (models/runtime weights excluded
  by `.gitignore`), README updated, commit `93e9020` pushed to
  `https://github.com/AbhayXplor/moe-expert-cache-study` (parent history preserved: October
  commit `2b10759`; new commit adds `december-v1/`, paper PDF, README/.gitignore changes).
- Cleanup performed only after that push: retained model/runtime files in Section 12.3; deleted
  13 non-retained model files/dirs (Inkling, Qwen3.5-9B, Qwen3.6-35B, Bonsai, dflash Q4_K_M,
  dspark, eagle3, Gemma 12B + 2 MTP copies, gpt-oss-20b, standalone IQ3_XXS GGUF), 12 non-retained
  runtime entries (b11537+zips, bonsai+zip, b13689, strata_main, strata_q4lite 0.1.93, strata_dl,
  strata_dl0194, unsloth_dl, cudart12.zip, llama-cuda12.zip) and `__pycache__`/`*.pyc`.
  `models/` went 172,510,416,383 B → 84,295,794,687 B (reclaimed 88,214,621,696 B / 82.16 GiB);
  `runtime/` went 14,860,069,211 B → 3,001,292,959 B (reclaimed 11,858,776,252 B / 11.04 GiB);
  total reclaimed **100,073,397,948 B (93.20 GiB / 100.07 GB)**. Nothing was moved to
  `D:\AI-Storage\llm-inference\` (did not exist; no valuable extra large files remained).
  No files outside the project folder were touched; unrelated projects/caches ignored.
- **Post-cleanup final verification (25 Dec 2026):** all three `serve_final_*.ps1` scripts
  re-run from `work/scripts/` against retained files with live `/v1/chat/completions` requests:
  - Strata (port 8111): health 200 `status: ok`, `"STRATA_OK.\n\n2 + 2 = 4."`, 14 tok,
    211.4 ms decode (66.2 tok/s cold), peak sampled VRAM 6493 MiB.
  - Gemma 26B Unsloth (port 8112): health 200 `status: ok`, `"GEMMA_OK. 4"`, 8 tok,
    188.4 ms (37.2 tok/s cold), peak sampled VRAM 6217 MiB.
  - Qwen4 llama.cpp Unsloth fallback (port 8113): health 200 `status: ok`,
    `"QWEN4_OK.\n\n2 + 2 = 4."`, 16 tok, 375.5 ms (39.9 tok/s cold), peak sampled VRAM
    6363 MiB.
  Each server was stopped and `nvidia-smi` returned 0 MiB. Logs: `logs/verify_after_*.out`,
  `logs/verify_after_*_resp.json`, `logs/verify_after_summary.json` (also archived in the repo).
- Repository state: `git status` clean at the final commit; remote `main` matches local HEAD;
  all October files and history preserved; no weights/runtimes/binaries (.gguf/.exe/.dll/.zip)
  tracked in `december-v1/`; 173 raw JSON runs, 450 logs and all reports/configs/scripts
  tracked. A second commit records the post-cleanup verification logs and this updated
  handoff (final commit hash in the final summary / `git log`).

**What is not included / not done:** NemoChonk 95B experiments, router pruning, pinning Qwen4
`-lm none`, custom builds/kernels, broad quality benchmarks, long-context >12.8k, and re-fit
of the October ratio model on December runtime. These are documented as future work, not
claimed as results. External source URLs should be re-checked against primary sources during
paper preparation.

*End of RESEARCH_HANDOFF.md.*
