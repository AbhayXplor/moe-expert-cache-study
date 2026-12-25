# Current Research Landscape — Local LLM Inference on an 8 GB Consumer Laptop (as of Dec 24, 2026)

Scope: developments after the previous paper (Oct 17, 2026) relevant to running the most capable open models at usable speed on an RTX 4060 Laptop 8 GB + 64 GB DDR5 + i7-13620H. Sources are listed at the end; claims from project pages/community reports are labelled as such until reproduced here.

## 1. What changed since October 2026

### 1.1 llama.cpp moved to a "v1.2" release train with a rebuilt MoE offload path
Mainline llama.cpp (b13689 / v1.2.0-dev, Dec 24, 2026) now has, among others:
- **In-graph MoE cache lookup** (PR #33963): expert captures/fills happen inside the decode graph rather than as blocking host-to-device copies between tokens.
- **Prefill scratch reused as expert cache** (PR #33473), reducingVRAM overhead.
- **Pipelined direct I/O** (#33698) and **pinned host experts with `-lm auto`** (#33612): host-resident expert weights are pinned so the CPU reads them without page-fault stalls, and uploads are asynchronous.
- **`--moe-cache-cpu-share F`**: a fraction of cache misses can be computed on the CPU from the host copy instead of being uploaded. This turns the GPU cache into a *hybrid* scheduler: GPU computes hits while the CPU computes the remaining misses in parallel.
- **`--moe-cache-fit`**: auto-selects cache size, CPU-offloaded expert layers, load mode, threads and batch sizes from free VRAM and CPU count.
- **Speculative decoding** in server: `draft-mtp`, `draft-eagle3`, `draft-dflash`, `draft-dflash2`, `draft-dspark`, n-gram variants.
- **KV cache quantization** `-ctk/-ctv q8_0` is mature; SWA options, `--swa-full`, hybrid linear-attention support for Qwen3.5/Qwen4 and Bonsai.

Implication for the previous paper: its two central caching results were measured on b11537, where cache misses were synchronous uploads and the break-even was coverage-driven (roughly one-third coverage; worse with smaller models). Under the new runtime the cost model changes: misses can overlap with GPU compute (CPU share) and host experts are pinned. A configuration with only ~15–20% expert coverage can now be much faster than the CPU-only baseline, so the old "coverage-only threshold" is not expected to transfer unchanged. This is the main falsification/reproduction experiment of this work.

### 1.2 New model families
- **Qwen4-35B-A3B** (Unsloth UD-Q3_K_XL / IQ4_XS / Q4_K_M etc.): hybrid linear + sparse attention, 1M context, 256 routed experts top-8, ~41 blocks incl. MTP head, ~16.6 GB of expert bytes in Q3_K_XL and an additional Engram per-layer token embedding table (~20B params) that should stay on CPU/SSD. Built-in MTP and DFlash/DFlash2 draft support; `reasoning_effort` levels. It is the strongest local MoE class currently fit-able on 8 GB via hybrid offload. Recent mainline merges include GDN replay instead of rollback, CUDA fusions (hyper-connection, GDN conv-state, sigmoid-scale-hc_post) and `--lazy-mode` Engram offloading.
- **Gemma 4 12B** (QAT UD-Q4_K_XL): dense 12B with a separately shipped MTP drafter (`mtp-gemma-4-12B-it.gguf`), automatic discovery in recent llama.cpp. QAT keeps quality high at ~6.7 GB.
- **Qwen3.5-9B**: dense hybrid (32 layers, full attention every 4th), 262K context, ~5.7 GB at Q4_K_M. Fast and robust; thinking-off mode works with `chat_template_kwargs.enable_thinking=false`.
- **Ternary Bonsai 2.5 27B** (PrismML, based on Qwen3.8-27B hybrid architecture): 1.76 bpw ternary (PTQ1_0), 5.93 GB file, deterministic-ish 2-bit; includes a built-in MTP draft head (accuracy-preserving to within KL ~5e-5 per vendor). Requires the PrismML fork. Vendor claims FP16-level tool calling (77.2 vs 77.7 on five agentic benchmarks) and ~82 vs 84.3 general; strong AIME/LiveCodeBench scores. Runs on stock llama.cpp only as Q2_0 (larger). This is the first serious "27B-class in <6 GB" contender.
- **Qwen3.6-35B-A3B Q4_K_M** (Unsloth, qwen35moe, 256 experts top-8, 19.57 GB experts): the exact model from the previous paper, now downloadable in one file, used here to replicate old vs new runtime results.
- **gpt-oss-20b MXFP4** (OpenAI, Apache 2.0): 21B total / 3.6B active, native MXFP4 experts (~11.3 GB), trained for reasoning and agentic use; EAGLE3 draft head available (`eagle3-gpt-oss-20b-Q8_0.gguf`, 879 MB) in llama.cpp.
- Other candidates tracked but not downloaded (budget/VRAM): newer 30–70B MoEs (Qwen4 larger variants, DeepSeek-style, GLM MoE) are too large for 8 GB with acceptable speed without router pruning; REAP/router-pruned variants of older models remain relevant mostly as research controls.

### 1.3 Quantization formats
- Unsloth **UD dynamic quants** (Q2_K_XL … Q4_K_XL) remain the practical default for big MoEs; Q3_K_XL for Qwen4 keeps weights ~31 GB while preserving quality better than uniform Q2.
- **MXFP4** is native in gpt-oss-20b and supported by recent llama.cpp; it avoids dequant overhead for that model family.
- **PTQ1_0 ternary** (Bonsai 2.5) is the most aggressive usable format: 1.75 bpw, vendor reports it beats several IQ2 builds on Terminal-Bench/SWE-bench Verified; needs PrismML fork (upstream PRs #29672/#29676 under review).
- **PQ2_0 / Q2_0** alternatives for Bonsai; Q2_0 runs on mainline but is larger/slower than PTQ1_0 per vendor.
- Low-bit KV cache: q8_0 is the safe default; q4_0 KV exists but hurts long-context accuracy except with calibration (e.g., Bonsai KV4 bias tooling); TurboQuant fork offers turbo3/turbo4 but is not mainline and was not adopted in this round.

### 1.4 Speculative decoding
- MTP draft heads are now first-class: Gemma 4 12B, Qwen4-35B-A3B (head embedded in every Unsloth GGUF; no `-md` needed), Bonsai 2.5 (built-in head), EAGLE3 for gpt-oss-20b, and DFlash/DFlash2 drafters for Qwen4 and Bonsai 2.
- DFlash2 for Qwen4 was enabled in mainline around Dec 3, 2026 (PR #33626) with the RadixArk Qwen4 DFlash2 drafter (395M params, GGUF conversions ~0.2–0.8 GB); a follow-up PR #33695 (open Dec 10–17) fixes the drafter layer signal and conversion path. Reports show very high acceptance on code (up to 87%, 1.4–2.2x decode) but collapse on prose (17%, sometimes a net loss), so drafter choice depends on workload. Best draft length commonly 3–5 (`n-max 4` fastest in published sweeps); `--spec-draft-p-min > 0` often slows DFlash2.
- 8 GB community evidence: Travellerr0x (`qwen4-35b-8gb-vram`) reports UD-IQ4_XS at 79–82 tok/s peak on Windows 11 + 8 GB VRAM + 32 GB RAM using DFlash2 (Q8/Q4 drafter) and a 3.45 GB GPU MoE cache, with 7.54 GB total VRAM; their 128K/256K profiles still get 65–69 tok/s average. BigIron's 8 GB guide (Q3-ish quant, experts in RAM, Engram on NVMe) measured no-MTP 17.9–18.6 tok/s and MTP n=2 21.5–24.2 tok/s (63–71% acceptance) — i.e., without DFlash2 the extra cache tuning matters less. GitHub discussion #33665 reports IQ2_XXS Qwen4 variants at 37–44 tok/s. Our own Qwen4 runs use UD-Q3_K_XL plus the embedded MTP head.
- MTP overhead is a second pass over the prompt (vendor shows prefill down 9–23% on NVIDIA) and extra VRAM (~0.2–0.8 GB), which matters at 8 GB; our own measurements quantify the trade-off per model.

### 1.5 Alternative engines/forks (claims, not verified here)
- **PrismML llama.cpp fork** (b12389): only practical route to PTQ1_0/Bonsai MTP; we verified it runs.
- **atomic-engine / Strata** (AtomicBot): claims ~3x faster than llama.cpp on 8 GB for large MoE via custom kernels/offload; closed/less documented, not validated here.
- **llama-cpp-turboquant (TheTom)**: TurboQuant KV cache (turbo3/turbo4); experimental, not mainline.
- **BasinKV, Zellige, KVzip forks**: KV cache compression/pruning research forks; no production-ready 8 GB win yet.
- **FreeToken / RapidMoE / SGLang Paged Experts**: research systems on paged/offloaded experts and speculative scheduling; promising for future work, but not drop-in on Windows/8 GB today.
- **Ollama 0.40.21** (installed): convenient but opaque; used only for the baseline sanity checks; all serious benchmarking here uses llama-server directly so flags and logs are visible.

## 2. Community evidence for 8 GB laptops (as reported, not yet reproduced unless noted)
- Qwen4-35B-A3B on 8 GB (BigIron guide): threads matter; `--n-cpu-moe 30/28`; keep Engram on CPU/SSD (`per_layer_token_embd=CPU`), lazy-mode auto; 19.7–21.4 tok/s; GPU expert cache was *slower* on a GTX 1070. Our warmed Qwen4 results with cache+share+MTP are 2–3x higher than that baseline, though on different hardware/quant.
- GitHub discussion #33665: IQ2_XXS Qwen4 variants 37–44 tok/s on 8 GB with tuning.
- Bonsai 2.5 27B vendor table: PTQ1_0 decode up to 189 tok/s on H200; MTP 1.5–1.8x on NVIDIA; 8 GB laptop not in vendor table. Our clean measurement: ~33 tok/s base, ~63 tok/s MTP with 6–7 GB VRAM.
- The previous paper's baseline facts we must compare against: Qwen3.6-35B-A3B Q4_K_M CPU-moe 22.02 tok/s; cache 2048 = 8.03 tok/s (−64%); REAP-48 12.56 → 39.65 tok/s at cache 5120 (+216%); PCIe 2.8→6.09 GB/s; Qwen3.5-9B via Ollama ~40.6 tok/s.

## 2b. Late-December 2026 updates (Dec 22-24, added during this continuation)
- **MoE cache is still moving fast**: PR #35512 (Dec 22, open) overlaps the shared-expert FFN with in-graph cache fills: +1.3% decode at 3300 MiB cache, hit rate 63.7%. PR #35740 (Dec 24) separates DFlash2 inject/draft graph arenas for graph reuse: +3.2-3.6% single-GPU decode. PR #35646 (Dec 23) weights ClassLRU frequency by layer visit count for looped models: +5.8-6.2% for Inkling-2-Mini, no change for Qwen4. PR #33248 adds a disk-backed host tier (`--moe-cache-host-mib`, mainline?) for experts that do not fit in RAM. PR #35724 fixes `--moe-cache-fit` with non-expert `-ot` overrides (our Qwen4 case; open). None of these except merged #33248/#35740 is in our b13689 build.
- **Looped MoE dedup merged** (#33130, in b13370 Dec 16, also in b13689): looped models (Inkling-2-Mini's 12 middle layers are executed 3x) no longer store the same expert up to three times in the GPU cache. Community reports on 8 GB: 2x faster generation and up to 2x prefill.
- **`--moe-cache-fit` community data (RTX 3070 8 GB, Qwen4 IQ4_XS)**: LowVRAMLab reports `-cmoe --moe-cache-fit` gives 93 code / 65 prose tok/s vs 60/48 without fit; adding `-cmoe` is required (fit alone did not load with their old flags); adding `--moe-cache-cpu-share 0.5` made it slower (69/47). `-fitt 512` slightly faster (98/69). Our own fit run on Qwen4 Q3_K_XL was prefill-biased (707 tok/s prefill, 25 tok/s decode) because fit chose 1731 MiB cache; different quant/hardware.
- **Prefill batching matters**: MAJOR//minor (RTX 3070, UD-IQ4_XS) went from 27-33 tok/s decode / 410 prefill to 36-42 tok/s decode / 625 prefill with `-b 2048 -ub 2048` + `--moe-cache-cpu-share 0.90`, while `--no-op-offload` alone gave 31.6-32.9 tok/s decode and 110 prefill. r/LocalLLaMA 4070L 8 GB report: `-np 1` is mandatory (defaults to 4 slots, each with Gated DeltaNet state), 3200 MiB ClassLRU cache + 0.90 share gives 36-42 tok/s warm decode / 625 prefill. We test -ub 1024/2048 in `arms_qwen4_extras.json`.
- **Qwen4 quant ladder on 8 GB (kextcache.com, RX 5700 XT 16 GB)**: UD-IQ2_XXS 23.4 GB with 18 expert layers on CPU gave 18.2 tok/s; UD-Q3_K_XL 30.9 GB with 30 layers CPU 8-9.6 tok/s; matches our Q3_K_XL CPU-moe baseline ~25 tok/s on faster DDR5. Downloads/quant size is the main lever when cache is off.
- **New strong 8 GB candidate: Inkling-2-Mini (Thinking Machines, 26.4B total / 3.4B active, looped MoE).** Stock llama.cpp supports it since b12600; `ggml-org/Inkling-2-Mini-GGUF` ships IQ4_NL 17.6 GB (Q8_0 27.8 GB, NVFP4 17.6 GB, BF16 52.2 GB). With 8 GB VRAM the experts go to host RAM + MoE cache, deduplicated by #33130. `femtoAI/femto-mini-1.0_26B_GGUF` is a 6.19 GB 1.90 bpw PTQ1_0 + Hadamard ternary build (98% of NVFP4 benchmark, 71 tok/s on RTX 3070, 237K ctx on 8 GB) but needs femto's fork (stock llama.cpp refuses custom PTQ1_0/Hadamard/q3_0 KV; Windows install path is WSL2 or their fork) so it was not benchmarked here; we downloaded the stock-compatible IQ4_NL + DSpark drafter for a direct measurement.
- **Other 8 GB stretch models**: Mistral 5 Nano (95B MoE, 37 GB IQ2_M / 53 GB Q4_K_XL) reportedly runs 27-29 tok/s on 8 GB + 64 GB RAM with `-cmoe --moe-cache-fit -fitt 256` (lowvramlab, RTX 3070), with caveats (IQ2_M loops and fails simple math; huge RAM use). Excluded here because 53 GB would not coexist with desktop RAM load and execution time is out of scope.

## 3. Gaps this project addresses
1. No public controlled test of whether llama.cpp v1.2's in-graph cache + pinned host experts + CPU-share flips the previous paper's negative cache result on the same model and hardware (we run old b11537 vs new b13689 on Qwen3.6-35B-A3B and Qwen4).
2. 8 GB-specific cache sizing vs VRAM cliff (WDDM shared-memory spill) for Qwen4 and Bonsai; cache-pool sweeps and CPU-share sweeps with warm caches.
3. Capability-adjusted comparison across architectural classes at the same ~6–7 GB footprint: dense 9B, dense 12B QAT, ternary 27B, MXFP4 20B MoE, 35B MoE Q3 — including deterministic coding/math/JSON/tool-calling/long-context tests rather than vendor benchmarks.
4. Practical startup configs and measured TTFT/prefill at 3K–8K context for each class.

## 4. Primary sources
- llama.cpp releases: https://github.com/ggml-org/llama.cpp/releases (b13689, Dec 24 2026; b11537, Oct 2026). Feature PRs: #33963, #33473, #33698, #33612, #33665; docs `docs/moe-cache.md` and `docs/speculative.md` in the llama.cpp tree.
- PrismML fork: https://github.com/PrismML-Eng/llama.cpp/releases (prism-b12389-d9963a7); model card https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF and Bonsai-demo README, MTP preset `presets/llama.cpp/mtp-cuda.json`.
- Qwen4-35B-A3B model card (Unsloth GGUF), Qwen3.5-9B, Qwen3.6-35B-A3B, Gemma 4 12B QAT, gpt-oss-20b (ggml-org GGUF repo with EAGLE3 drafter).
- Previous study: https://github.com/AbhayXplor/moe-expert-cache-study (paper Oct 17, 2026, full text at `work/research/paper_fulltext.txt`).
- Community: r/LocalLLaMA Qwen4 8 GB guide (BigIron), GitHub discussion #33665, Travellerr0x DFlash2 results, AtomicBot atomic-engine/Strata claims, TheTom llama-cpp-turboquant, BasinKV/Zellige/KVzip forks, RapidMoE, SGLang Paged Experts.

*This document is a living draft; benchmark-validated numbers are in `work/bench/runs` and the final report.*
