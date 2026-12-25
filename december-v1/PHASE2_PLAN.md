# Phase II plan: exploratory R&D beyond the Phase I baseline

Date: 2026-12-24. Phase I results and raw JSON under `work/REPORT.md` and `work/bench/runs/`
are frozen as the baseline. Phase II uses new `phase2_*` tags and never overwrites Phase I data.

## Hardware and constraints (unchanged)

- i7-13620H (6 P-cores + 4 E-cores, 16 threads, AVX2; no AVX-512), 64 GB DDR5, RTX 4060
  Laptop 8 GB (sm_89), driver 566.14 (CUDA 12.7 capable).
- Clean-window rule for reported comparisons: `nvidia-smi` idle VRAM <= 250 MiB and no
  external Ollama runner. External `prediction-engine` processes are never killed.
- No compiler/CUDA toolkit. Only prebuilt binaries inside `work/` and Python-level changes.
- RAM watchdog ceiling 55 GB; do not put the desktop at risk.
- Preserve existing files, models, runtimes and results.

## Phase I baseline to beat (verified, clean)

| Config | Prose decode | Prefill | Peak VRAM | Notes |
|---|---:|---:|---:|---|
| Qwen4-35B-A3B Q3_K_XL, t8, `-lm auto`, q8 KV, cache 3072, share 0.90, MTP n2, ub512 | 53.7 / 51.4 tok/s | 434 (long3k; 541 with ub1024) | 6.67 GB | 9/10 quality |
| Qwen4 ub1024 | 51.4 | 541 | ~6.9 GB | +47% prefill vs ub512 |
| Qwen3.6-35B-A3B Q4_K_M, cache 4096 share 0.85 | 43.0 / 32.8 | ~210-265 | 7.0 GB | |
| Dense Gemma 4 12B QAT MTP4 | 69.2-71.4 | high | 7.85 GB | 9/10 quality |
| Dense Qwen3.5-9B Q4_K_M ub512 | 40.9 | 1616-1843 | 6.17 GB | 7/10 quality |
| Bonsai 2.5 27B PTQ1_0 MTP3 | 52.8-68.2 | n/a | 7.21-7.94 GB | 9/10 quality |
| gpt-oss-20b MXFP4 ncmoe12 | 32.6-35.2 | n/a | 7.23 GB | 10/10 quality |
| Inkling-2-Mini UD-Q4_K_XL cache3072 share0.9 DSpark2 | 29.5-33.9 | 161 | 7.74 GB | no quality run |

## Hypotheses and acceptance criteria

### H1 - Strata engine on Qwen4 (new runtime, MIT)
Strata (github.com/Niko1221/Strata, MIT, v0.2.41) reports 75-84 tok/s prose, 2,000+ tok/s prefill
and ~19-25 GiB engine RAM for Qwen4 on an RTX 4060 Laptop 8 GB + 64 GB (IQ3_XXS or IQ4_XS),
far above Phase I llama.cpp (53.7 prose, 436 prefill). Test its `strata-q4-lite` Windows CUDA 12
engine with ISTA-DASLab Qwen4 IQ3_XXS + Q8_0 ngram table, MTP/DFlash2, `--ple-io direct`,
`--expert-cache auto`, `--prefill 4096`. Also test main `strata-engine` if compatible.
- Measure with the same prompts through `bench.py`-equivalent OpenAI calls (prose decode, long3k
  TTFT/prefill, decode after 8k if feasible), VRAM, engine RSS, clean windows.
- Quality: run `scripts/quality.py` 10-task suite (thinking off) against the same model family.
- Acceptance: >= 1.3x decode OR >= 1.5x prefill over Phase I Qwen4 at equal/better quality,
  with stable repeats and no crashes; otherwise document exact gap/limitation.

### H2 - llama.cpp placement/cache tuning (cheap, high-value)
Test hybrid placement: keep last layers' experts statically on GPU (`--n-cpu-moe 36/38`) and
shrink the expert cache to fit 8 GB; compare with pure cache. Test share 0.95/0.98 and cache
2900/3584 on Qwen4, and share 0.95/cache 2900 on Qwen3.6 (independent community lead).
- Acceptance: >= 10% decode at fixed VRAM (or equal decode at lower VRAM/RAM) with
  non-overlapping clean repeats and unchanged quality.

### H3 - Prefill acceleration in llama.cpp
Qwen4 prefill (434 tok/s ub512, 541 ub1024) is the main weakness. Test `-ub 2048/4096` with
`-b 2048/4096`, cache trade (2560/2304, share 0.9 vs 0), `-fitt 512`, and `-lv 4` diagnostics.
Measure TTFT long3k and long8k, decode after prefill, VRAM.
- Acceptance: >= 25% lower TTFT at equal decode/VRAM, or clear pareto improvement.

### H4 - New builds and patches: Unsloth fork, mainline, early-resident MoE cache
Test Unsloth `b13656-mix-68a3149` Windows CUDA 12 build for:
  - `LLAMA_MOE_CACHE_EARLY_RESIDENT=1` (PR #805 host-lookup cache)
  - `--moe-cache-mib auto` (PR #251)
  - Inkling down-expert DMA (PR #666) on Inkling-2-Mini cache3072/share0.9
  - compare with b13689. Check shared-expert overlap on mainline b13689 too.
- Acceptance: >= 10% decode on Inkling or Qwen4 without acceptance/quality regression; else
  record negative result with exact A/B numbers.

### H5 - Larger models on 8 GB
1. Gemma 4 26B-A4B QAT UD-Q4_K_XL (~13.3 GiB): expert cache + share, MTP if supported.
   Baseline quality reference: Gemma 4 12B (9/10) and Qwen4 (9/10).
2. Mistral 5 Nano low-bit (UD-IQ2_XXS 26.8 GB / UD-IQ3_XXS 41.4 GB) only if RAM-safe with
   desktop load (engine RAM must stay within watchdog; prefer mmap/SSD read if needed).
3. Evaluate Strata support for these if engine handles them.
- Acceptance: better capability than current frontier at usable speed (>= 20 tok/s decode)
  with documented quality suite and RAM/VRAM; a negative result is valid.

### H6 - Quant compression trade (ISTA IQ3_XXS vs Unsloth Q3_K_XL)
Compare speed, VRAM, RAM and quality of ISTA GSQ-RCO IQ3_XXS (15.54 GB trunk + 21.76 GB Q8
ngram; or Unsloth PLE) vs current Unsloth Q3_K_XL (19.36 + 11.52 GB) on llama.cpp and Strata.
- Acceptance: equal/better quality and speed with lower RAM/VRAM, or map the quality/speed
  frontier precisely.

### H7 - Router skew profiling and expert pruning/compression
Run `llama-imatrix` on Qwen4 with a domain calibration text; parse with moe-scalpel's
`expert_profile.py` (only reads imatrix, works with quantized model) to measure expert
frequency/entropy/tail. If skew is strong and implementable without a compiler:
  - prune coldest experts via Python GGUF surgery (quantized expert dim slicing if block
    alignment allows; BF16 route only if raw weights and quantize tool are available),
  - validate on `quality.py`, perplexity/KLD if available, and speed/cache hit.
- Acceptance: domain-agnostic quality within noise and >= 15% RAM reduction or >= 15% speed
  from better cache coverage. Otherwise document profile and why pruning is not viable on
  our quantized 8 GB setup.

### H8 - Adaptive speculative decoding
- Qwen4 MTP p-min/no-p-min variants (p-min 0.1, n-min 0; `q4_mtppmin`).
- Gemma 4 12B MTP n=5; Bonsai MTP n=4/no-p-min; Inkling DSpark2 with cache 2304 (7.7 GB
  currently near limit).
- Qwen4 DFlash2 under Strata (`--draft dflash2`, `--spec` sweep) vs MTP.
- Acceptance: >= 10% decode over current best per model with acceptance-rate and quality
  checks, stable across repeats.

### H9 - Other directions from research scan
- Check mainline PR #35740 DFlash2 graph reuse, #35518 mmap prefetch skip, #35646 ClassLRU
  weighting once builds are available; test only if measurable on our hardware.
- Any further Unix/engine/quant lead found during Phase II.

## Method and fairness rules

- Use `scripts/bench.py` / `run_clean.py` for llama.cpp comparisons (same prompts, repeats,
  interleaved order, provenance, VRAM/RAM sampling). For Strata, use equivalent OpenAI
  `/v1/chat/completions` requests with fixed prompts, temperature 0, thinking off, and
  record the same metrics; where harness features (timings) are missing, compute from
  stream timestamps and `nvidia-smi`.
- Report clean-window values separately from contaminated ones; repeat at least A-B-A/B-A
  for any claimed win; keep noise caveat (prose 128 tokens, long3k answer length).
- Quality: `scripts/quality.py` 10 tests; note any deviation in prompt/sampling.
- Log every run (positive and negative) in `work/EXPERIMENT_LOG.md`, raw JSON in
  `work/bench/runs/phase2_*` or `work/phase2/strata/runs/`, summary in
  `work/PHASE2_REPORT.md`, update `work/PROGRESS.md`.

## Order of work

1. H1 Strata Qwen4 setup + base benchmark (in progress: model download; engine downloaded).
2. H2/H3 quick llama.cpp sweeps in clean windows.
3. H4 Unsloth build + Inkling early-resident/DMA A/B.
4. H5 Gemma 4 26B-A4B download/test; decide on Mistral after RAM check.
5. H8 MTP/drafter tuning; H6 quant comparison; H7 imatrix/profile.
6. Write PHASE2_REPORT.md and update logs; keep Phase I artifacts unchanged.
