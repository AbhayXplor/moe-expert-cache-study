# Phase II report: exploratory R&D beyond the Phase I baseline

Date: 2026-12-24/25. Hardware and rules are unchanged from `work/PHASE2_PLAN.md`:
i7-13620H (6P+4E, AVX2), 64 GB DDR5, RTX 4060 Laptop 8 GB (8188 MiB, sm_89), Windows 11.
All numbers below are clean-window runs (`nvidia-smi` idle VRAM <= 250 MiB, no Ollama runner),
greedy decoding (temperature 0), prompts `prose` (71 tokens in, 128 generated), `code`
(76 in, 128 generated), `long3k` (4,838 in, 15 generated), and `long8k` (12,838 in, 15
generated). Raw JSON is in `work/bench/runs/phase2_*.json`; logs in `work/logs/`.
Phase I files and JSON are untouched.

## Summary of Phase II

| Hypothesis | Result | Verdict |
|---|---|---|
| H1 Strata engine on Qwen4 IQ3_XXS | Strata + DFlash2: **~79-103 prose, ~70-96 code tok/s**; prefill **1.71-1.73k tok/s** on long3k, **2.27k** on long8k; TTFT long3k **2.63 s**; 9/10 quality | **Strong win** over Phase I (53.7 prose, 434 prefill, 12.94 s TTFT) |
| H2 llama.cpp share/hybrid placement (Qwen4) | Share 0.95 49.8 vs ref mean 48.0; hybrids 43.9-46.9 (one 57.7 outlier), +0.8-1.3 GB VRAM | **Negative** (no reliable gain) |
| H3 Prefill ubatch (Qwen4) | ub1024: prefill 566 vs 377 (+50%), decode 53.8 vs 53.7; ub2048: prefill 734, decode 42.1 (-22%), +770 MiB | **ub1024 small win, ub2048 negative** |
| H4 Unsloth fork b13656 | 56.4-58.9 prose vs b13689 50.3-57.0; prefill ~810-830 vs ~375 (long3k, Unsloth base build); `--moe-cache-mib auto` only without `-ot`/`-ngl` | **No reliable decode win; auto-cache useful as memory fitter** |
| H5 Larger model: Gemma 4 26B-A4B QAT + MTP4 | cache 5120: **74-80 prose, 69-78 code**, prefill 488-496, VRAM 7633; quality **9/10** (math_train fails, logic_boxes passes) | **Win, with tight VRAM** |
| H6 ISTA IQ3_XXS vs Unsloth Q3_K_XL on llama.cpp | llama.cpp ISTA 36.9 prose / 20.6 long3k / 403 prefill, 6015 MiB VRAM, 41.9 GB RAM; quality **9/10** (logic_boxes only). Unsloth in same pairing: 38.2 / 32.4 / 362, 6651 MiB, 46.3 GB | ISTA is **smaller (0.65 GB VRAM, 4.4 GB RAM)** and higher prefill, similar prose, worse long3k decode; Strata is the right engine for ISTA |
| H7 Router skew / pruning | not run (blocked: `moe-scalpel` needs BF16/FP16 + compiler) | **Untested / blocked** |
| H8 MTP draft-length tuning (Qwen4) | n2 57.6/46.9 and 56.0/40.1; n1 46.7/42.6; n3 51.6/48.7; n4 48.4/39.6 | **n2 confirmed best overall** |

## H1 — Strata engine on Qwen4 IQ3_XXS (main win)

Setup: Strata q4-lite engine 0.1.93 (`runtime/strata_q4lite/strata.exe`), ISTA-DASLab
Qwen4-35B-A3B **IQ3_XXS** trunk (15.54 GB) + Q8_0 n-gram table (21.76 GB), DFlash2 `selq4`
pack (`models/ista_qwen4_iq3xxs/dflash2/`), `--ple-io direct`, `--expert-cache auto`,
`--pool-workers 6`, `--kv int8 --kv-resident 20480`, `--max-context 32768`.
Raw: `bench/runs/phase2_strata_base_df2.json`, `phase2_strata_specsweep.json`,
`phase2_strata_tune.json`, `phase2_strata_paired.json`, `phase2_strata_final.json`,
`phase2_strata_paired2.json`; configs in `phase2/strata/`.

### Important correction found during Phase II
The server ignores `"args": ["--spec", "2"]` in the config (`"user_args"` is needed to pin
it). Engine logs show `--spec 6 --draft-conf 0.35` unless overridden. Therefore the earlier
`df2_s2` 79.1 tok/s result was run-to-run variance, not a spec-2 effect. When `--spec 2`
was actually applied through `user_args`, decode dropped to 42-44 tok/s at conf 0.5-0.8.
**Default spec 6, conf 0.35 is the best Strata decode setting.**

### Final measurements (clean, paired)
- `phase2_strata_final.json` (p8192 config, quiet machine):
  prose 88.7, code 69.9, long3k 47.6 (prefill 1706), long8k 50.7 (prefill 2265.5),
  TTFT long3k **2.64 s**, peak VRAM 6491-6533 MiB, RAM 42.6-42.7 GB.
- `phase2_strata_paired2.json` (A-B-A-B, p8192 vs default p4096):
  - default (spec 6 conf 0.35): prose **91.7 / 102.6**, code **90.3 / 91.5**,
    long3k 47.7 / 67.6, prefill **1578 / 1606** tok/s, TTFT 2.90 / 3.03 s.
  - p8192: prose **79.4 / 85.5**, code **70.4 / 96.4**,
    long3k 50.7 / 55.2, prefill **1725 / 1706** tok/s (+8-9%), TTFT 2.63 s.
- Earlier paired run (`phase2_strata_paired.json`, busy CPU window): default prose 54.0/58.1,
  prefill 1574/1576; p8192 prose 53.2/45.4, prefill 1796/1791. This shows decode is sensitive
  to CPU contention (experts are path-dependent on CPU/PCIe); prefill gain from `--prefill
  8192` is consistent across both windows (+8-14%).
- Comparison with Phase I Qwen4 llama.cpp (53.7 prose, 36.9-42.8 long3k, 377 prefill,
  12.94 s TTFT): Strata is **~1.5-1.9x decode** on prose, **~2-2.6x on code**, **~4.2-4.6x
  prefill**, **~4.5x lower TTFT**, and uses less VRAM (6.5 vs 6.7 GB). Quality is the same
  model family and scores 9/10 (`phase2_quality_strata_df2_s2.json`, fails `logic_boxes` only;
  load 21.08 s, warmup 0.75 s, peak RAM 42.39 GB).
- Recommended Strata config for long prompts: `config_ista_df2_s2_p8192.json` (prefill 8192);
  for short decode-heavy use: default `config_ista_df2_s2.json`. Both stay at 6.5 GB VRAM.

## H2 — llama.cpp share/hybrid placement (Qwen4) — negative

Raw: `phase2_h2_share_hybrid_merged.json`, `phase2_h2b_hybrid_reps_merged.json`.
Best Qwen4 reference (cache 3072, share 0.90, MTP n2, t8, ub512): prose 47.2, 42.8, 48.5,
53.2 (mean 48.0), long3k 35.8-44.0, VRAM 6665 MiB.
- share 0.95 (cache 3070): prose 49.8, long3k 40.3 — within noise of reference.
- Hybrid `--n-cpu-moe 38` + cache 2816: prose 57.7 once, then cache 2560 repeat 46.9;
  VRAM 7401-7671. Hybrid ncmoe 37/cache 2304: 47.8; ncmoe 36/cache 2304: 43.9; VRAM 7561-7921.
- No hybrid arm gave a repeatable gain; VRAM rises 0.8-1.3 GB and prefill changes little
  (368-401 vs 370 tok/s, except the ncmoe36 arm which dropped to 273). Not recommended.

## H3 — Prefill ubatch (Qwen4)

Raw: `phase2_h3_ubatch_merged.json`.
Baseline `q4_ref` (ub512): prose 53.7, long3k 43.8, prefill 377, VRAM 6665.
- `q4_ub1024`: prose 53.8, long3k 42.5, prefill **566** (+50%), VRAM 6731. Matches Phase I.
- `q4_ub2048`: prose 42.1, long3k 35.3, prefill **734** (+95%), VRAM 7435, draft accept
  fell 67/118 (57%) vs 76/102 (75%) — decode loss makes it unsuitable for interactive use.
- A late baseline repeat (`__03_q4_ref`) was contaminated by an external process (prose
  decode 0.0, prefill 21.4 tok/s, RAM 51 GB) and must be ignored; `run_clean` did not flag
  it because no Ollama runner was present. kept in JSON for transparency.
Conclusion: use `-ub 1024` when prefill matters on Qwen4 (small decode cost, +50% prefill);
avoid `-ub 2048` unless only prompt ingestion matters.

## H4 — Unsloth fork b13656-mix-68a3149 — no reliable decode win

Raw: `phase2_h4_unsloth_merged.json`, `phase2_h4c_unsloth_fit_merged.json`.
Build: portable Windows x64 CUDA 12 zip `runtime/unsloth_dl/app-b13656-mix-68a3149-windows-x64-cuda12-portable.zip`,
extracted to `runtime/unsloth_b13656/`, CUDA DLLs copied from `runtime/b13689/`.

| arm | engine | prose | long3k decode | prefill long3k | VRAM |
|---|---|---:|---:|---:|---:|
| u_base | Unsloth | 53.3 | 36.4 | 807 | 6471-6793 |
| u_fit_auto2 | Unsloth, `--moe-cache-mib auto` (fitted 2430 MiB), no `-ngl`, no `-ot` | 56.4 | 40.3 | 812 | 6471-6793 |
| u_base_opt | Unsloth, env flags, cache 3072 | 58.9 | 41.7 | 832 | 6471-6793 |
| q4_b13689 (x4) | mainline | 55.1 / 50.3 / 57.0 / 55.2 | 43.5 / 41.3 / 46.1 / 41.6 | 377-381 | 6651-6665 |

Findings:
- Unsloth's base/fitted cache runs near mainline decode (56.4-58.9 vs 50.3-57.0) but the
  ranges overlap; no repeatable decode win. Its long3k prefill (807-832 tok/s) is much higher
  than mainline's ~377 on this model — worth a focused follow-up, but not verified with
  repeats across both builds under matched flags.
- `--moe-cache-mib auto` is rejected when `-ot` or `--n-cpu-moe` is given (warning: "places the
  tensors itself, drop -ot"). With `-ot` kept, shards ran at 21-24 tok/s because expert
  placement was degraded. With `-ot` and `-ngl` removed, auto fit worked (cache 2430 MiB,
  prose 56.4).
- `-ngl 999` (bench.py default) breaks auto fit ("n_gpu_layers already set by user to 999,
  abort"); `bench.py` now supports per-arm `no_ngl`.
- Verdict: keep mainline b13689 as the llama.cpp oracle; Unsloth auto-cache is a useful
  memory fitter but did not raise speed on this hardware.

## H5 — Gemma 4 26B-A4B QAT on 8 GB + MTP4 — win with tight VRAM

Raw: `phase2_h5_gemma26_merged.json`, `phase2_h5b_gemma_cache_merged.json`,
`phase2_h5c_gemma_tune_merged.json`; quality `phase2_quality_gemma26.json`.
Config: `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` + `MTP/mtp-gemma-4-26B-A4B-it-Q4_0.gguf`,
`-fa on -np 1 -b 2048 -ub 512 -t 8 -ot exps=CPU -ctk q8_0 -ctv q8_0 --moe-cache-cpu-share 0.90`,
`-c 16384`, `--spec-type draft-mtp --spec-draft-n-max 4`, thinking off.

| arm | prose | code | long3k decode | prefill long3k | VRAM | draft accept (prose) |
|---|---:|---:|---:|---:|---:|---|
| base cache3072 (x2) | 49.1 / 49.3 | 44.1 / 46.2 | 34.5 / 35.3 | 447-450 | 5381 | — |
| MTP4 cache3072 (x2) | 60.8 / 57.9 | 68.7 / 67.9 | 56.5 / 51.8 | 445-450 | 5595 | 81/180 |
| MTP4 cache4096 (x2) | 75.4 / 67.0 | 73.9 / 59.6 | 49.5 / 43.2 | 449-455 | 6609 | 87/157 |
| MTP4 cache4864 | 68.9 | 71.9 | 55.4 | 480 | 7379 | 82/179 |
| MTP4 cache4864 nmax5 | 66.9 | 80.2 | 41.9 | 479 | 7379 | 85/201 |
| MTP4 cache5120 (x2) | 79.8 / 74.2 | 78.3 / 69.4 | 53.8 / 50.6 | 489-491 | 7633 | 86/160 |
| MTP4 cache5120 share0.95 | 76.3 | 58.1 | 53.8 | 496 | 7633 | 86/161 |

Findings:
- Gemma 26B-A4B is a clear capability step over Gemma 4 12B and Qwen4-Q3: quality **9/10**
  (only `math_train` fails; `logic_boxes` and all others pass, including `tool_call`).
- MTP4 adds a big decode gain over base (49 -> 58-61 prose at cache 3072; 68-80 at cache
  4864-5120) with ~200 MiB extra VRAM for the drafter.
- Cache 5120 gives the best decode (74-80 prose, 69-78 code, 51-54 long3k) but uses 7633 MiB
  of 8188 (only ~555 MiB free before desktop/other GPU users). Cache 4864 at 7379 MiB is
  nearly as fast and safer. Cache 4096 at 6609 MiB is the balanced choice.
- `nmax 5` helps code (80.2) but not prose (66.9) and hurts long3k; keep n=4.
- Share 0.95 gave no benefit over 0.90 (code dropped).
- Peak RAM stays ~40 GB (safe under the 55 GB watchdog).

## H6 — ISTA GSQ-RCO IQ3_XXS vs Unsloth Q3_K_XL (llama.cpp)

Key finding: the ISTA repo's "shard 2 of 2" is not a missing file — it is the shared Q8_0/BF16
n-gram table in `ngram/`. README states that llama.cpp b13689 accepts it directly with
`--ple models/ista_qwen4_iq3xxs/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`. The model is complete
for both engines (15.54 GB trunk + 21.76 GB table).
Arms: `bench/arms_phase2_h6.json` (`ista_n2` vs `unsloth_n2`, same flags as Qwen4 baseline,
`-c 32768 -t 8 -b 2048 -ub 512 -ot exps=CPU,per_layer_token_embd=CPU -ctk/-ctv q8_0
--moe-cache-mib 3072 --moe-cache-cpu-share 0.90 --spec-type draft-mtp --spec-draft-n-max 2`).
Raw: `bench/runs/phase2_h6_ista_merged.json`, quality `bench/runs/phase2_quality_ista_llamacpp.json`.

| arm (llama.cpp b13689) | prose | long3k decode | prefill long3k | draft accept (prose) | peak VRAM | peak RAM | load |
|---|---:|---:|---:|---|---:|---:|---:|
| ista_n2 (IQ3_XXS + Q8 ngram) | 36.9 | 20.6 | 402.8 | 71/111 (64%) | 6015-6101 MiB | 41.9-42.1 GB | 21.45 s |
| unsloth_n2 (Q3_K_XL) | 38.2 | 32.4 | 362.1 | 76/102 (75%) | 6651-6665 MiB | 46.3-46.5 GB | 9.77 s |

- Both engines were paired in the same clean/no-Ollama window, but absolute llama.cpp decode
  in this window (38.2 vs 53-57 in other windows) shows CPU-load variance; the same-run
  relative picture is: ISTA keeps prose within noise, loses long3k decode (20.6 vs 32.4,
  only 15 tokens generated), wins prefill (+11%), and saves **~0.65 GB VRAM and ~4.4 GB RAM**.
- Quality on the 10-task suite: ISTA IQ3_XXS in llama.cpp scores **9/10**, fails only
  `logic_boxes` — identical to Unsloth Q3_K_XL in llama.cpp and to IQ3_XXS under Strata.
  So IQ3_XXS keeps the Qwen4 suite result at lower memory.
- Why llama.cpp ISTA is slow at decode: the IQ3_XXS expert tensors run on CPU with slower
  dequant, while the Strata engine has a dedicated q4-lite kernel + direct PLE path and DFlash2.
  **Use ISTA IQ3_XXS with Strata, not llama.cpp.** Keep llama.cpp Q3_K_XL for the oracle.

## H7 — Router skew / expert pruning — blocked

`moe-scalpel` expert profiling reads imatrix, but pruning quantized expert tensors needs
BF16/FP16 weights, a requantization tool, and (for any custom patch) a compiler/CUDA
toolkit. None is available on this machine under the clean-window rules, and Python-only
GGUF surgery on IQ3_XXS block formats is not safe. No pruning result is claimed.

## H8 — MTP draft-length tuning (Qwen4) — n2 confirmed

Arms: `bench/arms_phase2_h8.json`, raw `bench/runs/phase2_h8_mtp_merged.json`.
Same config as H3 `q4_ref` (cache 3072, share 0.90, t8, ub512), only `--spec-draft-n-max`
changes; `--spec-draft-p-min` is not supported by this b13689 build.

| n-max | prose | long3k decode | draft accept (prose) | VRAM |
|---|---:|---:|---|---:|
| 1 | 46.7 | 42.6 | 55/72 (76%) | 6649 |
| **2 (run 1 / run 2)** | **57.6 / 56.0** | **46.9 / 40.1** | 76/102 (75%) | 6651 |
| 3 | 51.6 | 48.7 | 81/137 (59%) | 6651 |
| 4 | 48.4 | 39.6 | 85/166 (51%) | 6653 |

- n=2 gives the best prose decode; n=3 slightly helps long3k (48.7 vs 40-47) but has lower
  acceptance and lower prose; n=4 costs decode. Keep `--spec-draft-n-max 2` for Qwen4.
- This matches Phase I and the H5 result for Gemma 26B (there n=4 is best because its MTP
  acceptance is higher and cheap); draft length must be tuned per model.

## Negatives and failed directions (kept for the record)

1. Strata `--spec 2` / `--draft-conf` 0.5-0.8: actually pins a worse draft policy (42-44 prose
   vs 70-90+ default). The server's `args --spec` is ignored without `user_args`; earlier
   79.1 "s2" result was variance.
2. Strata `STRATA_ADAPT_EVICT_SYNC=0`: no gain (56.6 vs 56.0 mean prose in tuning).
3. Strata main engine (`strata-engine`) rejects Qwen4; q4-lite works. `STRATA_KQP_CUDA` KQP
   kernel refused on 24-SM 4060 (`requires >=28 SMs`).
4. H2 hybrid `--n-cpu-moe` + smaller cache: no repeatable Qwen4 decode gain, +0.8-1.3 GB VRAM.
5. H4 Unsloth auto-cache with `-ot` or `-ngl 999`: rejected/aborted, temporarily 21-24 tok/s.
6. H3 Qwen4 ub2048: +95% prefill but -22% decode and +770 MiB.
7. One H3 baseline repeat was contaminated by an external process (RAM 51 GB, prose 0.0)
   without an Ollama runner present; `run_clean` cannot detect all external tenants.

## Recommendations (Phase II)

1. **Fastest Qwen-family agent:** Strata q4-lite + ISTA IQ3_XXS + DFlash2, `--prefill 8192`
   for long prompts (2.6 s TTFT on 4.8k, 2.26k tok/s prefill on 12.8k), default spec 6 for
   short prompts. ~6.5 GB VRAM, ~42.7 GB RAM, 9/10 quality.
2. **Best capability on 8 GB (llama.cpp):** Gemma 4 26B-A4B QAT + MTP4, cache 4864
   (7379 MiB, safer) or 5120 (7633 MiB, fastest), share 0.90, 9/10 quality.
3. **Qwen4 llama.cpp baseline:** keep cache 3072/share 0.90/MTP2/t8/ub512 as oracle; use
   ub1024 when prefill matters.
4. **Avoid:** Qwen4 ub2048 interactive; hybrid placement; Strata spec 2 / high conf;
   Unsloth auto-cache with `-ot`/`-ngl` overrides.

## Limitations

- Single machine, single driver; external `prediction-engine`/desktop CPU load causes
  run-to-run variance in CPU-offloaded decode (seen 45-103 tok/s for the same Strata config
  in different hours). Prefill is much more stable.
- `long3k`/`long8k` decode uses only 15 generated tokens, so decode-after-prefill numbers
  are small-sample.
- Quality suite has 10 deterministic tasks; treat scores as indicators, not a capability proof.
- No compiler/CUDA toolkit: no custom kernels, no modified llama.cpp/Strata builds, no pruning.
- H6/H7/H8 outcomes are as recorded below when the run finished; unresolved items are
  listed in `logs/` and `bench/runs/`.
