# Phase III report: final experimental phase of V1

Date: 2026-12-25. This is the last experimental phase of V1. It builds on Phase I
(`work/REPORT.md`) and Phase II (`work/PHASE2_REPORT.md`) under the same rules: clean GPU
windows (idle VRAM <= 250 MiB, no Ollama runner), greedy decode (temperature 0), 55 GB RAM
watchdog, no compiler/CUDA toolkit, earlier artifacts preserved.
Phase III plan: `work/PHASE3_PLAN.md`. Raw JSON: `work/bench/runs/p3_*.json`; logs:
`work/logs/run_p3_*.out`; configs: `work/phase3/strata/`, `work/bench/arms_p3_*.json`.
Prompts: `prose` (71 in, 128 generated), `code` (76 in, 128 generated), `long3k` (4,838 in,
15 generated), `long8k` (12,838 in, 15 generated). "P" = prefill tok/s, "D" = decode tok/s.

## Summary

| Hypothesis | Result | Verdict |
|---|---|---|
| P3-H1 Strata engine 0.1.94 vs 0.1.93 | ABBA means: 0.1.94 prose 93.1 vs 87.6, code 91.6 vs 97.3, long3k 73.2 vs 62.6, prefill 1823 vs 1854, TTFT 2.57 vs 2.60 s; same cache policy/slots in logs | **No clear difference** on q4-lite 8 GB |
| P3-H2 Strata flags | per-layer/ple-mmap/spec4/pool-auto neutral or mixed; pool-workers 9 clearly worse (-22%); L3_PF -40% decode; head-alias+short-read 0 -29% prefill, +490 MiB VRAM; route-prior/adapt-fetch/cpu-iq-exact within noise | **No reliable gain**; keep Phase II defaults |
| P3-H3 Gemma 26B frontier | mainline: cache 5376 = 77.2/79.1 prose/code at 7891 MiB; `-ub 1024` = prefill 767 (+58%) for same decode; **Unsloth b13656: prefill 1073-1077 (+122%), VRAM 6269-6395 (-1.1 GB), decode 78/84, long3k 52-56** | **Unsloth fork is the Gemma winner** |
| P3-H4 Unsloth Qwen4 matched | prefill long3k **809.7 vs 380.0/382.5 (2.13x)**; prose prefill 56.9 vs 47.4/50.6; VRAM 6471 vs 6651; decode similar | **Confirmed: Unsloth fork ~2.1x prefill on llama.cpp** |
| P3-H5 NemoChonk 95B | assessed: IQ2_XXS 28.14 GB + MTP 3.53 GB + 27 GB desktop baseline ~= 59 GB > 55 GB watchdog; 6.7B active on CPU; not run | **Blocked by RAM ceiling; future work** |
| P3-H6 Consolidation | `work/V1_REPORT.md`, final configs and reproduction (`work/REPRODUCE_V1.md`, `work/final_configs/`, `work/scripts/serve_final_*.ps1`) | Done |

## P3-H1 — Strata engine 0.1.94 vs 0.1.93 (ABBA)

Downloaded release v0.2.42 `strata-q4-lite-0.1.94-windows-x86_64-cuda-cuda12.tar.gz`
(`runtime/strata_q4lite_0194/`). Same config as Phase II (`config_ista_df2_s2_p8192.json`:
ISTA IQ3_XXS + Q8 ngram + DFlash2 selq4, `--ple-io direct`, `--expert-cache auto`,
`--prefill 8192`, `--spec 6 --draft-conf 0.35`). Raw: `bench/runs/p3_engine_ab.json`,
configs `phase3/strata/config_ista_0193.json` / `_0194.json`.

| arm run | prose D | code D | long3k D | long8k D | prefill long3k / long8k | TTFT long3k | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.1.93 #1 | 94.0 | 105.5 | 65.9 | 78.5 | 1910 / 2367 | 2.591 s | 6491-6533 |
| 0.1.93 #2 | 81.2 | 89.1 | 59.2 | 57.6 | 1797 / 2302 | 2.599 s | 6491-6533 |
| 0.1.94 #1 | 85.8 | 91.4 | 72.4 | 59.3 | 1901 / 2340 | 2.589 s | 6495-6537 |
| 0.1.94 #2 | 100.3 | 91.8 | 74.0 | 64.7 | 1745 / 2358 | 2.541 s | 6495-6537 |

Logs for both engines show identical placement: `expert cache auto: 3.72 GiB free ... ->
2286 slots`, `expert cache 2287 slots, 2.52 GiB`, 6 pool workers on logical processors
2,4,6,8,10,12, same prefill CPU-share rule. The claimed "smarter expert-cache placement"
does not change this 8 GB q4-lite path. Differences are inside run-to-run variance; 0.1.94
has useful new options (`--expert-cache-per-layer`, `--expert-profile-save`,
`--prefill-head-alias`) tested below. Verdict: either engine is equivalent; use 0.1.94 for
the new options, keep 0.1.93 as fallback.

## P3-H2 — Strata optional settings (engine 0.1.94)

All arms use the same base config (`p3_base`), changed by one setting; isolated GPU windows.
Raw: `bench/runs/p3_strata_flags.json`, `bench/runs/p3_strata_flags2.json`.

### Round 1

| arm | change | prose D | code D | long3k D | prefill long3k | TTFT | VRAM | note |
|---|---|---:|---:|---:|---:|---:|---:|---|
| p3_base #1 | none | 89.1 | 89.7 | 67.0 | 1866 | 2.636 s | 6495 | baseline |
| p3_base #2 | none (repeat) | 90.3 | 70.6 | 49.2 | 1811 | 2.694 s | 6495 | same-arm spread |
| p3_perlayer | `--expert-cache-per-layer` | 97.8 | 86.3 | 53.3 | 1815 | 2.665 s | 6399 | -96 MiB VRAM, no speed gain |
| p3_plemmap | `--ple-io mmap` | 90.1 | 86.4 | 54.2 | 1829 | 2.692 s | 6495 | neutral |
| p3_headalias | `--prefill-head-alias` | — | — | — | — | — | — | load failed: needs `--short-read 0` |
| p3_spec4 | `user_args --spec 4` | 89.9 | 98.9 | 49.7 | 1837 | 2.599 s | 6441 | mixed/neutral |
| p3_poolw9 | `--pool-workers 9` | 70.4 | 74.9 | 46.2 | 1872 | 2.613 s | 6495 | **clearly worse** (-22% prose) |
| p3_poolauto | `--pool-affinity auto` (no worker override) | 97.8 | 84.1 | 41.0 | 1829 | 2.596 s | 6495 | mixed/neutral |

Logs confirm `--spec 4` was applied (`--spec 4` in engine start line); `--ple-io mmap`
showed no benefit over direct SSD reads on this machine.

### Round 2 (opt-in switches from docs/DETAILS.md)

Arms: `p3_l3pf` (`STRATA_L3_PF=1`), `p3_routprior` (`STRATA_ROUTE_PRIOR=1.5`),
`p3_adaptfetch25` (`STRATA_ADAPT_FETCH=1` + `--pcie-frac 0.25`), `p3_headalias0`
(`--short-read 0 --prefill-head-alias`), `p3_cpuiqexact`
(`STRATA_CPU_IQ_ALL_EXACT1=1`), plus `p3_base` repeats at start and end. Results are in
the table below / `bench/runs/p3_strata_flags2.json`.

| arm | change | prose D | code D | long3k D | prefill long3k | TTFT | VRAM |
|---|---|---:|---:|---:|---:|---:|---:|
| p3_base (start) | none | 98.6 | 90.7 | 41.7 | 1795.8 | 2.639 s | 6495/6527 |
| p3_l3pf | `STRATA_L3_PF=1` | 56.9 | 47.8 | 25.4 | 1708.6 | 2.816 s | 6495/6527 |
| p3_routprior | `STRATA_ROUTE_PRIOR=1.5` | 91.2 | 86.3 | 65.9 | 1816.7 | 2.677 s | 6471/6503 |
| p3_adaptfetch25 | `STRATA_ADAPT_FETCH=1 --pcie-frac 0.25` | 95.2 | 89.6 | 59.7 | 1840.9 | 2.621 s | 6495/6527 |
| p3_headalias0 | `--short-read 0 --prefill-head-alias` | 91.3 | 85.7 | 41.2 | 1296.2 | 3.744 s | 6989/7011 |
| p3_cpuiqexact | `STRATA_CPU_IQ_ALL_EXACT1=1` | 95.6 | 87.2 | 48.2 | 1831.4 | 2.650 s | 6495/6527 |
| p3_base (end) | none (repeat) | 91.2 | 98.1 | 47.9 | 1846.2 | 2.650 s | 6495/6527 |

Base mean (2 ends): prose 94.9, code 94.4, long3k 44.8, prefill 1821, TTFT 2.645 s.
Reading: the bracketing baselines recovered after `p3_l3pf`, so the L3 prefetch switch is a
real, strong regression (-40% decode, 25.4 long3k). `p3_headalias0` loads now but is slower
(prefill 1296 vs 1821, TTFT 3.74 vs 2.65 s, VRAM +490 MiB) due to full-precision head I/O.
`p3_routprior`, `p3_adaptfetch25` and `p3_cpuiqexact` sit inside the same-window spread
(prose 91-99, code 86-98, prefill 1796-1846); the routprior long3k 65.9 vs base 41.7/47.9 is
a 15-token sample. No switch gave a repeatable win; keep the Phase II defaults. Results:
`bench/runs/p3_strata_flags2.json` (note: `bench_strata.py` writes the single<br>
`p3_strata_flags2.json` file, not a `_merged` file).

## P3-H3 — Gemma 4 26B-A4B tuning frontier and the Unsloth fork

Config base: `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` + `mtp-gemma-4-26B-A4B-it-Q4_0.gguf`,
`-fa on -np 1 -b 2048 -t 8 -ot exps=CPU -ctk q8_0 -ctv q8_0 --moe-cache-cpu-share 0.90
--spec-type draft-mtp --spec-draft-n-max 4 -c 16384`, thinking off, cache 4864 unless noted.
Raw: `bench/runs/p3_gemma.json`, `p3_gemma_unsloth.json`, `p3_gemma_unsloth2.json`.

| engine / arm | prose D | code D | long3k D | prompt P (prose / long3k) | VRAM MiB | draft accept |
|---|---:|---:|---:|---:|---:|---|
| b13689 ref #1 (cache 4864, ub512) | 73.3 | 81.2 | 60.1 | 71.7 / 485.2 | 7379-7389 | 82/179, 92/133 |
| b13689 ref #2 | 71.1 | 74.6 | 59.3 | 72.4 / 483.1 | 7379-7389 | 82/179, 92/133 |
| b13689 ub1024 | 73.0 | 75.2 | 57.3 | 69.2 / **767.2** | 7475-7499 | 82/179, 92/133 |
| b13689 cache 5120 | 74.5 | 74.8 | 56.5 | 72.7 / 500.6 | 7633-7643 | 86/160, 92/133 |
| b13689 cache 5376 | 77.2 | 79.1 | 56.9 | 77.3 / 501.6 | 7891-7901 | 86/162, 93/134 |
| **Unsloth b13656 cache 4864 #1** | 77.9 | 83.3 | 52.3 | 58.0 / **1076.5** | 6269-6395 | 86/157, 92/133 |
| **Unsloth b13656 cache 4864 #2** | 78.0 | 83.7 | 56.0 | 57.5 / **1072.1** | 6269-6395 | 86/157, 92/133 |
| Unsloth ub1024 | 72.4 | 71.7 | 49.9 | 57.2 / **1156.1** | 6255-6339 | 86/160, 91/141 |
| Unsloth cache 5632 | 77.5 | 79.0 | 55.2 | 58.4 / 1069.9 | 6269-6395 | 86/157, 92/133 |
| Unsloth cache 6144 | 72.0 | 75.2 | 52.4 | 58.7 / 1076.9 | 6269-6395 | 86/157, 92/133 |
| Unsloth cache 6656 | 68.5 | 76.0 | 52.9 | 58.2 / 1068.4 | 6269-6395 | 86/157, 92/133 |
| Unsloth cache 0 | 23.5 | 32.5 | 37.6 | 36.5/36.7 / 347.4 | 2653-2663 | 86/157, 92/133 |
| Unsloth cache 3072 | 72.5 | 77.2 | 49.2 | 54.8/54.3 / 1029.7 | 5761-5871 | 86/157, 92/133 | |

Findings:
- **Unsloth fork b13656 is a major win on Gemma 26B**: long3k prefill **1072-1077 tok/s
  (+122% vs mainline 483-485)**, VRAM **6269-6395 MiB (-1.1 GB)** for the same nominal
  cache 4864, decode 78/84 prose/code (slightly above mainline 71-73/75-81), long3k decode
  52-56 (within small-sample noise of 59-60). Log shows `MoE cache: n_batch = 4096 for
  layer-major prompts (LLAMA_MOE_LAYER_MAJOR_BATCH=0 keeps it)` and KV layer sharing
  (`layer 3 sharing with layer 29`, `layer 0/1/2 sharing with layer 28`). Short-prompt
  prefill is lower (58 vs 72) because of layer-major batching overhead, irrelevant for
  long prompts.
- **MoE cache size is clearly honored up to ~4864 MiB and is the main decode lever**: on the
  Unsloth fork, cache 0 -> VRAM 2653 MiB, warmup 28.5, prose/code/long3k 23.5/32.5/37.6
  (prefill long3k only 347); cache 3072 -> VRAM 5761-5871, 72.5/77.2/49.2 (prefill 1030);
  cache 4864 -> VRAM 6269-6395, 77.9-78.0/83.3-83.7/52.3-56.0 (prefill 1072-1077). Requests
  above 4864 (5632/6144/6656) left VRAM at 6269-6395 and gave no further decode gain
  (clamped at ~4864 by the fit/VRAM limit). Cache 4864 is the right setting on Unsloth;
  on mainline cache 5376 fitted at 7891-7901 MiB (~290 MiB free, tight) with best prose 77.2.
- `-ub 1024` on mainline raises long3k prefill **+58%** (485 -> 767) at neutral decode and
  +120 MiB VRAM; on Unsloth it raises prefill to 1156 (+7%) for -7% decode — not worth it
  because Unsloth's default prefill is already >1k tok/s.
- Recommended final Gemma config: **Unsloth b13656 build**, cache 4864 MiB, share 0.90,
  MTP4, `-b 2048 -ub 512 -t 8 -ot exps=CPU -ctk q8_0 -ctv q8_0 -c 16384`. Quality
  re-verified on this build below: **9/10**, fails only math_train, same as mainline.

## P3-H4 — Unsloth fork matched prefill check on Qwen4 (b13689 vs b13656)

Same arms (`bench/arms_p3_qwen_unsloth.json`, Qwen4 UD-Q3_K_XL, cache 3072, share 0.90,
MTP n2, `-b 2048 -ub 512 -t 8`, q8 KV, `-ot exps=CPU,per_layer_token_embd=CPU`),
sequence main, Unsloth, main. Raw: `bench/runs/p3_qwen_unsloth.json`.

| engine | prose P | long3k P (prefill) | prose D | long3k D | VRAM MiB | RAM GB |
|---|---:|---:|---:|---:|---:|---:|
| b13689 #1 | 47.4 | 380.0 | 44.5 | 37.9 | 6651-6665 | 44.5-44.8 |
| b13689 #2 | 50.6 | 382.5 | 48.0 | 40.5 | 6651-6665 | 44.8-44.9 |
| Unsloth b13656 | 56.9 | **809.7** | 45.1 | 33.1 | 6471-6793 | 42.7-43.0 |

Long3k prefill is **2.13x** on the Unsloth build, matching the Gemma result (2.22x); short
prose prompt prefill is also higher (56.9 vs 49). Decode is similar (long3k 33 vs 38-41 is
a 15-token sample; draft acceptance same 10/10). VRAM is slightly lower at load (6471 vs
6651) but rises to 6793 on long3k (vs 6665). This confirms Phase II's unmatched hint with a
proper paired control: **use the Unsloth b13656 build whenever llama.cpp is the engine**,
especially for prefill-heavy prompts; keep Strata as the fastest Qwen4 engine.

## P3-H5 — Mistral 5 NemoChonk Nano 95B-A7B: assessed, not run

New strong model family (Mistral 5 Nano Preview, 95.2B total / 6.7B active, 512 experts
top-10, 1M ctx, MTP). ISTA-DASLab GSQ-RCO GGUF sizes: IQ2_XXS 28.14 GB, IQ2_XS 31.09 GB,
IQ2_S 34.05 GB, IQ3_XXS 37.01 GB, IQ3_S 39.97 GB; MTP sidecar 3.53 GB. Strata v0.2.42
ships `strata-nemochonk` 0.1.94 and native `.strata` tiers 38-51 GB. On this laptop,
desktop baseline is ~27.2 GB used (41.2 GB available of 68.4 GB), so loading IQ2_XXS
(28.14 GB) + MTP (3.53 GB) as host experts plus engine buffers would push total RAM to
~59-62 GB, above the 55 GB safe watchdog; the engine also computes 6.7B active parameters
per token with 10 routed experts on an AVX2 CPU, likely giving single-digit tok/s decode.
IQ2_XXS keeps 95.8% of base quality on the vendor benchmark, but drops 10-13 points on
agentic benchmarks. Verdict: **not run**; documented as future work for a 96 GB+ RAM or
16 GB+ VRAM machine. All numbers and links are in `work/research/CURRENT_RESEARCH_LANDSCAPE.md`
and the release/README sources in this report.

## Final Phase III quality checks

Both final V1 configurations were run through the 10-task quality suite on the final
engine/build/config:

| Configuration | Score | Failures | Raw JSON |
|---|---:|---|---|
| Gemma 4 26B-A4B QAT + MTP4, Unsloth b13656, cache 4864, share 0.90 | **9/10** | math_train only (same as mainline) | `bench/runs/p3_quality_gemma_unsloth.json` |
| Strata q4-lite 0.1.94 + ISTA IQ3_XXS + Q8 ngram + DFlash2, p8192 | **9/10** | logic_boxes only (same as Phase II) | `bench/runs/p3_quality_strata_final.json` |

Strata load 21.67 s, warm requests 0.4–2.2 s. Gemma quality passes logic_boxes and
tool_call; math_train is the known weak spot. Logs: `logs/run_p3_quality_gemma.out`,
`logs/run_p3_quality_strata.out`.

## Negatives and failed directions (Phase III)

1. Strata engine 0.1.94 "smarter cache placement" showed no measurable change on this
   8 GB q4-lite pack (identical 2286-2287 slots and hit policy).
2. `--pool-workers 9` and `--pool-affinity auto` did not beat the explicit 6 workers;
   9 workers clearly reduced decode (prose 70.4 vs 89-90), consistent with E-core /
   hyper-thread contention.
3. `--expert-cache-per-layer` lowered VRAM by 96 MiB but did not raise speed; the uniform
   profile already places hot experts well (hit rates 75-82%).
4. `--ple-io mmap` did not improve prefill/decode over direct reads (SSD fast enough).
5. `--spec 4` and `--spec 8` (via `user_args`) were neutral or mixed; default spec 6 conf
   0.35 remains best.
6. `--prefill-head-alias` alone fails to load; with `--short-read 0` it loads but loses
   decode/prefill speed, TTFT (+1.1 s) and VRAM (+490 MiB); reject.
6b. `STRATA_L3_PF=1` is a strong regression (-40% decode); `STRATA_ROUTE_PRIOR=1.5`,
   `STRATA_ADAPT_FETCH=1 --pcie-frac 0.25` and `STRATA_CPU_IQ_ALL_EXACT1=1` are neutral.
7. Unsloth cache requests >4864 MiB did not increase VRAM or speed (ceiling ~4864; cache 0
   and 3072 confirmed the flag is active and is the main decode lever).
8. Unsloth fork short-prompt prefill is lower than mainline (58 vs 72 tok/s at 71 tokens);
   the layer-major batch path pays off only for longer prompts.
9. Mistral 5 NemoChonk 95B not run (RAM ceiling + speed risk).

## Limitations

- Single machine, CPU-load-sensitive decode; prefill/TTFT are more stable.
- long3k/long8k decode uses 15 generated tokens; treat as indicative.
- Quality suite has 10 deterministic tasks; Unsloth and Strata final-config quality values
  are reported below when run.
- No compiler/CUDA toolkit: no custom kernel or pruning work.

## Final Phase III verdict

The best V1 configurations are unchanged in rank order from Phase II, with one upgrade:
Gemma 4 26B-A4B on the **Unsloth b13656 build** (prefill 1073 tok/s, 78/84 decode, 6.27 GB
VRAM, 9/10 quality) is now a strictly better llama.cpp option than mainline b13689; Strata
0.1.94 + ISTA IQ3_XXS + DFlash2 remains the fastest Qwen4 configuration (79-103 prose,
70-96 code, 1.7-1.9k prefill, 2.6 s TTFT, 9/10 quality). See `work/V1_REPORT.md` for the
consolidated three-phase ranking, final configs and reproduction instructions.
