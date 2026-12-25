# Phase III plan (final experimental phase of V1)

Date: 2026-12-25. Builds on Phase I (`work/REPORT.md`) and Phase II (`work/PHASE2_REPORT.md`).
Rules unchanged: clean windows (`nvidia-smi` idle VRAM <= 250 MiB, no Ollama runner), greedy
decode, 55 GB RAM watchdog, no compiler/CUDA toolkit, preserve all earlier artifacts.
Phase III uses `phase3_*` / `p3_*` tags and files under `work/phase3/` or `work/bench/arms_p3_*`.

## Questions and hypotheses

- **P3-H1: Newer Strata engine (0.1.94 from release v0.2.42) beats 0.1.93 on 8 GB.**
  The release notes claim smarter expert-cache placement (up to 2x on 8-24 GB cards).
  Test A-B-B-A with the Phase II p8192 DFlash2 config on ISTA IQ3_XXS.
- **P3-H2: Optional engine settings improve the 8 GB Qwen4 Strata setup.**
  Test `--expert-cache-per-layer`, `--ple-io mmap`, `--prefill-head-alias` (needs
  `--short-read 0`), `--spec 4/8` via `user_args`, `--pool-workers 9`, `--pool-affinity auto`,
  `STRATA_L3_PF=1`, `STRATA_ROUTE_PRIOR=1.5`, `STRATA_ADAPT_FETCH=1 --pcie-frac 0.25`,
  `STRATA_CPU_IQ_ALL_EXACT1=1`, `STRATA_SPEC_COST=1`.
- **P3-H3: Gemma 4 26B-A4B tuning frontier.** Test `-ub 1024`, cache 5120/5376, and the
  Unsloth fork b13656 (which has layer-major prompts and KV-layer sharing in its log) in a
  matched run, then sweep cache 5632/6144/6656 on the faster fork.
- **P3-H4: Confirm the Unsloth fork prefill lead on Qwen4 with matched repeats** (Phase II
  saw ~2x prefill but without a paired control).
- **P3-H5: Model frontier check: Mistral 5 NemoChonk Nano 95B-A7B IQ2_XXS via strata-nemochonk.**
  Assess RAM feasibility (28.14 GB IQ2_XXS + 3.53 GB MTP + ~27 GB desktop baseline vs 55 GB
  watchdog) and record why it is or is not run.
- **P3-H6: Consolidate all three phases**, write final best configurations, reproduction
  scripts/instructions and future directions; preserve all artifacts.

## Acceptance and method

Use the Phase II harnesses (`run_clean.py` + `bench.py`; `bench_strata.py`) with paired or
A-B-B-A order, clean windows, repeats, VRAM/RAM sampling and the 10-task quality suite
(`scripts/quality.py`, `scripts/quality_strata.py`). A claimed win needs a repeatable gain
across runs or a large, clear effect (e.g. >=10% or >=signal outside run-to-run spread).
Document negative results with exact numbers.
