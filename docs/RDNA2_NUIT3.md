# RDNA2 (gfx1031) — faster prompt reading for Qwen4 35B-A3B (q4_lite)

Unofficial, tested on one RX 6750 XT (12 GB), Qwen4-35B-A3B Heretic UD-IQ4_XS, MTP `--spec 2`, on top of `rdna2-elastic`.

## What changed
1. **Prompt QSA attention without matrix cores** (`qsa_pattn.cu`, opt-in `STRATA_PATTN_SM60=1`).
   RDNA2 has no matrix cores, so the prompt path ran its attention through the decode kernel 32 queries at a time
   (~20 % of prompt time). The sm_6x score/value kernels use only FP32 + warp shuffles; they are now built for HIP
   wave32 and `sm6x_device()` accepts HIP. Their score kernel was written for 12 query heads per KV head; q4_lite has 8,
   so a G = 8 butterfly was added (without it the kernel read past an 8-entry array: long-context recall 7/24).
   `qsa_pattn_parity` on the card: 468 cases, 0 differ.
2. **rocBLAS tuning table** `tools/hip/gfx1031-rocblas-tuning.txt` for `STRATA_ROCBLAS_TUNING` (made with `tune_rocblas`:
   expert GEMMs T 8..3072, dense T 256..8192). rocBLAS defaults pick small tiles on gfx1031.

## Recipe (qwen-web style config)
`--prefill 8192`, env `STRATA_ROCBLAS_TUNING=<table>`, `STRATA_PATTN_SM60=1`, plus the engine's existing fusions
`STRATA_TSUM CVEC_FUSE EXPDEC = 1`. Leave `STRATA_LFUSE`, `QFUSE`, `PLE_BATCH` off on this card: no speed gain here
and outputs then change from run to run.

## Measured (same machine, GPU alone)
| | before | after |
|---|---|---|
| decode (9 requests, mean of 4-5 runs) | 91.2 tok/s | 93.8 tok/s |
| prompt 2.7K / 13K / 20K tokens | 680 / 770 / 843 tok/s | 853 / 1200 / 1240 tok/s |
| HumanEval+MBPP 200 (executed) | 185 | 188 |
| GSM8K 150 | 146 | 146 |
| needle recall 24 (6-20K tokens) | 24 | 24 |

Not bit-identical to the old path (summation order changes); with this recipe, two runs gave the same text on 6/6
long prompts. Not used: `--prefill 12288` (+5-8 % at 20K tokens but not deterministic here),
`STRATA_PREFILL_CPU_SHARE=auto` (+5 % but timing-dependent, outputs change run to run).
