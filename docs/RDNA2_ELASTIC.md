# rdna2-elastic: `--vram-elastic` on AMD (HIP) + 12 GB recipe for Qwen4-35B-A3B

Unofficial fork branch of [Niko1221/Strata](https://github.com/Niko1221/Strata) v0.2.28 (engine 0.1.75).
Tested on an RX 6750 XT 12 GB (gfx1031), Ryzen 5 5600, 32 GB DDR4, Linux (CachyOS), ROCm TheRock 7.13.

## What it changes

Upstream, `--vram-elastic` (#533, the segmented expert cache that `POST /v1/vram` shrinks and grows) is
NVIDIA-only: on HIP the GPU vision reader has to keep its room in `--vram-reserve-mib` all the time
("no shrinking expert cache on HIP" in `serve/server.py`). With 12 GB that is ~950 MiB of VRAM that never
holds experts.

This branch implements the segmented arena with the HIP virtual memory API
(`hipMemAddressReserve` / `hipMemCreate` / `hipMemMap` / `hipMemSetAccess` / `hipMemUnmap`), same logic as
the CUDA path (`engine/src/core/expert_cache.cpp`), and lifts the HIP gate in `generate.cpp`. It is opt-in:
the engine only accepts `--vram-elastic` on HIP when `STRATA_HIP_VMM=1` is set.

With the config below the vision reader starts with the first picture: the cache gives back its last
segments for it (`VRAM 2560`), and takes them back when the reader has been idle for 120 s.

## Results (RX 6750 XT, Qwen4-35B-A3B UD-IQ4_XS, MTP drafting `--spec 2`)

Decode tok/s, aggregate of 3 prompts x 3-4 repetitions x 400 tokens (greedy), runs interleaved to cancel drift.
A Wallpaper Engine instance sharing the GPU costs ~10%, so results are split by whether it was running.

| Config | expert slots | cache hit | tok/s (wallpaper running) | tok/s (GPU alone) |
|---|---|---|---|---|
| official 0.1.75.1, vision reader resident | 3324 | 86.8% | 76.9 | ~85 |
| this build, `--vram-elastic` off | 3324 | 87.1% | 77.1 | 82.9 |
| this build, `--vram-elastic` + on-demand vision | 4097 | 89.8% | **78.0** | **86.2** |
| full recipe (elastic + MTP Q4 experts + FR draft vocab + `--mtp-q4 head`) vs my previous config | 4097 vs 3126 | | **77.2 vs 73.4** | **88.0** |

The engine change alone is worth +1 to +4% here (23% fewer expert misses); the bigger win is the ~950 MiB
the vision reader no longer pins. First picture after an idle period: ~5 s (reader start), then 2-4 s.
Stress test: 15 shrink/grow cycles (down to 315 slots and back) + 3 pictures, no fault, answers unchanged.

## Config (strata-qwen4 JSON used by `serve/server.py`)

```json
"vram_elastic": true,
"env": { "STRATA_HIP_VMM": "1" },
"vision": { "gpu": true, "elastic": true, "elastic_mib": 2560, ... }
```

Other settings that helped on 12 GB (all measured, see table):

- MTP draft layer experts in IQ4_XS/Q4_K instead of Q8_0: `tools/rdna2/quant_mtp_q4.py` (-390 MiB, same acceptance).
- `--mtp-draft-vocab` with a French+code vocabulary subset (`tools/draft_vocab.py`) and `--mtp-q4 head`.
- Did not help: learned expert profile (the adaptive tier already converges), `--mtp-q4 all`, `--spec 3`.

## Build

```bash
VARIANT=rx6000 ARCHS=gfx1031 SHAPE=q4_lite NO_PACKAGE=1 HP=... CORE=... LIBW=... \
  bash tools/packaging/build_hip_linux.sh
```

Drop the resulting `strata` into the official `strata-q4-lite-0.1.75.1-linux-x86_64-hip-rx6000` engine folder
(same ROCm libraries).
