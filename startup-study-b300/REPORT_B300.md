# SGLang Diffusion cold start on 1× NVIDIA B300: Wan 2.1 I2V 14B 720P

NVIDIA counterpart to the moonrise (MI350X) startup-time port study. It A/Bs Creatify's open PRs and proposal items, fal's flashpack, and the parallel O_DIRECT safetensors reader from sgl-project/sglang#55966 against current SGLang main. Every number below comes from runs on this box. Scripts, raw logs and per-run tables are in this directory.

## TL;DR

* **On main, the first DiT forward is 78.0 s cold and 71.4 s warm.** On a first boot with empty kernel caches it is 140.2 s. Weight I/O is a small share: the NVMe RAID gives 66 GB/s O_DIRECT and 37 GB/s buffered. The time goes to Python imports (~52 s, because the image sets `PYTHONDONTWRITEBYTECODE=1`) and to first-request JIT on an empty cache (~62 s).
* **With every measured change stacked, the first DiT forward is 25.0 s cold and 24.7 s warm (−53 s / −47 s).** The stack is the `.pyc` cache, Creatify #10 worker prestart (prototype), direct-GPU DiT, the parallel reader for the DiT and the text encoders, and #53295. Creatify reports 20 s on B200 for H3, Wan and LTX.
* **Ranked by seconds saved on B300:**
  1. persist kernel caches: 62 s, first start only
  2. persist `.pyc`: 29 s
  3. start the worker first (#10): 18 s alone, 11 s on top of the rest
  4. `--direct-gpu-weight-loading` (already on main): 9 s cold
  5. #51774 prefetch: 5 s cold, 0 on top of the stack
  6. text-encoder direct-GPU (#12): 3 s
  7. #53295: 1 s
  8. #54525: 0 s cold vs the streamer
  9. #55966-style reader: 0.3-1 s vs the streamer on this disk, but ~9 s vs the default loader
  10. flashpack: DiT 1.3 s from a bf16 pack, 10-40× faster than diffusers' own loader, but only ~1 s ahead of SGLang's direct-GPU readers
* **The moonrise diffusion reader (kevin-mii `parallel-safetensors-diffusion`) had 3 bugs, found here and fixed in d7320c7467:**
  1. misaligned adopted views crashed CuTe kernels at the first step (NVIDIA only)
  2. retained staging buffers held +64 GB of VRAM
  3. the `auto` probe poisoned itself across restarts

  The fixed reader was verified on B300.

## Setup

| | |
|---|---|
| Host | RunPod, Lenovo ThinkSystem SR680a V4, bare metal in a Docker container, 2× Xeon 6787P (344 threads), 4 TB RAM |
| GPU | 1× NVIDIA B300 SXM6 (275 GB), driver 595.112 |
| Storage | overlay → ext4 → md1 RAID10 of 6× Samsung PM1743 Gen5 NVMe |
| Software | lmsysorg/sglang:dev, torch 2.14.1+cu130, SGLang main `51d9f3de` |
| Model | `Wan-AI/Wan2.1-I2V-14B-720P-Diffusers`, 90.1 GB on disk: DiT 65.6 GB fp32 in 14 shards, UMT5 22.7 GB fp32, CLIP 1.3 GB, VAE 0.5 GB |
| Request | `sglang generate`, image-to-video 1280×720, 17 frames, 2 steps, seed 0; the moonrise first-request shape |
| Placement | Auto memory policy keeps every component resident on the GPU (no CPU offload) |

**Clock.** Seconds from launching `sglang generate` to the `[DenoisingStage] started` log line, called "first DiT forward". Each log line is timestamped against the launch (see `scripts/run_gen.sh`).

**Cold.** Every model file is evicted with `posix_fadvise(DONTNEED)`, since `/proc/sys/vm/drop_caches` is read-only. The container shares the host kernel, so this is a real eviction and no host page cache sits underneath. It was checked with `mincore` (100% → 0% resident) and with `md1` diskstats, which show the bytes being re-read from the disks.

**Warm.** The whole model is in the page cache; it is read in before the run.

**Kernel caches** (`~/.cache/sglang`, `~/.cache/sgl_diffusion`, `~/.nv/ComputeCache`) are warm unless the row says "first boot".

**Reps.** Each arm ran 2× cold and 2× warm, alternating. Run-to-run spread is under 0.7 s.

## Raw disk (step 2)

`scripts/diskbench.py` reads the 14 DiT shards (65.6 GB, evicted before each pass) in 16 MiB chunks.

| threads | buffered | O_DIRECT |
|---:|---:|---:|
| 1 | 3.45 GB/s | 21.8 GB/s |
| 16 | 36.7 GB/s | **65.9 GB/s** |
| 64 | 34.3 GB/s | 60.0 GB/s |
| 16, 4 MiB chunks | 9.9 GB/s | 61.1 GB/s |
| 64, 4 MiB chunks | 7.0 GB/s | 60.3 GB/s |

O_DIRECT beats buffered by about 1.8× at the best thread count. Buffered is fast only with large chunks and many threads; single-threaded it is 3.45 GB/s.

So B300 sits between the two published cases. Creatify's B200/Modal hosts read 16-17 GB/s buffered with no O_DIRECT gain. MI350X caps buffered at 3-6 GB/s.

From the page cache, a parallel reader reaches ~30 GB/s to the GPU, about the same as O_DIRECT from disk (31 GB/s). On this box O_DIRECT never loses, even when the cache is hot.

## Baseline: where 78 seconds go (main, step 1)

| Phase (s since launch) | first boot | cold | warm |
|---|---:|---:|---:|
| CLI imports + server-arg resolution ("Starting server") | 28.2 | 28.0 | 28.0 |
| Worker spawned and imported (first worker log line) | 51.8 | 51.6 | 51.6 |
| Pipeline init → `Loading pipeline modules` | 55.1 | 54.9 | 54.9 |
| DiT load (fp32 → bf16) | 12.8 | 12.8 | 8.0 |
| Text encoder (UMT5) load | 4.2 | 4.0 | 2.8 |
| Image encoder (CLIP) load | 0.9 | 0.7 | 0.35 |
| VAE load | 1.8 | 0.5 | 0.4 |
| Worker ready | 76.9 | 75.1 | 68.5 |
| First request: text encode / image encode / VAE encode | 32.8 / 7.6 / 21.7 | 1.8 / 0.4 / 0.7 | 1.8 / 0.4 / 0.7 |
| **First DiT forward** | **140.2** | **78.0** | **71.4** |
| First denoise step done | 152.7 | 82.7 | 76.0 |
| Process exit | 161.5 | 89.7 | 82.8 |

* **Imports are ~52 s of every start.** The image sets `PYTHONDONTWRITEBYTECODE=1` and the editable SGLang tree has no `__pycache__`. Each process therefore compiles ~4,000 SGLang modules from source: 9.5 s of `builtins.compile` in a cProfile of `import sglang.srt.layers.quantization` alone. That happens twice, in the launcher and then in the spawned worker.
* **Even with `.pyc` cached, the registry import costs ~10 s per process.** `sglang.multimodal_gen.registry` → pipeline configs → `configs/models/dits/cosmos3video` → `sglang.srt.layers.quantization` (6 s) → every quantization method plus flashinfer, cutlass-dsl, transformers and diffusers.
* **The default DiT path is CPU-bound.** It mmaps the fp32 shards and calls `.to(cuda, bf16)`, so the cast runs on the CPU. Warm that is 8 s for 65.6 GB (~8 GB/s); cold it is 12.8 s. On one shard, casting on the GPU instead is 2.2× faster (`scripts/h2d_bench.py`).
* **First boot adds 62.2 s of JIT** across text encode, image encode and VAE encode, plus a slower first step. That is ~718 MB in `~/.cache/sglang/nv` (cute-dsl / sgl JIT), 18 MB in `~/.nv/ComputeCache` and Triton files. Its first 76 s are identical to a cold start.

## A/B results (step 3), one change at a time vs main

All numbers are mean seconds to the first DiT forward. "Phase" is where the time moved. Full per-run tables: `logs/batch1_table.md`, `logs/batch2_table.md`, and `scripts/aggregate.py`.

| Arm | cold | Δ cold | warm | Δ warm | Phase hit |
|---|---:|---:|---:|---:|---|
| main | 78.0 | — | 71.4 | — | |
| first boot (kernel caches empty) | 140.2 | **+62.2** | | | first request (JIT) |
| `.pyc` persisted (#55582 guidance; Creatify #4) | 48.7 | **−29.3** | 42.5 | **−28.9** | launcher 28.0 → 13.5 s, worker up 51.6 → 24.3 s |
| #10 worker prestart (prototype, below) | 59.7 | **−18.3** | 53.8 | **−17.6** | worker imports overlap the launcher's (worker up at 31 s) |
| `--direct-gpu-weight-loading` (main; Run:ai streamer) | 68.6 | **−9.4** | 67.3 | −4.1 | DiT 12.8 → 3.3 s; streamer reads O_DIRECT at 20 GiB/s |
| #55966-style reader, fixed (`parallel-safetensors-diffusion` d7320c7467, + direct-GPU) | 69.0 | −9.0 | 66.8 | −4.6 | DiT 2.6 s (30 GB/s); vs the streamer: −0.3 cold, −0.5 warm |
| #54525 pinned reader (+ direct-GPU) | 69.5 | −8.5 | 65.1 | −6.3 | DiT 4.1 cold / 2.0 warm; vs the streamer: **+0.9 cold**, −2.2 warm |
| #51774 page-cache prefetch | 72.6 | **−5.4** | 72.3 | **+0.9** | DiT 12.8 → 8.3, TE 4.0 → 2.9 cold; prefetch read 90.1 GB in 2.0 s at 45 GB/s |
| #12 text-encoder direct-GPU (prototype) | 75.3 | −2.7 | 70.2 | −1.2 | UMT5 4.0 → 1.4 s, CLIP 0.7 → 0.1 s |
| #53295 package-distributions once per worker | 77.1 | −0.9 | 70.2 | −1.2 | worker imports; `packages_distributions()` is 0.8 s here and called twice |
| #8 lazy `sglang.srt.layers.quantization` (prototype) | — | ≈0 | — | ≈0 | worker import 11.38 → 11.67 s: same deps arrive via other paths |

Notes:

* **Run:ai and #55966 leave the page cache cold.** Both read the DiT with O_DIRECT, so a "warm" restart after them still reads the DiT from disk. `run_gen.sh` reads the model in before every warm run. The earlier direct-GPU warm runs were re-run as `directgpu_tw*` (67.3 s).
* **#51774 is +0.9 s when warm.** Its helpers re-read 90 GB that is already cached.
* **#54525 vs the Run:ai streamer:** no cold gain, a warm gain only. This confirms the moonrise review and the PR's own cold result (65.1 vs 65.0 s).
* **#53295:** the moonrise estimate was ~0.34 s per GPU process; here it is ~1 s, because `packages_distributions()` costs 0.8 s per call on this image.

### Stacks (all with `.pyc` persisted)

| Stack | cold | warm |
|---|---:|---:|
| `.pyc` + `--direct-gpu-weight-loading`: available on main today, no code | 43.2 | 43.7 |
| + parallel reader (DiT + encoders) + #12 + #51774 + #53295, no prestart | 36.2 | 36.0 |
| **+ #10 prestart** (`stack_all`) | **25.0** | **24.7** |
| same without #51774 | 24.7 | 24.8 |

Phases of `stack_all` (cold):
* launcher imports + server args: 13.8 s, now the critical path
* worker running: 14.6 s
* `Loading pipeline modules`: 16.4 s
* loads: DiT 2.6 s, UMT5 0.6 s, CLIP 0.1 s, VAE 0.3 s
* worker ready: 22.0 s
* first DiT forward: 25.0 s

The prestarted worker finishes its own imports before the launcher does and waits for the spec. The next item is therefore Creatify #7: resolve built-in pipeline configs without importing pipelines, so the launcher stops importing the full registry. That is the 0.6 s launcher in their RFC (#51383) and is not prototyped here.

## flashpack (fal) vs safetensors

`scripts/flashpack_bench.py` uses flashpack `b1058b4` (v0.4.x). Its diffusers and transformers mixins wrap `WanTransformer3DModel`, `UMT5EncoderModel`, `CLIPVisionModel` and `AutoencoderKLWan`.

Each component is converted at its serving dtype: DiT, UMT5 and CLIP in bf16, the VAE in fp32. As a control, each is also re-saved as plain safetensors at the same dtype, which separates the reader's effect from the fp32 → bf16 size halving. Conversion takes 73 s (DiT) + 28 s (UMT5) + 6 s + 2 s.

Each load runs in a fresh process, to `cuda`, timed after imports. Columns are mean of 2 (individual runs in brackets). Raw data: `logs/flashpack_load.log`.

| Component | orig: hub checkpoint via diffusers / transformers | st: bf16 safetensors via diffusers | **flashpack** | SGLang direct-GPU, for reference (end-to-end runs above) |
|---|---|---|---|---|
| DiT (32.9 GB bf16; 65.6 GB fp32 orig) | 54.7 cold / 26.9 warm | 13.0 / 6.3 | **1.28 / 1.28** (25.7 GB/s) | 3.3-3.5 (Run:ai), 2.6 (parallel reader), fp32 files |
| UMT5 (11.4 GB bf16; 22.7 GB fp32 orig) | 16.1 / 5.0 | 4.3 / 2.5 | **0.88 / 0.86** | 0.6 (parallel reader, #12 prototype), fp32 files |
| CLIP (0.6 GB) | 0.34 / 0.13 | 0.62 / 0.43 | 0.59 / 0.57 | 0.1 |
| VAE (0.5 GB fp32) | 0.27 / 0.16 | 0.25 / 0.14 | 0.29 / 0.29 | 0.3 |

**Reading:**

* **Inside diffusers, flashpack is a 10-40× win.** Diffusers' safetensors path is single-threaded mmap plus a CPU cast. flashpack is O_DIRECT (cold-gated by mincore) + 16 pinned `preadv` threads + overlapped H2D.
* **Against SGLang it is a much smaller gain.** SGLang already has direct-GPU readers that load the same DiT from the original fp32 files in 2.6-3.3 s. flashpack's remaining edge (1.3 vs 2.6 s for the DiT) is mostly the pre-cast bf16 pack, which halves the bytes. A bf16 safetensors file through the #55966-style reader would get most of it (est. 32.9 GB / 30 GB/s ≈ 1.1 s).
* **flashpack is slower on small components.** On CLIP and the VAE its fixed per-load cost (pinned buffers, threads) makes it slower than plain safetensors.
* **Its reader design is the same recipe as #55966.** Both also do sharded distributed reads (flashpack v0.4.1 has sharded reads, #55966 all-gathers slabs). So on SGLang the reader half of flashpack is already covered.
* **Not tested here:** flashpack inside SGLang. SGLang's DiT is its own class with fused QKV etc., so a flashpack pack of the diffusers module does not map 1:1. Multi-GPU sharded reads also need more than one GPU.

## Bugs found in the moonrise diffusion reader (`parallel-safetensors-diffusion` @ 0f559dee0f), fixed in d7320c7467

1. **Misaligned adopted views → CuTe crash (NVIDIA only).** Tensors whose checkpoint dtype matched the model dtype were adopted as views into the staging buffer at their safetensors offset, which is only itemsize-aligned. The CuTe-DSL fused residual+norm kernel raised `Misaligned Tensor data on argument #5` at the first denoising step: 12/12 runs failed. ROCm does not use those kernels, so MI350X passed.
2. **+64 GB VRAM.** Those views pinned whole ~4.9 GB staging buffers ("12 replaced for retained views"). The loaded DiT used 95.09 GB vs 30.54 GB. Moonrise reproduced this on MI350X.
3. **`auto` probe self-poisoning.** The timed 4 × 16 MiB buffered probe leaves its windows in the page cache. On the next start the probe hits them (8.8 GB/s, while mincore says 1.8% resident) and picks buffered for a cold file. End to end: 13/14 files buffered at 19 GB/s vs 31 GB/s.

The fix clones every tensor out of staging and makes `auto` mincore-only. Verified here (`logs/verify_psfix.out`): 4/4 runs succeed, vram 30.54 GB, peak 61.2 GB (same as main). O_DIRECT counts are right in all four cases: 14/14 cold, 14/14 after an O_DIRECT restart, 0/14 fully cached, 14/14 after evicting again.

## Prototypes written for this study (Creatify proposal items with no public code)

Code is in `prototypes/creatify_10_12_prototype.diff`, applied on main `51d9f3de` and env-gated.

* **#10 worker prestart** (`SGLANG_DIFFUSION_WORKER_PRESTART=1`). `sglang.cli.main` spawns one worker per GPU right after argparse. Each one runs platform init and plugin hooks, imports `gpu_worker`, then blocks on a pipe. `_start_scheduler_processes` sends each the `SchedulerProcessSpec` plus the launcher's `os.environ` instead of spawning. It is single-node only, and an unclaimed worker exits on EOF.
  * **Caveat:** env vars that are read at import time are frozen before the launcher resolves its arguments.
* **#12 text-encoder direct-GPU** (`SGLANG_DIFFUSION_TE_DIRECT_GPU=1`). `TextEncoderLoader._get_all_weights(to_cpu=False)` feeds the fixed parallel reader. It is used only when the encoder is GPU-resident and unquantized, and it covers UMT5 and CLIP.
* **Parallel reader for DiT direct-GPU loads** (`SGLANG_DIFFUSION_PARALLEL_SAFETENSORS=1`). It reuses the d7320c7467 reader through a hook in `safetensors_weights_iterator`.

## Ranked table (step 4)

**Does it carry to AMD?** MI350X buffered reads cap at 3-6 GB/s and O_DIRECT reaches 18-33 GB/s (moonrise). Per moonrise, the Run:ai streamer is not installed on ROCm, so direct-GPU falls back to `safe_open(device=cuda)`.

| # | Technique | Phase | B300 saved | Carries to AMD? |
|---:|---|---|---:|---|
| 1 | Persist kernel caches across containers (#55582; Creatify #14) | first request (JIT) | **62 s** (first start of a container) | **Yes.** It is per-container compile work. ROCm JIT (aiter, Triton, HIP) differs in size; measure on moonrise. |
| 2 | Persist `.pyc` / ship bytecode in the image (#55582; Creatify #4) | launcher + worker imports | **29 s** | **Yes, if the ROCm image also sets `PYTHONDONTWRITEBYTECODE=1`.** CPU-bound, independent of disk. |
| 3 | Start the worker before the launcher resolves args (Creatify #10, prototype) | launcher ∥ worker imports | **18 s** alone, **11 s** on top of #2 | **Yes.** CPU-bound. |
| 4 | Direct-GPU DiT load (`--direct-gpu-weight-loading`, main) | DiT load | **9 s** cold, 4 s warm | **Only with a fast reader.** On ROCm it falls back to `safe_open(cuda)` (buffered, single-threaded), so pair it with #5. |
| 5 | Parallel O_DIRECT reader (#55966 → `parallel-safetensors-diffusion`) | DiT (+ encoder) load | ~9 s vs the default loader; 0.3-1 s vs the Run:ai streamer | **Yes, larger on AMD.** It replaces a 3-6 GB/s buffered path with 18-33 GB/s O_DIRECT and has no streamer to compete with. |
| 6 | Page-cache prefetch during imports (#51774) | component loads (cold) | 5 s cold, −0.9 s warm, 0 on top of the stack | **Partly.** It reads buffered (8 × 4 readers), so on MI350X 90 GB takes ~15-30 s. That still overlaps ~50 s of imports on main, but not a 15 s stack. Useless before an O_DIRECT reader. |
| 7 | Text-encoder direct-GPU (Creatify #12, prototype) | UMT5 + CLIP load | 3 s cold, 1 s warm | **Yes, larger on AMD.** 24 GB of encoders on the buffered path is ~4-8 s there. |
| 8 | Package-distributions once per worker (#53295) | worker imports | 1 s | **Yes.** CPU-bound. |
| 9 | Pinned parallel reader (#54525) | DiT load | 0 s cold, 2 s warm vs the streamer | **Superseded by #5:** no O_DIRECT and no cross-GPU split. |
| 10 | Lazy quantization registry (Creatify #8, prototype) | imports | ≈0 alone | **Not alone.** The real win is Creatify #7: the launcher stops importing the registry, worth up to ~13 s on the stack's critical path. |
| 11 | flashpack (fal), as a format for SGLang | DiT / encoder load | est. ~1-1.5 s vs SGLang's fixed parallel reader (DiT 1.3 vs 2.6 s); 10-40× vs diffusers' own loader | **Reader: same as #5, so yes** (O_DIRECT + pinned + streams). The extra gain comes from a pre-cast bf16 pack and does not depend on the platform. A new on-disk format is a large change for ~1 s; a bf16 safetensors re-save through #5 gets most of it. |

**Not measured:**
* Creatify #13 (prefetch into exportable VRAM)
* #7 / #6 / #9 import trims (only #8 was tried)
* #2 / #5 multi-GPU items: already merged on main and inert at 1 GPU
* Multi-GPU sharding for #55966 or flashpack: this box has one GPU

## Files

* `scripts/run_gen.sh`: one timed `sglang generate` (cold = fadvise evict, warm = read in first)
* `scripts/parse_runs.py`, `scripts/aggregate.py`: log → milestone tables
* `scripts/pagecache.py`: evict and residency via `posix_fadvise` / `mincore`
* `scripts/diskbench.py`: buffered vs O_DIRECT
* `scripts/h2d_bench.py`: per-path shard → GPU
* `scripts/probe_check.py`: the `auto` probe check
* `scripts/flashpack_bench.py`: convert and load per component
* `scripts/batch*.sh`: the exact A/B sequences that were run
* `logs/runs/*.log`: every run's timestamped log; `.resident` is page-cache residency at launch
* `logs/importtime_*`, `logs/*.prof`: import profiles
* `prototypes/`: Creatify #10 / #12 prototype diff, and the first O_DIRECT reader prototype
