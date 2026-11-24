# Community benchmark on AMD Radeon

> INVALID AS A MEASUREMENT — do not quote. This run ran while `sudo btrfs balance start /` was
> relocating the filesystem that holds the model files (03:17:10-05:00:41). The engine's startup
> PLE probe read 85,006 rows/s against 135,000+ on a quiet drive; the 16K repeats degraded
> 3979 -> 472 -> 167 tok/s, the 60 s no-progress watchdog fired mid-16K ("15 of 40 threads waiting
> on the disk (__iomap_dio_rw)"), and the agent test crashed the engine (SIGABRT 03:49:03, issue
> #29 hang guard). Kept as evidence of the contention failure mode; see the clean rerun in
> `2026-11-24-community-unknown-qwen-flash-iq3/`.

Measured on 2026-11-24 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon, 24 GiB VRAM
- CPU: AMD Ryzen 9 5900 12-Core Processor (12 cores, 24 threads); installed RAM: 62.7 GiB; storage: not measured
- OS: Linux 7.3.4-1-cachyos; GPU driver: 7.3.4-1-cachyos; CUDA: not read
- Strata: project 0.1.49.1, commit 64744457; engine 0.1.49.1
- Background workloads and power limits: not recorded

## Model and configuration

- Model and quantization: qwen-flash-iq3-IQ3_S
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged (hip backend); thinking off for the suite; temperature 0

```text
strata --pack iq3_s --native Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --expert-profile expert-profile.bin --prefill auto --spec 4 --spec-min-p 0.5 --mtp rt --max-context 262144 --kv int8 --ple-io direct --stats --vision --expert-cache auto --ple-row-cache 1048576 --conversation-cache-mib 4096 --conversation-cache-slots 1 --conversation-cache-min-free-mib 1024 --mtp-draft-vocab draft_vocab_zh60k.bin --kv-resident 32768 --pcie-frac 0 --vram-reserve-mib 896 --pool-workers 11 --mtp-q4 all --mtp-window 4096 --adapt-every 1 --adapt-swaps 32
```

Environment of the config: `STRATA_HIPBLASLT_TUNING=gfx1100-hipblaslt-100401.txt`, `STRATA_RDNA_MMVQ_WAVE=3`, `STRATA_PEER_TRANSPORT=host`, `STRATA_HIP_WMMA=1`, `STRATA_SELECT_WMMA=1`, `STRATA_SH_STREAM=0`, `STRATA_PREFILL_AUTO_MAX=32768`, `STRATA_PREFILL_MMQ_TILE_ROWS=32`, `STRATA_GR_RDNA=1`, `STRATA_GR_RDNA_Q8=1`, `STRATA_RDNA_Q6K=1`, `STRATA_GR_RDNA_A8=1`, `STRATA_QFUSE=1`, `STRATA_COMBINE_CPU=1`, `STRATA_VERIFY_QDEDUP=1`, `STRATA_WAIT_FUSE=1`, `STRATA_ROUTE_PUBLISH=1`, `STRATA_GR_INJ_UP=1`, `STRATA_PF_FUSED=1`, `STRATA_STAGER_RING=64`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_PREFILL_CPU_SHARE_MAX=4096`, `STRATA_GR_FUSED=1`, `STRATA_GDN_HEAD=1`, `STRATA_GDN_CHUNKED=1`, `STRATA_GDN_CHUNK_GDV=0`, `STRATA_PA_KLDS=1`, `STRATA_GDN_PP=1`, `STRATA_GDN_CONVL2=1`, `STRATA_GDN_NOY=1`, `STRATA_PF_GEMM=1`, `STRATA_PF_PAD=1`, `STRATA_HC_UPMIX=1`, `STRATA_PF_HCDOWN=1`, `STRATA_FUSE_CONVAB=1`, `STRATA_HEAD_MIX_MULTI=1`, `STRATA_PA_FAST=1`, `STRATA_PF_GROUP_RES=1`, `STRATA_PF_F16=2`, `STRATA_PREFILL_RING=192`, `STRATA_KV_HOST_DMA=1`, `STRATA_ADAPT_OVERLAP=1`, `STRATA_TOPK_SPLIT_MIN=98304`, `STRATA_QSA_ROWS=1`, `STRATA_ENGINE_NICE=0`

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 60.9 (34.3-89.3) | 0.48 (0.40-3.62) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 2158.2 (1365.6-2219.1) | not measured | 1.88 (1.83-2.96) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 471.9 (166.7-3979.1) | not measured | 34.05 (4.06-96.38) |
| agent session, follow-up turns | 14604 (14597-14611) at the last turn | see below | up to 64 | 2 | see below | 73.3 (33.6-127.7) | 1.99 (1.66-9.83) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.6 % (69.6-69.6); earlier-turn tokens read again per session: 3 (0-5) (earlier turns that the cache did not hold; the 13753 (0-13755) new tokens of the files are read once); first turn (nothing cached) first token: 15.73 s (3.93-27.54).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |

### Skipped and failed

- failed agent: {'type': 'server_error', 'message': 'the engine stopped unexpectedly (exit code -6); the next request restarts it'}

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. Total time of the suite: 259 s.
