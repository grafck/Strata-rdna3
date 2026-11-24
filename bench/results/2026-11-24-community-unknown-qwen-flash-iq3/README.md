# Community benchmark on AMD Radeon

Measured on 2026-11-24 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon, 24 GiB VRAM
- CPU: AMD Ryzen 9 5900 12-Core Processor (12 cores, 24 threads); installed RAM: 62.7 GiB; storage: not measured
- OS: Linux 7.3.4-1-cachyos; GPU driver: 7.3.4-1-cachyos; CUDA: not read
- Strata: project 0.1.49.1, commit 7cc97ca5; engine 0.1.49.1
- Background workloads and power limits: recorded — `sudo btrfs balance start /` (started 03:17 on the filesystem holding the model files) ended at 05:00:41, more than an hour before this run (06:04-06:08); the run went against the already-running `inference.strata.service` with the VRAM switcher and all other engine units stopped, no other load; power limit 303 W (unchanged).

## Model and configuration

- Model and quantization: qwen-flash-iq3
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0. The server was the systemd unit `inference.strata.service`, whose full engine environment (the Pareto-tuned `STRATA_*` set: `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_RDNA_MMVQ_WAVE=3`, `STRATA_TOPK_SPLIT_MIN=98304`, hipBLASLt gfx1100-100401 profile, GPU pinned by UID `GPU-110069a31ca0e438`) is in `rdna3/configs/iq3-1gpu.json` and the unit's drop-in, and is the same set the two earlier runs of today used.

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 101.2 (79.4-108.3) | 0.42 (0.37-0.47) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 2156.9 (1741.6-2208.8) | not measured | 1.88 (1.84-2.33) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3991.9 (2846.5-4053.5) | not measured | 4.05 (3.99-5.67) |
| agent session, follow-up turns | 14597 (14588-14606) at the last turn | see below | up to 64 | 3 | see below | 110.7 (83.3-129.1) | 1.75 (1.61-1.86) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.6 % (69.5-69.6); earlier-turn tokens read again per session: 4 (3-74) (earlier turns that the cache did not hold; the 13755 (13755-13755) new tokens of the files are read once); first turn (nothing cached) first token: 1.63 s (1.49-1.76).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 414.0 | 1.49 | 106.1 |
| 1 | 4126 | 631 | 3495 | 1901.5 | 1.861 | 83.3 |
| 2 | 5659 | 4189 | 1470 | 861.4 | 1.727 | 106.3 |
| 3 | 9092 | 5723 | 3369 | 1855.6 | 1.837 | 111.7 |
| 4 | 11848 | 9140 | 2708 | 1477.8 | 1.862 | 113.2 |
| 5 | 14606 | 11889 | 2717 | 1569.5 | 1.756 | 106.5 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. Total time of the suite: 80 s.
