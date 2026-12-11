# Community benchmark on AMD Radeon

Measured on 2026-11-24 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon, 24 GiB VRAM
- CPU: AMD Ryzen 9 5900 12-Core Processor (12 cores, 24 threads); installed RAM: 62.7 GiB; storage: not measured
- OS: Linux 7.3.4-1-cachyos; GPU driver: 7.3.4-1-cachyos; CUDA: not read
- Strata: project 0.1.49.1, commit 66453d4f; engine 0.1.49.1
- Background workloads and power limits: not recorded

## Model and configuration

- Model and quantization: qwen3.8-flash-next-gyro-gyro-m
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged (hip backend); thinking off for the suite; temperature 0

```text
strata --pack gyro-gyro-m --native Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf --ple-gguf Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf --expert-profile expert-profile.bin --expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5 --mtp rt --max-context 262144 --kv int8 --kv-resident 32768 --vision --vram-reserve-mib 700
```

Environment of the config: `STRATA_HIPBLASLT_TUNING=gfx1100-hipblaslt-100401.txt`

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 94.7 (73.6-99.4) | 0.38 (0.33-0.57) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 2332.4 (2233.3-2334.6) | not measured | 1.74 (1.74-1.82) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 4145.4 (4044.1-4148.0) | not measured | 3.90 (3.90-4.00) |
| agent session, follow-up turns | 14592 (14582-14602) at the last turn | see below | up to 64 | 3 | see below | 103.2 (48.8-145.5) | 1.71 (1.64-82.66) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.6 % (69.6-69.7); earlier-turn tokens read again per session: 3 (2-4) (earlier turns that the cache did not hold; the 13754 (13753-13754) new tokens of the files are read once); first turn (nothing cached) first token: 1.53 s (1.39-1.56).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 443.3 | 1.391 | 84.2 |
| 1 | 4124 | 631 | 3493 | 1939.9 | 1.824 | 75.1 |
| 2 | 5657 | 4187 | 1470 | 907.3 | 1.643 | 106.8 |
| 3 | 9090 | 5721 | 3369 | 1874.6 | 1.821 | 103.6 |
| 4 | 11838 | 9130 | 2708 | 1560.1 | 1.768 | 117.6 |
| 5 | 14582 | 11865 | 2717 | 1533.6 | 1.793 | 103.2 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. Total time of the suite: 192 s.
