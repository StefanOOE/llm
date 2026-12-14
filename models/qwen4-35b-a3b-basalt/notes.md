# Qwen4-35B-A3B on Basalt

`gb10-reasoning` boot-default since 2026-12-14 (replaces
`qwen3.8-27b-uc-nvfp4`, which stays as an on-demand member).

## What runs

- Model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
  (Apache 2.0). MoE 256 experts top-8 + 1 shared (~3B active), 30 Gated
  DeltaNet + 10 Qwen Sparse Attention layers, a 20B-parameter n-gram
  embedding table at layer 2, MTP, vision + video, 1M native context.
- Pack: [jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt),
  `Qwen4-35B-A3B-NVFP4.basalt`, 34.4 GB, SHA-256
  `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0`
  (verified after download). Calibrated NVFP4 experts, int8 dense, IQ4_NL
  n-gram table, MTP + DFlash 2 drafters, BF16 vision. Card: KLD 0.071 vs
  BF16, 93.7 % top-1 (chat/multilingual ~91 %, code/reasoning ~97.7 %).
  Lives in `BASALT_MODELS_DIR` (`~/models/basalt`), mounted read-only.
- Engine: [Basalt](https://github.com/jesdga95/basalt) v0.7.3 (MIT), tag
  object `d569c5c`, commit `fc721de`. Native CUDA engine + Python server,
  OpenAI + Anthropic API. Supports the GB10 (arm64, sm_121) on the R580
  driver.

## Image

```sh
git clone --depth 1 --branch v0.7.3 https://github.com/jesdga95/basalt ~/src/basalt
cd ~/src/basalt && docker build --build-arg BASALT_MODELS=qwen4exp -t basalt:0.7.3-qwen4 .   # ~3 min
cd ~/llm/models/qwen4-35b-a3b-basalt/docker
docker build -f Dockerfile.nomonitor --build-arg BASE=basalt:0.7.3-qwen4 -t basalt-gb10:0.7.3 .
```

On arm64 CMake builds for sm_121 by itself (the Dockerfile's comment says
sm_120, which is the x86 default). `BASALT_MODELS=qwen4exp` builds only this
architecture.

Reviewed before use: the server makes no outbound calls except fetching
image URLs, which requests from other machines may only do for hosts allowed
with `--image-url-host` (none set). `serve/util/telemetry.py` only reads
local GPU/CPU stats for `/metrics`. The conversation disk tier is off by
default. `debug` (one log line per request) is off.

**Monitor patch** (`docker/Dockerfile.nomonitor`): Basalt keeps the last
100 requests (input, reasoning, output) in memory and serves them at
`/api/monitor`, open when no API key is set. This box keeps no prompts, so
`RECORDS = 0`. Verified: `/api/monitor` returns an empty list after the
benchmark, and `engine.log` (under `BASALT_DATA_ROOT/<slug>/.cache`) only
holds token counts and timings.

## Serving

`RUNTIME=basalt` in model.env. `common/lib.sh` writes
`BASALT_DATA_ROOT/<slug>/basalt_config.json` from model.env and runs the
image with the same container name, port and health semantics as the vLLM
models (`health-loading 503`: `/health` is 200 only once loaded), so the
systemd template, `wait_turn` and llmctl are unchanged.

- Load time about 12 s (19.1 GiB weights on the GPU, 0.5 GiB RAM).
- n-gram table read from the NVMe (`ple-io direct`), not pinned in RAM.
- KV int8, elastic pool up to 11.9 GiB, 4 slots up to 262144 tokens each.
- Process memory measured: 21.4 GiB after the benchmark, versus 35.8 GiB for
  qwen3.8-uc with the adapter.
- Default sampling comes from the pack: temperature 1.0, top_p 0.95,
  top_k 20.
- Thinking is on by default, at reasoning effort `high` (Qwen4 encoder).
  `chat_template_kwargs.enable_thinking` and `reasoning_effort` work per
  request.
- Any requested model name is answered. Hermes' fixed label works.
- Tool calls come back in OpenAI format (`tool_calls`), and
  `reasoning_content` is separate.
- Image input works (`vision dynamic`).

## Comparison of the gb10-reasoning variants (2026-12-14)

`common/bench/compare_reasoning.py`, the same prompts and checks for every
variant, on the live box next to gemma4 + bge (+ ComfyUI idle). The stock
NVFP4 and FP8 variants ran as one-offs with `MAX_MODEL_LEN=131072` and a
fixed 5.5 GiB KV, like qwen3.8-uc.

- decode: 3 prompts, streamed
- prefill: time to first token
- correct: 6 tool calls + 8 exact-answer math + 3 JSON + 2 German
  instructions, all checked automatically

| variant | decode tok/s (no think / think) | prefill 17.7k / 70.6k tok (s) | 4 parallel tok/s | correct think / no think | median tokens think | wall s, 19 tasks think | memory GiB |
|---|---|---|---|---|---|---|---|
| qwen3.8-uc NVFP4 + harness LoRA | 19.9 / 15.4 | 10.4 / 56.4 | 62 | 19/19 / 19/19 | 133 | 177 | 35.8 |
| qwen3.8-uc NVFP4, no LoRA | 21.3 / 17.6 | 7.6 / 43.9 | 70 | 18/19 / 19/19 | 100 | 142 | 35.8 |
| qwen3.8 stock NVFP4 (NVIDIA) | 31.3 / 26.4 | 7.0 / 41.5 | 98 | 18/19 / 19/19 | 137 | 99 | 31.1 |
| qwen3.8-uc FP8 | 18.3 / 16.0 | 9.5 / 51.3 | 60 | 19/19 / 19/19 | 156 | 219 | 38.2 |
| **Qwen4-35B-A3B, Basalt** | **131.2 / 115.0** | **2.5 / 10.0** | **255** | 19/19 / 19/19 | 158 | **28** | **21.4** |

Reading it:

- Qwen4 on Basalt decodes about 6x faster than the qwen3.8 variants: 3B
  active instead of 27B dense, plus DFlash 2 drafts. It reads prompts about
  4x faster and needs 14 GiB less memory.
- The correctness set is a sanity check, not a ranking. Every variant
  solves (almost) everything; the only misses are a German length limit.
- Side finding: the NVIDIA stock NVFP4 (ModelOpt) decodes ~50 % faster than
  orcarouter's uncensored NVFP4 (compressed-tensors) of the same model.
  That fits the kernel-path note in qwen3.8-27b-uc-nvfp4/model.env.
- Not measured here: long agent sessions under Hermes, and refusal
  behaviour (Qwen4 is the stock model, not abliterated).

## 1M context test (2026-12-14)

One-off with `MAX_MODEL_LEN=1048576`, 4 slots, int8 KV. A synthetic filler
text with a 6-digit code in the middle; the question asks for the code.
One request at a time, no prefix-cache hits.

| prompt tokens | time to first token | prefill tok/s | code found | MemAvailable after |
|---|---|---|---|---|
| 125k | 18 s | 6,850 | yes | 25.1 GiB |
| 250k | 40 s | 6,260 | yes | 22.1 GiB |
| 500k | 104 s | 4,830 | yes | 15.6 GiB |
| 985k | 275 s | 3,590 | yes | 5.0 GiB |

- 1M works: the needle was found at every length. Prefill slows from
  ~6.9k to ~3.6k tok/s, so a full 1M prompt takes ~4.5 minutes.
- The problem is memory. The elastic KV pool's ceiling is the smaller of
  slots x context and the free memory: 4 x 256k = 11.9 GiB, but 4 x 1M =
  41 GiB (all the free memory). Each slot keeps its last conversation, so
  the four test conversations held ~21 GiB and MemAvailable stayed at
  5 GiB until a restart. That would starve gemma4 / ComfyUI.
- `vram-reserve-mib` is no cap: it is a free-memory floor, so Basalt would
  refuse requests whenever ComfyUI is loaded. No other config key caps the
  pool.
- Decision (user): back to 262144 x 4 slots. Same ~12 GiB bound with
  1M x 1 slot or 512k x 2 slots if longer context is ever needed.
