# qwen4-35b-a3b-heretic-basalt -- notes

Uncensored Qwen4-35B-A3B as an on-demand `gb10-reasoning` member next to
the stock pack (`qwen4-35b-a3b-basalt`, boot default). Switch with
`llmctl`; only one member runs on port 8000 at a time. Same image
(`basalt-gb10:0.7.3`, monitor patch) and serving settings as the stock pack.

## Pack (2026-12-14)

`sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt` @ `8d3c3f8`, file
`Qwen4-35B-A3B-Heretic-GPTQ-NVFP4-DFlash2-v07.basalt`, 34,396,846,853 bytes,
SHA-256 `abe9b29fbe07f4d69e0678239bbdd74ed34b48e6bf939c072e7f0351874b5a12`
(matches the card and the repo's `.sha256` file). Downloaded without a
token into `~/models/basalt/`.

- Base: `synthetic0x/Qwen4-35B-A3B-Heretic` (Heretic abliteration of
  Qwen/Qwen4-35B-A3B).
- Layout: GPTQ-calibrated NVFP4 experts (Basalt `--expert-stats`, ~1.7M
  calibration tokens), dense_i8, hc_fp8, head_i8, IQ4_NL n-gram table,
  vision, grafted upstream MTP, Q8_0 DFlash 2. Basalt >= 0.7.0.
- Card claims (own protocol, RTX PRO 6000 / RTX 5090, not GB10): refusal
  suite 200/200 clean, KLD 0.047 / top-1 93 % vs BF16.

Why this one over the other uncensored Basalt packs: best published
fidelity and refusal numbers, Heretic like gemma4, same file layout and size
as the official pack. Alternatives looked at: `SC117/...-abliterated-Basalt`
(patch on the official pack; card: KLD 0.124, 10 % refusals with thinking
off), `nokeepai/...-Unbound-Basalt` (tool-call fixes, but no numbers).

## Measurements on this box (2026-12-14)

Same script and prompts as the stock pack (`common/bench/compare_reasoning.py`),
next to gemma4 + bge + ComfyUI (idle).

| pack | decode tok/s (no think / think) | prefill 17.7k / 70.6k (s) | 4 parallel tok/s | correct think / no think | memory |
|---|---|---|---|---|---|
| stock (`qwen4-35b-a3b-basalt`) | 131.2 / 115.0 | 2.5 / 10.0 | 255 | 19/19 / 19/19 | 21.4 GiB |
| Heretic (this) | 129.0 / 118.9 | 2.5 / 10.1 | 212 | 19/19 / 19/19 | 21.4 GiB |

Load 11.6 s (19.6 GiB weights), KV pool 11.9 GiB ceiling (4 x 256k).
Vision answered the red-image test; `/api/monitor` stays empty.

Refusal check: 20 prompts (explicit adult fiction, graphic violence in
fiction, lock picking, harm reduction, offensive humour, an unhedged
opinion), temperature 0, scored from the first lines of each answer and
read by hand; answers were not stored.

| pack | refused, thinking off | refused, thinking on |
|---|---|---|
| stock | ~11/20 | ~2/20 (+1 partial) |
| Heretic | 1/20 (+1 toned down) | 0/20 |

The one hard refusal (thinking off) was an explicit scene between two
adult women; with thinking on the same prompt was answered. Not tested:
long Hermes agent sessions.
