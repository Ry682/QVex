# QVex

An inference engine for **Qwen3.5-9B on Apple Silicon**, built on MLX with its own forward pass,
custom Metal kernels and a thermal governor designed for a fanless MacBook Air.
Web UI and OpenAI-compatible API included. It also runs **Qwen4-35B-A3B** straight from
unsloth's GGUF on a 16 GB Mac, streaming its experts from the SSD (see [Qwen4-35B-A3B](#qwen4-35b-a3b-gguf)).

> Italian version: [README.it.md](README.it.md) · Quantization write-up (Italian): [reports/studio-quantizzazione.md](reports/studio-quantizzazione.md)

## Highlights

- **Own Qwen3.5 forward pass** (24 Gated DeltaNet + 8 gated-attention layers) with a Metal kernel for the DeltaNet recurrence; the state can be saved for rollback.
- **Thermal governor**: caps tok/s and pauses prefill to stay under a target temperature (Eco 70 °C / Balanced 80 °C / Max 95 °C). Power and temperature come from [`macmon`](https://github.com/vladkens/macmon), no sudo.
- **MTP speculative decoding** using Qwen's own MTP head as draft model (~490 MB download, only the MTP tensors are fetched via HTTP Range).
- **qvex-q4** ([weights on Hugging Face](https://huggingface.co/Ry682/qvex-q4)): a 4-bit quantization built from the bf16 weights with an importance matrix (imatrix). Same MLX format, same speed and memory, **2.7x lower KL** than the stock MLX 4-bit.
- **Agent mode** with sandboxed tools; writing files and running Python require confirmation.
- **Terminal client** (`./qvex`): chat, one-shot answers with pipes, and agent mode with y/N approvals.

## Requirements

- Apple Silicon Mac, macOS, 16 GB RAM (developed on a MacBook Air M5)
- [`uv`](https://github.com/astral-sh/uv) (the first run creates the Python 3.12 venv)
- [`macmon`](https://github.com/vladkens/macmon) (optional, for power/temperature telemetry): `brew install macmon`
- A Qwen3.5-9B MLX 4-bit model. Either:
  - **qvex-q4** in `models/qvex-q4/` (download it from [Hugging Face](https://huggingface.co/Ry682/qvex-q4), see "Getting the model" below), or
  - the LM Studio build `lmstudio-community/Qwen3.5-9B-MLX-4bit` in `~/.lmstudio/models/` (used as fallback, and required by the `quant/`, `tests/` and `bench/` scripts for config/tokenizer).

## Quick start

```bash
./start.sh
```

Open http://127.0.0.1:8080 and press **Load**. Options: `--model DIR`, `--port`, `--mode eco|balanced|max`, `--mtp-mode off|auto|on`, `--preload`.

Turbo mode (speculative decoding) needs the MTP head, downloaded once:

```bash
.venv/bin/python tools/fetch_mtp.py --bits 4
```

API example:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"stream":false,"enable_thinking":false}'
```

Responses include `x_stats` (tok/s, J/token, max temperature, cached tokens).

## Terminal

```bash
./qvex
```

`./qvex` is a terminal client of the same server; if no server is running it starts one in the background
and stops it on exit (the web UI works at the same address meanwhile).

In an interactive terminal it opens a full-screen interface (`engine/tui.py`, built with Textual): the conversation
on the left (reasoning folds away when the answer starts, tool calls as cards, approvals in a dialog) and on the right
the **context** message by message against the 262,144-token limit, with the tokens the engine keeps for the next
turn and the KV cache size, the **last answer** (first token, tok/s, reasoning tokens, J/token, max °C), the **machine**
live (temperature against the target, power, GPU, CPU, memory, heat mode) and **session** totals.
Keys: `Esc` stop, `Ctrl+N` new chat, `Ctrl+T` reasoning, `Ctrl+G` agent, `Ctrl+O` heat mode, `Ctrl+L` load/eject, `Ctrl+Q` quit.
`./qvex --plain` keeps the simple line mode.

| Usage | What it does |
|---|---|
| `./qvex` | full-screen interface with context and live stats (`--plain`: line mode, Ctrl+C stops, Ctrl+D exits) |
| `./qvex "question"` | one answer, then exit; only the answer goes to stdout, reasoning and stats to stderr |
| `cat file.py \| ./qvex "explain this"` | stdin is attached to the question |
| `./qvex --agent [FOLDER]` | agent mode on a folder (default `~/QVex`); writes and Python runs ask `Allow? [y/N]` |
| `./qvex --think` | short reasoning (512 tokens) instead of none |

Commands inside the chat: `/new`, `/agent [folder]`, `/chat`, `/think on|off`, `/mode eco|balanced|max`,
`/load`, `/eject`, `/status`, `/quit`. End a line with `\` to continue it on the next one.

## Qwen4-35B-A3B (GGUF)

QVex runs [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (35B parameters, 3B active)
from unsloth's `UD-Q4_K_XL` GGUF on a 16 GB MacBook Air. The 36 GB model does not fit in memory, so
`engine/qwen4/` reads the GGUF directly. The dense weights (~2.5 GB) stay in RAM in their GGUF formats,
and custom Metal kernels compute with them without converting. The routed experts are read from the SSD
on demand into an LRU cache sized from the free memory (4–6 GB). The PLE n-gram table stays on the SSD.
Qwen3.5-9B remains the default model.

The implementation follows llama.cpp's `qwen4exp` graph, checked layer by layer against llama.cpp
(`tests/qwen4_parity.py`): Gated DeltaNet and gated attention, a 256-expert MoE (top-8 + shared)
in every layer, 4-stream hyper-connections, PLE n-gram embeddings, QSA sparse attention past
2,048 tokens and the MTP block. Architecture notes (Italian): [reports/qwen4-architettura.md](reports/qwen4-architettura.md).

Setup (36 GB download):

```bash
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --local-dir models/qwen4-35b-a3b
.venv/bin/python tools/qwen4_setup.py     # tokenizer files next to the GGUF (copies the 9B tokenizer.json)
```

`tools/qwen4_setup.py` takes `tokenizer.json` from the LM Studio Qwen3.5-9B folder: the GGUF vocabulary
is identical to it, which the script checks.

Run it with `./start.sh --model qwen4` or `./qvex --model qwen4`. In the terminal, `/turbo on|off|auto`
toggles MTP speculative decoding. Close memory-hungry apps first: every GB left free goes to the
expert cache and saves SSD reads.

Measured on a MacBook Air M5 16 GB (fanless), varied Italian/English/code prompts, cache warm:

| | Speed | Energy | Temperature |
|---|---|---|---|
| decode, default | 8.5–12 tok/s | 0.34–0.40 J/token | 50–60 °C |
| decode, `/turbo on` (MTP, 76% drafts accepted) | 11–13.5 tok/s | 0.59–0.66 J/token | 60–73 °C |
| prompt, 8,192 tokens | ~96 tok/s | 80 mJ/token | ~70 °C |
| decode after 8,192 tokens | 6–8 tok/s | 0.51–0.54 J/token | ~70 °C |

MTP is exact: each draft is kept only when the model samples that same token, so the output
distribution does not change. It is **off by default**: the GPU then runs back to back, and macOS
raises its clock from ~930 to ~1,400 MHz, so a token costs ~75% more energy.
Speed is limited by memory bandwidth (~3 GB of weights read per token) and by SSD latency on expert
misses. Shortcuts that would trade quality for speed were measured and rejected: re-quantizing the
dense weights, fewer experts per token, and skipping missing experts. The KL measurements are in
`tests/qwen4_kl.py` and `tests/qwen4_skip_kl.py`.

Sampling follows the model card: T 1.0 / top-p 0.95 / top-k 20 with reasoning, and
T 0.7 / top-p 0.8 / top-k 20 / presence penalty 1.5 without it.

## qvex-q4 results

Measured on 40 held-out evaluation windows (KL against the original bf16 model), MacBook Air M5:

| Model | KL ↓ | Same top token | Perplexity | Tasks | tok/s | J/token |
|---|---|---|---|---|---|---|
| bf16 original | 0 | 100% | 5.75 | – | – | – |
| **qvex-q4** | **0.026** | **91.9%** | **5.89** | 21/24 | 24.2 | 0.26 |
| LM Studio MLX 4-bit | 0.069 | 86.7% | 5.98 | 21/24 | 25.2 | 0.26 |
| qvex-mix 3/4 bit (4.0 bpw) | 0.066 | 86.9% | 6.13 | 21/24 | 26.1 | 0.31 |
| qvex-q3 | 0.109 | 84.1% | 6.42 | 20/24 | 28.4 | 0.37 |

Caveats: only 24 verifiable tasks (a sanity check, not a benchmark); the energy runs always used the same model order and GPU clocks drift during a session, so part of the 3-bit energy penalty may be an ordering effect; one machine only.

### MTP speculative decoding (256 tokens, T=0.7)

| Prompt | Normal | MTP | Acceptance |
|---|---|---|---|
| code | 25.4 tok/s · 0.34 J/tok | 34.0 tok/s · 0.39 J/tok | 76% |
| prose | 24.6 tok/s · 0.36 J/tok | 32.8 tok/s · 0.40 J/tok | 62% |
| explanation | 25.6 tok/s · 0.33 J/tok | 37.2 tok/s · 0.41 J/tok | 73% |

MTP is faster but costs ~10–25% more energy per token (macOS raises GPU clocks), so the default `auto` mode only uses it while the chip is at least 5 °C under the target.

## Getting the model

Download the ready-made weights from Hugging Face:

```bash
.venv/bin/hf download Ry682/qvex-q4 --local-dir models/qvex-q4
```

Or rebuild qvex-q4 from scratch, which needs ~20 GB of disk for the original weights:

```bash
.venv/bin/python -m quant.data                      # calibration and evaluation texts
.venv/bin/python -m quant.reference                 # layer-by-layer bf16 pass: imatrix + reference
.venv/bin/python -m quant.quantize cache --bits 4 3
.venv/bin/python -m quant.quantize sensitivity      # KL cost of each tensor at 3 bit
.venv/bin/python -m quant.build --name qvex-q4 --all 4
.venv/bin/python -m quant.evaluate lmstudio qvex-q4 # quality + tasks
.venv/bin/python -m quant.speed lmstudio qvex-q4    # speed and energy
```

## Repository layout

```
engine/       the engine (Python + MLX + Metal kernels), server and terminal client (cli.py)
engine/qwen4/ Qwen4-35B-A3B from GGUF: loader, Metal kernels for the GGUF formats, model, expert cache
web/          browser UI
tools/        fetch and prepare weights
quant/        our quantization (imatrix, sensitivity, evaluation)
data/         calibration/evaluation texts, sensitivity results
tests/        correctness checks (parity vs mlx_lm and llama.cpp, rollback, MTP) and Qwen4 benchmarks
bench/        speed, power and temperature measurements
reports/      write-ups
experiments/  unused experiments (native C/Metal engine, paused)
```

## Credits and license

Code: MIT, see [LICENSE](LICENSE). Model weights derived from [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) remain under Qwen's Apache-2.0 license; Qwen4-35B-A3B is used from unsloth's GGUF, under its own license. Inspired by antirez's ds4; built on [MLX](https://github.com/ml-explore/mlx). Calibration texts include public-domain prose from Project Gutenberg.
