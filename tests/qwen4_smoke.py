"""First run of engine/qwen4: load, prefill a prompt, greedy-decode a few tokens.

    .venv/bin/python tests/qwen4_smoke.py ["prompt"] [n_tokens]

Uses the Qwen3.5 tokenizer.json: the GGUF vocab and merges are identical.
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
from tokenizers import Tokenizer

from engine.qwen4.model import Qwen4

ROOT = Path(__file__).resolve().parent.parent
GGUF = ROOT / "models/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
TOK = Path.home() / ".lmstudio/models/lmstudio-community/Qwen3.5-9B-MLX-4bit/tokenizer.json"

prompt = sys.argv[1] if len(sys.argv) > 1 else "The capital of France is"
n_new = int(sys.argv[2]) if len(sys.argv) > 2 else 16

tok = Tokenizer.from_file(str(TOK))
t0 = time.perf_counter()
model = Qwen4(GGUF)
print(f"load {time.perf_counter() - t0:.1f}s, GPU active {mx.get_active_memory() / 1e9:.2f} GB")

ids = tok.encode(prompt).ids
cache = model.make_cache()
t0 = time.perf_counter()
logits = model(ids, cache)
mx.eval(logits)
print(f"prefill {len(ids)} tok {time.perf_counter() - t0:.2f}s")

out = []
t0 = time.perf_counter()
for _ in range(n_new):
    nxt = int(mx.argmax(logits[-1]).item())
    out.append(nxt)
    print(tok.decode([nxt]), end="", flush=True)
    logits = model([nxt], cache)
    mx.eval(logits)
dt = time.perf_counter() - t0
e = model.experts
print(f"\n\ndecode {n_new / dt:.2f} tok/s | experts hit {e.hits} miss {e.misses} "
      f"cache {e.used / 1e9:.2f} GB | GPU peak {mx.get_peak_memory() / 1e9:.2f} GB")
print(repr(prompt + tok.decode(out)))
