"""Layer-by-layer parity of engine/qwen4 against llama.cpp on the same GGUF.

1. dump llama.cpp's intermediates (CPU, f32 activations):
   llama-eval-callback -m <gguf> -ngl 0 -p "<prompt>" -n 1 -t 8 -c 512 > dump.txt
2. .venv/bin/python tests/qwen4_parity.py dump.txt "<prompt>" [--emulate-cpu]

--emulate-cpu reproduces the CPU backend's roundings (8-bit matmul inputs, F16 KV):
without it the engine computes in float32 and drifts from the CPU dump by ~1%.

The callback prints, for every node, the first and last 3 values along each dimension
(4 decimals) and the full sum. Both are compared for the tensors named in
Qwen4.__call__'s trace.
"""
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

import engine.qwen4.model as qmodel
from engine.qwen4.model import Qwen4

ROOT = Path(__file__).resolve().parent.parent
GGUF = ROOT / "models/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
TOK = Path.home() / ".lmstudio/models/lmstudio-community/Qwen3.5-9B-MLX-4bit/tokenizer.json"

HEAD = re.compile(r"common_debug_cb_eval:\s+(.+?) = \(f32\)\s+\S+\(.*\) = \{([\d, ]+)\}")
NUM = re.compile(r"-?\d+\.\d+(?:e[-+]?\d+)?|-?nan|-?inf")


def parse(path):
    out, cur = {}, None
    for line in open(path, errors="replace"):
        m = HEAD.match(line)
        if m:
            name, dims = m.group(1), [int(d) for d in m.group(2).split(",")]
            cur = None if name in out else {"dims": dims, "vals": []}
            if cur is not None:
                out[name] = cur
            continue
        if cur is None:
            continue
        s = line.strip()
        if s.startswith("sum ="):
            cur["sum"] = float(s.split("=")[1])
            cur = None
        elif s.startswith("["):
            cur["vals"] += [float(x) for x in NUM.findall(s)]
    return out


def preview(a: np.ndarray, dims):
    """The values ggml's printer shows for an array with ggml dims `dims`."""
    shape = [d for d in reversed(dims)]
    a = a.reshape(shape)
    sel = [list(range(n)) if n <= 6 else [0, 1, 2, n - 3, n - 2, n - 1] for n in shape]
    return a[np.ix_(*sel)].reshape(-1)


def main():
    dump, prompt = sys.argv[1], sys.argv[2]
    qmodel.EMULATE_LLAMA_CPU = "--emulate-cpu" in sys.argv
    ref = parse(dump)
    tok = Tokenizer.from_file(str(TOK))
    ids = tok.encode(prompt).ids
    model = Qwen4(GGUF)
    trace = {}
    logits = model(ids, model.make_cache(), trace=trace)
    mx.eval(logits, list(trace.values()))

    print(f"{'tensor':24s} {'ref sum':>14s} {'our sum':>14s} {'rel':>9s} {'max|d| shown':>12s}")
    worst = 0.0
    for name, ours in trace.items():
        if name not in ref:
            continue
        r = ref[name]
        a = np.array(ours, dtype=np.float32)
        n_ref = int(np.prod(r["dims"]))
        if a.size != n_ref:  # llama.cpp crops the last layer to the output token
            a = a.reshape(-1, n_ref)[-1]
        a = a.reshape(-1)
        p = preview(a, r["dims"])
        d = np.abs(p - np.array(r["vals"])).max() if len(p) == len(r["vals"]) else float("nan")
        s = float(a.astype(np.float64).sum())
        rel = abs(s - r["sum"]) / max(abs(r["sum"]), 1e-6)
        scale = np.abs(np.array(r["vals"])).max() + 1e-6
        worst = max(worst, d / scale)
        print(f"{name:24s} {r['sum']:14.4f} {s:14.4f} {rel:9.2e} {d:12.4f}")
    print(f"\nworst shown diff / tensor scale: {worst:.2e}")
    print("our top-5 tokens:", [tok.decode([int(i)]) for i in np.argsort(-np.array(logits[-1]))[:5]])


if __name__ == "__main__":
    main()
