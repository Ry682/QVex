"""Time the decode spends waiting for PLE table rows (from the SSD), old path (one mmap row
at a time, when the layer needs them) vs parallel preads started before layer 0. Modes swap
prompts between rounds so neither always gets the page cache the other warmed.

    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_ple_wait.py [tokens]
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx

import engine.qwen4.model as qm
from engine.tokenizer import ChatTokenizer
from qwen4_route_trace import PROMPTS, ROOT
from qwen4_smoke_paths import GGUF

n = int(sys.argv[1]) if len(sys.argv) > 1 else 80
tok = ChatTokenizer(ROOT / "models/qwen4-35b-a3b")
m = qm.Qwen4(GGUF)
wait = [0.0]
_embed = qm.PLE.embed


def embed(self, *a, **k):
    t0 = time.perf_counter()
    r = _embed(self, *a, **k)
    wait[0] += time.perf_counter() - t0
    return r


qm.PLE.embed = embed
names = list(PROMPTS)
tot = {0: [0.0, 0], 1: [0.0, 0]}
for rnd in range(2):
    for k, mode in enumerate((0, 1)):
        qm.PLE_ASYNC = mode
        name = names[(k + rnd) % len(names)]
        ids = tok.encode(tok.render([{"role": "user", "content": PROMPTS[name] + f" ({rnd})"}], enable_thinking=False))
        c = m.make_cache()
        nxt = int(mx.argmax(m(ids, c)[-1]))
        wait[0] = 0.0
        for _ in range(n):
            nxt = int(mx.argmax(m([nxt], c)[-1]))
        tot[mode][0] += wait[0]; tot[mode][1] += n
        print(f"{'parallel' if mode else 'mmap    '} {name:6s}: PLE wait {1e3 * wait[0] / n:.2f} ms/token", flush=True)
for mode in (0, 1):
    print(f"ALL {'parallel' if mode else 'mmap'}: {1e3 * tot[mode][0] / tot[mode][1]:.2f} ms/token")
