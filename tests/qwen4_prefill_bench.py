"""Prefill speed: one chunk of n tokens from an empty cache (and the time split).

    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_prefill_bench.py [n]
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
from tokenizers import Tokenizer

import engine.qwen4.model as qm
from engine.telemetry import PowerMonitor
from qwen4_smoke_paths import GGUF, TOK

n = int(sys.argv[1]) if len(sys.argv) > 1 else 512
tok = Tokenizer.from_file(str(TOK))
text = ("La storia di Venezia è lunga e complessa: una repubblica marinara che per secoli "
        "dominò i commerci del Mediterraneo orientale, costruita su un arcipelago di isole. ") * 200
ids = tok.encode(text).ids[:n]

acc = {"experts": 0.0}
_get = qm.ExpertCache.get
def get(self, *a, **k):
    t0 = time.perf_counter(); r = _get(self, *a, **k); acc["experts"] += time.perf_counter() - t0
    return r
qm.ExpertCache.get = get

with PowerMonitor() as mon:
    m = qm.Qwen4(GGUF)
    mx.eval(m(ids[:16], m.make_cache()))                 # compile / warm the paths
    for rep in range(2):
        acc["experts"] = 0.0
        c = m.make_cache()
        t0 = time.perf_counter()
        lg = m(ids, c)
        mx.eval(lg, c.state())
        dt = time.perf_counter() - t0
        time.sleep(0.3)
        pw = mon.window(t0, t0 + dt)
        print(f"prefill {n} tokens: {dt:.2f} s = {n / dt:.0f} tok/s | reading experts {acc['experts']:.2f} s "
              f"| SoC {pw.get('soc_w', 0):.1f} W, {pw.get('soc_w', 0) * dt / n * 1000:.0f} mJ/token, max {pw.get('max_gpu_c', 0):.0f} °C")
