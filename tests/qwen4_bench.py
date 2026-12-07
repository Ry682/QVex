"""Decode speed, energy and temperature: prefill a prompt, warm the expert cache,
let the chip cool down, then time n greedy tokens.

    .venv/bin/python tests/qwen4_bench.py [n_tokens] [cool_to_celsius]

The MacBook Air has no fan: back-to-back runs heat it and macOS lowers clocks without
warning, so every run starts from the same temperature.
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
from tokenizers import Tokenizer

from engine.qwen4.model import Qwen4
from engine.telemetry import PowerMonitor
from qwen4_smoke_paths import GGUF, TOK

n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
cool_to = float(sys.argv[2]) if len(sys.argv) > 2 else 50.0
mon = PowerMonitor().__enter__()
tok = Tokenizer.from_file(str(TOK))
m = Qwen4(GGUF)
c = m.make_cache()
lg = m(tok.encode("Scrivi una breve storia su un gatto che vive a Venezia.").ids, c)
mx.eval(lg)
out = []
for phase, k in (("warmup", 30), ("timed", n)):
    if phase == "timed":
        t_wait = time.perf_counter()
        while mon.current_temp() > cool_to and time.perf_counter() - t_wait < 300:
            time.sleep(1)
        print(f"cooled to {mon.current_temp():.0f} °C in {time.perf_counter() - t_wait:.0f} s")
    h0, m0, p0 = m.experts.hits, m.experts.misses, m.experts.prefetched
    t0 = time.perf_counter()
    for _ in range(k):
        out.append(int(mx.argmax(lg[-1]).item()))
        lg = m([out[-1]], c)
        mx.eval(lg)
    dt = time.perf_counter() - t0
    h, mi, pf = m.experts.hits - h0, m.experts.misses - m0, m.experts.prefetched - p0
    time.sleep(0.3)
    pw = mon.window(t0, t0 + dt)
    print(f"{phase}: {k / dt:.2f} tok/s ({dt / k * 1000:.0f} ms/token), "
          f"{mi / k:.1f} expert misses/token ({pf / max(mi, 1):.0%} prefetched), hit {h / (h + mi):.0%} | "
          f"SoC {pw.get('soc_w', 0):.1f} W, {pw.get('soc_w', 0) * dt / k:.2f} J/token, "
          f"max {pw.get('max_gpu_c', 0):.0f} °C")
print(repr(tok.decode(out)[:200]))
mon.__exit__(None, None, None)
