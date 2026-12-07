"""Decode benchmark on varied prompts (prose, code, facts back to back, one expert cache):
tok/s, expert misses/token, time waiting on expert reads, J/token, temperature.

    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_decode_mix.py [tokens_per_prompt]
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx

import engine.qwen4.model as qm
from engine.telemetry import PowerMonitor
from engine.tokenizer import ChatTokenizer
from qwen4_route_trace import PROMPTS, ROOT
from qwen4_smoke_paths import GGUF

n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
tok = ChatTokenizer(ROOT / "models/qwen4-35b-a3b")
m = qm.Qwen4(GGUF)
wait = [0.0]
_get = qm.ExpertCache.get


def get(self, *a, **k):
    t0 = time.perf_counter()
    r = _get(self, *a, **k)
    wait[0] += time.perf_counter() - t0
    return r


qm.ExpertCache.get = get
tot = {"tokens": 0, "time": 0.0, "energy": 0.0, "misses": 0, "wait": 0.0, "max_c": 0.0}
with PowerMonitor() as mon:
    for name, prompt in PROMPTS.items():
        ids = tok.encode(tok.render([{"role": "user", "content": prompt}], enable_thinking=False))
        c = m.make_cache()
        nxt = int(mx.argmax(m(ids, c)[-1]))
        for _ in range(8):                                  # settle
            nxt = int(mx.argmax(m([nxt], c)[-1]))
        m0, wait[0] = m.experts.misses, 0.0
        t0 = time.perf_counter()
        for _ in range(n):
            nxt = int(mx.argmax(m([nxt], c)[-1]))
        dt = time.perf_counter() - t0
        time.sleep(0.3)
        pw = mon.window(t0, t0 + dt)
        miss = m.experts.misses - m0
        print(f"{name:6s}: {n / dt:5.2f} tok/s | {miss / n:5.1f} misses/token, reads {wait[0] / n * 1000:5.1f} ms/token "
              f"| {pw.get('soc_w', 0) * dt / n:.2f} J/token, max {pw.get('max_gpu_c', 0):.0f} °C "
              f"| GPU {pw.get('gpu_w', 0):.1f} W @ {pw.get('gpu_mhz', 0):.0f} MHz, CPU {pw.get('cpu_w', 0):.1f} W", flush=True)
        for k, v in (("tokens", n), ("time", dt), ("energy", pw.get("soc_w", 0) * dt), ("misses", miss), ("wait", wait[0])):
            tot[k] += v
        tot["max_c"] = max(tot["max_c"], pw.get("max_gpu_c", 0))
T = tot["tokens"]
print(f"ALL   : {T / tot['time']:5.2f} tok/s | {tot['misses'] / T:5.1f} misses/token, reads {tot['wait'] / T * 1000:5.1f} ms/token "
      f"| {tot['energy'] / T:.2f} J/token, max {tot['max_c']:.0f} °C | cache target {m.expert_target / 1e9:.1f} GB")
