"""Where one decode token's time goes, as the server runs it (sampling, auto expert budget):
GPU work waited on at the 40 router syncs, expert reads, final eval, Python graph building.

    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_token_breakdown.py [tokens]
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx

import engine.qwen4.model as qm
from engine import qwen4_backend
from engine.sampler import Sampler, SamplingParams
from engine.telemetry import PowerMonitor
from engine.tokenizer import ChatTokenizer
from qwen4_route_trace import PROMPTS, ROOT

n = int(sys.argv[1]) if len(sys.argv) > 1 else 120
tok = ChatTokenizer(ROOT / "models/qwen4-35b-a3b")
be = qwen4_backend.Qwen4Backend(ROOT / "models/qwen4-35b-a3b")
be.warmup()
m = be.model
acc = {"sync": 0.0, "read": 0.0, "final": 0.0}
for L in m.layers:
    moe = L["moe"]
    for attr in ("_route_c", "_route"):
        f = getattr(moe, attr)
        def timed(x, f=f):
            r = f(x)
            t0 = time.perf_counter(); mx.eval(r); acc["sync"] += time.perf_counter() - t0
            return r
        setattr(moe, attr, timed)
_get = qm.ExpertCache.get
def get(self, *a, **k):
    t0 = time.perf_counter(); r = _get(self, *a, **k); acc["read"] += time.perf_counter() - t0
    return r
qm.ExpertCache.get = get
_eval = qwen4_backend.mx.eval

with PowerMonitor() as mon:
    while mon.current_temp() > 50:
        time.sleep(2)
    tot = 0.0; N = 0; miss0 = m.experts.misses; mhz = 0.0; joules = 0.0
    for name, prompt in PROMPTS.items():
        ids = tok.encode(tok.render([{"role": "user", "content": prompt}], enable_thinking=False))
        c = be.make_cache(); lg = be.prefill(ids, c)
        s = Sampler(SamplingParams(**qwen4_backend.SAMPLING), be.vocab_size)
        t = int(mx.argmax(lg[0, -1]).item())
        for _ in range(8):
            out = m([t], c); mx.eval(out, c.state()); t = int(s.pick(s.scores(out[0])).item())
        for k in acc: acc[k] = 0.0 if N == 0 and name == next(iter(PROMPTS)) else acc[k]
        t0 = time.perf_counter()
        for _ in range(n):
            out = m([t], c)
            if m.mtp is not None and c.mtp_h is not None:
                m.draft([t], c, h=c.mtp_h)
            c.mtp_h = m.hidden[-1:]
            f0 = time.perf_counter(); mx.eval(out, c.state()); acc["final"] += time.perf_counter() - f0
            t = int(s.pick(s.scores(out[0])).item())
        dt = time.perf_counter() - t0; tot += dt; N += n
        time.sleep(0.6); w = mon.window(t0, t0 + dt)
        mhz += w.get("gpu_mhz", 0) * dt; joules += w.get("soc_w", 0) * dt
    ms = lambda v: 1e3 * v / N
    py = tot - acc["sync"] - acc["read"] - acc["final"]
    print(f"{N / tot:.2f} tok/s = {ms(tot):.0f} ms/token, {joules / N:.2f} J/token, GPU {mhz / tot:.0f} MHz, "
          f"{(m.experts.misses - miss0) / N:.0f} misses/token, expert budget {m.experts.budget / 1e9:.1f} GB")
    print(f"  GPU waited at router syncs {ms(acc['sync']):5.1f} ms")
    print(f"  expert get (reads)         {ms(acc['read']):5.1f} ms")
    print(f"  final eval (tail + MTP)    {ms(acc['final']):5.1f} ms")
    print(f"  Python / graph building    {ms(py):5.1f} ms")
