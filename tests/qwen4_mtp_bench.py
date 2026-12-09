"""Decode with and without MTP through Qwen4Backend.decode, on the varied prompts:
tok/s, J/token, acceptance, temperature. Greedy and the model's sampling (T=1.0).

    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_mtp_bench.py [tokens] [greedy|sample] [reps] [draft_rows]

With draft_rows, compares MTP with the full draft head against MTP drafting on the first
draft_rows vocabulary rows (instead of plain vs MTP).
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx

from engine import qwen4_backend
qwen4_backend.TURBO = "mtp"   # these tests are about MTP, not the default split turbo
from engine.sampler import Sampler, SamplingParams
from engine.telemetry import PowerMonitor
from engine.tokenizer import ChatTokenizer
from qwen4_route_trace import PROMPTS, ROOT

n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
mode = sys.argv[2] if len(sys.argv) > 2 else "greedy"
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
ROWS = int(sys.argv[4]) if len(sys.argv) > 4 else None
COOL_C = 55
params = SamplingParams(temperature=0.0) if mode == "greedy" else SamplingParams(**qwen4_backend.SAMPLING)
tok = ChatTokenizer(ROOT / "models/qwen4-35b-a3b")
be = qwen4_backend.Qwen4Backend(ROOT / "models/qwen4-35b-a3b")
be.warmup()
with PowerMonitor() as mon:
    for variant in ((0, ROWS) if ROWS else (False, True)) * REPS:
        use = ROWS is not None or variant
        if ROWS:
            be.model.mtp.set_draft_rows(variant)
        while mon.current_temp() > COOL_C:     # same starting temperature for every run
            time.sleep(2)
        tot = {"n": 0, "t": 0.0, "j": 0.0, "c": 0, "a": 0, "max": 0.0, "mhz": 0.0, "gw": 0.0, "cw": 0.0}
        miss0 = be.model.experts.misses
        texts = []
        for name, prompt in PROMPTS.items():
            mx.random.seed(0)
            ids = tok.encode(tok.render([{"role": "user", "content": prompt}], enable_thinking=False))
            c = be.make_cache()
            lg = be.prefill(ids, c)
            spec = {}
            gen = be.decode(Sampler(params, be.vocab_size), c, lg[0, -1], [], use_mtp=lambda: use, spec=spec)
            out = [next(gen) for _ in range(8)]          # settle
            t0 = time.perf_counter()
            for _ in range(n):
                out.append(next(gen))
            dt = time.perf_counter() - t0
            gen.close()
            time.sleep(0.3)
            pw = mon.window(t0, t0 + dt)
            tot["n"] += n; tot["t"] += dt; tot["j"] += pw.get("soc_w", 0) * dt
            tot["c"] += spec.get("cycles", 0); tot["a"] += spec.get("accepted", 0)
            tot["max"] = max(tot["max"], pw.get("max_gpu_c", 0))
            for k, f in (("mhz", "gpu_mhz"), ("gw", "gpu_w"), ("cw", "cpu_w")):
                tot[k] += pw.get(f, 0) * dt
            texts.append(tok.decode(out[:24]))
        acc = f", acceptance {tot['a'] / tot['c']:.0%}" if tot["c"] else ""
        label = f"MTP/{variant or 'all'}" if ROWS else ('MTP ' if use else 'plain')
        print(f"{label} ({mode}): {tot['n'] / tot['t']:5.2f} tok/s, {tot['j'] / tot['n']:.2f} J/token, "
              f"max {tot['max']:.0f} °C{acc} | GPU {tot['gw'] / tot['t']:.1f} W @ {tot['mhz'] / tot['t']:.0f} MHz, "
              f"CPU {tot['cw'] / tot['t']:.1f} W | {(be.model.experts.misses - miss0) / tot['n']:.0f} misses/token", flush=True)
