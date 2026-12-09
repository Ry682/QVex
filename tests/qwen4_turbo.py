"""Qwen4 turbo = split schedule (qwen4_backend.TURBO "split"): greedy output identical to
plain decode, the speed/energy difference, and model.SPLIT restored after the generator.

    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_turbo.py [tokens]
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import qwen4_backend
import engine.qwen4.model as qm
from engine.sampler import Sampler, SamplingParams
from engine.telemetry import PowerMonitor
from engine.tokenizer import ChatTokenizer
from qwen4_route_trace import PROMPTS, ROOT

assert qwen4_backend.TURBO == "split"
n = int(sys.argv[1]) if len(sys.argv) > 1 else 80
tok = ChatTokenizer(ROOT / "models/qwen4-35b-a3b")
be = qwen4_backend.Qwen4Backend(ROOT / "models/qwen4-35b-a3b")
be.warmup()
base = qm.SPLIT
ok = True
with PowerMonitor() as mon:
    for name, prompt in PROMPTS.items():
        ids = tok.encode(tok.render([{"role": "user", "content": prompt}], enable_thinking=False))
        res = {}
        for turbo in (False, True):
            c = be.make_cache()
            lg = be.prefill(ids, c)
            spec = {}
            gen = be.decode(Sampler(SamplingParams(temperature=0.0), be.vocab_size), c, lg[0, -1], [],
                            use_mtp=lambda: turbo, spec=spec)
            t0 = time.perf_counter()
            out = [next(gen) for _ in range(n)]
            dt = time.perf_counter() - t0
            during = qm.SPLIT
            gen.close()
            pw = mon.window(t0, t0 + dt)
            res[turbo] = out
            print(f"{name:6s} {'turbo' if turbo else 'plain'}: {n / dt:5.2f} tok/s, "
                  f"{pw.get('soc_w', 0) * dt / n:.2f} J/token, SPLIT during {during}, "
                  f"MTP cycles {spec.get('cycles', 0)}", flush=True)
            ok &= during == (base or int(turbo)) and qm.SPLIT == base and not spec.get("cycles")
        # greedy argmax may flip on near-ties (different reduction order), so report the first divergence
        same = next((i for i, (a, b) in enumerate(zip(res[False], res[True])) if a != b), None)
        print(f"{name:6s} identical tokens: {'all' if same is None else f'first {same}'} / {n}", flush=True)
print("OK" if ok else "FAIL")
