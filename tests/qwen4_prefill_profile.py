"""Prefill time per block type (syncs around each block, so totals run a bit high).

    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_prefill_profile.py [n]
"""
import sys
import time
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
from tokenizers import Tokenizer

import engine.qwen4.model as qm
from qwen4_smoke_paths import GGUF, TOK

acc = defaultdict(float)


def timed(cls, meth, name):
    orig = getattr(cls, meth)

    def f(self, *a, **k):
        mx.eval([v for v in a if isinstance(v, mx.array)])
        t0 = time.perf_counter()
        r = orig(self, *a, **k)
        mx.eval([v for v in (r if isinstance(r, (tuple, list)) else (r,)) if isinstance(v, mx.array)])
        acc[name] += time.perf_counter() - t0
        return r
    setattr(cls, meth, f)


timed(qm.HCMix, "__call__", "hc mix (x81)")
timed(qm.DeltaNet, "__call__", "deltanet (x30)")
timed(qm.Attention, "__call__", "attention (x10)")
timed(qm.PLE, "__call__", "ple")
timed(qm.MoE, "_shared", "shared expert")
timed(qm.MoE, "_batch", "routed experts (incl. reads)")
timed(qm.ExpertCache, "get_batch", "  of which SSD reads")

n = int(sys.argv[1]) if len(sys.argv) > 1 else 512
tok = Tokenizer.from_file(str(TOK))
ids = tok.encode("La storia di Venezia è lunga e complessa: una repubblica marinara che per secoli "
                 "dominò i commerci del Mediterraneo orientale. " * 200).ids[:n]
m = qm.Qwen4(GGUF)
mx.eval(m(ids[:16], m.make_cache()))
acc.clear()
t0 = time.perf_counter()
c = m.make_cache()
mx.eval(m(ids, c), c.state())
print(f"total {time.perf_counter() - t0:.1f} s for {n} tokens")
for k, v in acc.items():
    print(f"  {k:30s} {v:5.2f} s")
