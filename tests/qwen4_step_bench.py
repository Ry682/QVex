"""GPU cost of one decode step with every expert already cached (no SSD), short
enough not to heat the chip; variants are interleaved and the median kept.

    .venv/bin/python tests/qwen4_step_bench.py
"""
import statistics
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

import engine.qwen4.kernels as K
import engine.qwen4.model as qm
from qwen4_smoke_paths import GGUF

VARIANTS = {"deq, 1 row": {"dot": 0, "nr": 1}, "dot, 1 row": {"dot": 1, "nr": 1},
            "dot, adaptive": {"dot": 1, "nr": "adaptive"}}

m = qm.Qwen4(GGUF, expert_budget_gb=1.0)
FIXED = list(range(8))
for i in range(m.cfg.n_layer):           # the same 8 experts everywhere: always hits
    m.experts.get(i, FIXED)
qm.MoE._route_c = lambda self, x: (mx.array([FIXED]), mx.ones((1, 8)) / 8)


def step_ms(n=12):
    c = m.make_cache()
    mx.eval(m([1, 2, 3], c))
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        mx.eval(m([5], c))
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times[2:])


res = {k: [] for k in VARIANTS}
for rnd in range(4):
    for name, v in VARIANTS.items():
        K.VARIANT.update(v)
        res[name].append(step_ms())
for name, r in res.items():
    print(f"{name:14s} median {statistics.median(r):5.1f} ms/step   runs {' '.join(f'{x:.1f}' for x in r)}")
