"""Bandwidth of the qmatvec kernel (one token) per format, on model-sized matrices.

    .venv/bin/python tests/qwen4_kernel_bench.py
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

from engine.qwen4.gguf import GGML_TYPES
from engine.qwen4.kernels import FORMATS, qmatvec

rng = np.random.default_rng(0)
CASES = [("Q8_0", 12288, 2048), ("Q8_0", 2048, 4096), ("Q8_0", 8192, 256),
         ("Q6_K", 248320, 2048), ("Q4_K", 8192, 2048), ("Q5_K", 8192, 2048), ("IQ4_NL", 8192, 2048)]
for name, rows, cols in CASES:
    _, blk, size = GGML_TYPES[FORMATS[name]]
    nbytes = rows * cols // blk * size
    raw = rng.integers(0, 256, nbytes, dtype=np.uint8)
    W = mx.array(raw).reshape(1, -1)
    x = mx.array(rng.standard_normal((1, 1, cols)).astype(np.float32))
    mat = mx.zeros((1, 1), mx.int32)
    for _ in range(3):
        mx.eval(qmatvec(W, name, rows, cols, x, mat))
    n = 50 if nbytes < 1e8 else 10
    t0 = time.perf_counter()
    outs = [qmatvec(W, name, rows, cols, x, mat) for _ in range(n)]
    mx.eval(outs)
    dt = (time.perf_counter() - t0) / n
    print(f"{name:7s} {rows:6d}x{cols:4d} {nbytes / 1e6:7.1f} MB  {dt * 1e3:6.2f} ms  {nbytes / dt / 1e9:6.1f} GB/s")
