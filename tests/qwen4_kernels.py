"""Metal GGUF kernels (engine/qwen4/kernels.py) vs the numpy reference (dequant.py),
on random blocks with sane scales: dequant must match exactly, qmatvec closely.

    .venv/bin/python tests/qwen4_kernels.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

from engine.qwen4.dequant import dequantize
from engine.qwen4.gguf import GGML_TYPES
from engine.qwen4.kernels import FORMATS, NSEP, REPACK_BITS, dequant, qmatvec, qmatvec_sep, repack_mlx

rng = np.random.default_rng(0)


def random_blocks(name, n_blocks):
    _, blk, size = GGML_TYPES[FORMATS[name]]
    raw = rng.integers(0, 256, (n_blocks, size), dtype=np.uint8)
    half = lambda k: np.float16(rng.uniform(-0.05, 0.05, (n_blocks, k))).view(np.uint8)
    if name in ("Q8_0", "IQ4_NL"):
        raw[:, 0:2] = half(1)
    elif name in ("Q4_K", "Q5_K"):
        raw[:, 0:4] = half(2)
    elif name == "Q6_K":
        raw[:, 208:210] = half(1)
    return raw


fails = 0
for name in FORMATS:
    _, blk, size = GGML_TYPES[FORMATS[name]]
    for n_mats, rows, cols in [(1, 64, 2048), (5, 36, 512), (1, 260, 8192)]:
        raw = random_blocks(name, n_mats * rows * cols // blk)
        ref = dequantize(raw.tobytes(), name, (n_mats, rows, cols))
        W = mx.array(raw.reshape(n_mats, -1))

        got = np.array(dequant(W, name, (n_mats, rows, cols), mx.float32))
        ok_deq = np.array_equal(got, ref)

        # 3 tokens, each picking 2 matrices; shared and per-matrix inputs
        T, M = 3, 2
        mat = rng.integers(0, n_mats, (T, M)).astype(np.int32)
        errs = []
        for XN in (1, M):
            x = rng.standard_normal((T, XN, cols)).astype(np.float32)
            out = np.array(qmatvec(W, name, rows, cols, mx.array(x), mx.array(mat)))
            exp = np.einsum("tmrc,tmc->tmr", ref[mat], np.broadcast_to(x, (T, M, cols)))
            errs.append(np.abs(out - exp).max() / (np.abs(exp).max() + 1e-9))
        # one token, 1..NSEP separate matrices (expert cache path)
        for k in (1, 3, NSEP):
            sel = rng.integers(0, n_mats, k)
            for XN in (1, k):
                x = rng.standard_normal((XN, cols)).astype(np.float32)
                out = np.array(qmatvec_sep([W[int(i)] for i in sel], name, rows, cols, mx.array(x)))
                exp = np.einsum("mrc,mc->mr", ref[sel], np.broadcast_to(x, (k, cols)))
                errs.append(np.abs(out - exp).max() / (np.abs(exp).max() + 1e-9))
        err = max(errs)
        ok = ok_deq and err < 1e-5
        fails += not ok
        print(f"{name:7s} {n_mats}x{rows:3d}x{cols:4d}  deq {'exact' if ok_deq else 'DIFF'}"
              f"  matvec rel err {err:.1e}  {'OK' if ok else 'FAIL'}")

# Q4_K/Q5_K -> MLX affine (gather_qmm): exact against the reference dequant
for name, bits in REPACK_BITS.items():
    _, blk, size = GGML_TYPES[FORMATS[name]]
    G, rows, cols = 3, 64, 512
    raw = random_blocks(name, G * rows * cols // blk)
    ref = dequantize(raw.tobytes(), name, (G, rows, cols))
    wq, sc, bi = repack_mlx(mx.array(raw.reshape(G, -1)), name, (G, rows, cols))
    deq = np.array(mx.dequantize(wq, sc, bi, group_size=32, bits=bits))
    err_d = np.abs(deq - ref).max() / np.abs(ref).max()
    x = rng.standard_normal((5, 1, cols)).astype(np.float32)
    idx = np.array([0, 0, 1, 2, 2], np.uint32)
    out = np.array(mx.gather_qmm(mx.array(x), wq, sc, bi, rhs_indices=mx.array(idx), transpose=True,
                                 group_size=32, bits=bits))[:, 0]
    exp = np.einsum("pc,prc->pr", x[:, 0], ref[idx])
    err_m = np.abs(out - exp).max() / np.abs(exp).max()
    ok = err_d < 1e-6 and err_m < 1e-4
    fails += not ok
    print(f"{name:7s} repack -> MLX {bits}-bit  dequant rel err {err_d:.1e}  gather_qmm rel err {err_m:.1e}  {'OK' if ok else 'FAIL'}")

print("all OK" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
