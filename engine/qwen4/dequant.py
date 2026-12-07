"""Reference dequantization of the GGUF block formats, in numpy.

Slow and simple on purpose: it is the ground truth the Metal kernels are tested
against, and it loads the small tensors (norms, gates) that are not worth a kernel.
Layouts follow ggml-quants.c (block_q4_K etc.).

    dequantize(raw_bytes, type_name, shape) -> float32 array of `shape`
"""

import numpy as np

QK_K = 256

# non-linear 4-bit codebook shared by IQ4_NL and IQ4_XS
KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                          1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


def _blocks(raw, size):
    a = np.frombuffer(raw, dtype=np.uint8)
    assert a.size % size == 0, (a.size, size)
    return a.reshape(-1, size)


def _f16(b):  # [n, 2] uint8 -> [n, 1] float32
    return b.copy().view(np.float16).astype(np.float32)


def _scale_min_k4(sc):
    """The 12 packed bytes of Q4_K/Q5_K -> (scales[n, 8], mins[n, 8]), 6 bits each."""
    sc = sc.astype(np.uint8)
    d = np.empty((sc.shape[0], 8), np.uint8)
    m = np.empty_like(d)
    d[:, :4] = sc[:, 0:4] & 63
    m[:, :4] = sc[:, 4:8] & 63
    d[:, 4:] = (sc[:, 8:12] & 0xF) | ((sc[:, 0:4] >> 6) << 4)
    m[:, 4:] = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
    return d.astype(np.float32), m.astype(np.float32)


def deq_q8_0(raw):
    b = _blocks(raw, 34)
    d = _f16(b[:, :2])
    return d * b[:, 2:].view(np.int8).astype(np.float32)


def deq_iq4_nl(raw):
    b = _blocks(raw, 18)
    d = _f16(b[:, :2])
    qs = b[:, 2:]
    q = np.concatenate([qs & 0xF, qs >> 4], axis=1)  # [n, 32]
    return d * KVALUES_IQ4NL[q]


def deq_q4_k(raw):
    b = _blocks(raw, 144)
    d, dmin = _f16(b[:, 0:2]), _f16(b[:, 2:4])
    sc, mn = _scale_min_k4(b[:, 4:16])
    qs = b[:, 16:].reshape(-1, 4, 32)                # 4 chunks of 64 values
    q = np.stack([qs & 0xF, qs >> 4], axis=2)        # [n, 4, 2, 32]
    q = q.reshape(-1, 8, 32).astype(np.float32)      # sub-block s = 2*chunk + half
    y = (d * sc)[:, :, None] * q - (dmin * mn)[:, :, None]
    return y.reshape(-1, QK_K)


def deq_q5_k(raw):
    b = _blocks(raw, 176)
    d, dmin = _f16(b[:, 0:2]), _f16(b[:, 2:4])
    sc, mn = _scale_min_k4(b[:, 4:16])
    qh = b[:, 16:48]                                  # [n, 32]
    qs = b[:, 48:].reshape(-1, 4, 32)
    lo = np.stack([qs & 0xF, qs >> 4], axis=2).reshape(-1, 8, 32)
    bit = np.arange(8, dtype=np.uint8)                # sub-block s uses bit s of qh
    hi = ((qh[:, None, :] >> bit[None, :, None]) & 1) << 4
    q = (lo + hi).astype(np.float32)
    y = (d * sc)[:, :, None] * q - (dmin * mn)[:, :, None]
    return y.reshape(-1, QK_K)


def deq_q6_k(raw):
    b = _blocks(raw, 210)
    ql = b[:, 0:128].reshape(-1, 2, 64)
    qh = b[:, 128:192].reshape(-1, 2, 32)
    sc = b[:, 192:208].view(np.int8).astype(np.float32).reshape(-1, 2, 8)
    d = _f16(b[:, 208:210])
    a, c = ql[:, :, :32], ql[:, :, 32:]
    q = np.stack([
        (a & 0xF) | (((qh >> 0) & 3) << 4),
        (c & 0xF) | (((qh >> 2) & 3) << 4),
        (a >> 4) | (((qh >> 4) & 3) << 4),
        (c >> 4) | (((qh >> 6) & 3) << 4),
    ], axis=2).astype(np.float32) - 32                # [n, 2, 4, 32]
    # each 32 values split in two halves of 16 with their own scale
    q = q.reshape(-1, 2, 4, 2, 16)
    s = sc.reshape(-1, 2, 4, 2)                       # scale index = 2*quarter + half
    y = d[:, :, None, None, None] * s[..., None] * q
    return y.reshape(-1, QK_K)


def _plain(dtype):
    return lambda raw: np.frombuffer(raw, dtype=dtype).astype(np.float32)


def _bf16(raw):
    u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32)


DEQUANT = {
    "F32": _plain(np.float32), "F16": _plain(np.float16), "BF16": _bf16,
    "Q8_0": deq_q8_0, "IQ4_NL": deq_iq4_nl,
    "Q4_K": deq_q4_k, "Q5_K": deq_q5_k, "Q6_K": deq_q6_k,
}


def dequantize(raw, type_name: str, shape) -> np.ndarray:
    if type_name not in DEQUANT:
        raise NotImplementedError(f"no dequantizer for {type_name}")
    return DEQUANT[type_name](raw).reshape(shape)
