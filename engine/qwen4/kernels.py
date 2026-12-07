"""Metal kernels that compute straight from GGUF block-quantized weights.

qmatvec: out[t, m, r] = dot(W[mat[t, m]] row r, x[t, xi]) where xi = m if every
matrix has its own input (expert down projections) or 0 if they share it (expert
gate/up, every dense matrix). W is a uint8 array [n_mats, rows * row_bytes] in the
GGUF layout, so a dense tensor is one matrix and an expert tensor (or the expert
cache) is many; the 8 experts of a token are one dispatch.

Layout of work: one simdgroup per output row. A row is cut into 32-value
sub-blocks (Q8_0 / IQ4_NL blocks, or 1/8 of a K-quant super-block); lane i takes
sub-blocks i, i+32, ... and the simdgroup sums. Correctness first: byte loads,
no vectorization. Tested against dequant.py in tests/test_qwen4_kernels.py.

deq: the same per-sub-block decoders writing float values, for prefill (dequantize
a matrix once, then one mx.matmul for all the prompt tokens) and for tests.
"""

import mlx.core as mx

from .gguf import GGML_TYPES

FORMATS = {"Q8_0": 8, "IQ4_NL": 20, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14}

_HEADER = """
constant float kvalues_iq4nl[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
                                     1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f};

inline float ld_half(device const uchar* p) { return float(*(device const half*)p); }

inline void scale_min_k4(int s, device const uchar* q, thread float& sc, thread float& m) {
    if (s < 4) { sc = q[s] & 63; m = q[s + 4] & 63; }
    else {
        sc = (q[s + 4] & 0xF) | ((q[s - 4] >> 6) << 4);
        m  = (q[s + 4] >> 4)  | ((q[s] >> 6) << 4);
    }
}

// the 32 values of sub-block `s` of the block at p, into v[0..31]
template <int FMT>
inline void deq32(device const uchar* p, int s, thread float* v) {
    if (FMT == 8) {                                  // Q8_0: half d, 32 x int8
        const float d = ld_half(p);
        device const char* q = (device const char*)(p + 2);
        for (int l = 0; l < 32; ++l) v[l] = d * float(q[l]);
    } else if (FMT == 20) {                          // IQ4_NL: half d, 16 bytes of nibbles
        const float d = ld_half(p);
        device const uchar* q = p + 2;
        for (int l = 0; l < 16; ++l) {
            v[l]      = d * kvalues_iq4nl[q[l] & 0xF];
            v[l + 16] = d * kvalues_iq4nl[q[l] >> 4];
        }
    } else if (FMT == 12 || FMT == 13) {            // Q4_K / Q5_K
        const float d = ld_half(p), dmin = ld_half(p + 2);
        float sc, mn;
        scale_min_k4(s, p + 4, sc, mn);
        const float a = d * sc, b = dmin * mn;
        const int j = s >> 1, shift = (s & 1) * 4;
        device const uchar* qs = p + (FMT == 12 ? 16 : 48) + 32 * j;
        for (int l = 0; l < 32; ++l) {
            float q = float((qs[l] >> shift) & 0xF);
            if (FMT == 13) q += float(((p[16 + l] >> s) & 1) << 4);
            v[l] = a * q - b;
        }
    } else if (FMT == 14) {                          // Q6_K
        const int n = s >> 2, qq = s & 3;
        device const uchar* ql = p + 64 * n + (qq & 1) * 32;
        device const uchar* qh = p + 128 + 32 * n;
        device const char* sc = (device const char*)(p + 192) + 8 * n + 2 * qq;
        const float d = ld_half(p + 208);
        const int lshift = (qq >> 1) * 4, hshift = 2 * qq;
        const float d0 = d * float(sc[0]), d1 = d * float(sc[1]);
        for (int l = 0; l < 32; ++l) {
            const int q = (((ql[l] >> lshift) & 0xF) | (((qh[l] >> hshift) & 3) << 4)) - 32;
            v[l] = (l < 16 ? d0 : d1) * float(q);
        }
    }
}
// dot product of sub-block `s` of the block at p with 32 floats: decoded on the fly,
// 4 values per load (packed types: GGUF blocks are only 2-byte aligned)
template <int FMT>
inline float dot32(device const uchar* p, int s, device const float* xs) {
    device const float4* x4 = (device const float4*)xs;
    if (FMT == 8) {                                  // Q8_0
        device const packed_char4* q = (device const packed_char4*)(p + 2);
        float acc = 0.0f;
        for (int i = 0; i < 8; ++i) acc += dot(float4(char4(q[i])), x4[i]);
        return ld_half(p) * acc;
    } else if (FMT == 20) {                          // IQ4_NL
        device const packed_uchar4* q = (device const packed_uchar4*)(p + 2);
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const uchar4 b = uchar4(q[i]);
            const float4 lo = float4(kvalues_iq4nl[b.x & 0xF], kvalues_iq4nl[b.y & 0xF],
                                     kvalues_iq4nl[b.z & 0xF], kvalues_iq4nl[b.w & 0xF]);
            const float4 hi = float4(kvalues_iq4nl[b.x >> 4], kvalues_iq4nl[b.y >> 4],
                                     kvalues_iq4nl[b.z >> 4], kvalues_iq4nl[b.w >> 4]);
            acc += dot(lo, x4[i]) + dot(hi, x4[i + 4]);
        }
        return ld_half(p) * acc;
    } else if (FMT == 12 || FMT == 13) {            // Q4_K / Q5_K
        float sc, mn;
        scale_min_k4(s, p + 4, sc, mn);
        const int j = s >> 1;
        const uchar shift = (s & 1) * 4;
        device const packed_uchar4* qs = (device const packed_uchar4*)(p + (FMT == 12 ? 16 : 48) + 32 * j);
        device const packed_uchar4* qh = (device const packed_uchar4*)(p + 16);
        float accq = 0.0f, accx = 0.0f;
        for (int i = 0; i < 8; ++i) {
            float4 q = float4((uchar4(qs[i]) >> shift) & uchar(0xF));
            if (FMT == 13) q += float4(((uchar4(qh[i]) >> uchar(s)) & uchar(1)) << uchar(4));
            accq += dot(q, x4[i]);
            accx += dot(float4(1.0f), x4[i]);
        }
        return ld_half(p) * sc * accq - ld_half(p + 2) * mn * accx;
    } else {                                         // Q6_K
        const int n = s >> 2, qq = s & 3;
        device const packed_uchar4* ql = (device const packed_uchar4*)(p + 64 * n + (qq & 1) * 32);
        device const packed_uchar4* qh = (device const packed_uchar4*)(p + 128 + 32 * n);
        device const char* sc = (device const char*)(p + 192) + 8 * n + 2 * qq;
        const uchar lshift = (qq >> 1) * 4, hshift = 2 * qq;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const uchar4 lo = (uchar4(ql[i]) >> lshift) & uchar(0xF);
            const uchar4 hi = (uchar4(qh[i]) >> hshift) & uchar(3);
            const float4 q = float4(int4(lo | (hi << uchar(4))) - 32);
            if (i < 4) acc0 += dot(q, x4[i]); else acc1 += dot(q, x4[i]);
        }
        return ld_half(p + 208) * (float(sc[0]) * acc0 + float(sc[1]) * acc1);
    }
}
"""
_QMATVEC_SRC = """
    const uint lane = thread_position_in_threadgroup.x;
    const uint r0 = thread_position_in_grid.y * NR;     // first of this simdgroup's NR rows
    const uint tm = thread_position_in_grid.z;          // t * M + m
    if (r0 >= ROWS) return;
    const uint t = tm / M, m = tm % M;

    constexpr int SUBS = BLK / 32;                      // sub-blocks per block
    constexpr int NSUB = COLS / 32;                     // sub-blocks per row
    constexpr uint ROW_BYTES = COLS / BLK * BSIZE;

    device const uchar* w = W + uint64_t(mat[tm]) * W_shape[1] + uint64_t(r0) * ROW_BYTES;
    const uint xi = XPER ? m : 0;
    auto xr = x + (uint64_t(t) * XN + xi) * COLS;

    float acc[NR] = {0.0f};
    for (int sub = lane; sub < NSUB; sub += 32) {
        const uint off = (sub / SUBS) * BSIZE;
        for (int rr = 0; rr < NR; ++rr)
            if (DOT) acc[rr] += dot32<FMT>(w + rr * ROW_BYTES + off, sub % SUBS, xr + sub * 32);
            else {
                float v[32];
                deq32<FMT>(w + rr * ROW_BYTES + off, sub % SUBS, v);
                for (int l = 0; l < 32; ++l) acc[rr] += v[l] * xr[sub * 32 + l];
            }
    }
    for (int rr = 0; rr < NR; ++rr) {
        const float a = simd_sum(acc[rr]);
        if (lane == 0 && r0 + rr < ROWS) out[uint64_t(tm) * ROWS + r0 + rr] = a;
    }
"""

_DEQ_SRC = """
    const uint sub = thread_position_in_grid.x;         // global sub-block index
    if (sub >= NTOT) return;
    constexpr int SUBS = BLK / 32;
    float v[32];
    deq32<FMT>(W + uint64_t(sub / SUBS) * BSIZE, sub % SUBS, v);
    auto o = out + uint64_t(sub) * 32;
    for (int l = 0; l < 32; ++l) o[l] = static_cast<OutT>(v[l]);
"""

_qmatvec = mx.fast.metal_kernel(
    name="qwen4_qmatvec", input_names=["W", "x", "mat"], output_names=["out"],
    source=_QMATVEC_SRC, header=_HEADER)

_deq = mx.fast.metal_kernel(
    name="qwen4_deq", input_names=["W"], output_names=["out"],
    source=_DEQ_SRC, header=_HEADER)

ROWS_PER_TG = 4   # simdgroups per threadgroup


def _rows_per_simd(type_name, rows, cols):
    """Rows per simdgroup: 2 pays off only on the big Q8_0 matrices (measured on M5,
    tests/qwen4_kernel_bench.py); elsewhere one row per simdgroup is as fast or faster."""
    if VARIANT["nr"] == "adaptive":
        return 2 if type_name == "Q8_0" and rows * cols >= 16 * 2**20 else 1
    return VARIANT["nr"]


VARIANT = {"dot": 1, "nr": "adaptive"}   # inner loop and rows per simdgroup; switchable for tests/qwen4_step_bench.py


def _fmt(type_name):
    fid = FORMATS[type_name]
    _, blk, size = GGML_TYPES[fid]
    return fid, blk, size


def qmatvec(W: mx.array, type_name: str, rows: int, cols: int,
            x: mx.array, mat: mx.array) -> mx.array:
    """W uint8 [n_mats, rows*row_bytes]; x [T, XN, cols] with XN 1 (shared) or M;
    mat int32 [T, M] -> float32 [T, M, rows]."""
    fid, blk, size = _fmt(type_name)
    assert cols % blk == 0 and W.dtype == mx.uint8 and W.ndim == 2
    assert W.shape[1] == rows * cols // blk * size, (W.shape, rows, cols)
    T, M = mat.shape
    XN = x.shape[1]
    NR = _rows_per_simd(type_name, rows, cols)
    assert x.shape == (T, XN, cols) and XN in (1, M), (x.shape, mat.shape)
    return _qmatvec(
        inputs=[W, x.astype(mx.float32), mat.astype(mx.uint32)],
        template=[("FMT", fid), ("BLK", blk), ("BSIZE", size), ("ROWS", rows),
                  ("COLS", cols), ("M", M), ("XN", XN), ("XPER", int(XN > 1)), ("NR", NR), ("DOT", VARIANT["dot"])],
        grid=(32, -(-rows // NR), T * M), threadgroup=(32, ROWS_PER_TG, 1),
        output_shapes=[(T, M, rows)], output_dtypes=[mx.float32],
    )[0]


def dequant(W: mx.array, type_name: str, shape, dtype=mx.float16) -> mx.array:
    """Whole tensor (uint8, GGUF layout, any leading shape) -> dtype array of `shape`."""
    fid, blk, size = _fmt(type_name)
    n = 1
    for d in shape:
        n *= d
    assert W.size == n // blk * size, (W.size, shape)
    return _deq(
        inputs=[W.reshape(-1)],
        template=[("FMT", fid), ("BLK", blk), ("BSIZE", size), ("NTOT", n // 32), ("OutT", dtype)],
        grid=(n // 32, 1, 1), threadgroup=(min(256, n // 32), 1, 1),
        output_shapes=[tuple(shape)], output_dtypes=[dtype],
    )[0]


# ---- one token, N separate matrices (the experts straight from the cache, no stacking)

NSEP = 8          # experts per token
NSEP_MAX = 24     # separate matrices per dispatch (3 tokens x 8 experts; Metal allows 31 buffers)

_QMATVEC_SEP_SRC = """
    const uint lane = thread_position_in_threadgroup.x;
    const uint r0 = thread_position_in_grid.y * NR;
    const uint m = thread_position_in_grid.z;
    if (r0 >= ROWS) return;

    constexpr int SUBS = BLK / 32;
    constexpr int NSUB = COLS / 32;
    constexpr uint ROW_BYTES = COLS / BLK * BSIZE;

    device const uchar* base;
    switch (m) {
        SWITCH_CASES
    }
    device const uchar* w = base + uint64_t(r0) * ROW_BYTES;
    auto xr = x + (XPER ? m : 0) * COLS;

    float acc[NR] = {0.0f};
    for (int sub = lane; sub < NSUB; sub += 32) {
        const uint off = (sub / SUBS) * BSIZE;
        for (int rr = 0; rr < NR; ++rr)
            if (DOT) acc[rr] += dot32<FMT>(w + rr * ROW_BYTES + off, sub % SUBS, xr + sub * 32);
            else {
                float v[32];
                deq32<FMT>(w + rr * ROW_BYTES + off, sub % SUBS, v);
                for (int l = 0; l < 32; ++l) acc[rr] += v[l] * xr[sub * 32 + l];
            }
    }
    for (int rr = 0; rr < NR; ++rr) {
        const float a = simd_sum(acc[rr]);
        if (lane == 0 && r0 + rr < ROWS) out[m * ROWS + r0 + rr] = a;
    }
"""

def _sep_kernel(n):
    cases = " ".join(f"case {i}: base = W{i}; break;" for i in range(n - 1)) + f" default: base = W{n - 1}; break;"
    return mx.fast.metal_kernel(
        name=f"qwen4_qmatvec_sep{n}", input_names=[f"W{i}" for i in range(n)] + ["x"],
        output_names=["out"], source=_QMATVEC_SEP_SRC.replace("SWITCH_CASES", cases), header=_HEADER)


_qmatvec_sep = {}


def qmatvec_sep(Ws: list, type_name: str, rows: int, cols: int, x: mx.array) -> mx.array:
    """Ws: 1..NSEP uint8 arrays, one matrix each (GGUF layout); x [1 or len(Ws), cols]
    -> float32 [len(Ws), rows], row m = Ws[m] @ x[m or 0]."""
    fid, blk, size = _fmt(type_name)
    n = len(Ws)
    assert 1 <= n <= NSEP_MAX and cols % blk == 0
    if n not in _qmatvec_sep:
        _qmatvec_sep[n] = _sep_kernel(n)
    XN = x.shape[0]
    assert x.shape == (XN, cols) and XN in (1, n)
    NR = _rows_per_simd(type_name, rows, cols)
    return _qmatvec_sep[n](
        inputs=[*Ws, x.astype(mx.float32)],
        template=[("FMT", fid), ("BLK", blk), ("BSIZE", size), ("ROWS", rows),
                  ("COLS", cols), ("XPER", int(XN > 1)), ("NR", NR), ("DOT", VARIANT["dot"])],
        grid=(32, -(-rows // NR), n), threadgroup=(32, ROWS_PER_TG, 1),
        output_shapes=[(n, rows)], output_dtypes=[mx.float32],
    )[0]


# ---- Q4_K / Q5_K -> MLX affine quantization (group 32), for mx.gather_qmm
# Both GGUF formats are affine per 32 values: v = (d*sc) * q - (dmin*m), q unsigned 4/5-bit.
# MLX stores v = scale * q + bias with q as a little-endian bitstream (value i at bit
# bits*i), so the conversion is exact with float32 scales and biases.

REPACK_BITS = {"Q4_K": 4, "Q5_K": 5}

_REPACK_SRC = """
    const uint gi = thread_position_in_grid.x;       // one group of 32 values
    if (gi >= NGROUPS) return;
    const uint b = gi / 8, s = gi % 8;
    device const uchar* p = W + uint64_t(b) * BSIZE;
    float sc, mn;
    scale_min_k4(s, p + 4, sc, mn);
    scales[gi] = ld_half(p) * sc;
    biases[gi] = -ld_half(p + 2) * mn;
    device const uchar* qs = p + (BITS == 4 ? 16 : 48) + (s / 2) * 32;
    const uint shift = (s % 2) * 4;
    uint words[BITS] = {0};
    for (uint i = 0; i < 32; ++i) {
        uint q = (qs[i] >> shift) & 0xF;
        if (BITS == 5) q |= ((p[16 + i] >> s) & 1) << 4;
        const uint bit = i * BITS;
        words[bit / 32] |= q << (bit % 32);
        if (bit % 32 + BITS > 32) words[bit / 32 + 1] |= q >> (32 - bit % 32);
    }
    for (uint k = 0; k < BITS; ++k) wq[uint64_t(gi) * BITS + k] = words[k];
"""

_repack = mx.fast.metal_kernel(
    name="qwen4_repack_k", input_names=["W"], output_names=["wq", "scales", "biases"],
    source=_REPACK_SRC, header=_HEADER)


def repack_mlx(W: mx.array, type_name: str, shape) -> tuple:
    """Q4_K/Q5_K tensor (uint8, GGUF layout) of `shape` [..., rows, cols] -> (wq uint32,
    scales f32, biases f32) for mx.(gather_)qmm with group_size=32, bits=REPACK_BITS."""
    bits = REPACK_BITS[type_name]
    fid, blk, size = _fmt(type_name)
    *lead, rows, cols = shape
    n = rows * cols
    for d in lead:
        n *= d
    assert W.size == n // blk * size
    g = n // 32
    wq, s, b = _repack(
        inputs=[W.reshape(-1)],
        template=[("BITS", bits), ("BSIZE", size), ("NGROUPS", g)],
        grid=(g, 1, 1), threadgroup=(min(256, g), 1, 1),
        output_shapes=[(g * bits,), (g,), (g,)], output_dtypes=[mx.uint32, mx.float32, mx.float32],
    )
    return (wq.reshape(*lead, rows, cols * bits // 32), s.reshape(*lead, rows, cols // 32),
            b.reshape(*lead, rows, cols // 32))
