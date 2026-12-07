"""Qwen4-35B-A3B forward pass, straight from unsloth's GGUF (arch `qwen4exp`).

Spec: reports/qwen4-architettura.md. Reference: llama.cpp src/models/qwen4exp.cpp.

Memory plan (16 GB machine): every tensor except the routed experts and the PLE
n-gram table is copied to the GPU once (~2.8 GB, still block-quantized). Experts are
read from the mmap'd file when the router picks them and kept in an LRU cache
(ExpertCache). The PLE table (file 2) stays on SSD: 16 rows of 72 bytes per token.

Activations are float32 everywhere in this first version: correctness first, the
parity test against llama.cpp decides what can go to 16 bits later.

Attention is QSA (Indexer): every token attends to its top 512 blocks of 4 tokens plus
the incomplete block it is in. Up to ~2048 tokens that is every block, i.e. plain causal
attention, which is the path taken there.
"""

import fcntl
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from ..kernels import gated_delta
from .dequant import dequantize
from .gguf import GGML_TYPES, open_gguf
from .kernels import FORMATS, NSEP, NSEP_MAX, REPACK_BITS, dequant, qmatvec, qmatvec_sep, repack_mlx

HC = 4                 # hyper-connection streams
QMATVEC_MAX_T = 8      # above this many tokens, dequantize once and use mx.matmul
# Next-layer experts to read ahead of time (0: off). Off by default: measured on M5
# (2026-12-04) it covers ~58% of misses but wrong guesses double the SSD reads, so
# decode went 12 -> 10 tok/s and 0.7 -> 0.9 J/token.
PREFETCH = int(os.environ.get("QWEN4_PREFETCH", 0))
# decode: compute cached experts while the misses load (ds4's split schedule). Off: it hides
# only 2-4 ms/token of reads, but the queued GPU work makes macOS raise the GPU clock
# (~1000 -> ~1500 MHz) and CPU power: 10.5 -> 15 tok/s at 0.35 -> 0.65 J/token, 85 degC.
SPLIT = int(os.environ.get("QWEN4_SPLIT", 0))
# MTP drafts scored on the first N vocabulary rows only (ds4's DS4_QWEN4_MTP_DRAFT_ROWS; 0: all).
# Exact either way (the trunk verifies every draft); it trades acceptance for head reads.
MTP_DRAFT_ROWS = int(os.environ.get("QWEN4_MTP_DRAFT_ROWS", 0))
EXPERT_GROUP = 64      # prefill: experts converted at a time (Q4_K/Q5_K -> MLX quantized, Q6_K -> float16)
PLE_ASYNC = int(os.environ.get("QWEN4_PLE_ASYNC", 1))
PLE_THREADS = 16       # parallel preads of the PLE table rows
_PLE_POOL = ThreadPoolExecutor(PLE_THREADS)
KEEP_LAST = 1          # prefill: experts used by the chunk's last token stay in the decode cache

# Test only (tests/qwen4_parity.py): reproduce the roundings of llama.cpp's CPU backend,
# which quantizes each matmul's input to the weight's "vec_dot_type" and keeps the KV
# cache in F16. With it on, every layer must match llama.cpp's dump to print precision.
EMULATE_LLAMA_CPU = False
_TRACE = None  # dict while a traced forward runs (see Qwen4.__call__)


def available_memory_gb() -> float:
    """What macOS could hand out without swapping: free + inactive + speculative + purgeable."""
    import subprocess
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(out.split("page size of ")[1].split(" ")[0])
    pages = {l.split(":")[0].strip(): int(l.split(":")[1].strip().rstrip(".")) for l in out.splitlines()[1:]
             if ":" in l and l.split(":")[1].strip().rstrip(".").isdigit()}
    n = sum(pages.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"))
    return n * page / 1e9


def _arrays(obj, depth=0):
    """Every mx.array reachable from a layer dict (to evaluate the resident weights once)."""
    if isinstance(obj, mx.array):
        return [obj]
    if depth > 6:
        return []
    if isinstance(obj, dict):
        items = obj.values()
    elif isinstance(obj, (list, tuple)):
        items = obj
    elif hasattr(obj, "__dict__") and not isinstance(obj, (ExpertCache, Files)):
        items = vars(obj).values()
    else:
        return []
    return [a for v in items for a in _arrays(v, depth + 1)]


def _use_compiled(x) -> bool:
    """Compiled graphs only for decode steps (1 token, or 2-3 when verifying an MTP draft):
    mx.compile retraces for every new shape, so prefill chunks would recompile each prompt."""
    return _TRACE is None and x.shape[0] <= 3


def _t(name, x):
    if _TRACE is not None:
        _TRACE[name] = x
    return x


def _q8_0(x):
    """ggml quantize_row_q8_0 + dequantize, per 32 values"""
    b = x.reshape(*x.shape[:-1], -1, 32)
    d = mx.abs(b).max(axis=-1, keepdims=True) / 127
    q = mx.round(b / mx.where(d > 0, d, 1))
    return (q * d.astype(mx.float16).astype(mx.float32)).reshape(x.shape)


def _q8_k(x):
    """ggml quantize_row_q8_K + dequantize, per 256 values (scale from the signed max)"""
    b = x.reshape(*x.shape[:-1], -1, 256)
    i = mx.argmax(mx.abs(b), axis=-1, keepdims=True)
    mx_ = mx.take_along_axis(b, i, axis=-1)
    iscale = mx.where(mx_ != 0, -127.0 / mx.where(mx_ != 0, mx_, 1), 0)
    q = mx.minimum(mx.round(iscale * b), 127)
    return (q * mx.where(iscale != 0, 1 / mx.where(iscale != 0, iscale, 1), 0)).reshape(x.shape)


def act(x, wtype):
    """The matmul input as llama.cpp's CPU backend sees it (identity unless emulating)."""
    if not EMULATE_LLAMA_CPU:
        return x
    if wtype in ("Q8_0", "IQ4_NL"):
        return _q8_0(x)
    if wtype in ("Q4_K", "Q5_K", "Q6_K"):
        return _q8_k(x)
    if wtype == "BF16":
        return x.astype(mx.bfloat16).astype(mx.float32)
    if wtype == "F16":
        return x.astype(mx.float16).astype(mx.float32)
    return x


@dataclass
class Config:
    n_layer: int
    hidden: int
    vocab: int
    eps: float
    n_head: int
    n_kv: int
    head_dim: int
    rope_dims: int
    rope_theta: float
    n_expert: int
    n_expert_used: int
    ssm_hk: int        # DeltaNet key heads (group_count)
    ssm_hv: int        # DeltaNet value heads (time_step_rank)
    ssm_d: int         # head dim (state_size)
    conv_kernel: int
    attn_interval: int
    ple_layers: list
    ple_mult: list
    ple_offsets: list
    ple_vocab: list
    ple_per_gram: int
    ple_ngram: int
    ple_head_dim: int
    ple_conv_kernel: int
    eos: int           # PLE context reset token
    idx_heads: int     # QSA indexer heads
    idx_dim: int       # QSA indexer head size
    idx_top_k: int     # QSA token budget (top_k / kpool blocks)
    kpool: int         # QSA block size (compress ratio)

    @classmethod
    def from_meta(cls, m: dict) -> "Config":
        a = "qwen4exp."
        return cls(
            n_layer=m[a + "block_count"] - m.get(a + "nextn_predict_layers", 0),
            hidden=m[a + "embedding_length"], vocab=0,
            eps=m[a + "attention.layer_norm_rms_epsilon"],
            n_head=m[a + "attention.head_count"], n_kv=m[a + "attention.head_count_kv"],
            head_dim=m[a + "attention.key_length"], rope_dims=m[a + "rope.dimension_count"],
            rope_theta=m[a + "rope.freq_base"],
            n_expert=m[a + "expert_count"], n_expert_used=m[a + "expert_used_count"],
            ssm_hk=m[a + "ssm.group_count"], ssm_hv=m[a + "ssm.time_step_rank"],
            ssm_d=m[a + "ssm.state_size"], conv_kernel=m[a + "ssm.conv_kernel"],
            attn_interval=m[a + "full_attention_interval"],
            ple_layers=list(m[a + "ple.layers"]), ple_mult=list(m[a + "ple.layer_multipliers"]),
            ple_offsets=list(m[a + "ple.head_offsets"]), ple_vocab=list(m[a + "ple.head_vocab_sizes"]),
            ple_per_gram=m[a + "ple.heads_per_ngram"], ple_ngram=m[a + "ple.ngram_size"],
            ple_head_dim=m[a + "embedding_length_per_layer_input"],
            ple_conv_kernel=m[a + "ple.conv_kernel"], eos=m[a + "ple.eos_token_id"],
            idx_heads=m[a + "attention.indexer.head_count"],
            idx_dim=m[a + "attention.indexer.key_length"],
            idx_top_k=m[a + "attention.indexer.top_k"],
            kpool=max(m[a + "attention.compress_ratios"]),
        )

    def is_linear(self, i: int) -> bool:
        return (i + 1) % self.attn_interval != 0


# ---------------------------------------------------------------- weights


class Files:
    """The GGUF split files, mmap'd; tensors are looked up by name across them."""

    def __init__(self, first: Path):
        first = Path(first)
        name = first.name
        if "-00001-of-" in name:
            n = int(name.split("-of-")[1].split(".")[0])
            paths = [first.with_name(name.replace("-00001-of-", f"-{i:05d}-of-")) for i in range(1, n + 1)]
        else:
            paths = [first]
        self.meta = None
        self.where = {}  # tensor name -> (Tensor, mmap)
        self.fds = {}    # tensor name -> fd opened with F_NOCACHE, for pread
        self.cached_fds = {}  # tensor name -> plain fd: reads go through (and fill) the page cache
        self._maps = []
        for p in paths:
            g, mm = open_gguf(p)
            self._maps.append(mm)
            fd = os.open(p, os.O_RDONLY)
            # experts are cached by us: don't let macOS keep a second copy in the page cache
            fcntl.fcntl(fd, getattr(fcntl, "F_NOCACHE", 48), 1)
            cfd = os.open(p, os.O_RDONLY)
            if self.meta is None:
                self.meta = g.meta
            for t in g.tensors.values():
                self.where[t.name] = (t, mm)
                self.fds[t.name] = fd
                self.cached_fds[t.name] = cfd

    def has(self, name):
        return name in self.where

    def info(self, name):
        return self.where[name][0]

    def raw(self, name, start=0, nbytes=None) -> np.ndarray:
        """Zero-copy uint8 view of (part of) a tensor's bytes in the mmap."""
        t, mm = self.where[name]
        n = t.nbytes - start if nbytes is None else nbytes
        return np.frombuffer(mm, dtype=np.uint8, count=n, offset=t.offset + start)

    def pread(self, name, start, nbytes) -> np.ndarray:
        """Read part of a tensor with one pread (releases the GIL: callable from threads)."""
        t = self.info(name)
        b = os.pread(self.fds[name], nbytes, t.offset + start)
        assert len(b) == nbytes
        return np.frombuffer(b, dtype=np.uint8)

    def pread_into(self, name, start, buf: np.ndarray):
        """Read part of a tensor straight into buf (preallocated, pages already touched)."""
        t = self.info(name)
        n = os.preadv(self.fds[name], [buf], t.offset + start)
        assert n == buf.nbytes

    def array(self, name, dtype=mx.float32) -> mx.array:
        """Small or float tensor, dequantized on CPU into an MLX array."""
        t = self.info(name)
        if t.type == "BF16" and dtype == mx.bfloat16:
            u16 = self.raw(name).view(np.uint16).reshape(t.shape)
            return mx.array(u16).view(mx.bfloat16)
        return mx.array(dequantize(self.raw(name), t.type, t.shape)).astype(dtype)


# Q8_0 dense weights: exact copy in MLX's 8-bit affine format (group 32, scale d, bias
# -128 d) where MLX's matvec is faster than ours, decided per shape at load by timing both.
# Off: 2x faster in isolation on the hyper-connection matrices, but no gain inside a whole
# token (35.9 -> 37.8 ms, GPU bandwidth-bound: bytes per token are what count).
Q8_MLX = int(os.environ.get("QWEN4_Q8_MLX", 0))
# Requantize Q8_0 dense weights (not experts, not the output head) to MLX affine
# DENSE_BITS, group 64: fewer bytes per token. 0 = keep Q8_0 (exact).
DENSE_BITS = int(os.environ.get("QWEN4_DENSE_BITS", 0))
_Q8_FASTER: dict = {}


def q8_to_mlx(raw: np.ndarray, rows: int, cols: int):
    """Q8_0 blocks (f16 d, 32 x int8) -> (wq uint32, scales, biases) for MLX bits=8, group 32."""
    blk = np.asarray(raw, dtype=np.uint8).reshape(rows, cols // 32, 34)
    d = blk[:, :, :2].copy().view(np.float16)[:, :, 0].astype(np.float32)
    q = (blk[:, :, 2:].view(np.int8).astype(np.int16) + 128).astype(np.uint8)
    return mx.array(q.reshape(rows, cols).view(np.uint32)), mx.array(d), mx.array(-128.0 * d)


def _q8_mlx_faster(rows: int, cols: int) -> bool:
    key = (rows, cols)
    if key not in _Q8_FASTER:
        import time
        raw = np.zeros((rows, cols // 32, 34), np.uint8)
        raw[:, :, :2] = np.frombuffer(np.float16(0.01).tobytes(), np.uint8)
        raw[:, :, 2:] = np.random.randint(0, 256, (rows, cols // 32, 32), dtype=np.uint8)
        W = mx.array(raw.reshape(1, -1))
        wq, sc, bi = q8_to_mlx(raw, rows, cols)
        xs = [mx.random.normal((1, cols)) for _ in range(16)]
        mat = mx.zeros((1, 1), mx.int32)
        ours = lambda x: qmatvec(W, "Q8_0", rows, cols, x[:, None, :], mat)
        theirs = lambda x: mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=32, bits=8)
        best = {}
        for name, f in (("ours", ours), ("mlx", theirs)) * 2:
            mx.eval([f(x) for x in xs])
            t0 = time.perf_counter()
            for _ in range(4):
                mx.eval([f(x) for x in xs])
            best[name] = min(best.get(name, 1e9), time.perf_counter() - t0)
        _Q8_FASTER[key] = best["mlx"] < 0.9 * best["ours"]
    return _Q8_FASTER[key]


class QMat:
    """A dense 2-D weight kept on the GPU in its GGUF block format: y = W x."""

    def __init__(self, files: Files, name: str):
        t = files.info(name)
        self.type, (self.rows, self.cols) = t.type, t.shape
        self.mlx = None
        self.gs, self.bits = 32, 8
        if self.type == "Q8_0" and DENSE_BITS and name != "output.weight" and not EMULATE_LLAMA_CPU:
            W = dequant(mx.array(files.raw(name)).reshape(1, -1), "Q8_0", (self.rows, self.cols), mx.float32)
            self.gs, self.bits = 64, DENSE_BITS
            self.mlx = mx.quantize(W, group_size=self.gs, bits=self.bits)
            mx.eval(self.mlx)
            self.W = None
        elif self.type == "Q8_0" and Q8_MLX and not EMULATE_LLAMA_CPU and _q8_mlx_faster(self.rows, self.cols):
            self.mlx = q8_to_mlx(files.raw(name), self.rows, self.cols)
            self.W = None
        elif self.type in FORMATS:
            self.W = mx.array(files.raw(name)).reshape(1, -1)
        else:  # F32 / F16 / BF16: plain float32 matmul (few and small)
            self.W = files.array(name)

    def first_rows(self, n: int) -> "QMat":
        """The same matrix cut to its first n rows (GGUF rows are contiguous: a slice, no copy)."""
        if n <= 0 or n >= self.rows or self.mlx is not None or self.type not in FORMATS:
            return self
        sub = object.__new__(QMat)
        sub.__dict__.update(self.__dict__)
        sub.rows = n
        sub.W = self.W[:, : self.W.shape[1] // self.rows * n]
        return sub

    def __call__(self, x: mx.array) -> mx.array:
        """x [T, cols] -> float32 [T, rows]"""
        x = act(x, self.type)
        if self.mlx is not None:
            wq, sc, bi = self.mlx
            if x.shape[0] <= QMATVEC_MAX_T:
                return mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=self.gs, bits=self.bits)
            return x @ mx.dequantize(wq, sc, bi, group_size=self.gs, bits=self.bits).T
        if self.type not in FORMATS:
            return x @ self.W.T
        T = x.shape[0]
        if T <= QMATVEC_MAX_T:
            mat = mx.zeros((T, 1), mx.int32)
            return qmatvec(self.W, self.type, self.rows, self.cols, x[:, None, :], mat)[:, 0]
        Wd = dequant(self.W, self.type, (self.rows, self.cols), mx.float32)
        return x @ Wd.T


class ExpertCache:
    """Routed experts read from the GGUF on demand, LRU-evicted past a byte budget.

    An entry is one expert of one layer: its gate, up and down matrices as GPU uint8
    arrays in GGUF layout. Misses are read with pread on a thread pool (the SSD wants
    many requests in flight) and bypass the OS page cache.
    """

    def __init__(self, files: Files, cfg: Config, budget_bytes: int, threads: int = 8):
        self.files, self.cfg, self.budget = files, cfg, budget_bytes
        self.lru: OrderedDict = OrderedDict()
        self.used = 0
        self.hits = self.misses = 0
        self.prefetched = 0   # misses whose read had already started from a prediction
        self.batch_reads = 0  # experts read for prefill chunks
        self.pending = {}     # (layer, expert) -> futures of the 3 reads
        self.pool = ThreadPoolExecutor(threads)
        self._tls = threading.local()
        self.kinds = {}
        for i in range(cfg.n_layer + 1):
            if f"blk.{i}.ffn_gate_exps.weight" not in files.where:
                continue                       # no MTP block in this file
            for p in ("gate", "up", "down"):
                t = files.info(f"blk.{i}.ffn_{p}_exps.weight")
                self.kinds[(i, p)] = (t.type, t.shape[1], t.shape[2], t.nbytes // t.shape[0])

    def _read(self, layer, e, p):
        """One matrix of one expert as an MLX array, done entirely on the worker thread:
        pread into this thread's reusable buffer (no fresh pages to fault in per read), then
        one copy into MLX memory. Measured: the copies used to run one by one on the
        calling thread, holding reads at ~3.5 GB/s of the SSD's ~6."""
        size = self.kinds[(layer, p)][3]
        buf = getattr(self._tls, "buf", None)
        if buf is None or buf.nbytes < size:
            buf = self._tls.buf = np.ones(max(size, 1 << 21), np.uint8)
        view = buf[:size]
        self.files.pread_into(f"blk.{layer}.ffn_{p}_exps.weight", e * size, view)
        return mx.array(view)

    def _submit(self, layer, experts):
        """Start reading the experts that are neither cached nor already being read."""
        for e in experts:
            key = (layer, e)
            if key not in self.lru and key not in self.pending:
                self.pending[key] = [self.pool.submit(self._read, layer, e, p) for p in ("gate", "up", "down")]

    def _insert(self, key):
        mats = [f.result() for f in self.pending.pop(key)]
        self.lru[key] = mats
        self.used += sum(m.nbytes for m in mats)

    def get_batch(self, layer: int, experts: list[int], keep: set) -> list[list[mx.array]]:
        """For a prefill chunk: [gate, up, down] of every expert it uses. Misses are read but
        only the ones in `keep` (used by the chunk's last tokens, what decode needs next) enter
        the LRU: a long prompt touches nearly every expert and would flush the decode cache."""
        experts = list(dict.fromkeys(experts))
        missing = [e for e in experts if (layer, e) not in self.lru]
        # the transient reads count against the budget: the cache shrinks first, so
        # cache + this layer's reads never exceed it (else long prefills swap)
        need = len(missing) * sum(self.kinds[(layer, p)][3] for p in ("gate", "up", "down"))
        hits = {(layer, e) for e in experts}
        for key in [k for k in self.lru if k not in hits]:
            if self.used + need <= self.budget:
                break
            self.used -= sum(m.nbytes for m in self.lru.pop(key))
        jobs = {(e, p): self.pool.submit(self._read, layer, e, p)
                for e in missing for p in ("gate", "up", "down")}
        out = []
        for e in experts:
            key = (layer, e)
            if key in self.lru:
                self.lru.move_to_end(key)
                out.append(self.lru[key])
                continue
            mats = [jobs[(e, p)].result() for p in ("gate", "up", "down")]
            if e in keep:
                self.lru[key] = mats
                self.used += sum(m.nbytes for m in mats)
            out.append(mats)
        self.batch_reads += len(missing)
        protect = {(layer, e) for e in experts}
        while self.used > self.budget and len(self.lru) > len(protect):
            key = next(iter(self.lru))
            if key in protect:
                break
            self.used -= sum(m.nbytes for m in self.lru.pop(key))
        return out

    def get(self, layer: int, experts: list[int], prefetch=None, overlapped=False) -> list[list[mx.array]]:
        """[gate, up, down] for each expert, in order. prefetch=(layer, experts): start
        reading those too (after this layer's own misses) without waiting for them.
        overlapped: the caller already submitted this layer's misses (MoE._split)."""
        experts_u = list(dict.fromkeys(experts))
        n_miss = sum((layer, e) not in self.lru for e in experts_u)
        if not overlapped:
            self.prefetched += sum((layer, e) in self.pending for e in experts_u)
        self._submit(layer, experts_u)
        if prefetch is not None:
            self._submit(*prefetch)
        for e in experts_u:
            if (layer, e) in self.pending:
                self._insert((layer, e))
        # prefetches that turned out unused: never wait for them; once read, keep them at the
        # cold end of the LRU (first to go), so a wrong guess can't push out a useful expert
        for key in [k for k, fs in self.pending.items() if all(f.done() for f in fs)]:
            self._insert(key)
            self.lru.move_to_end(key, last=False)
        self.misses += n_miss
        self.hits += len(experts) - n_miss
        out = []
        for e in experts:
            self.lru.move_to_end((layer, e))
            out.append(self.lru[(layer, e)])
        protect = {(layer, e) for e in experts}
        while self.used > self.budget and len(self.lru) > len(protect):
            key = next(iter(self.lru))
            if key in protect:
                break
            old = self.lru.pop(key)
            self.used -= sum(m.nbytes for m in old)
        return out


# ---------------------------------------------------------------- blocks


def _silu(x):
    return x * mx.sigmoid(x)


class HCMix:
    """Hyper-connection mixer: 4 residual streams -> 1 block input (+ 4 inject weights)."""

    def __init__(self, files, prefix, inject: bool, cfg: Config):
        self.cfg = cfg
        self.norm = files.array(f"{prefix}_norm.weight").reshape(HC, cfg.hidden)
        self.down = QMat(files, f"{prefix}_down_inject.weight" if inject else f"{prefix}_down.weight")
        self.up = QMat(files, f"{prefix}_up.weight")
        self.inject = inject
        self._compiled = mx.compile(self._run)

    def __call__(self, R):
        """R [T, 4, H] -> x [T, H], inject [T, 4] or None"""
        out = self._compiled(R) if _use_compiled(R) else self._run(R)
        return (out[0], out[1]) if self.inject else (out[0], None)

    def _run(self, R):
        T = R.shape[0]
        xn = mx.fast.rms_norm(R, None, self.cfg.eps) * self.norm
        flat = xn.reshape(T, HC * self.cfg.hidden)
        lo = self.down(flat) / HC
        inj = None
        if self.inject:
            lo, inj = lo[:, :-HC], lo[:, -HC:]
        gate = self.up(_silu(lo)).reshape(T, HC, self.cfg.hidden)
        h = mx.mean(xn * mx.sigmoid(gate), axis=1)
        return (h, inj) if self.inject else (h,)


@mx.compile
def hc_combine(R, y, inj):
    return R + (2 * mx.sigmoid(inj))[:, :, None] * y[:, None, :]


def rope_at(x, pos, cfg: Config):
    """Neox RoPE on the first rope_dims dims of x [n, d], row j at position pos[j]
    (IMRoPE with text positions: the same rotation mx.fast.rope applies)."""
    half = cfg.rope_dims // 2
    inv = cfg.rope_theta ** (-mx.arange(half, dtype=mx.float32) * 2 / cfg.rope_dims)
    ang = pos.astype(mx.float32)[:, None] * inv[None]
    cos, sin = mx.cos(ang), mx.sin(ang)
    a, b = x[:, :half], x[:, half:2 * half]
    return mx.concatenate([a * cos - b * sin, b * cos + a * sin, x[:, 2 * half:]], axis=-1)


class Indexer:
    """QSA block selection (llama.cpp build_qsa_sel). Tokens are grouped in blocks of kpool
    from the start of the sequence; a block's key is the mean of its members' raw indexer
    keys, rms-normed and rotated to the position of its first member. A token scores the
    complete blocks that end at or before it with sum_h relu(q_h . k_block) / sqrt(d) and
    attends to the cells of its best top_k/kpool blocks plus its own incomplete block."""

    def __init__(self, files, i, cfg: Config):
        p = f"blk.{i}.indexer."
        self.cfg = cfg
        self.wq, self.wk = QMat(files, p + "q_proj.weight"), QMat(files, p + "k_proj.weight")
        self.q_norm = files.array(p + "q_norm.weight")
        self.k_norm = files.array(p + "k_norm.weight")
        self.n_top = cfg.idx_top_k // cfg.kpool
        self.shift = 0

    def update(self, x, cache: "KVCache"):
        """Pool the blocks this chunk completes (always, so the keys exist once needed)."""
        c, P = self.cfg, self.cfg.kpool
        raw = self.wk(x)                                          # [T, d], no norm, no rope
        if cache.keep:
            cache.undo = (cache.n_blocks, cache.raw, raw)
        if cache.raw is not None:
            raw = mx.concatenate([cache.raw, raw])
        n = raw.shape[0] // P
        cache.raw = raw[n * P:] if raw.shape[0] > n * P else None
        if n:
            k = raw[:n * P].reshape(n, P, -1).mean(axis=1)
            k = mx.fast.rms_norm(k, self.k_norm, c.eps)
            k = rope_at(k, (cache.n_blocks + mx.arange(n)) * P + self.shift, c)
            cache.add_blocks(k)

    def scores(self, x, cache: "KVCache", start: int):
        """[T, n_blocks] block scores for the tokens at start, start+1, ..."""
        c = self.cfg
        T = x.shape[0]
        q = self.wq(x).reshape(T, c.idx_heads, c.idx_dim)
        q = mx.fast.rms_norm(q, self.q_norm, c.eps).transpose(1, 0, 2)       # [h, T, d]
        q = mx.fast.rope(q, dims=c.rope_dims, traditional=False, base=c.rope_theta,
                         scale=1.0, offset=start + self.shift)
        s = mx.maximum(q @ cache.blocks().T, 0).sum(axis=0)                  # [T, nb]
        return s * c.idx_dim ** -0.5

    def cells(self, x, cache: "KVCache", start: int):
        """One token (decode): the cache cells it attends to, [n_top*kpool + tail]."""
        P = self.cfg.kpool
        nb = cache.n_blocks                     # every complete block is visible to the last token
        top = mx.argpartition(-self.scores(x, cache, start)[0], kth=self.n_top - 1)[:self.n_top]
        cells = (top[:, None] * P + mx.arange(P)[None]).reshape(-1)
        tail = mx.arange(nb * P, start + 1)     # the token's incomplete block, itself included
        return mx.concatenate([cells.astype(mx.int32), tail.astype(mx.int32)])

    def mask(self, x, cache: "KVCache", start: int):
        """A chunk (prefill): bool [T, N] of the cells each token attends to."""
        P = self.cfg.kpool
        T, nb, N = x.shape[0], cache.n_blocks, start + x.shape[0]
        pos = start + mx.arange(T)
        nv = (pos + 1) // P                                       # visible blocks per token
        s = self.scores(x, cache, start)
        s = mx.where(mx.arange(nb)[None] < nv[:, None], s, -mx.inf)
        k = min(self.n_top, nb)
        top = mx.argpartition(-s, kth=k - 1, axis=-1)[:, :k]
        live = mx.take_along_axis(s, top, axis=-1) > -mx.inf     # short rows pick invisible ones
        keep = mx.put_along_axis(mx.zeros((T, nb), mx.bool_), top, live, axis=-1)
        cell = mx.arange(N)[None]
        in_block = mx.concatenate([mx.repeat(keep, P, axis=1),
                                   mx.zeros((T, N - nb * P), mx.bool_)], axis=1)
        tail = (cell >= nv[:, None] * P) & (cell <= pos[:, None])
        return in_block | tail


class Attention:
    def __init__(self, files, i, cfg: Config):
        p = f"blk.{i}."
        self.cfg = cfg
        self.wq, self.wk = QMat(files, p + "attn_q.weight"), QMat(files, p + "attn_k.weight")
        self.wv, self.wo = QMat(files, p + "attn_v.weight"), QMat(files, p + "attn_output.weight")
        self.q_norm = files.array(p + "attn_q_norm.weight")
        self.k_norm = files.array(p + "attn_k_norm.weight")
        self.indexer = Indexer(files, i, cfg) if (p + "indexer.k_proj.weight") in files.where else None
        self.shift = 0     # rope position = cache rank + shift (1 for the MTP block)
        if self.indexer is not None:
            self.indexer.shift = 0

    def __call__(self, x, cache):
        c = self.cfg
        T, D = x.shape[0], c.head_dim
        start = cache.offset
        qg = self.wq(x).reshape(T, c.n_head, 2 * D)
        q, gate = qg[..., :D], qg[..., D:]
        k = self.wk(x).reshape(T, c.n_kv, D)
        v = self.wv(x).reshape(T, c.n_kv, D)
        q = mx.fast.rms_norm(q, self.q_norm, c.eps).transpose(1, 0, 2)[None]
        k = mx.fast.rms_norm(k, self.k_norm, c.eps).transpose(1, 0, 2)[None]
        v = v.transpose(1, 0, 2)[None]
        # IMRoPE with text-only positions = neox RoPE on the first rope_dims dims
        rope = dict(dims=c.rope_dims, traditional=False, base=c.rope_theta, scale=1.0, offset=cache.offset + self.shift)
        q, k = mx.fast.rope(q, **rope), mx.fast.rope(k, **rope)
        # float16 KV cache and attention (as llama.cpp): half the memory and the bytes read per
        # token at long context; softmax and accumulation stay float32 inside sdpa
        q, k, v = (a.astype(mx.float16) for a in (q, k, v))
        k, v = cache.update(k, v)
        mask = "causal" if T > 1 else None
        if self.indexer is not None:
            self.indexer.update(x, cache)
            # dense equals QSA while every token sees at most n_top blocks
            if (start + T) // c.kpool > self.indexer.n_top:
                if T == 1:
                    idx = self.indexer.cells(x, cache, start)
                    k, v = mx.take(k, idx, axis=2), mx.take(v, idx, axis=2)
                    mask = None
                else:
                    mask = self.indexer.mask(x, cache, start)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -0.5, mask=mask).astype(mx.float32)
        o = o[0].transpose(1, 0, 2).reshape(T, -1)
        return self.wo(o * mx.sigmoid(gate.reshape(T, -1)))


class DeltaNet:
    def __init__(self, files, i, cfg: Config):
        p = f"blk.{i}."
        self.cfg, self.i = cfg, i
        self.qkvz = QMat(files, p + "attn_qkv_gate.weight")
        self.ba = QMat(files, p + "ssm_beta_alpha.weight")
        self.out = QMat(files, p + "ssm_out.weight")
        self.conv_w = files.array(p + "ssm_conv1d.weight")[:, :, None]   # [C, K, 1]
        self.A_log = mx.log(-files.array(p + "ssm_a"))                   # ssm_a = -exp(A_log)
        self.dt_bias = files.array(p + "ssm_dt.bias")
        self.norm = files.array(p + "ssm_norm.weight")
        self.key_dim = cfg.ssm_hk * cfg.ssm_d
        self.value_dim = cfg.ssm_hv * cfg.ssm_d
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self._compiled = mx.compile(self._run)

    def __call__(self, x, cache):
        c = self.cfg
        if cache.conv is None:
            cache.conv = mx.zeros((c.conv_kernel - 1, self.conv_dim), mx.float32)
            cache.ssm = mx.zeros((1, c.ssm_hv, c.ssm_d, c.ssm_d), mx.float32)
        if cache.keep and x.shape[0] > 1:
            y, cache.conv, cache.ssm, cache.steps = self._run(x, cache.conv, cache.ssm, keep=True)
            return y
        fn = self._compiled if _use_compiled(x) else self._run
        y, cache.conv, cache.ssm = fn(x, cache.conv, cache.ssm)
        return y

    def _run(self, x, conv, ssm, keep=False):
        """keep: also return the (conv, ssm) state after each token but the last, so an
        MTP verification can roll back (Cache.rollback)."""
        c = self.cfg
        T = x.shape[0]
        n = f"-{self.i}"
        qkvz = _t("linear_attn_qkvz" + n, self.qkvz(x))
        qkv, z = qkvz[:, :self.conv_dim], qkvz[:, self.conv_dim:]
        ba = _t("beta_alpha" + n, self.ba(x))
        b, a = ba[:, :c.ssm_hv], ba[:, c.ssm_hv:]
        if _TRACE is not None:
            _t("beta_sigmoid" + n, mx.sigmoid(b))
            sp = a + self.dt_bias
            _t("gate" + n, mx.where(sp > 20, sp, mx.log1p(mx.exp(sp))) * -mx.exp(self.A_log))

        conv_in = mx.concatenate([conv, qkv])
        conv = conv_in[-(c.conv_kernel - 1):]
        co = mx.conv1d(conv_in[None], self.conv_w, groups=self.conv_dim)[0]
        co = _t("conv_output_silu" + n, _silu(co))

        q, k, v = mx.split(co, [self.key_dim, 2 * self.key_dim], axis=-1)
        q = q.reshape(1, T, c.ssm_hk, c.ssm_d)
        k = k.reshape(1, T, c.ssm_hk, c.ssm_d)
        v = v.reshape(1, T, c.ssm_hv, c.ssm_d)
        inv = c.ssm_d ** -0.5
        # l2 norm with eps 1e-6 on the squared norm = rms_norm with eps 1e-6 / d, times 1/sqrt(d)
        l2_eps = 1e-6 / c.ssm_d
        q = (inv * inv) * mx.fast.rms_norm(q, None, l2_eps)   # q also gets 1/sqrt(d)
        k = inv * mx.fast.rms_norm(k, None, l2_eps)
        _t("q_conv_predelta" + n, q / inv)   # llama.cpp applies q's 1/sqrt(d) inside the op
        _t("k_conv_predelta" + n, k)
        # ggml maps value head hv to key head hv % Hk; the kernel maps it to hv // (Hv/Hk):
        # tiling the key heads up to Hv makes both the identity
        rep = c.ssm_hv // c.ssm_hk
        q, k = mx.tile(q, (1, 1, rep, 1)), mx.tile(k, (1, 1, rep, 1))

        steps = []
        if keep:
            ys = []
            for j in range(T):
                sl = slice(j, j + 1)
                yj, ssm = gated_delta(q[:, sl], k[:, sl], v[:, sl], a[None][:, sl], b[None][:, sl],
                                      self.A_log, self.dt_bias, ssm)
                ys.append(yj)
                if j < T - 1:
                    steps.append((conv_in[j + 1:j + c.conv_kernel], ssm))
            y = mx.concatenate(ys, axis=1)
        else:
            y, ssm = gated_delta(q, k, v, a[None], b[None], self.A_log, self.dt_bias, ssm)

        _t("attn_output" + n, y[0])
        y = mx.fast.rms_norm(y[0], self.norm, c.eps) * mx.sigmoid(z.reshape(T, c.ssm_hv, c.ssm_d))
        out = self.out(_t("final_output" + n, y.reshape(T, -1)))
        return (out, conv, ssm, steps) if keep else (out, conv, ssm)


class MoE:
    def __init__(self, files, i, cfg: Config, experts: ExpertCache):
        p = f"blk.{i}."
        self.i, self.cfg, self.experts = i, cfg, experts
        self.router = files.array(p + "ffn_gate_inp.weight")            # F32 [E, H]
        self.sh_gate = files.array(p + "ffn_gate_inp_shexp.weight")     # F32 [H]
        self.sh_g, self.sh_u = QMat(files, p + "ffn_gate_shexp.weight"), QMat(files, p + "ffn_up_shexp.weight")
        self.sh_d = QMat(files, p + "ffn_down_shexp.weight")

        self.next_router = None   # set by Qwen4: the following layer's router, to prefetch its experts
        self._route_c = mx.compile(self._route)
        self._one_c = mx.compile(self._one)
        self._part_c = mx.compile(self._part)
        self._few_c = mx.compile(self._few)
        self._head_c = mx.compile(self._head)

    def _route(self, x):
        probs = mx.softmax(x @ self.router.T, axis=-1)
        top = mx.argpartition(-probs, self.cfg.n_expert_used - 1, axis=-1)[:, :self.cfg.n_expert_used]
        w = mx.take_along_axis(probs, top, axis=-1)
        if self.next_router is None:
            return top, w / w.sum(axis=-1, keepdims=True)
        # the next layer's router on this layer's input predicts ~80% of its experts
        guess = mx.argpartition(-(x[-1:] @ self.next_router.T), PREFETCH - 1, axis=-1)[:, :PREFETCH]
        return top, w / w.sum(axis=-1, keepdims=True), guess

    def _shared(self, x):
        sh = self.sh_d(_silu(self.sh_g(x)) * self.sh_u(x))
        return mx.sigmoid(x @ self.sh_gate)[:, None] * sh

    def _one(self, x, w, *W):
        """One token: W = 8 gate, 8 up, 8 down matrices straight from the cache."""
        kg, ku, kd = (self.experts.kinds[(self.i, p)] for p in ("gate", "up", "down"))
        g = qmatvec_sep(list(W[0:8]), kg[0], kg[1], kg[2], act(x, kg[0]))
        u = qmatvec_sep(list(W[8:16]), ku[0], ku[1], ku[2], act(x, ku[0]))
        d = qmatvec_sep(list(W[16:24]), kd[0], kd[1], kd[2], act(_silu(g) * u, kd[0]))  # [8, H]
        return (d * w[0][:, None]).sum(axis=0, keepdims=True) + self._shared(x)

    def _few(self, x, w, *W):
        """2-3 tokens, W = gate/up/down of every (token, slot) pair, token-major."""
        T, K = w.shape
        n = T * K
        kg, ku, kd = (self.experts.kinds[(self.i, p)] for p in ("gate", "up", "down"))
        xr = mx.repeat(x, K, axis=0)                                   # [n, H], row = pair
        g = qmatvec_sep(list(W[:n]), kg[0], kg[1], kg[2], act(xr, kg[0]))
        u = qmatvec_sep(list(W[n:2 * n]), ku[0], ku[1], ku[2], act(xr, ku[0]))
        d = qmatvec_sep(list(W[2 * n:]), kd[0], kd[1], kd[2], act(_silu(g) * u, kd[0]))
        return (d.reshape(T, K, -1) * w[:, :, None]).sum(axis=1) + self._shared(x)

    def _part(self, x, w, *W):
        """One token, n = len(W)/3 experts: their routing-weighted sum."""
        n = len(W) // 3
        kg, ku, kd = (self.experts.kinds[(self.i, p)] for p in ("gate", "up", "down"))
        g = qmatvec_sep(list(W[:n]), kg[0], kg[1], kg[2], act(x, kg[0]))
        u = qmatvec_sep(list(W[n:2 * n]), ku[0], ku[1], ku[2], act(x, ku[0]))
        d = qmatvec_sep(list(W[2 * n:]), kd[0], kd[1], kd[2], act(_silu(g) * u, kd[0]))
        return (d * w[:, None]).sum(axis=0, keepdims=True)

    def _head(self, x, w, *W):
        """Shared expert plus the cached routed experts (may be none)."""
        y = self._shared(x)
        return y + self._part(x, w, *W) if W else y

    def _split(self, x, w, ids, compiled):
        """One token with misses (ds4's split schedule): start reading the missing experts,
        let the GPU run the shared and the cached ones meanwhile, then add the rest."""
        ec, layer = self.experts, self.i
        hit = [k for k, e in enumerate(ids) if (layer, e) in ec.lru]
        miss = [k for k in range(len(ids)) if k not in hit]
        ec._submit(layer, [ids[k] for k in miss])
        part, head = (self._part_c, self._head_c) if compiled else (self._part, self._head)
        Wh = [ec.lru[(layer, ids[k])][j] for j in range(3) for k in hit]
        y = head(x, w[0][mx.array(hit)] if hit else w[0][:0], *Wh)
        mx.async_eval(y)
        mats = ec.get(layer, ids, overlapped=True)          # waits for the reads, LRU bookkeeping
        Wm = [mats[k][j] for j in range(3) for k in miss]
        return y + part(x, w[0][mx.array(miss)], *Wm)

    def __call__(self, x):
        c = self.cfg
        T = x.shape[0]
        compiled = _use_compiled(x)
        r = self._route_c(x) if compiled else self._route(x)
        top, w = r[0], r[1]
        mx.eval(r)                                            # sync: experts come from the CPU side
        ids = np.array(top)
        prefetch = (self.i + 1, np.array(r[2])[0].tolist()) if len(r) > 2 else None
        if T == 1 and SPLIT and prefetch is None and any((self.i, int(e)) not in self.experts.lru for e in ids[0]):
            return self._split(x, w, ids[0].tolist(), compiled)
        if 1 < T and T * c.n_expert_used <= NSEP_MAX:
            # MTP verification (2-3 tokens): the union of experts, read once, no stacking
            flat = ids.reshape(-1).tolist()
            mats = self.experts.get(self.i, flat, prefetch)
            W = [m[j] for j in range(3) for m in mats]
            return (self._few_c if compiled else self._few)(x, w, *W)
        if T == 1 and c.n_expert_used == NSEP:
            mats = self.experts.get(self.i, ids[0].tolist(), prefetch)
            W = [m[j] for j in range(3) for m in mats]
            return (self._one_c if compiled else self._one)(x, w, *W)
        if T <= QMATVEC_MAX_T:
            # a few tokens: quantized kernels, indexing the experts per token
            kg, ku, kd = (self.experts.kinds[(self.i, p)] for p in ("gate", "up", "down"))
            uniq, inv = np.unique(ids, return_inverse=True)
            mats = self.experts.get(self.i, uniq.tolist(), prefetch)
            Wg, Wu, Wd = (mx.stack([m[j] for m in mats]) for j in range(3))
            mat = mx.array(inv.reshape(T, -1).astype(np.int32))
            g = qmatvec(Wg, kg[0], kg[1], kg[2], act(x, kg[0])[:, None, :], mat)
            u = qmatvec(Wu, ku[0], ku[1], ku[2], act(x, ku[0])[:, None, :], mat)
            d = qmatvec(Wd, kd[0], kd[1], kd[2], act(_silu(g) * u, kd[0]), mat)  # [T, 8, H]
            return (d * w[:, :, None]).sum(axis=1) + self._shared(x)
        return self._batch(x, ids, w)

    def _batch(self, x, ids, w):
        """Prefill: sort the (token, slot) pairs by expert, dequantize each expert used once
        (EXPERT_GROUP at a time, to bound memory) and run one gather_mm per matrix per group."""
        T, K = ids.shape
        flat = ids.reshape(-1)
        order = np.argsort(flat, kind="stable")
        uniq, starts = np.unique(flat[order], return_index=True)
        local = np.searchsorted(uniq, flat[order]).astype(np.uint32)   # expert slot, sorted
        mats = self.experts.get_batch(self.i, uniq.tolist(), keep=set(ids[-KEEP_LAST:].reshape(-1).tolist()))
        kinds = [self.experts.kinds[(self.i, p)] for p in ("gate", "up", "down")]
        # [P, 1, H] by reshape: MLX 0.32's sorted gather_mm reads the wrong rows when the
        # size-1 axis comes from [:, None, :] on a gathered array (reproduced 2026-12-05)
        P, H = len(flat), x.shape[-1]
        xs = mx.contiguous(x[mx.array((order // K).astype(np.int32))]).reshape(P, 1, H)  # float32
        bounds = list(starts) + [len(flat)]
        parts = []
        for g0 in range(0, len(uniq), EXPERT_GROUP):
            g1 = min(g0 + EXPERT_GROUP, len(uniq))
            p0, p1 = bounds[g0], bounds[g1]
            idx = mx.array(local[p0:p1] - g0)

            def mm(a, j):
                typ, rows, cols, _ = kinds[j]
                Wq = mx.stack([m[j] for m in mats[g0:g1]])
                if typ in REPACK_BITS:          # exact, straight on the quantized weights
                    wq, sc, bi = repack_mlx(Wq, typ, (g1 - g0, rows, cols))
                    return mx.gather_qmm(a, wq, sc, bi, rhs_indices=idx, transpose=True, group_size=32,
                                         bits=REPACK_BITS[typ], sorted_indices=True)
                Wf = dequant(Wq, typ, (g1 - g0, rows, cols), mx.float16).swapaxes(-1, -2)
                return mx.gather_mm(a.astype(mx.float16), Wf, rhs_indices=idx, sorted_indices=True).astype(mx.float32)

            xg = xs[p0:p1]
            h = _silu(mm(xg, 0)) * mm(xg, 1)
            h = mx.contiguous(h.reshape(-1, h.shape[-1])).reshape(-1, 1, h.shape[-1])
            parts.append(mm(h, 2))
            mx.eval(parts[-1])                    # free this group's converted weights
        y = mx.concatenate(parts)[:, 0, :].astype(mx.float32)            # [P, H], sorted
        y = y[mx.array(np.argsort(order).astype(np.int32))].reshape(T, K, -1)
        return (y * w[:, :, None]).sum(axis=1) + self._shared(x)


class PLE:
    """n-gram hash embedding injected into the residual streams before layer `i`."""

    def __init__(self, files, i, cfg: Config):
        p = f"blk.{i}."
        self.cfg, self.files = cfg, files
        self.key = QMat(files, p + "ple_key.weight")
        self.value = QMat(files, p + "ple_value.weight")
        H = cfg.hidden
        self.norm_key = files.array(p + "ple_norm_key.weight").reshape(HC, H)
        self.norm_query = files.array(p + "ple_norm_query.weight").reshape(HC, H)
        self.norm_conv = files.array(p + "ple_norm_conv.weight").reshape(HC, H)
        self.conv_w = files.array(p + "ple_conv1d.weight")                 # [HC*H, K]
        self.dil = cfg.ple_ngram
        self.hist = (cfg.ple_conv_kernel - 1) * self.dil
        t = files.info("per_layer_token_embd.weight")
        self.table_type = t.type
        self.row_bytes = t.nbytes // t.shape[0]
        self.n_heads = cfg.ple_per_gram * (cfg.ple_ngram - 1)

    def rows(self, tokens: list[int], start: int) -> np.ndarray:
        """Table rows for tokens[start:], each hashed with its own n-gram context."""
        c = self.cfg
        n_prev = c.ple_ngram - 1
        out = np.empty((len(tokens) - start, self.n_heads), np.int64)
        for i in range(start, len(tokens)):
            ctx = [tokens[i]]
            cut = False
            for s in range(1, c.ple_ngram):
                t = tokens[i - s] if i - s >= 0 and not cut else -1
                cut = cut or t < 0 or t == c.eos
                ctx.append(c.eos if cut else t)
            for n in range(2, c.ple_ngram + 1):
                mixed = 0
                for j in range(n):
                    mixed ^= (ctx[j] * c.ple_mult[j]) & 0xFFFFFFFFFFFFFFFF
                base = (n - 2) * c.ple_per_gram
                for g in range(c.ple_per_gram):
                    h = base + g
                    out[i - start, h] = mixed % c.ple_vocab[h] + c.ple_offsets[h]
        assert n_prev == 2
        return out

    def _read(self, rows: np.ndarray, out: np.ndarray):
        """pread each row (GIL released, so the workers' SSD reads overlap) into out."""
        name = "per_layer_token_embd.weight"
        fd, base, rb = self.files.cached_fds[name], self.files.info(name).offset, self.row_bytes
        mv = memoryview(out)
        for k, r in enumerate(rows.tolist()):
            os.preadv(fd, [mv[k * rb:(k + 1) * rb]], base + r * rb)

    def start(self, tokens, start):
        """Begin reading the table rows of tokens[start:] on worker threads; embed() collects
        them. The table lives on the SSD and its rows are random: read one by one through the
        mmap they cost ~5 ms per decoded token and ~9 s per 8k-token prompt (cold), so they are
        read in parallel while the GPU runs the layers before this one (as ds4 does)."""
        rows = self.rows(tokens, start)
        uniq, inv = np.unique(rows.reshape(-1), return_inverse=True)      # sorted file offsets
        raw = np.empty(len(uniq) * self.row_bytes, np.uint8)
        parts = np.array_split(np.arange(len(uniq)), min(PLE_THREADS, len(uniq)))
        rb = self.row_bytes
        futs = [_PLE_POOL.submit(self._read, uniq[p], raw[p[0] * rb:(p[-1] + 1) * rb]) for p in parts if len(p)]
        return rows.shape[0], inv, raw, futs

    def embed(self, tokens, start, pending=None):
        if not PLE_ASYNC:   # the old path, for A/B measurements: one mmap row at a time
            rows = self.rows(tokens, start)
            rb = self.row_bytes
            raw = np.concatenate([self.files.raw("per_layer_token_embd.weight", int(r) * rb, rb) for r in rows.reshape(-1)])
            return mx.array(dequantize(raw, self.table_type, (rows.shape[0], self.n_heads * self.cfg.ple_head_dim)))
        T, inv, raw, futs = pending if pending is not None else self.start(tokens, start)
        for f in futs:
            f.result()
        raw = raw.reshape(-1, self.row_bytes)[inv.reshape(-1)].reshape(-1)
        emb = dequantize(raw, self.table_type, (T, self.n_heads * self.cfg.ple_head_dim))
        return mx.array(emb)

    def __call__(self, R, tokens, start, cache, trace=None, pending=None):
        c = self.cfg
        T, H = R.shape[0], c.hidden
        emb = self.embed(tokens, start, pending)                           # [T, 2048]
        if trace is not None:
            trace["ple_embd"] = emb
        key = mx.fast.rms_norm(self.key(emb).reshape(T, HC, H), None, c.eps) * self.norm_key
        query = mx.fast.rms_norm(R, None, c.eps) * self.norm_query
        s = (key * query).sum(axis=-1) / (H ** 0.5)                        # [T, HC]
        gate = mx.sigmoid(mx.sign(s) * mx.sqrt(mx.maximum(mx.abs(s), 1e-6)))
        gated = self.value(emb)[:, None, :] * gate[:, :, None]             # [T, HC, H]

        normed = (mx.fast.rms_norm(gated, None, c.eps) * self.norm_conv).reshape(T, HC * H)
        if cache.ple is None:
            cache.ple = mx.zeros((self.hist, HC * H), mx.float32)
        padded = mx.concatenate([cache.ple, normed])                       # [hist + T, C]
        cache.ple = padded[-self.hist:]
        if cache.keep:
            cache.ple_steps = [padded[j + 1:j + 1 + self.hist] for j in range(normed.shape[0] - 1)]
        K = self.conv_w.shape[1]
        conv = mx.zeros((T, HC * H), mx.float32)
        for k in range(K):
            off = self.hist - (K - 1 - k) * self.dil
            conv = conv + self.conv_w[:, k] * padded[off:off + T]
        return R + gated + _silu(conv).reshape(T, HC, H)


# ---------------------------------------------------------------- caches


class KVCache:
    """Keys/values [1, heads, capacity, dim], grown in steps so a token costs a slice
    write, not a copy of the whole cache."""
    STEP = 256

    def __init__(self):
        self.k = self.v = None
        self.offset = 0
        self.pool = None      # QSA block keys [capacity, d], first n_blocks rows live
        self.n_blocks = 0
        self.raw = None       # raw indexer keys of the incomplete last block [r < kpool, d]
        self.keep = False     # the next call may be rolled back (MTP verification)
        self.undo = None

    def rollback(self, n: int, kept: int, kpool: int):
        """Forget the last n tokens of the last call, which added n + kept."""
        self.offset -= n
        if self.undo is not None:
            nb, raw0, raw_new = self.undo
            rows = raw_new[:kept] if raw0 is None else mx.concatenate([raw0, raw_new[:kept]])
            full = rows.shape[0] // kpool
            self.n_blocks = nb + full
            self.raw = rows[full * kpool:] if rows.shape[0] > full * kpool else None

    def add_blocks(self, k):
        n = k.shape[0]
        if self.pool is None or self.n_blocks + n > self.pool.shape[0]:
            cap = (self.n_blocks + n + self.STEP - 1) // self.STEP * self.STEP
            new = mx.zeros((cap, k.shape[1]), k.dtype)
            if self.pool is not None:
                new[:self.n_blocks] = self.pool[:self.n_blocks]
            self.pool = new
        self.pool[self.n_blocks:self.n_blocks + n] = k
        self.n_blocks += n

    def blocks(self):
        return self.pool[:self.n_blocks]

    def update(self, k, v):
        n = k.shape[2]
        if self.k is None or self.offset + n > self.k.shape[2]:
            cap = (self.offset + n + self.STEP - 1) // self.STEP * self.STEP
            shape = (*k.shape[:2], cap, k.shape[3])
            nk, nv = mx.zeros(shape, k.dtype), mx.zeros(shape, v.dtype)
            if self.k is not None:
                nk[:, :, :self.offset] = self.k[:, :, :self.offset]
                nv[:, :, :self.offset] = self.v[:, :, :self.offset]
            self.k, self.v = nk, nv
        self.k[:, :, self.offset:self.offset + n] = k
        self.v[:, :, self.offset:self.offset + n] = v
        self.offset += n
        return self.k[:, :, :self.offset], self.v[:, :, :self.offset]

    def snapshot(self):
        if self.k is None:
            return None
        # copies: later writes into the preallocated buffers must not leak into the snapshot
        pool = mx.array(self.blocks()) if self.n_blocks else None
        return (mx.array(self.k[:, :, :self.offset]), mx.array(self.v[:, :, :self.offset]),
                pool, self.raw)

    def restore(self, snap):
        self.__init__()
        if snap is not None:
            k, v, pool, raw = snap
            self.update(k, v)
            if pool is not None:
                self.add_blocks(pool)
            self.raw = raw


class RecurrentCache:
    def __init__(self):
        self.conv = self.ssm = None
        self.ple = None     # PLE conv history (only used on the PLE layer)
        self.keep = False   # the next call may be rolled back (MTP verification)
        self.steps = []     # (conv, ssm) after each token of that call but the last
        self.ple_steps = []

    def snapshot(self):
        return (self.conv, self.ssm, self.ple)   # immutable arrays: no copy needed

    def restore(self, snap):
        self.conv, self.ssm, self.ple = snap


class Cache:
    """Everything a conversation prefix leaves behind: per-layer KV or recurrent state,
    the PLE conv history and the tokens (the PLE n-gram hash reads the previous two)."""

    def __init__(self, cfg: Config):
        self.layers = [RecurrentCache() if cfg.is_linear(i) else KVCache() for i in range(cfg.n_layer)]
        self.ple = RecurrentCache()
        self.mtp = KVCache()          # the MTP block's attention history
        self.mtp_h = None             # trunk streams of the last position, not yet paired with its next token
        self.tokens: list[int] = []

    def state(self):
        out = []
        for c in self.layers + [self.ple, self.mtp]:
            for a in ("k", "v", "pool", "raw", "conv", "ssm", "ple"):
                x = getattr(c, a, None)
                if x is not None:
                    out.append(x)
        if self.mtp_h is not None:
            out.append(self.mtp_h)
        return out

    def snapshot(self) -> dict:
        """Self-contained copy of this state (evaluated), for a prompt cache."""
        snap = {"tokens": list(self.tokens), "ple": self.ple.snapshot(),
                "layers": [c.snapshot() for c in self.layers], "mtp": self.mtp.snapshot(),
                "mtp_h": self.mtp_h}
        arrays = [x for l in snap["layers"] + [snap["mtp"]] if l for x in l if x is not None]
        mx.eval(arrays + [x for x in snap["ple"] if x is not None])
        return snap

    def restore(self, snap: dict):
        self.tokens = list(snap["tokens"])
        self.ple.restore(snap["ple"])
        for c, s in zip(self.layers, snap["layers"]):
            c.restore(s)
        self.mtp.restore(snap.get("mtp"))
        self.mtp_h = snap.get("mtp_h")

    @property
    def offset(self) -> int:
        return len(self.tokens)

    def keep_steps(self, on: bool):
        """Make the next call keep what Cache.rollback needs (intermediate states)."""
        for c in self.layers + [self.ple]:
            c.keep = on          # what the last kept call saved stays until the next one

    def rollback(self, n: int, cfg: Config):
        """Drop the last n tokens of the previous call (made with keep_steps(True))."""
        if n <= 0:
            return
        last = self.last_T
        kept = last - n
        assert kept >= 1
        for c in self.layers:
            if isinstance(c, KVCache):
                c.rollback(n, kept, cfg.kpool)
            else:
                c.conv, c.ssm = c.steps[kept - 1]
        self.ple.ple = self.ple.ple_steps[kept - 1]
        del self.tokens[-n:]

    def nbytes(self) -> int:
        return sum(c.k.nbytes + c.v.nbytes + (c.pool.nbytes if c.pool is not None else 0)
                   for c in self.layers + [self.mtp] if getattr(c, "k", None) is not None)


# ---------------------------------------------------------------- model


class MTP:
    """The multi-token-prediction block (blk.<n_layer>, llama.cpp graph_mtp): it pairs the
    trunk's residual streams at position p (before the head mixer) with the embedding of
    token p+1, runs one more full layer at position p+1 with its own KV history, and
    predicts token p+2 through its own head mixer and the shared output matrix."""

    def __init__(self, files, cfg: Config, experts, output):
        i, p = cfg.n_layer, f"blk.{cfg.n_layer}."
        self.cfg = cfg
        self.eh = QMat(files, p + "nextn.eh_proj.weight")
        self.enorm = files.array(p + "nextn.enorm.weight")
        self.hnorm = files.array(p + "nextn.hnorm.weight").reshape(HC, cfg.hidden)
        self.attn_mix = HCMix(files, p + "hc_attn", True, cfg)
        self.attn = Attention(files, i, cfg)
        self.attn.shift = 1
        if self.attn.indexer is not None:
            self.attn.indexer.shift = 1
        self.ffn_mix = HCMix(files, p + "hc_ffn", True, cfg)
        self.moe = MoE(files, i, cfg, experts)
        self.head = HCMix(files, p + "nextn.hc_head", False, cfg)
        self.full_output = output
        self.set_draft_rows(MTP_DRAFT_ROWS)

    def set_draft_rows(self, n: int):
        self.output = self.full_output.first_rows(n)

    def __call__(self, h, e, cache: KVCache, last_only=True):
        """h [T, HC, H] trunk streams at p, e [T, H] embeddings of p+1 -> (logits, streams)."""
        c = self.cfg
        T = h.shape[0]
        en = mx.fast.rms_norm(e, self.enorm, c.eps)
        hn = mx.fast.rms_norm(h, None, c.eps) * self.hnorm
        x = mx.concatenate([mx.broadcast_to(en[:, None], hn.shape), hn], axis=-1)
        R = self.eh(x.reshape(T * HC, -1)).reshape(T, HC, c.hidden)
        y, inj = self.attn_mix(R)
        R = hc_combine(R, self.attn(y, cache), inj)
        y, inj = self.ffn_mix(R)
        R = hc_combine(R, self.moe(y), inj)
        out = R[-1:] if last_only else R
        hh, _ = self.head(out)
        return self.output(hh), R


class Qwen4:
    # MLX keeps freed buffers for reuse; prefill frees gigabytes of dequantized weights per
    # chunk and that pool reached 8 GB on top of ~5 GB in use: macOS swapped and late layers
    # ran 5-15x slower. Bounding it keeps the whole process inside 16 GB.
    BUFFER_CACHE_GB = 1.5

    MAX_EXPERT_GB = 6.0      # past this the hit rate barely moves (5.6% misses at 6 GB, 4.5% at 10)
    MIN_EXPERT_GB = 2.0
    PREFILL_GB = 1.0         # extra room for prefill activations (chunks > 64 tokens)
    RESERVE_GB = 2.5         # vs "available": activations, staging, KV growth, and inactive pages macOS can't really free (3.5 cost decode speed: 3.8 GB of experts in the server; prefill gets PREFILL_GB more)

    def __init__(self, path, expert_budget_gb: float | None = None, mtp: bool = True):
        """expert_budget_gb None: sized from the memory macOS reports available once the
        resident weights are loaded (an oversized expert cache swaps, which costs far more
        than the misses it saves). It is a target: it also shrinks as the KV cache grows."""
        mx.set_cache_limit(int(self.BUFFER_CACHE_GB * 2**30))
        self.files = files = Files(path)
        self.cfg = cfg = Config.from_meta(files.meta)
        emb = files.info("token_embd.weight")
        cfg.vocab = emb.shape[0]
        self.experts = ExpertCache(files, cfg, int(self.MAX_EXPERT_GB * 1e9))
        self.layers = []
        for i in range(cfg.n_layer):
            p = f"blk.{i}."
            self.layers.append(dict(
                attn_mix=HCMix(files, p + "hc_attn", True, cfg),
                mixer=DeltaNet(files, i, cfg) if cfg.is_linear(i) else Attention(files, i, cfg),
                ffn_mix=HCMix(files, p + "hc_ffn", True, cfg),
                moe=MoE(files, i, cfg, self.experts),
                ple=PLE(files, i, cfg) if i in cfg.ple_layers else None,
            ))
        for a, b in zip(self.layers, self.layers[1:]) if PREFETCH else ():
            a["moe"].next_router = b["moe"].router
        self.head_mix = HCMix(files, "output_hc", False, cfg)
        self.output = QMat(files, "output.weight")
        self.mtp = MTP(files, cfg, self.experts, self.output) if mtp and f"blk.{cfg.n_layer}.nextn.eh_proj.weight" in files.where else None
        self.emb_type = emb.type
        self.emb_row_bytes = emb.nbytes // emb.shape[0]
        mx.eval(_arrays([self.layers, self.head_mix, self.output, self.mtp]))   # resident weights in place
        if expert_budget_gb is None:
            expert_budget_gb = self.auto_expert_budget_gb()
        self.expert_target = int(expert_budget_gb * 1e9)
        self.experts.budget = self.expert_target

    def auto_expert_budget_gb(self) -> float:
        """ds4's rule (qwen4_streaming_memory_admit): min(7/8 RAM, Metal's recommended
        working set) - resident weights - buffer cache - 2 layers of prefill staging - 2 GB,
        and never more than what macOS reports available now minus a reserve."""
        info = mx.device_info()
        cap = min(info["memory_size"] * 7 / 8, info["max_recommended_working_set_size"]) / 1e9
        layer = self.cfg.n_expert * sum(self.experts.kinds[(0, p)][3] for p in ("gate", "up", "down")) / 1e9
        b = cap - mx.get_active_memory() / 1e9 - self.BUFFER_CACHE_GB - 2 * layer - 2.0
        b = min(b, available_memory_gb() - self.BUFFER_CACHE_GB - self.RESERVE_GB)
        return min(self.MAX_EXPERT_GB, max(self.MIN_EXPERT_GB, b))

    def draft(self, next_ids: list[int], cache: Cache, h=None, last_only=True):
        """MTP: logits for the token after each of next_ids. h: the trunk streams of the
        positions just before next_ids (default: the last call's), one row per id."""
        h = self.hidden[-len(next_ids):] if h is None else h
        logits, _ = self.mtp(h, self.embed(next_ids), cache.mtp, last_only)
        return logits

    def make_cache(self) -> Cache:
        return Cache(self.cfg)

    def embed(self, ids: list[int]) -> mx.array:
        rb = self.emb_row_bytes
        raw = np.concatenate([self.files.raw("token_embd.weight", t * rb, rb) for t in ids])
        return mx.array(dequantize(raw, self.emb_type, (len(ids), self.cfg.hidden)))

    def __call__(self, ids: list[int], cache: Cache, last_only=True, trace=None) -> mx.array:
        """ids: new tokens -> float32 logits [T or 1, vocab].
        trace: optional dict filled with intermediates named as llama.cpp's eval callback."""
        global _TRACE
        _TRACE = trace
        t = _t

        start = len(cache.tokens)
        cache.tokens.extend(ids)
        cache.last_T = len(ids)
        # the KV cache (and the QSA block keys) grow with the context: the experts give way
        # long prefill chunks need ~1 GB more for activations: the experts give way meanwhile
        extra = self.PREFILL_GB * 1e9 if len(ids) > 64 else 0
        self.experts.budget = max(int(self.MIN_EXPERT_GB * 1e9), int(self.expert_target - cache.nbytes() - extra))
        # the PLE table rows come from the SSD: start reading them now, used a layer or more later
        pending = {i: L["ple"].start(cache.tokens, start) if PLE_ASYNC else None
                   for i, L in enumerate(self.layers) if L["ple"] is not None}
        x = t("model.input_embed", self.embed(ids))
        R = mx.broadcast_to(x[:, None, :], (x.shape[0], HC, self.cfg.hidden))
        for i, L in enumerate(self.layers):
            if L["ple"] is not None:
                R = t(f"ple-{i}", L["ple"](R, cache.tokens, start, cache.ple, trace, pending.pop(i)))
            h, inj = L["attn_mix"](R)
            t(f"hc_mixed-{i}", h)
            y = L["mixer"](h, cache.layers[i])
            t(f"linear_attn_out-{i}" if self.cfg.is_linear(i) else f"attn_output-{i}", y)
            R = hc_combine(R, y, inj)
            h, inj = L["ffn_mix"](R)
            y = t(f"ffn_out-{i}", L["moe"](h))
            R = t(f"l_last-{i}", hc_combine(R, y, inj))
        self.hidden = R                  # residual streams per position, for the MTP block
        if last_only:
            R = R[-1:]
        h, _ = self.head_mix(R)
        t("result_norm", h)
        out = t("result_output", self.output(h))
        _TRACE = None
        return out
