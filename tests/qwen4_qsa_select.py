"""QSA block selection of one real indexer (layer 3) on random inputs vs a float64 numpy
reference written from the spec: chunk mask, token-by-token cells and the reference must
pick the same cells (up to near-ties in the scores).

    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_qsa_select.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

import engine.qwen4.model as qm
from engine.qwen4.dequant import dequantize
from qwen4_smoke_paths import GGUF

files = qm.Files(GGUF)
g, _ = qm.open_gguf(GGUF)
cfg = qm.Config.from_meta(g.meta)
ix = qm.Indexer(files, 3, cfg)
N_TOP, P = 24, cfg.kpool
ix.n_top = N_TOP
T = 300
rng = np.random.default_rng(1)
x = rng.standard_normal((T, cfg.hidden)).astype(np.float32)


def W(name):
    t = files.info(name)
    return dequantize(files.raw(name, 0, t.nbytes), t.type, t.shape).astype(np.float64)


def rms(v, w):
    return v / np.sqrt((v * v).mean(-1, keepdims=True) + cfg.eps) * w


def rope(v, pos):
    h = cfg.rope_dims // 2
    ang = pos[:, None] * cfg.rope_theta ** (-np.arange(h) * 2 / cfg.rope_dims)[None]
    a, b = v[..., :h], v[..., h:2 * h]
    c, s = np.cos(ang), np.sin(ang)
    if v.ndim == 3:
        c, s = c[:, None], s[:, None]
    return np.concatenate([a * c - b * s, b * c + a * s, v[..., 2 * h:]], -1)


p = "blk.3.indexer."
kr = x.astype(np.float64) @ W(p + "k_proj.weight").T
nb = T // P
kb = rms(kr[:nb * P].reshape(nb, P, -1).mean(1), np.array(files.array(p + "k_norm.weight")))
kb = rope(kb, np.arange(nb) * P.__float__())
q = (x.astype(np.float64) @ W(p + "q_proj.weight").T).reshape(T, cfg.idx_heads, cfg.idx_dim)
q = rope(rms(q, np.array(files.array(p + "q_norm.weight"))), np.arange(T, dtype=np.float64))
S = np.maximum(np.einsum("thd,bd->thb", q, kb), 0).sum(1) / np.sqrt(cfg.idx_dim)


def ref_cells(t):
    nv = (t + 1) // P
    order = np.argsort(-S[t, :nv], kind="stable")[:N_TOP]
    cells = {b * P + j for b in order for j in range(P)}
    return cells | set(range(nv * P, t + 1)), S[t, order[-1]] if nv > N_TOP else None


# one chunk
c1 = qm.KVCache()
c1.offset = 0
ix.update(mx.array(x), c1)
mask = np.array(ix.mask(mx.array(x), c1, 0))
# token by token
c2 = qm.KVCache()
step = []
for t in range(T):
    ix.update(mx.array(x[t:t + 1]), c2)
    c2.offset = t + 1
    if (t + 1) // P > N_TOP:
        step.append((t, set(np.array(ix.cells(mx.array(x[t:t + 1]), c2, t)).tolist())))

bad_mask = bad_step = 0
for t, cells in step:
    ref, thr = ref_cells(t)
    got_mask = set(np.nonzero(mask[t])[0].tolist())
    for got, name in ((got_mask, "mask"), (cells, "step")):
        if got != ref:
            # a swap is fine only between blocks scoring within 1e-3 of the cut
            diff = {c // P for c in got ^ ref}
            near = all(abs(S[t, b] - thr) < 1e-3 * max(1, abs(thr)) for b in diff)
            if not near:
                if name == "mask":
                    bad_mask += 1
                else:
                    bad_step += 1
print(f"{len(step)} tokens past the budget ({N_TOP} blocks): "
      f"mask path wrong on {bad_mask}, token-by-token path wrong on {bad_step}")
for t in range(min(N_TOP * P, T)):   # under the budget: plain causal
    assert set(np.nonzero(mask[t])[0].tolist()) == set(range(t + 1)), t
print("under the budget the mask is exactly causal")
