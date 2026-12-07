"""Decode-path quality of expert-dropping policies, teacher forced on a real text:
KL vs the full top-8 decode, top-1 agreement, expert reads per token (fixed 4 GB cache).

    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_skip_kl.py [tokens]
policies: top-k (always drop the lowest), skip-miss<w (drop an expert only when it is not
cached and its renormalized weight is below w; the rest are renormalized).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

import engine.qwen4.model as qm
from qwen4_smoke_paths import GGUF, TOK

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
root = Path(__file__).resolve().parent.parent
text = (root / "reports/qwen4-architettura.md").read_text()[3000:12000]
ids = Tokenizer.from_file(str(TOK)).encode(text).ids[:64 + N]
m = qm.Qwen4(GGUF, expert_budget_gb=4.0, mtp=False)
POLICY = [("full", None)]
orig = qm.MoE.__call__


def patched(self, x):
    kind, arg = POLICY[0]
    if kind == "full" or x.shape[0] != 1:
        return orig(self, x)
    r = self._route_c(x)
    mx.eval(r)
    ids_ = np.array(r[0])[0].tolist()
    w = np.array(r[1])[0]
    keep = list(range(len(ids_)))
    if kind == "topk":
        keep = sorted(keep, key=lambda k: -w[k])[:arg]
    elif kind == "skip":
        keep = [k for k in keep if (self.i, ids_[k]) in self.experts.lru or w[k] >= arg]
    sel = [ids_[k] for k in keep]
    ww = w[keep] / w[keep].sum()
    mats = self.experts.get(self.i, sel)
    W = [mm[j] for j in range(3) for mm in mats]
    return self._head_c(x, mx.array(ww), *W)


qm.MoE.__call__ = patched
ref = None
for policy in [("full", None), ("topk", 7), ("topk", 6), ("skip", 0.03), ("skip", 0.06), ("skip", 0.10)]:
    POLICY[0] = policy
    m.experts.lru.clear(); m.experts.used = 0
    c = m.make_cache()
    mx.eval(m(ids[:64], c), c.state())
    m0 = m.experts.misses
    lps = []
    for t in ids[64:64 + N]:
        lg = m([t], c)[0]
        lps.append(np.array(lg - mx.logsumexp(lg)))
    lp = np.stack(lps)
    misses = (m.experts.misses - m0) / N
    if ref is None:
        ref = lp
        print(f"{'full top-8':16s}: reference, {misses:.0f} expert reads/token", flush=True)
        continue
    p = np.exp(ref)
    kl = (p * (ref - lp)).sum(-1)
    agree = (lp.argmax(-1) == ref.argmax(-1)).mean()
    print(f"{policy[0]}-{policy[1]!s:12s}: KL {kl.mean():.4f} (p99 {np.percentile(kl, 99):.2f}), top-1 {agree:.1%}, "
          f"{misses:.0f} expert reads/token", flush=True)
