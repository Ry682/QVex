"""Where a decode step's time goes: GPU work, expert loading, everything else.

    .venv/bin/python tests/qwen4_profile.py [n_tokens]
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
from tokenizers import Tokenizer

import engine.qwen4.model as qm
from qwen4_smoke_paths import GGUF, TOK

acc = {"gpu_wait": 0.0, "experts": 0.0}
_get = qm.ExpertCache.get
def get(self, layer, experts, prefetch=None):
    t0 = time.perf_counter(); r = _get(self, layer, experts, prefetch); mx.eval(r)
    acc["experts"] += time.perf_counter() - t0
    return r
qm.ExpertCache.get = get
_moe = qm.MoE.__call__
def moe(self, x):
    t0 = time.perf_counter(); mx.eval(x); acc["gpu_wait"] += time.perf_counter() - t0
    return _moe(self, x)
qm.MoE.__call__ = moe

n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
tok = Tokenizer.from_file(str(TOK))
m = qm.Qwen4(GGUF)
c = m.make_cache()
lg = m(tok.encode("Scrivi una breve storia su un gatto che vive a Venezia.").ids, c)
mx.eval(lg)
for phase in ("cold", "warm"):
    for k in acc:
        acc[k] = 0.0
    h0, m0 = m.experts.hits, m.experts.misses
    t0 = time.perf_counter()
    for _ in range(n):
        lg = m([int(mx.argmax(lg[-1]).item())], c)
        mx.eval(lg)
    ms = (time.perf_counter() - t0) / n * 1000
    h, mi = m.experts.hits - h0, m.experts.misses - m0
    g, e = acc["gpu_wait"] / n * 1000, acc["experts"] / n * 1000
    print(f"{phase}: {ms:.0f} ms/token ({1000 / ms:.1f} tok/s) | GPU wait {g:.0f} | experts {e:.0f} "
          f"({mi / n:.0f} misses/token, hit {h / (h + mi):.0%}) | rest {ms - g - e:.0f}")
