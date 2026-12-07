"""QSA consistency with a small block budget (so selection kicks in on a short prompt):
one-chunk prefill (mask path), chunked prefill, and token-by-token decode (gather path)
must agree with each other, and differ from dense attention.

    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_qsa.py [n_top_blocks]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

import engine.qwen4.model as qm
from qwen4_smoke_paths import GGUF, TOK

n_top = int(sys.argv[1]) if len(sys.argv) > 1 else 16
tok = Tokenizer.from_file(str(TOK))
text = ("Nel 1797 la Repubblica di Venezia cadde dopo più di mille anni. Napoleone entrò in città, "
        "il Bucintoro fu bruciato e i cavalli di San Marco portati a Parigi. Il trattato di Campoformio "
        "cedette poi la città all'Austria. ") * 8
ids = tok.encode(text).ids[:200]
m = qm.Qwen4(GGUF)
for L in m.layers:
    if getattr(L["mixer"], "indexer", None) is not None:
        L["mixer"].indexer.n_top = n_top


def run(chunks):
    c, out, i = m.make_cache(), [], 0
    for n in chunks:
        out.append(np.array(m(ids[i:i + n], c, last_only=False)))
        i += n
    return np.concatenate(out)


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def kl(a, b):
    pa, pb = softmax(a), softmax(b)
    return (pa * (np.log(pa + 1e-12) - np.log(pb + 1e-12))).sum(-1)


one = run([len(ids)])
chunked = run([37] * 5 + [len(ids) - 185])
steps = run([1] * len(ids))
start = n_top * 4          # first position where a token sees more blocks than the budget
for name, other in [("chunked prefill", chunked), ("token by token", steps)]:
    k = kl(one, other)[start:]
    print(f"one chunk vs {name:16s}: top-1 agreement {(one.argmax(-1) == other.argmax(-1))[start:].mean():.0%}, "
          f"KL median {np.median(k):.1e}, max {k.max():.1e}")
for L in m.layers:
    if getattr(L["mixer"], "indexer", None) is not None:
        L["mixer"].indexer.n_top = 10 ** 9
dense = run([len(ids)])
k = kl(one, dense)[start:]
print(f"QSA vs dense attention          : top-1 agreement {(one.argmax(-1) == dense.argmax(-1))[start:].mean():.0%}, "
      f"KL median {np.median(k):.1e}, max {k.max():.1e}")
k = kl(one, dense)[:start]
print(f"  (before the budget is reached : KL max {k.max():.1e}, must be ~0)")
