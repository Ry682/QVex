"""Quality of an engine variant vs the reference: KL divergence of the next-token
distributions and top-1 agreement over a real text (teacher forced), plus GPU ms/token.

    QWEN4_DENSE_BITS=6 .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_kl.py ref.npz [save]
Run once with save to write the reference (unchanged engine), then per variant.
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

import engine.qwen4.model as qm
from qwen4_smoke_paths import GGUF, TOK

ref_path, save = sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == "save"
root = Path(__file__).resolve().parent.parent
text = (root / "reports/qwen4-architettura.md").read_text()
it_text = "La memoria unificata permette a CPU e GPU di condividere la stessa RAM. " * 3
ids = Tokenizer.from_file(str(TOK)).encode(text[:6000] + "\n\n" + it_text).ids[:1024]
m = qm.Qwen4(GGUF, mtp=False)
c = m.make_cache()
logp = []
for i in range(0, len(ids), 256):
    lg = m(ids[i:i + 256], c, last_only=False)
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    # keep the top 64 of each row (the KL is dominated by them) to save space
    logp.append(np.array(lp))
lp = np.concatenate(logp)
top = np.argsort(-lp, axis=-1)[:, :64]
if save:
    np.savez(ref_path, top=top, lp=np.take_along_axis(lp, top, -1), full_argmax=lp.argmax(-1))
    print("reference saved")
else:
    r = np.load(ref_path)
    p_ref = np.exp(r["lp"])                                    # reference probs on its top 64
    lq = np.take_along_axis(lp, r["top"], -1)
    kl = (p_ref * (r["lp"] - lq)).sum(-1)                     # KL(ref || variant), top-64 mass
    agree = (lp.argmax(-1) == r["full_argmax"]).mean()
    print(f"KL mean {kl.mean():.4f}, p99 {np.percentile(kl, 99):.3f}, top-1 agreement {agree:.1%}")
# GPU time per decode token (everything cached, as in the normal path)
for _ in range(3):
    mx.eval(m([1234], c), c.state())
snap = c.snapshot(); ts = []
for _ in range(20):
    cc = m.make_cache(); cc.restore(snap)
    t0 = time.perf_counter(); mx.eval(m([1234], cc), cc.state()); ts.append(time.perf_counter() - t0)
print(f"decode step {np.median(ts) * 1e3:.1f} ms (all experts cached), resident {mx.get_active_memory() / 1e9 - m.experts.used / 1e9:.2f} GB")
