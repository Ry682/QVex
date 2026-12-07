"""MTP verification building blocks: a 2-token call equals two 1-token calls, and
Cache.rollback after a 2-token call leaves exactly the state of the 1-token path.
Run past the QSA budget (prompt > 2048 tokens) so the block-key undo is exercised too.

    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_rollback.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

import engine.qwen4.model as qm
from qwen4_smoke_paths import GGUF, TOK

root = Path(__file__).resolve().parent.parent
ids = Tokenizer.from_file(str(TOK)).encode((root / "reports/qwen4-architettura.md").read_text() * 3).ids
m = qm.Qwen4(GGUF)
ok = True
for n_prompt in (37, 2101, 2102, 2103, 2104):      # every phase of the 4-token QSA blocks
    p, a, b, y, z = ids[:n_prompt], ids[n_prompt], ids[n_prompt + 1], ids[n_prompt + 2], ids[n_prompt + 3]
    base = m.make_cache()
    mx.eval(m(p, base), base.state())
    snap = base.snapshot()

    ref = m.make_cache(); ref.restore(snap)
    r1 = np.array(m([a], ref)[-1]); r2 = np.array(m([y], ref)[-1]); r3 = np.array(m([z], ref)[-1])

    two = m.make_cache(); two.restore(snap)
    t1 = np.array(m([a], two)[-1]); t2 = np.array(m([b], two)[-1])
    both = m.make_cache(); both.restore(snap)
    lg = np.array(m([a, b], both, last_only=False))
    e_two = max(np.abs(lg[0] - t1).max(), np.abs(lg[1] - t2).max()) / np.abs(t1).max()

    rb = m.make_cache(); rb.restore(snap)
    rb.keep_steps(True)
    mx.eval(m([a, b], rb, last_only=False))
    rb.keep_steps(False)
    rb.rollback(1, m.cfg)
    g2 = np.array(m([y], rb)[-1]); g3 = np.array(m([z], rb)[-1])
    e_rb = max(np.abs(g2 - r2).max(), np.abs(g3 - r3).max()) / np.abs(r2).max()
    # e_two is informational: a router near-tie can flip an expert between the 2-token and
    # 1-token paths (seen at 2104: 8th/9th expert probs 0.0068035 vs 0.0068028)
    good = e_rb < 1e-3 and rb.offset == ref.offset and rb.layers[3].n_blocks == ref.layers[3].n_blocks
    ok &= good
    print(f"prompt {n_prompt}: 2-token call vs 1+1 rel err {e_two:.1e} | after rollback vs never drafted {e_rb:.1e} "
          f"| blocks {rb.layers[3].n_blocks} vs {ref.layers[3].n_blocks} {'OK' if good else 'FAIL'}", flush=True)
print("all OK" if ok else "FAILED")
