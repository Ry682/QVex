"""MTP draft restricted to the first N vocabulary rows (ds4's DS4_QWEN4_MTP_DRAFT_ROWS):
how much first-draft acceptance it loses. One run: the full draft logits are computed once
and the restricted draft is their argmax over the first N rows, which is exactly what a
head with only those rows would pick. Verification stays exact either way (a draft is
only a proposal), so acceptance is the only thing at stake.

    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_draft_rows.py [n_tokens]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx

import engine.qwen4.model as qm
from engine.tokenizer import ChatTokenizer
from qwen4_route_trace import PROMPTS, ROOT
from qwen4_smoke_paths import GGUF

ROWS = [None, 131072, 98304, 65536, 32768]
n = int(sys.argv[1]) if len(sys.argv) > 1 else 120
tok = ChatTokenizer(ROOT / "models/qwen4-35b-a3b")
m = qm.Qwen4(GGUF)


def picks(logits):
    return [int(mx.argmax(logits if r is None else logits[:r])) for r in ROWS]


tot = {r: 0 for r in ROWS}
high = 0
for name, prompt in PROMPTS.items():
    ids = tok.encode(tok.render([{"role": "user", "content": prompt}], enable_thinking=False))
    c = m.make_cache()
    nxt = int(mx.argmax(m(ids, c, last_only=False)[-1]))
    d = picks(m.draft(ids[1:] + [nxt], c, h=m.hidden)[-1])
    ok = {r: 0 for r in ROWS}
    out = [nxt]
    for _ in range(n):
        nxt = int(mx.argmax(m([nxt], c)[-1]))
        out.append(nxt)
        high += nxt >= 65536
        for r, x in zip(ROWS, d):
            ok[r] += x == nxt
        d = picks(m.draft([nxt], c)[-1])
    for r in ROWS:
        tot[r] += ok[r]
    print(f"{name:6s}: " + "  ".join(f"{r or 'full'}: {ok[r] / n:.0%}" for r in ROWS), flush=True)
N = n * len(PROMPTS)
print("ALL   : " + "  ".join(f"{r or 'full'}: {tot[r] / N:.1%}" for r in ROWS))
print(f"generated tokens with id >= 65536: {high}/{N}")
