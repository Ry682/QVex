"""MTP draft acceptance under greedy decode: at every step the MTP block predicts the
token after the one just sampled; count how often the trunk then picks that token.
The MTP block sees every prompt position first (its own KV history), as llama.cpp does.

    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_mtp_accept.py [n_tokens]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx

import engine.qwen4.model as qm
from engine.tokenizer import ChatTokenizer
from qwen4_route_trace import PROMPTS, ROOT
from qwen4_smoke_paths import GGUF

n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
tok = ChatTokenizer(ROOT / "models/qwen4-35b-a3b")
m = qm.Qwen4(GGUF)
tot_ok = tot = 0
for name, prompt in PROMPTS.items():
    ids = tok.encode(tok.render([{"role": "user", "content": prompt}], enable_thinking=False))
    c = m.make_cache()
    nxt = int(mx.argmax(m(ids, c, last_only=False)[-1]))
    H = m.hidden                                           # streams at positions 0..N-1
    draft = int(mx.argmax(m.draft(ids[1:] + [nxt], c, h=H)[-1]))   # pairs (h_p, x_p+1), p = 0..N-1
    ok, out = 0, [nxt]
    for _ in range(n):
        nxt = int(mx.argmax(m([nxt], c)[-1]))
        ok += draft == nxt
        out.append(nxt)
        draft = int(mx.argmax(m.draft([nxt], c)[-1]))
    tot_ok += ok
    tot += n
    print(f"{name:6s}: first-draft acceptance {ok / n:.0%}  | {tok.decode(out[:40])!r}", flush=True)
print(f"ALL   : {tot_ok / tot:.0%} of {tot} drafts")
