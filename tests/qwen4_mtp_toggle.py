"""MTP switched on and off in the middle of an answer (as "auto" does): greedy output must
match plain decode (up to near-ties of the 2-token path) and acceptance must stay ~76%,
which needs the MTP history caught up correctly after each off stretch.

    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_mtp_toggle.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import qwen4_backend
qwen4_backend.TURBO = "mtp"   # these tests are about MTP, not the default split turbo
from engine.sampler import Sampler, SamplingParams
from engine.tokenizer import ChatTokenizer
from qwen4_route_trace import PROMPTS, ROOT

tok = ChatTokenizer(ROOT / "models/qwen4-35b-a3b")
be = qwen4_backend.Qwen4Backend(ROOT / "models/qwen4-35b-a3b")
N = 120
for name, prompt in PROMPTS.items():
    ids = tok.encode(tok.render([{"role": "user", "content": prompt}], enable_thinking=False))
    outs = {}
    for label, sched in (("plain", lambda i: False), ("toggle", lambda i: (i // 15) % 2 == 1), ("mtp", lambda i: True)):
        c = be.make_cache(); lg = be.prefill(ids, c); spec = {}
        count = [0]
        def use():
            return sched(count[0])
        gen = be.decode(Sampler(SamplingParams(temperature=0.0), be.vocab_size), c, lg[0, -1], [], use_mtp=use, spec=spec)
        out = []
        for t in gen:
            out.append(t); count[0] += 1
            if len(out) >= N:
                break
        gen.close()
        outs[label] = out
        acc = f"{spec.get('accepted', 0)}/{spec.get('cycles', 0)}"
        same = next((i for i, (a, b) in enumerate(zip(out, outs["plain"])) if a != b), None)
        print(f"{name:6s} {label:6s}: drafts accepted {acc:8s} first difference from plain at {same}", flush=True)
