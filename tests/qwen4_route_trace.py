"""Record the experts the router picks at every layer during greedy decode (for cache
policy simulation): writes models/qwen4-35b-a3b/route-trace.npz with one [steps, 40, 8]
array per prompt.

    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_route_trace.py [n_tokens]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

import engine.qwen4.model as qm
from engine.tokenizer import ChatTokenizer
from qwen4_smoke_paths import GGUF

ROOT = Path(__file__).resolve().parent.parent
n = int(sys.argv[1]) if len(sys.argv) > 1 and __name__ == "__main__" else 400
PROMPTS = {
    "prose": "Scrivi un racconto lungo e dettagliato su un gatto che vive a Venezia.",
    "code": "Write a Python implementation of an LRU cache with type hints, docstrings and unit tests.",
    "facts": "Spiega in dettaglio come funziona la fotosintesi, passo per passo.",
}


def main():
    tok = ChatTokenizer(ROOT / "models/qwen4-35b-a3b")
    m = qm.Qwen4(GGUF)
    log = []
    _get = qm.ExpertCache.get


    def get(self, layer, experts, prefetch=None):
        log.append((layer, list(experts)))
        return _get(self, layer, experts, prefetch)


    qm.ExpertCache.get = get
    out = {}
    for name, prompt in PROMPTS.items():
        ids = tok.encode(tok.render([{"role": "user", "content": prompt}], enable_thinking=False))
        c = m.make_cache()
        nxt = int(mx.argmax(m(ids, c)[-1]))
        log.clear()
        for _ in range(n):
            nxt = int(mx.argmax(m([nxt], c)[-1]))
        steps = np.array([e for _, e in log], np.int16).reshape(n, m.cfg.n_layer, -1)
        out[name] = steps
        print(name, steps.shape, "->", tok.decode([]) or "", flush=True)
    np.savez(ROOT / "models/qwen4-35b-a3b/route-trace.npz", **out)
    print("saved")


if __name__ == "__main__":
    main()
