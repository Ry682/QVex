"""QSA against llama.cpp on a 2998-token prompt (the last token keeps 512 of 749 blocks).

    llama-eval-callback -m <gguf> -ngl 0 -f parity/qsa-prompt.txt -n 1 -t 8 -c 4096 -b 4096 -ub 512 > parity/qsa-callback.txt
    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_qsa_parity.py

Compares the last ubatch's tensors (shown values) for: ours with QSA, ours with dense attention.
"""
import ast
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

import engine.qwen4.model as qm
from qwen4_parity import HEAD, NUM, preview
from qwen4_smoke_paths import GGUF

PAR = Path(__file__).resolve().parent.parent / "models/qwen4-35b-a3b/parity"
ids = ast.literal_eval((PAR / "qsa-prompt-ids.txt").read_text())
NAMES = [f"attn_output-{i}" for i in (3, 19, 35, 39)] + [f"indexer_score-{i}" for i in (3, 39)] + ["result_output"]


def parse_last(path, names):
    """Last occurrence of each tensor (the last ubatch)."""
    out, cur = {}, None
    for line in open(path, errors="replace"):
        m = HEAD.match(line)
        if m:
            name = m.group(1)
            cur = None
            if name in names:
                cur = out[name] = {"dims": [int(d) for d in m.group(2).split(",")], "vals": []}
            continue
        if cur is None:
            continue
        s = line.strip()
        if s.startswith("sum ="):
            cur["sum"] = float(s.split("=")[1])
            cur = None
        elif s.startswith("["):
            cur["vals"] += [float(x) for x in NUM.findall(s)]
    return out



def main():
    global m, last
    ref = parse_last(PAR / "qsa-callback.txt", set(NAMES))
    qm.EMULATE_LLAMA_CPU = True
    m = qm.Qwen4(GGUF)
    last = len(ids) - (len(ids) - 1) // 512 * 512


    def run(dense):
        for L in m.layers:
            if getattr(L["mixer"], "indexer", None) is not None:
                L["mixer"].indexer.n_top = 10 ** 9 if dense else 512
        c, scores = m.make_cache(), {}
        for s in range(0, len(ids) - last, 512):
            mx.eval(m(ids[s:s + 512], c), c.state())
        # capture the indexer scores of the last chunk
        orig = qm.Indexer.scores

        def cap(self, x, cache, start):
            r = orig(self, x, cache, start)
            scores[self] = r
            return r
        qm.Indexer.scores = cap
        tr = {}
        lg = m(ids[-last:], c, trace=tr)
        mx.eval(lg, list(tr.values()))
        qm.Indexer.scores = orig
        tr["result_output"] = lg
        for i in (3, 39):
            ix = m.layers[i]["mixer"].indexer
            if ix in scores:
                s = np.array(scores[ix])
                nv = (len(ids) - last + np.arange(last) + 1) // 4
                s = np.where(np.arange(s.shape[1])[None] < nv[:, None], s, -np.inf)
                pad = np.full((s.shape[0], 768 - s.shape[1]), -np.inf)
                tr[f"indexer_score-{i}"] = np.concatenate([s, pad], 1)
        return {k: np.array(v, dtype=np.float32) for k, v in tr.items()}


    res = {"qsa": run(False), "dense": run(True)}
    print(f"{'tensor':20s} {'ref sum':>12s} | {'QSA: rel err shown':>18s} {'sum':>12s} | {'dense: rel err':>14s} {'sum':>12s}")
    for name in NAMES:
        if name not in ref:
            continue
        r = ref[name]
        rv = np.array(r["vals"])
        row = f"{name:20s} {r.get('sum', float('nan')):12.3f} |"
        for k in ("qsa", "dense"):
            if name not in res[k]:
                row += f" {'-':>18s} {'-':>12s} |"
                continue
            a = res[k][name]
            n_ref = int(np.prod(r["dims"]))
            if a.size != n_ref:
                a = a.reshape(-1, n_ref)[-1]
            p = preview(a.reshape(-1), r["dims"])
            fin = np.isfinite(rv) & np.isfinite(p)
            err = np.abs(p - rv)[fin].max() / (np.abs(rv[fin]).max() + 1e-9)
            same_inf = (np.isfinite(rv) == np.isfinite(p)).all()
            s = float(a[np.isfinite(a)].astype(np.float64).sum())
            row += f" {err:15.2e}{'' if same_inf else ' !inf'} {s:12.3f} |"
        print(row)
    for k in ("qsa", "dense"):
        print(k, "top-5 ids", np.argsort(-res[k]["result_output"].reshape(-1))[:5])


if __name__ == "__main__":
    main()
