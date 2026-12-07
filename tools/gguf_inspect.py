"""Summarize a GGUF file's metadata and tensors, local or remote (HTTP Range: only the header is fetched).

    .venv/bin/python tools/gguf_inspect.py UD-Q4_K_XL            # unsloth/Qwen4-35B-A3B-GGUF, file 1 of 2
    .venv/bin/python tools/gguf_inspect.py path/to/file.gguf --tensors
"""

import argparse
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.qwen4.gguf import open_gguf, parse  # noqa: E402

REPO = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main"


def fetch_header(url: str):
    size = 8 << 20
    while True:
        req = urllib.request.Request(url, headers={"Range": f"bytes=0-{size - 1}", "User-Agent": "qvex"})
        buf = urllib.request.urlopen(req).read()
        try:
            return parse(buf), len(buf)
        except EOFError:
            if len(buf) < size:
                raise
            size *= 2


def short(v):
    if isinstance(v, list):
        return f"[{len(v)} items] {v[:4]}..." if len(v) > 8 else str(v)
    if isinstance(v, str) and len(v) > 160:
        return repr(v[:120]) + f"... ({len(v)} chars)"
    return repr(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="local .gguf path, URL, or an unsloth quant name like UD-Q4_K_XL")
    ap.add_argument("--part", type=int, default=1, help="split file number (quant names only)")
    ap.add_argument("--tensors", action="store_true", help="list every tensor")
    args = ap.parse_args()

    src = args.src
    if Path(src).exists():
        g, _ = open_gguf(src)
    else:
        if not src.startswith("http"):
            src = f"{REPO}/{src}/Qwen4-35B-A3B-{src}-{args.part:05d}-of-00002.gguf"
        g, n = fetch_header(src)
        print(f"# fetched {n / 1e6:.0f} MB of header from {src}")

    print(f"# GGUF v{g.version}, {len(g.meta)} keys, {len(g.tensors)} tensors, data at {g.data_offset}")
    for k, v in g.meta.items():
        if not k.startswith("tokenizer.ggml.") or not isinstance(v, list):
            print(f"{k} = {short(v)}")

    # bytes per type, and per role with layer numbers folded away
    by_type, by_role = Counter(), defaultdict(Counter)
    for t in g.tensors.values():
        by_type[t.type] += t.nbytes
        by_role[re.sub(r"blk\.\d+\.", "blk.N.", t.name)][f"{t.type} {list(t.shape)}"] += 1
    print("\n# bytes per type")
    for ty, b in by_type.most_common():
        print(f"  {ty:8s} {b / 1e9:8.3f} GB")
    print(f"  {'total':8s} {sum(by_type.values()) / 1e9:8.3f} GB")
    # routed experts can stay on SSD; the rest is read every token
    exps = [t for t in g.tensors.values() if "_exps." in t.name]
    rest = sum(t.nbytes for t in g.tensors.values()) - sum(t.nbytes for t in exps)
    if exps:
        n_exp = exps[0].shape[0]
        per_layer = defaultdict(int)
        for t in exps:
            per_layer[t.name.split(".")[1]] += t.nbytes // n_exp
        sizes = sorted(per_layer.values())
        print(f"\n# routed experts {sum(t.nbytes for t in exps) / 1e9:.3f} GB "
              f"(one expert {sizes[0] / 1e6:.2f}-{sizes[-1] / 1e6:.2f} MB), everything else {rest / 1e9:.3f} GB")
    print("\n# tensors by role (count x type shape)")
    for role in sorted(by_role):
        kinds = ", ".join(f"{n}x {k}" for k, n in by_role[role].items())
        print(f"  {role:48s} {kinds}")
    if args.tensors:
        for t in g.tensors.values():
            print(f"{t.name:56s} {t.type:8s} {list(t.shape)} @{t.offset} {t.nbytes}")


if __name__ == "__main__":
    main()
