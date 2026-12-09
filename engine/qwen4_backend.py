"""Qwen4-35B-A3B (engine/qwen4, straight from GGUF) behind the few calls Engine needs.

The 9B path in engine.py stays as it is; Engine switches to this adapter when the model
path holds a GGUF (models/qwen4-35b-a3b, or the .gguf file itself). Differences from the 9B
that this hides: ids go in as a Python list, the cache is one object with its own
snapshot/restore, logits come back as [1, vocab], and there is no MTP head (plain decode).
"""

import os
from functools import lru_cache
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parent.parent
QWEN4_DIR = ROOT / "models/qwen4-35b-a3b"
EXPERT_BUDGET_GB = None   # None: sized from available memory at load (Qwen4.__init__)
# the model's recommended sampling: with thinking as in the GGUF (general.sampling.*); without
# thinking the Qwen4 model card's non-thinking setting (ds4 uses the same pair)
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}
SAMPLING_DIRECT = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
# The template writes `<think>reasoning</think>answer` with no line breaks around the tags.
THINK_CLOSE = "\n\nConsidering the limited time, I have to give the solution based on the thinking directly now.</think>"


def find_gguf(path: str | Path) -> Path | None:
    """The first (or only) GGUF file of a model: the path itself or one found below it."""
    path = Path(path)
    if path.is_file():
        return path if path.suffix == ".gguf" else None
    if not path.is_dir():
        return None
    files = sorted(path.rglob("*-00001-of-*.gguf")) or sorted(path.rglob("*.gguf"))
    return files[0] if files else None


def is_qwen4(path: str | Path) -> bool:
    return find_gguf(path) is not None


def tokenizer_dir(path: str | Path) -> Path:
    """Folder with tokenizer.json / chat_template.jinja: the model folder, or the nearest
    parent of a .gguf file that has them (tools/qwen4_setup.py writes them there)."""
    path = Path(path)
    for d in [path, *path.parents] if path.is_dir() else path.parents:
        if (d / "tokenizer.json").exists():
            return d
    raise FileNotFoundError(f"no tokenizer.json in or above {path} (run tools/qwen4_setup.py)")


@lru_cache
def context_info(path: str | Path) -> tuple[int, int]:
    """(context length, KV-cache bytes per token) from the GGUF metadata, without loading weights."""
    from .qwen4.gguf import open_gguf
    from .qwen4.model import Config
    g, mm = open_gguf(find_gguf(path))
    try:
        cfg = Config.from_meta(g.meta)
        limit = g.meta.get("qwen4exp.context_length", 262144)
    finally:
        mm.close()
    n_attn = sum(not cfg.is_linear(i) for i in range(cfg.n_layer))
    return limit, n_attn * 2 * cfg.n_kv * cfg.head_dim * 2  # K and V, float16


@lru_cache
def has_mtp(path: str | Path) -> bool:
    """Whether the GGUF carries the MTP block (blk.<n_layer>.nextn.*), without loading weights."""
    from .qwen4.gguf import open_gguf
    g, mm = open_gguf(find_gguf(path))
    try:
        return g.meta.get("qwen4exp.nextn_predict_layers", 0) > 0
    finally:
        mm.close()


# Turbo ("mtp_mode" in Engine, /turbo in the clients) is off by default (energy and
# temperature first); "auto" uses it only with thermal headroom. What turbo runs:
# - "split" (default): the split schedule (model.MoE._split), cached experts computed while
#   the misses load. Exact; measured 2026-12-07 on varied prompts: 9.3 -> 13.8 tok/s,
#   0.34 -> 0.66 J/token, GPU ~950 -> ~1500 MHz. Needs no MTP block.
# - "mtp": MTP speculative decoding, 72-76% of drafts accepted, 9.3 -> ~11 tok/s at
#   ~0.63 J/token (same run); split on top of it adds nothing (verification is 2 tokens).
DEFAULT_MTP_MODE = "off"
TURBO = os.environ.get("QWEN4_TURBO", "split")


class Qwen4Backend:
    think_close = THINK_CLOSE

    def __init__(self, path: str | Path, expert_budget_gb: float = EXPERT_BUDGET_GB):
        from .qwen4.model import Qwen4
        self.gguf = find_gguf(path)
        if self.gguf is None:
            raise FileNotFoundError(f"no .gguf file in {path}")
        self.model = Qwen4(self.gguf, expert_budget_gb=expert_budget_gb)
        self.vocab_size = self.model.cfg.vocab

    def make_cache(self):
        return self.model.make_cache()

    def warmup(self):
        cache = self.make_cache()
        self.prefill([1, 2, 3, 4], cache)
        self.prefill([5], cache)

    def prefill(self, ids: list[int], cache) -> mx.array:
        """Feed ids, evaluate the cache; returns the last token's logits as [1, 1, vocab]
        (the 9B's shape, so Engine reads both with logits[0, -1]). With an MTP block the
        prompt also runs through it (pairs (h_p, x_p+1)), so its KV history is complete."""
        m = self.model
        logits = m(list(ids), cache)
        if m.mtp is not None:
            H = m.hidden
            if cache.mtp_h is None:
                h, nxt = H[:-1], list(ids[1:])
            else:
                h, nxt = mx.concatenate([cache.mtp_h, H[:-1]]), list(ids)
            if nxt:
                m.draft(nxt, cache, h=h)
            cache.mtp_h = H[-1:]
        mx.eval(logits, cache.state())
        return logits[None]

    @staticmethod
    def snapshot(cache) -> dict:
        return cache.snapshot()  # evaluated, self-contained copy

    def restore(self, snap: dict):
        cache = self.make_cache()
        cache.restore(snap)
        return cache

    def decode(self, sampler, cache, first_logits: mx.array, forced: list[int],
               use_mtp=lambda: False, spec: dict | None = None):
        """Generator of token ids. forced tokens (appended by the caller at any time) are
        emitted next instead of sampled ones, as in speculative.decode.

        use_mtp() is the turbo switch: with TURBO "split" it turns on the split schedule.
        With TURBO "mtp" (use_mtp() true and the GGUF has the block): each step verifies the
        current token plus one greedy draft in a single 2-token forward. Every emitted token
        is still sampled from the trunk's own distribution (the draft is kept only when the
        sample equals it), so the output distribution is unchanged; a rejected draft is
        rolled back (Cache.rollback) instead of recomputed."""
        from .qwen4 import model as qm
        m = self.model
        spec = {} if spec is None else spec
        split_base = qm.SPLIT                   # QWEN4_SPLIT=1 keeps it on outside turbo too

        def turbo() -> bool:
            on = use_mtp()
            if TURBO == "split":
                qm.SPLIT = split_base or int(on)
                return False                    # no MTP steps
            return on

        def pick(logits):
            if forced:
                return forced.pop(0)
            t = sampler.pick(sampler.scores(logits))
            mx.eval(t)
            return t.item()

        tid = pick(first_logits)
        draft = None
        # With MTP off the block is not run per token (an extra layer with its own expert
        # reads and router sync): the (streams, next token) pairs it has not seen wait here
        # and are fed in one batch when MTP turns on. cache.mtp_h: trunk streams of the last
        # processed position whose pair the block has not seen yet (None: nothing pending).
        backlog_h, backlog_ids = [], []
        try:
            while True:
                sampler.observe(tid)
                yield tid
                if m.mtp is None or not turbo():
                    logits = m([tid], cache)
                    if m.mtp is not None:
                        if cache.mtp_h is not None:
                            backlog_h.append(cache.mtp_h)
                            backlog_ids.append(tid)
                        cache.mtp_h = m.hidden[-1:]
                    mx.eval(logits, cache.state())
                    tid, draft = pick(logits[0]), None
                    continue
                if draft is None:              # MTP (re)starts: catch up, then draft from the pending pair
                    hs, ids = backlog_h + [cache.mtp_h], backlog_ids + [tid]
                    backlog_h, backlog_ids = [], []
                    d = m.draft(ids, cache, h=mx.concatenate(hs))
                    draft = int(mx.argmax(d[-1]).item())
                # verify [tid, draft]: row 0 predicts the token after tid, row 1 the one after draft
                cache.keep_steps(True)
                logits = m([tid, draft], cache, last_only=False)
                cache.keep_steps(False)
                H = m.hidden
                mx.eval(logits, H)
                spec["cycles"] = spec.get("cycles", 0) + 1
                y = pick(logits[0])
                if y == draft:
                    spec["accepted"] = spec.get("accepted", 0) + 1
                    sampler.observe(y)
                    yield y
                    z = pick(logits[1])
                    d = m.draft([y, z], cache, h=H)          # pairs (h_tid, y), (h_y, z)
                    cache.mtp_h, tid = None, z
                else:
                    cache.rollback(1, m.cfg)
                    d = m.draft([y], cache, h=H[:1])          # pair (h_tid, y)
                    cache.mtp_h, tid = None, y
                draft = int(mx.argmax(d[-1]).item())
        finally:
            qm.SPLIT = split_base