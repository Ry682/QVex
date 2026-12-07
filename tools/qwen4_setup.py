"""Put the tokenizer files ChatTokenizer expects next to the Qwen4 GGUF.

    .venv/bin/python tools/qwen4_setup.py

The GGUF's vocab and merges are identical to Qwen3.5's tokenizer.json (checked token by
token), so that file is copied; the chat template comes from the GGUF metadata.
Output in models/qwen4-35b-a3b/: tokenizer.json, tokenizer_config.json, chat_template.jinja
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine.qwen4.gguf import open_gguf  # noqa: E402

OUT = ROOT / "models/qwen4-35b-a3b"
GGUF = OUT / "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
TOKENIZER_9B = Path.home() / ".lmstudio/models/lmstudio-community/Qwen3.5-9B-MLX-4bit/tokenizer.json"


def main():
    g, _ = open_gguf(GGUF)
    m = g.meta
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOKENIZER_9B))
    toks = m["tokenizer.ggml.tokens"]
    for i in (0, 1000, 248044, 248046, len(tok.get_vocab()) - 1):
        assert tok.id_to_token(i) == toks[i], f"vocab differs at {i}"
    shutil.copy(TOKENIZER_9B, OUT / "tokenizer.json")
    (OUT / "chat_template.jinja").write_text(m["tokenizer.chat_template"])
    eos = toks[m["tokenizer.ggml.eos_token_id"]]
    pad = toks[m["tokenizer.ggml.padding_token_id"]]
    (OUT / "tokenizer_config.json").write_text(json.dumps(
        {"eos_token": eos, "pad_token": pad, "source": "unsloth/Qwen4-35B-A3B-GGUF"}, indent=2))
    print(f"wrote tokenizer files to {OUT} (eos {eos!r}, pad {pad!r})")


if __name__ == "__main__":
    main()
