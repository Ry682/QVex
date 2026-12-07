"""Model and tokenizer paths shared by the qwen4 test scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GGUF = ROOT / "models/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
TOK = Path.home() / ".lmstudio/models/lmstudio-community/Qwen3.5-9B-MLX-4bit/tokenizer.json"
