"""Long context: prefill speed per 512-token chunk as the context grows, then decode speed,
with QSA (default) or dense attention (--dense).

    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_long_bench.py [n_ctx] [--dense] [--budget=GB]
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
from tokenizers import Tokenizer

import engine.qwen4.model as qm
from engine.telemetry import PowerMonitor
from qwen4_smoke_paths import GGUF, TOK

def swap_gb():
    import subprocess
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(out.split("used = ")[1].split("M")[0]) / 1024


args = [a for a in sys.argv[1:] if not a.startswith("--")]
n_ctx = int(args[0]) if args else 8192
dense = "--dense" in sys.argv
budget = next((float(a.split("=")[1]) for a in sys.argv if a.startswith("--budget=")), None)
root = Path(__file__).resolve().parent.parent
text = "".join(p.read_text() for p in sorted((root / "engine").rglob("*.py")))
tok = Tokenizer.from_file(str(TOK))
ids = tok.encode(text).ids
assert len(ids) >= n_ctx + 64, len(ids)

m = qm.Qwen4(GGUF, expert_budget_gb=budget)
print(f"expert cache target {m.expert_target / 1e9:.1f} GB (available at load {qm.available_memory_gb():.1f} GB)")
if dense:
    for L in m.layers:
        if getattr(L["mixer"], "indexer", None) is not None:
            L["mixer"].indexer.n_top = 10 ** 9
with PowerMonitor() as mon:
    c = m.make_cache()
    t_all = time.perf_counter()
    for s in range(0, n_ctx, 512):
        t0 = time.perf_counter()
        mx.eval(m(ids[s:s + 512], c), c.state())
        dt = time.perf_counter() - t0
        if s // 512 in (0, 3, 7, 11, 15, 23, 31) or s + 512 >= n_ctx:
            print(f"  chunk at {s:6d}: {512 / dt:5.0f} tok/s | MLX active {mx.get_active_memory() / 1e9:.1f} GB, "
                  f"expert LRU {m.experts.used / 1e9:.1f} GB, swap used {swap_gb():.1f} GB")
    t_pre = time.perf_counter() - t_all
    pw = mon.window(t_all, t_all + t_pre)
    print(f"prefill {n_ctx}: {n_ctx / t_pre:.0f} tok/s, {pw.get('soc_w', 0) * t_pre / n_ctx * 1000:.0f} mJ/token, "
          f"max {pw.get('max_gpu_c', 0):.0f} °C, peak MLX memory {mx.get_peak_memory() / 1e9:.1f} GB")
    nxt = ids[n_ctx]
    for i in range(8):                       # warm the expert cache for decode
        nxt = int(mx.argmax(m([nxt], c)[-1]))
    t0 = time.perf_counter()
    n = 48
    for i in range(n):
        nxt = int(mx.argmax(m([nxt], c)[-1]))
    dt = time.perf_counter() - t0
    time.sleep(0.3)
    pw = mon.window(t0, t0 + dt)
    print(f"decode at {n_ctx}: {n / dt:.1f} tok/s, {pw.get('soc_w', 0) * dt / n:.2f} J/token, max {pw.get('max_gpu_c', 0):.0f} °C"
          f" ({'dense' if dense else 'QSA'})")
