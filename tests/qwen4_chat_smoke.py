"""Qwen4-35B-A3B through the Engine: streaming, prompt cache, thinking on/off, stats.

    .venv/bin/python tools/gpu_lock.py .venv/bin/python tests/qwen4_chat_smoke.py

T1/T2: thinking off, T2 must restore T1's snapshot (cached_tokens > 0).
T4: MTP on (draft + verify), continuing T3's thread: drafts must be used.
T3: thinking on with a small budget. The template's system line says "Reasoning effort is
set to off/high", so switching thinking on changes the first tokens: T3 starts fresh.
"""
import sys, threading
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine import qwen4_backend
from engine.engine import Engine
from engine.qwen4_backend import QWEN4_DIR

eng = Engine(QWEN4_DIR)
tel = eng.telemetry()
assert eng.qwen4 and eng.mtp_mode == "off" and tel["mtp_available"] and tel["mtp_supported"]
print("model:", eng.model_name, "| memory", round(eng.telemetry()["memory_gb"], 2), "GB")


def ask(messages, thinking, budget=None, max_tokens=120):
    done = threading.Event(); out = {"content": "", "reasoning": ""}
    def emit(ev):
        if ev["type"] in ("content", "reasoning"):
            out[ev["type"]] += ev["text"]
        elif ev["type"] == "done":
            out["stats"] = ev["stats"]; out["finish"] = ev["finish_reason"]; done.set()
        elif ev["type"] == "error":
            print("ERROR", ev); out["finish"] = "error"; out["stats"] = {}; done.set()
    params = replace(eng.default_params(thinking), max_tokens=max_tokens, seed=0)
    eng.submit(messages, params, thinking, emit, budget)
    done.wait()
    return out


def show(name, r):
    s = {k: round(v, 3) if isinstance(v, float) else v for k, v in r["stats"].items()}
    if r["reasoning"]:
        print(f"{name} reasoning ({len(r['reasoning'])} chars):", r["reasoning"].strip()[:300].replace("\n", " "))
    print(f"{name} content:", r["content"].strip()[:400])
    print("   ", r["finish"], s)


msgs = [{"role": "user", "content": "Ciao! In una frase: cos'è la memoria unificata?"}]
r = ask(msgs, False)
show("T1", r)
assert r["finish"] in ("stop", "length") and r["content"].strip() and not r["reasoning"]

msgs += [{"role": "assistant", "content": r["content"]}, {"role": "user", "content": "E perché aiuta i modelli linguistici? Una frase."}]
r = ask(msgs, False)
show("T2", r)
assert r["stats"]["cached_tokens"] > 0, "T2 did not reuse the T1 snapshot"

msgs += [{"role": "assistant", "content": r["content"]}, {"role": "user", "content": "Quanto fa 17 * 23? Rispondi col numero."}]
r = ask(msgs, True, budget=48, max_tokens=200)
show("T3", r)
assert r["reasoning"] and r["stats"]["reasoning_tokens"] > 0

eng.set_mtp_mode("on")
msgs += [{"role": "assistant", "content": r["content"]}, {"role": "user", "content": "Elenca i giorni della settimana."}]
r = ask(msgs, True, budget=48, max_tokens=150)
show("T4", r)
s4 = r["stats"]
assert r["content"].strip(), s4
if qwen4_backend.TURBO == "mtp":
    assert s4["mtp_cycles"] > 0 and s4["mtp_accepted"] > 0, s4
    print(f"    MTP: {s4['mtp_accepted']}/{s4['mtp_cycles']} drafts accepted")
else:                                   # split turbo: no MTP steps
    assert s4["mtp_cycles"] == 0, s4
    print(f"    turbo (split): {s4['decode_tps']} tok/s")
eng.set_mtp_mode("off")
print("OK")
