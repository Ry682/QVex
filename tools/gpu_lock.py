"""Run a command while holding an exclusive machine-wide lock on the GPU/RAM.

    .venv/bin/python tools/gpu_lock.py <command> [args...]

Two Qwen4 processes (~8.5 GB each) don't fit in 16 GB together: they swap and skew
every benchmark. Wrap any command that loads a model in this, and it waits its turn.
"""
import fcntl
import subprocess
import sys
import time
from pathlib import Path

LOCK = Path(__file__).resolve().parent.parent / "models" / ".gpu.lock"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    LOCK.parent.mkdir(exist_ok=True)
    with open(LOCK, "w") as f:
        t0 = time.time()
        fcntl.flock(f, fcntl.LOCK_EX)
        waited = time.time() - t0
        if waited > 1:
            print(f"[gpu_lock] waited {waited:.0f} s", file=sys.stderr, flush=True)
        sys.exit(subprocess.call(sys.argv[1:]))


if __name__ == "__main__":
    main()
