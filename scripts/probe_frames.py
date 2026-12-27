"""Launch octsim-gui; on Hyprland openwindow, capture rapid grim frames of the window region."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    out_dir = Path(sys.argv[1])
    n_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("f*.png"):
        old.unlink()
    sig = os.environ["HYPRLAND_INSTANCE_SIGNATURE"]
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(f"{os.environ['XDG_RUNTIME_DIR']}/hypr/{sig}/.socket2.sock")
    sock.settimeout(0.05)
    t0 = time.perf_counter()
    proc = subprocess.Popen([".venv/bin/octsim-gui"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    buf = b""
    opened = None
    while time.perf_counter() - t0 < 30 and opened is None:
        try:
            buf += sock.recv(65536)
        except TimeoutError:
            continue
        for line in buf.split(b"\n"):
            if line.startswith(b"openwindow>>") and b"octsim" in line:
                opened = time.perf_counter()
        buf = buf.split(b"\n")[-1]
    if opened is None:
        print("window never opened")
        proc.kill()
        return 1
    print(f"openwindow at t={opened - t0:.2f}s", flush=True)
    clients = json.loads(subprocess.run(["hyprctl", "clients", "-j"], capture_output=True, text=True).stdout)
    c = next(c for c in clients if c["pid"] == proc.pid or "octsim" in c["title"])
    geo = f"{c['at'][0]},{c['at'][1]} {c['size'][0]}x{c['size'][1]}"
    print("geometry", geo, flush=True)
    for i in range(n_frames):
        ts = time.perf_counter() - opened
        subprocess.run(["grim", "-s", "0.5", "-g", geo, str(out_dir / f"f{i:03d}_{int(ts * 1000):05d}ms.png")])
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
