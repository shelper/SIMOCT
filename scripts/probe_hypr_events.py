"""Launch octsim-gui and log Hyprland IPC window events (socket2) with timestamps."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time

WATCH = ("openwindow", "closewindow", "movewindow", "windowtitle", "fullscreen", "changefloatingmode",
         "activewindow", "urgent", "pin", "togglegroup", "windowtitlev2", "activewindowv2")


def main() -> int:
    duration = float(sys.argv[1]) if len(sys.argv) > 1 else 14.0
    sig = os.environ["HYPRLAND_INSTANCE_SIGNATURE"]
    path = f"{os.environ['XDG_RUNTIME_DIR']}/hypr/{sig}/.socket2.sock"
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(path)
    sock.settimeout(0.05)
    t0 = time.perf_counter()
    proc = subprocess.Popen([".venv/bin/octsim-gui"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    buf = b""
    while time.perf_counter() - t0 < duration:
        try:
            data = sock.recv(65536)
        except TimeoutError:
            continue
        if not data:
            break
        buf += data
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            txt = line.decode("utf-8", "replace")
            name = txt.split(">>", 1)[0]
            if name in WATCH and ("python" in txt.lower() or "octsim" in txt.lower() or name in ("closewindow", "movewindow", "fullscreen")):
                print(f"t={time.perf_counter() - t0:5.2f}s {txt}", flush=True)
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
