"""Launch octsim-gui and log every top-level window the compositor sees (Hyprland diagnostic)."""

from __future__ import annotations

import json
import subprocess
import sys
import time


def clients() -> dict[str, dict]:
    out = subprocess.run(["hyprctl", "clients", "-j"], capture_output=True, text=True).stdout
    try:
        return {c["address"]: c for c in json.loads(out)}
    except json.JSONDecodeError:
        return {}


def main() -> int:
    duration = float(sys.argv[1]) if len(sys.argv) > 1 else 14.0
    before = set(clients())
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [".venv/bin/octsim-gui"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    seen: dict[str, tuple] = {}
    while time.perf_counter() - t0 < duration:
        for addr, c in clients().items():
            if addr in before:
                continue
            state = (c["mapped"], c["title"], c["class"], tuple(c["size"]), c["xwayland"], c["pid"])
            if seen.get(addr) != state:
                seen[addr] = state
                print(
                    f"t={time.perf_counter() - t0:5.2f}s addr={addr} mapped={c['mapped']} "
                    f"xwayland={c['xwayland']} class={c['class']!r} title={c['title']!r} "
                    f"size={c['size']} pid={c['pid']}",
                    flush=True,
                )
        gone = [a for a in seen if a not in clients()]
        for a in gone:
            print(f"t={time.perf_counter() - t0:5.2f}s addr={a} CLOSED", flush=True)
            seen.pop(a)
        time.sleep(0.02)
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    print(f"distinct top-level windows observed: {len(seen)} still open", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
