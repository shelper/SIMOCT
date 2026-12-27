"""Correlate Qt resize/paint events with rapid grim captures of the real octsim window (Hyprland)."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_API", "pyside6")

from PySide6 import QtWidgets as W  # noqa: E402
from PySide6.QtCore import QEvent, QObject, QTimer  # noqa: E402

from octsim.gui.app import configure_app  # noqa: E402
from octsim.gui.main_window import MainWindow  # noqa: E402

T0 = time.perf_counter()
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
for old in OUT.glob("*.ppm"):
    old.unlink()
STOP = threading.Event()
SHOWN_AT: list[float] = []


class Spy(QObject):
    def eventFilter(self, obj, ev):  # noqa: N802
        if ev.type() == QEvent.Type.Resize and obj.__class__.__name__ in ("QWindow", "MainWindow"):
            print(
                f"EVT t={time.perf_counter() - T0:6.3f} {obj.__class__.__name__} Resize "
                f"{ev.oldSize().width()}x{ev.oldSize().height()} -> {ev.size().width()}x{ev.size().height()}",
                flush=True,
            )
        return False


def grabber() -> None:
    while not SHOWN_AT:
        time.sleep(0.001)
    i = 0
    while not STOP.is_set():
        ts = time.perf_counter() - T0
        subprocess.run(
            ["grim", "-t", "ppm", "-s", "0.5", "-g", "0,0 1260x806", str(OUT / f"g{i:03d}_{ts:07.3f}.ppm")],
            check=False,
        )
        i += 1


def main() -> int:
    app = W.QApplication(sys.argv)
    configure_app(app)
    win = MainWindow()
    spy = Spy()
    win.installEventFilter(spy)
    threading.Thread(target=grabber, daemon=True).start()
    win.show()
    win.windowHandle().installEventFilter(spy)
    SHOWN_AT.append(time.perf_counter() - T0)
    print(f"EVT t={SHOWN_AT[0]:6.3f} show() returned", flush=True)
    QTimer.singleShot(3000, lambda: (STOP.set(), app.quit()))
    app.exec()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
