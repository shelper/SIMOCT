"""Control experiment: does a trivial Qt window also get two compositor resizes on Hyprland?"""

from __future__ import annotations

import sys
import time

from PySide6 import QtWidgets as W
from PySide6.QtCore import QEvent, QObject, QTimer

T0 = time.perf_counter()


class Spy(QObject):
    def eventFilter(self, obj, ev):  # noqa: N802
        if ev.type() == QEvent.Type.Resize:
            print(
                f"  t={time.perf_counter() - T0:6.3f} Resize {ev.oldSize().width()}x{ev.oldSize().height()} "
                f"-> {ev.size().width()}x{ev.size().height()}",
                flush=True,
            )
        elif ev.type() == QEvent.Type.Show:
            print(f"  t={time.perf_counter() - T0:6.3f} Show", flush=True)
        return False


def main() -> int:
    app = W.QApplication(sys.argv)
    win = W.QMainWindow()
    win.setCentralWidget(W.QLabel("control"))
    win.resize(1480, 920)
    spy = Spy()
    win.installEventFilter(spy)
    win.show()
    win.windowHandle().installEventFilter(spy)
    QTimer.singleShot(2500, app.quit)
    app.exec()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
