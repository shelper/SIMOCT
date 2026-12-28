"""Log Qt window lifecycle events (Show/Resize/Expose/Paint/Configure) of the real octsim GUI on Wayland."""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("QT_API", "pyside6")

from PySide6 import QtWidgets as W  # noqa: E402
from PySide6.QtCore import QEvent, QObject, Qt, QTimer  # noqa: E402

from octsim.gui.app import configure_app  # noqa: E402
from octsim.gui.main_window import MainWindow  # noqa: E402

T0 = time.perf_counter()
NAMES = {
    QEvent.Type.Show: "Show",
    QEvent.Type.Hide: "Hide",
    QEvent.Type.Resize: "Resize",
    QEvent.Type.Move: "Move",
    QEvent.Type.Expose: "Expose",
    QEvent.Type.PlatformSurface: "PlatformSurface",
    QEvent.Type.WinIdChange: "WinIdChange",
    QEvent.Type.ScreenChangeInternal: "ScreenChange",
    QEvent.Type.ShowToParent: "ShowToParent",
    QEvent.Type.UpdateRequest: "UpdateRequest",
}


class Spy(QObject):
    def __init__(self, tag: str) -> None:
        super().__init__()
        self.tag = tag
        self.n_paint = 0

    def eventFilter(self, obj, ev):  # noqa: N802
        t = ev.type()
        if t == QEvent.Type.Paint:
            self.n_paint += 1
            if self.n_paint <= 3 or self.n_paint % 20 == 0:
                print(f"  t={time.perf_counter() - T0:6.3f} [{self.tag}] Paint#{self.n_paint}", flush=True)
        elif t in NAMES:
            extra = ""
            if t == QEvent.Type.Resize:
                extra = f" {ev.oldSize().width()}x{ev.oldSize().height()} -> {ev.size().width()}x{ev.size().height()}"
            print(f"  t={time.perf_counter() - T0:6.3f} [{self.tag}] {NAMES[t]}{extra}", flush=True)
        return False


def main() -> int:
    app = W.QApplication(sys.argv)
    configure_app(app)
    print(f"platform={app.platformName()}", flush=True)
    win = MainWindow()
    print(f"t={time.perf_counter() - T0:6.3f} MainWindow constructed, calling show()", flush=True)
    spy_win = Spy("QMainWindow")
    win.installEventFilter(spy_win)
    v3d = win.quad_view.vol3d_widget
    spy_canvas = Spy("VTK-canvas")

    def watch_canvas(_index: int) -> None:
        if v3d._canvas is not None:
            print(f"t={time.perf_counter() - T0:6.3f} 3D canvas ready", flush=True)
            v3d._canvas.installEventFilter(spy_canvas)
            QTimer.singleShot(1500, app.quit)

    v3d._canvas_stack.currentChanged.connect(watch_canvas)
    win.show()
    print(f"t={time.perf_counter() - T0:6.3f} show() returned", flush=True)
    wh = win.windowHandle()
    spy_wh = Spy("QWindow")
    wh.installEventFilter(spy_wh)
    QTimer.singleShot(15000, app.quit)
    app.exec()
    if v3d._canvas is None:
        print("No 3D canvas before exit", flush=True)
        return 1
    print(f"canvas winId native={v3d._canvas.testAttribute(Qt.WidgetAttribute.WA_NativeWindow)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
