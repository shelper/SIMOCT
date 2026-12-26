"""Application setup and launcher for the SIMOCT PySide6 + pyqtgraph + PyVista GUI."""

from __future__ import annotations

import os
import sys

# Ensure qtpy/pyvistaqt bind to PySide6 before any Qt or VTK imports
os.environ.setdefault("QT_API", "pyside6")

# On Linux Wayland sessions, run Qt via XWayland so VTK's QVTKRenderWindowInteractor renders reliably
if (
    sys.platform == "linux"
    and os.environ.get("WAYLAND_DISPLAY")
    and os.environ.get("DISPLAY")
    and "QT_QPA_PLATFORM" not in os.environ
):
    os.environ["QT_QPA_PLATFORM"] = "xcb"

import pyqtgraph as pg
from PySide6 import QtWidgets as W
from PySide6.QtGui import QColor, QPalette

from octsim.gui.main_window import MainWindow


def configure_app(app: W.QApplication) -> None:
    app.setApplicationName("SIMOCT")
    app.setStyle("Fusion")
    palette = QPalette()
    colors = {
        "Window": "#17212e",
        "WindowText": "#dee7f1",
        "Base": "#0e1723",
        "AlternateBase": "#14202f",
        "Button": "#233246",
        "ButtonText": "#e2eaf5",
        "Text": "#e2eaf5",
        "Highlight": "#237a76",
        "HighlightedText": "#ffffff",
        "ToolTipBase": "#243345",
        "ToolTipText": "#ebf4fe",
        "Link": "#56d9c3",
        "PlaceholderText": "#8e9eb2",
    }
    for role, hx in colors.items():
        palette.setColor(getattr(QPalette.ColorRole, role), QColor(hx))
    for role in ("ButtonText", "Text", "WindowText"):
        palette.setColor(QPalette.ColorGroup.Disabled, getattr(QPalette.ColorRole, role), QColor("#6e7e92"))
    app.setPalette(palette)
    pg.setConfigOptions(
        background="#0e1723",
        foreground="#b6c6d9",
        antialias=True,
        imageAxisOrder="row-major",
    )


def main() -> int:
    app = W.QApplication.instance()
    owns_app = app is None
    if app is None:
        app = W.QApplication(sys.argv)
    configure_app(app)
    win = MainWindow()
    win.show()
    if owns_app:
        return app.exec()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
