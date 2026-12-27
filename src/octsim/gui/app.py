"""Application setup and launcher for the octsim PySide6 + pyqtgraph + PyVista GUI."""

from __future__ import annotations

import os
import sys

# Ensure qtpy/pyvistaqt bind to PySide6 before any Qt or VTK imports
os.environ.setdefault("QT_API", "pyside6")

import pyqtgraph as pg
from PySide6 import QtWidgets as W
from PySide6.QtGui import QColor, QPalette, QSurfaceFormat

from octsim.gui.main_window import MainWindow


def configure_app(app: W.QApplication) -> None:
    app.setApplicationName("octsim")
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
    if owns_app and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
        fmt = QSurfaceFormat()
        fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
        fmt.setVersion(3, 2)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setDepthBufferSize(24)
        fmt.setSwapBehavior(QSurfaceFormat.SwapBehavior.DoubleBuffer)
        QSurfaceFormat.setDefaultFormat(fmt)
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
