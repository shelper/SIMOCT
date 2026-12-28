"""Per-signal display limits for image and volume rendering."""
from PySide6 import QtWidgets as W


class LimitBox(W.QDoubleSpinBox):
    def __init__(self, value, minimum=-1e12):
        super().__init__()
        self.setDecimals(10)
        self.setRange(minimum, 1e12)
        self.setValue(value)
        self.setStepType(W.QAbstractSpinBox.AdaptiveDecimalStepType)
        self.setMinimumWidth(145)

    def textFromValue(self, value):
        return self.locale().toString(value, "f", 10).rstrip("0").rstrip(self.locale().decimalPoint())



class DisplayRanges(W.QDialog):
    def __init__(self, parent, signals, overrides):
        super().__init__(parent)
        self.setWindowTitle("Display ranges")
        layout = W.QGridLayout(self)
        layout.addWidget(W.QLabel("B-scan, C-scan and 3D share these limits. Signed signals stay centered on zero."), 0, 0, 1, 4)
        for column, text in enumerate(("Signal", "Auto", "Minimum", "Maximum")):
            layout.addWidget(W.QLabel(text), 1, column)
        self.controls = {}
        for row, (key, label, default, signed) in enumerate(signals, start=2):
            auto = W.QCheckBox()
            low, high = overrides.get(key, default)
            lo = LimitBox(low)
            hi = LimitBox(high, 1e-10 if signed else -1e12)
            if signed:
                lo.setReadOnly(True)
                hi.valueChanged.connect(lambda value, other=lo: other.setValue(-value))
            auto.toggled.connect(lo.setDisabled)
            auto.toggled.connect(hi.setDisabled)
            auto.setChecked(key not in overrides)
            self.controls[key] = (auto, lo, hi)
            for column, widget in enumerate((W.QLabel(label), auto, lo, hi)):
                layout.addWidget(widget, row, column)
        self.error = W.QLabel()
        self.error.setStyleSheet("color:#ff8585")
        layout.addWidget(self.error, layout.rowCount(), 0, 1, 4)
        buttons = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons, layout.rowCount(), 0, 1, 4)

    def accept(self):
        self.values = {}
        for key, (auto, lo, hi) in self.controls.items():
            if not auto.isChecked():
                if lo.value() >= hi.value():
                    self.error.setText("The minimum must be less than the maximum.")
                    hi.setFocus()
                    return
                self.values[key] = (lo.value(), hi.value())
        super().accept()
