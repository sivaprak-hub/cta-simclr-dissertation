import os

from qtpy.QtWidgets import QWidget, QVBoxLayout, QPushButton, QApplication
from qtpy.QtCore import Qt, QThread, Signal

from ..backend import convert_single_vsi


def _screen_geom():
    app = QApplication.instance()
    if app is None:
        return 1920, 1080
    screen = app.primaryScreen()
    if screen is None:
        return 1920, 1080
    g = screen.availableGeometry()
    return g.width(), g.height()


class VsiConverterWorker(QThread):
    progress = Signal(int)
    status = Signal(str)
    error_signal = Signal(str)
    finished = Signal()

    def __init__(self, files):
        super().__init__()
        self.files = files

    def run(self):
        total = len(self.files)
        for i, f in enumerate(self.files):
            success, message = convert_single_vsi(f)
            if success:
                self.status.emit(f"Converted: {message}")
            else:
                self.error_signal.emit(f"Failed to convert {os.path.basename(f)}:\n{message}")
            self.progress.emit(int(((i + 1) / total) * 100))
        self.finished.emit()


class CollapsibleSection(QWidget):
    """A titled section that can be expanded or collapsed by clicking its header."""

    _ACCENT_COLORS = ['#5c7cfa', '#20c997', '#f59f00', '#74c0fc', '#e64980']
    _instance_count = 0

    def __init__(self, title, parent=None, expanded=True):
        super().__init__(parent)
        self._accent = CollapsibleSection._ACCENT_COLORS[
            CollapsibleSection._instance_count % len(CollapsibleSection._ACCENT_COLORS)
        ]
        CollapsibleSection._instance_count += 1

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 4)
        root.setSpacing(0)

        self._title = title

        self._btn = QPushButton()
        self._btn.setCheckable(True)
        self._btn.setChecked(expanded)
        self._btn.toggled.connect(self._on_toggled)

        self._body = QWidget()
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(8, 6, 8, 8)
        self._body_layout.setSpacing(5)
        self._body.setVisible(expanded)

        root.addWidget(self._btn)
        root.addWidget(self._body)
        self._refresh_label(expanded)
        self.apply_theme('dark')

    def apply_theme(self, theme: str = 'dark'):
        if theme == 'light':
            btn_bg    = 'qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #e8ecf8,stop:1 #dde3f5)'
            btn_hover = 'qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #d8e0f5,stop:1 #ccd4f0)'
            btn_chk   = 'qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #d0d8f5,stop:1 #dde3f5)'
            btn_top   = '#c0cce8'
            btn_color = '#1e2340'
            body_bg   = '#f0f4fc'
            body_bdr  = '#c8d4e8'
        else:
            btn_bg    = 'qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #252840,stop:1 #1e2130)'
            btn_hover = 'qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #2d3255,stop:1 #252840)'
            btn_chk   = 'qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #2d3255,stop:1 #1e2130)'
            btn_top   = '#2e3248'
            btn_color = '#c5cae9'
            body_bg   = '#191c2e'
            body_bdr  = '#2e3248'
        self._btn.setStyleSheet(
            f"QPushButton {{"
            f"  text-align: left; font-weight: 600; font-size: 11px; padding: 6px 8px;"
            f"  background: {btn_bg}; border: none;"
            f"  border-left: 3px solid {self._accent}; border-top: 1px solid {btn_top};"
            f"  border-radius: 0px; color: {btn_color}; letter-spacing: 0.3px;"
            f"}}"
            f"QPushButton:hover {{ background: {btn_hover}; }}"
            f"QPushButton:checked {{ background: {btn_chk}; }}"
        )
        self._body.setStyleSheet(
            f"QWidget {{ background: {body_bg};"
            f"  border-left: 1px solid {body_bdr}; border-right: 1px solid {body_bdr};"
            f"  border-bottom: 1px solid {body_bdr}; }}"
        )

    def _refresh_label(self, expanded):
        icon = "▼" if expanded else "▶"
        self._btn.setText(f"  {icon}  {self._title}")

    def _on_toggled(self, checked):
        self._body.setVisible(checked)
        self._refresh_label(checked)

    @property
    def body_layout(self):
        return self._body_layout

    def is_expanded(self):
        return self._btn.isChecked()

    def set_expanded(self, val: bool):
        self._btn.setChecked(val)


class GraphWindow(QWidget):
    """Floating graph window that hosts the matplotlib canvas independently of the bottom panel."""

    def __init__(self, results_widget, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self._rw = results_widget
        self.setWindowTitle("Calcium Transient Traces")
        self.setMinimumSize(500, 320)
        self._theme = 'dark'

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(0)

    def auto_resize(self, n_traces: int):
        w = max(620, min(1600, 480 + n_traces * 110))
        h = max(380, min(900, 360 + n_traces * 12))
        self.resize(w, h)

    def apply_theme(self, theme: str = 'dark'):
        self._theme = theme
        bg = '#f5f6fa' if theme == 'light' else '#171a2c'
        self.setStyleSheet(f"QWidget {{ background: {bg}; }}")

    def closeEvent(self, event):
        event.ignore()
        rw = self._rw
        if rw is not None and hasattr(rw, '_content_splitter'):
            rw._content_splitter.insertWidget(0, rw.canvas)
            rw.canvas.show()
            w = rw._content_splitter.width()
            if w > 20:
                rw._content_splitter.setSizes([w // 2, w // 2])
        self.hide()
