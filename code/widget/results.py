import os
import numpy as np

import matplotlib
matplotlib.use('qtagg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.signal import find_peaks as _scipy_find_peaks

from qtpy.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
                             QFileDialog, QSpinBox, QSplitter, QSizePolicy,
                             QTableWidget, QTableWidgetItem, QHeaderView)
from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QColor

from .styles import _PANEL_STYLE, _PANEL_STYLE_DARK, _PANEL_STYLE_LIGHT
from .components import GraphWindow
from ..backend import extract_beat_averaged_features


class ResultsWidget(QWidget):
    def __init__(self, viewer, controls, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.controls = controls
        self.results = None
        self.bin_size = 1
        self.selected_coords = []

        self.setMinimumHeight(180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(_PANEL_STYLE)
        self._theme = 'dark'

        import matplotlib.pyplot as plt
        cmap = plt.get_cmap('tab20')
        self.colors = [matplotlib.colors.to_hex(cmap(i)) for i in np.linspace(0, 1, 50)]

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(6)
        lbl_max = QLabel("Max Points:")
        lbl_max.setStyleSheet("font-size: 11px; color: #8890b0;")
        ctrl.addWidget(lbl_max)
        self.spin_max = QSpinBox()
        self.spin_max.setRange(1, 50)
        self.spin_max.setValue(6)
        self.btn_random = QPushButton("Random Sample")
        self.btn_random.setStyleSheet(
            "QPushButton { background: #252840; border: 1px solid #3a3e58; color: #c8d0ec;"
            "  border-radius: 4px; padding: 4px 10px; font-size: 11px; }"
            "QPushButton:hover { background: #2d3255; border-color: #5c7cfa; color: #e8ecff; }"
        )
        self.btn_random.clicked.connect(self.random_sample)
        self.btn_clear = QPushButton("Clear")
        self.btn_clear.setStyleSheet(
            "QPushButton { background: #2d1a1a; border: 1px solid #5c2020; color: #e57373;"
            "  border-radius: 4px; padding: 4px 10px; font-size: 11px; }"
            "QPushButton:hover { background: #3d2020; border-color: #8c3030; color: #ff8a80; }"
        )
        self.btn_clear.clicked.connect(self.clear_all)
        self.btn_save = QPushButton("Save Graph")
        self.btn_save.setStyleSheet(
            "QPushButton {"
            "  background: qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            "    stop:0 #4a72e0, stop:1 #3558b8);"
            "  color: white; font-weight: bold; font-size: 11px;"
            "  border: 1px solid #3050a0; border-radius: 4px; padding: 4px 12px;"
            "}"
            "QPushButton:hover { background: qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            "  stop:0 #5a84f4, stop:1 #4468cc); }"
        )
        self.btn_save.clicked.connect(self.save_graph)
        ctrl.addWidget(self.spin_max)
        ctrl.addWidget(self.btn_random)
        ctrl.addWidget(self.btn_clear)
        ctrl.addStretch()
        ctrl.addWidget(self.btn_save)
        layout.addLayout(ctrl)

        self.canvas = FigureCanvas(Figure())
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.canvas.figure.set_tight_layout(True)
        self.canvas.figure.patch.set_facecolor('#ffffff')
        self.ax = self.canvas.figure.add_subplot(111)
        self.ax.set_facecolor('#ffffff')
        self.ax.tick_params(colors='#444444', labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_edgecolor('#bbbbbb')
        self.ax.set_xlabel("Time (s)", fontweight='bold', color='#444444')
        self.ax.set_ylabel("Amplitude (a.u.)", fontweight='bold', color='#444444')

        self._trace_lines = []
        self._selected_trace = None
        self._picked_this_click = False
        self._syncing = False
        self.canvas.mpl_connect('pick_event',         self._on_graph_pick)
        self.canvas.mpl_connect('button_press_event', self._on_canvas_click)

        self._graph_window = GraphWindow(self)
        self._graph_window.hide()

        self.table = QTableWidget()
        cols = [
            "Cell",
            "BPM", "Amp", "F0",
            "T_ON_ms", "T10_ON", "T50_ON", "T90_ON",
            "T_OFF_ms", "T10_OFF", "T50_OFF", "T90_OFF",
            "CD",
        ]
        col_tips = [
            "Cell identifier",
            "Beats Per Minute",
            "Amplitude — peak ΔF/F above baseline",
            "Baseline fluorescence (F₀)",
            "Rise time: 10% → 90% of peak (ms)",
            "Time from 10% of rise to peak (ms)",
            "Time from 50% of rise to peak (ms)",
            "Time from 90% of rise to peak (ms)",
            "Decay time: 90% → 10% of peak (ms)",
            "Decay from peak to 10% of amplitude (ms)",
            "Decay from peak to 50% of amplitude (ms)",
            "Decay from peak to 90% of amplitude (ms)",
            "Calcium transient Duration at 50% amplitude (ms)",
        ]
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        for i, tip in enumerate(col_tips):
            self.table.horizontalHeaderItem(i).setToolTip(tip)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._on_table_select)

        self._content_splitter = QSplitter(Qt.Orientation.Horizontal)
        self._content_splitter.addWidget(self.canvas)
        self._content_splitter.addWidget(self.table)
        self._content_splitter.setStretchFactor(0, 1)
        self._content_splitter.setStretchFactor(1, 1)
        layout.addWidget(self._content_splitter)

        QTimer.singleShot(400, self._init_equal_split)

        self.viewer.mouse_drag_callbacks.append(self.on_click)
        self.viewer.dims.events.current_step.connect(self.update_points_z)

    def apply_theme(self, theme: str = 'dark'):
        self._theme = theme
        self.setStyleSheet(_PANEL_STYLE_LIGHT if theme == 'light' else _PANEL_STYLE_DARK)
        self.canvas.figure.patch.set_facecolor('#ffffff')
        self.ax.set_facecolor('#ffffff')
        self.ax.tick_params(colors='#444444')
        for sp in self.ax.spines.values():
            sp.set_edgecolor('#bbbbbb')
        self.ax.grid(True, color='#e8e8e8', linestyle='--', linewidth=0.5, alpha=0.9)
        if theme == 'light':
            self.btn_random.setStyleSheet(
                "QPushButton { background:#e8ecf8; border:1px solid #c0cce8; color:#2a3560;"
                "  border-radius:4px; padding:4px 10px; font-size:11px; }"
                "QPushButton:hover { background:#d8e0f5; border-color:#7a8cc0; color:#1a2040; }"
            )
            self.btn_clear.setStyleSheet(
                "QPushButton { background:#fde8e8; border:1px solid #e0a0a0; color:#b03030;"
                "  border-radius:4px; padding:4px 10px; font-size:11px; }"
                "QPushButton:hover { background:#fcd0d0; border-color:#c06060; color:#8c2020; }"
            )
        else:
            self.btn_random.setStyleSheet(
                "QPushButton { background:#252840; border:1px solid #3a3e58; color:#c8d0ec;"
                "  border-radius:4px; padding:4px 10px; font-size:11px; }"
                "QPushButton:hover { background:#2d3255; border-color:#5c7cfa; color:#e8ecff; }"
            )
            self.btn_clear.setStyleSheet(
                "QPushButton { background:#2d1a1a; border:1px solid #5c2020; color:#e57373;"
                "  border-radius:4px; padding:4px 10px; font-size:11px; }"
                "QPushButton:hover { background:#3d2020; border-color:#8c3030; color:#ff8a80; }"
            )
        if hasattr(self, '_graph_window') and self._graph_window is not None:
            self._graph_window.apply_theme(theme)
        self.canvas.draw_idle()

    def set_data(self, results, bin_size):
        self.results = results
        self.bin_size = bin_size
        self.selected_coords = []
        self.refresh_ui()

    def reset(self):
        self.results = None
        self.selected_coords = []
        self.refresh_ui()

    def clear_all(self):
        self.selected_coords = []
        self.refresh_ui()

    def get_current_metrics(self, filename):
        rows = []
        if not self.results:
            return rows
        time = self.results['time']
        sigs = self.results['corrected_signals']
        raw_sigs = self.results.get('raw_signals')
        W = self.results['dims'][1]
        beat_peaks = self.results.get('beat_peaks', np.array([]))
        for i, (y, x) in enumerate(self.selected_coords):
            idx = y * W + x
            raw = raw_sigs[idx] if raw_sigs is not None else None
            m = extract_beat_averaged_features(time, sigs[idx], beat_peaks, raw_signal=raw)
            if m:
                m.pop('CD_estimated', None)
                row = {
                    'Filename':   filename,
                    'Cell':       f'P{i + 1}',
                    'X (Binned)': x,
                    'Y (Binned)': y,
                    'BPM':        m.get('BPM'),
                    'Amp':        m.get('Amp'),
                    'F0':         m.get('F0'),
                    'T_ON_ms':    m.get('T_ON_ms'),
                    'T10_ON':     m.get('T10_ON'),
                    'T50_ON':     m.get('T50_ON'),
                    'T90_ON':     m.get('T90_ON'),
                    'T_OFF_ms':   m.get('T_OFF_ms'),
                    'T10_OFF':    m.get('T10_OFF'),
                    'T50_OFF':    m.get('T50_OFF'),
                    'T90_OFF':    m.get('T90_OFF'),
                    'CD':         m.get('CD'),
                }
                rows.append(row)
        return rows

    def get_current_traces(self, filename):
        rows = []
        if not self.results:
            return rows
        time = self.results['time']
        sigs = self.results['corrected_signals']
        W = self.results['dims'][1]
        for i, (y, x) in enumerate(self.selected_coords):
            idx = y * W + x
            rows.append({
                'Filename': filename,
                'Cell':     f'P{i + 1}',
                'X':        x,
                'Y':        y,
                'time':     list(time),
                'signal':   [float(v) for v in sigs[idx]],
            })
        return rows

    def random_sample(self):
        if not self.results:
            return
        limit = self.spin_max.value()
        labels = self.results['labels']
        active_idx = np.where(labels >= -1)[0]
        if len(active_idx) == 0:
            self.selected_coords = []
            self.refresh_ui()
            return

        sigs = self.results['corrected_signals'][active_idx]
        amps = np.nan_to_num(np.max(sigs, axis=1) - np.min(sigs, axis=1), nan=0.0)
        w = amps ** 2
        total = np.sum(w)
        probs = w / total if total > 0 else None
        n = min(limit, len(active_idx))
        chosen = np.random.choice(active_idx, size=n, replace=False, p=probs)

        W = self.results['dims'][1]
        self.selected_coords = [(int(idx // W), int(idx % W)) for idx in chosen]
        self.refresh_ui()

    def save_graph(self):
        if not self.results or not self.selected_coords:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Graph", "calcium_traces.png", "PNG Image (*.png)"
        )
        if path:
            self.canvas.figure.savefig(path, bbox_inches='tight', dpi=300)

    def _show_graph_popup(self):
        if self._graph_window is None:
            return
        if self.canvas.parent() is not self._graph_window:
            self._graph_window.layout().addWidget(self.canvas)
        n = max(1, len(self.selected_coords))
        self._graph_window.auto_resize(n)
        fname = getattr(self.controls, 'last_path', None)
        if fname:
            self._graph_window.setWindowTitle(os.path.basename(fname))
        self._graph_window.show()
        self._graph_window.raise_()
        self._graph_window.activateWindow()

    def on_click(self, viewer, event):
        if getattr(event, 'button', 0) != 1:
            return
        if self.results is None:
            return
        if 'Selection' not in self.viewer.layers or not self.viewer.layers['Selection'].visible:
            return

        dragged = False
        yield
        while event.type == 'mouse_move':
            dragged = True
            yield

        if dragged:
            return

        c = viewer.cursor.position
        if len(c) == 3:
            _, y_raw, x_raw = c
        else:
            y_raw, x_raw = c
        y, x = int(y_raw / self.bin_size), int(x_raw / self.bin_size)
        H, W = self.results['dims']
        if not (0 <= x < W and 0 <= y < H):
            return
        pt = (y, x)
        if pt in self.selected_coords:
            self.selected_coords.remove(pt)
        else:
            self.selected_coords.append(pt)
            while len(self.selected_coords) > self.spin_max.value():
                self.selected_coords.pop(0)
        self.refresh_ui()

    def refresh_ui(self):
        self.ax.clear()
        self.table.setRowCount(0)
        self._trace_lines = []
        self._selected_trace = None

        self.canvas.figure.patch.set_facecolor('#ffffff')
        self.ax.set_facecolor('#ffffff')
        self.ax.tick_params(colors='#444444', labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_edgecolor('#bbbbbb')
        self.ax.set_xlabel("Time (s)", fontweight='bold', color='#444444')
        self.ax.set_ylabel("Amplitude (a.u.)", fontweight='bold', color='#444444')
        self.ax.grid(True, color='#e8e8e8', linestyle='--', linewidth=0.5, alpha=0.7)

        fname = getattr(self.controls, 'last_path', None)
        if fname:
            self.ax.set_title(os.path.basename(fname), fontsize=9, color='#333333', pad=3)

        if not self.results or not self.selected_coords:
            self.ax.text(
                0.5, 0.5,
                "Click on the image to select cells",
                transform=self.ax.transAxes,
                ha='center', va='center',
                fontsize=11, style='italic',
                color='#aaaaaa',
            )
            self.canvas.draw()
            return

        time = self.results['time']
        sigs = self.results['corrected_signals']
        raw_sigs = self.results.get('raw_signals')
        W = self.results['dims'][1]
        t_idx = self.viewer.dims.current_step[0] if len(self.viewer.dims.current_step) > 2 else 0

        points_data = []
        face_colors = []
        text_labels = []

        beat_peaks = self.results.get('beat_peaks', np.array([]))

        for i, (y, x) in enumerate(self.selected_coords):
            idx = y * W + x
            sig = sigs[idx]
            raw = raw_sigs[idx] if raw_sigs is not None else None
            color = self.colors[i % len(self.colors)]

            (line,) = self.ax.plot(time, sig, color=color, label=f"P{i+1}",
                                   linewidth=1.2, picker=5)
            self._trace_lines.append(line)

            sig_range = float(np.max(sig) - np.min(sig))
            if sig_range > 1e-6:
                dt = (time[-1] - time[0]) / max(len(time) - 1, 1)
                fps_est = 1.0 / max(dt, 1e-6)
                cell_peaks, _ = _scipy_find_peaks(
                    sig,
                    prominence=sig_range * 0.10,
                    distance=max(int(fps_est * 0.5), 2),
                )
                if len(cell_peaks) > 0:
                    self.ax.plot(time[cell_peaks], sig[cell_peaks], 'v',
                                 color=color, markersize=5, alpha=0.7)

            m = extract_beat_averaged_features(time, sig, beat_peaks, raw_signal=raw)
            r = self.table.rowCount()
            self.table.insertRow(r)
            self.table.setItem(r, 0, QTableWidgetItem(f"P{i+1}"))
            self.table.item(r, 0).setForeground(QColor(color))
            if m:
                keys = ['BPM', 'Amp', 'F0', 'T_ON_ms', 'T10_ON', 'T50_ON', 'T90_ON',
                        'T_OFF_ms', 'T10_OFF', 'T50_OFF', 'T90_OFF', 'CD']
                for c_idx, key in enumerate(keys):
                    val = m.get(key, np.nan)
                    txt = f"{val:.1f}" if not (isinstance(val, float) and np.isnan(val)) else "—"
                    self.table.setItem(r, c_idx + 1, QTableWidgetItem(txt))

            row_bg = QColor(color)
            row_bg.setAlpha(30)
            for c_idx in range(self.table.columnCount()):
                it = self.table.item(r, c_idx)
                if it is None:
                    it = QTableWidgetItem("")
                    self.table.setItem(r, c_idx, it)
                it.setBackground(row_bg)

            offset = (self.bin_size - 1) / 2
            py = offset + y * self.bin_size
            px = offset + x * self.bin_size
            points_data.append([t_idx, py, px])
            face_colors.append(color)
            text_labels.append(f"P{i+1}")

        if self.selected_coords:
            leg = self.ax.legend(loc='upper right', fontsize='small')
            leg.get_frame().set_facecolor('#ffffff')
            leg.get_frame().set_edgecolor('#bbbbbb')
            for text in leg.get_texts():
                text.set_color('#333333')
        self.canvas.draw()

        if 'Selection' in self.viewer.layers:
            layer = self.viewer.layers['Selection']
            if points_data:
                layer.data = np.array(points_data)
                layer.face_color = face_colors
                layer.text = {'string': text_labels, 'color': 'white',
                              'translation': np.array([0, -5, 0])}
            else:
                layer.data = np.empty((0, 3))
            layer.refresh()

        if hasattr(self, '_graph_window') and self._graph_window is not None:
            fname = getattr(self.controls, 'last_path', None)
            if fname:
                self._graph_window.setWindowTitle(os.path.basename(fname))
            if self._graph_window.isVisible():
                self._graph_window.auto_resize(len(self.selected_coords))

    # ── Graph ↔ Table interaction ────────────────────────────────────────────

    def _on_graph_pick(self, event):
        if not isinstance(event.artist, Line2D):
            return
        try:
            idx = self._trace_lines.index(event.artist)
        except ValueError:
            return
        self._picked_this_click = True
        self._toggle_highlight(idx)

    def _on_canvas_click(self, event):
        if not self._picked_this_click:
            self._toggle_highlight(None)
        self._picked_this_click = False

    def _on_table_select(self):
        if self._syncing:
            return
        rows = self.table.selectionModel().selectedRows()
        idx = rows[0].row() if rows else None
        self._selected_trace = idx
        self._apply_highlight()

    def _toggle_highlight(self, idx):
        if self._selected_trace == idx:
            idx = None
        self._selected_trace = idx
        self._apply_highlight()

    def _apply_highlight(self):
        idx = self._selected_trace
        for i, line in enumerate(self._trace_lines):
            if idx is None:
                line.set_alpha(1.0)
                line.set_linewidth(1.2)
            elif i == idx:
                line.set_alpha(1.0)
                line.set_linewidth(2.5)
                line.set_zorder(5)
            else:
                line.set_alpha(0.2)
                line.set_linewidth(1.0)
                line.set_zorder(2)
        self._syncing = True
        if idx is None:
            self.table.clearSelection()
        else:
            self.table.selectRow(idx)
        self._syncing = False
        self.canvas.draw_idle()

    def _init_equal_split(self):
        w = self._content_splitter.width()
        if w > 20:
            half = w // 2
            self._content_splitter.setSizes([half, half])
        else:
            QTimer.singleShot(200, self._init_equal_split)

    def update_points_z(self, event):
        if not self.results or 'Selection' not in self.viewer.layers:
            return
        layer = self.viewer.layers['Selection']
        if len(layer.data) == 0:
            return
        t_idx = self.viewer.dims.current_step[0] if len(self.viewer.dims.current_step) > 2 else 0
        new_data = layer.data.copy()
        new_data[:, 0] = t_idx
        layer.data = new_data
