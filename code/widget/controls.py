import os
import numpy as np
import pandas as pd
import napari

from qtpy.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFileDialog,
                             QSpinBox, QDoubleSpinBox, QComboBox,
                             QProgressBar, QMessageBox, QListWidget, QListWidgetItem,
                             QCheckBox, QAbstractItemView, QScrollArea, QSizePolicy, QApplication)
from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QColor

from .styles import _PANEL_STYLE_DARK, _PANEL_STYLE_LIGHT
from .components import _screen_geom, VsiConverterWorker, CollapsibleSection
from .results import ResultsWidget
from ..backend import (AnalysisWorker, BatchWorker,
                        load_image, read_file_timing, save_fps_sidecar)


class CalciumControls(QWidget):
    """Left-panel controls — napari plugin widget (SimCLR-enhanced fork)."""

    _results_docks = {}   # id(viewer) → results dock widget

    def __init__(self, viewer: 'napari.viewer.Viewer'):
        super().__init__()
        self.viewer = viewer
        self._theme = getattr(viewer, 'theme', 'dark')
        self.setStyleSheet(_PANEL_STYLE_LIGHT if self._theme == 'light' else _PANEL_STYLE_DARK)
        self.raw_stack = None
        self.processed_results = None
        self.last_path = None
        self.master_results = []
        self.master_traces = []
        self._fps_source = None
        # cache key: (path, bin, model, mode, val, simclr_epochs)
        self._results_cache = {}
        self._verified_paths = set()
        self._file_states = {}   # path → 'unprocessed'|'analysed'|'verified'
        self._file_ui_state = {}   # full UI state per file for lossless switching

        sw, _sh = _screen_geom()
        panel_w = max(200, sw // 8)
        self.setMinimumWidth(panel_w)
        self.setMaximumWidth(int(panel_w * 1.25))
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ── Plugin title header ─────────────────────────────────────────────
        self._header_widget = QWidget()
        h_lay = QVBoxLayout(self._header_widget)
        h_lay.setContentsMargins(8, 8, 8, 6)
        h_lay.setSpacing(2)

        title_row = QHBoxLayout()
        title_row.setSpacing(6)

        self.lbl_title = QLabel("CTA — SimCLR Enhanced")
        self.lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        title_row.addStretch(1)
        title_row.addWidget(self.lbl_title, 5)
        title_row.addStretch(1)

        self.lbl_current_file = QLabel("No file loaded")
        self.lbl_current_file.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_current_file.setWordWrap(True)

        h_lay.addLayout(title_row)
        h_lay.addWidget(self.lbl_current_file)
        outer.addWidget(self._header_widget)
        self._apply_header_theme(self._theme)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        inner_widget = QWidget()
        self.layout = QVBoxLayout(inner_widget)
        self.layout.setContentsMargins(6, 6, 6, 6)
        self.layout.setSpacing(6)

        scroll.setWidget(inner_widget)
        outer.addWidget(scroll)

        # --- Collapse All / Expand All ---
        self._btn_collapse_all = QPushButton("Collapse All")
        self._btn_collapse_all.setStyleSheet(
            "font-size: 10px; padding: 3px 8px;"
            "background: #1e2130; border: 1px solid #333650;"
            "border-radius: 3px; color: #6870a0;"
        )
        self._btn_collapse_all.clicked.connect(self._toggle_collapse_all)
        self.layout.addWidget(self._btn_collapse_all)

        # --- 1. FILE QUEUE ---
        sec_queue = CollapsibleSection("1. File Queue")
        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list_widget.setMaximumHeight(120)
        self.list_widget.setMinimumHeight(60)
        self.list_widget.currentItemChanged.connect(self.on_queue_item_changed)

        btn_layout = QHBoxLayout()
        btn_add_files = QPushButton("Add Files...")
        btn_add_files.clicked.connect(self.add_files_to_queue)
        btn_remove = QPushButton("Remove")
        btn_remove.setObjectName("btn_danger")
        btn_remove.clicked.connect(self.remove_selected_file)
        btn_remove_all = QPushButton("Clear All")
        btn_remove_all.setObjectName("btn_danger")
        btn_remove_all.clicked.connect(self.remove_all_files)
        btn_layout.addWidget(btn_add_files)
        btn_layout.addWidget(btn_remove)
        btn_layout.addWidget(btn_remove_all)

        self.chk_auto = QCheckBox("Auto-Process on Load")
        self.chk_auto.setChecked(False)

        sec_queue.body_layout.addLayout(btn_layout)
        sec_queue.body_layout.addWidget(self.list_widget)
        sec_queue.body_layout.addWidget(self.chk_auto)

        # --- 2. PARAMETERS ---
        sec_param = CollapsibleSection("2. Parameters")
        from qtpy.QtWidgets import QFormLayout
        l_param = QFormLayout()
        l_param.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        l_param.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        l_param.setContentsMargins(2, 2, 2, 2)
        self.combo_mode = QComboBox(); self.combo_mode.addItems(["FPS", "Duration (s)"]); self.combo_mode.setCurrentText("Duration (s)")
        self.spin_val = QDoubleSpinBox(); self.spin_val.setValue(15.0); self.spin_val.setRange(0.1, 9999)
        self.spin_bin = QSpinBox();       self.spin_bin.setValue(16);   self.spin_bin.setRange(2, 128)
        self.combo_model = QComboBox();   self.combo_model.addItems(["Single Exp", "Boundary"])
        # SimCLR-specific: training epoch count
        self.spin_epochs = QSpinBox()
        self.spin_epochs.setRange(20, 500)
        self.spin_epochs.setValue(100)
        self.spin_epochs.setSingleStep(10)
        self.spin_epochs.setToolTip(
            "SimCLR training epochs per recording.\n"
            "20–50 for quick exploration, 100 (default) for good embeddings,\n"
            "200+ for maximum quality on clean recordings."
        )

        self.lbl_val = QLabel("Duration (s):")
        l_param.addRow("Mode:",           self.combo_mode)
        l_param.addRow(self.lbl_val,      self.spin_val)
        l_param.addRow("Bin size:",       self.spin_bin)
        l_param.addRow("Baseline:",       self.combo_model)
        l_param.addRow("SimCLR Epochs:",  self.spin_epochs)
        sec_param.body_layout.addLayout(l_param)

        self.lbl_frames = QLabel("Frames: — | Duration: — s")
        self.lbl_frames.setWordWrap(True)
        self.lbl_frames.setStyleSheet("color: #90CAF9; font-size: 11px;")
        sec_param.body_layout.addWidget(self.lbl_frames)

        self.combo_mode.currentTextChanged.connect(self._on_mode_changed)
        self.spin_val.valueChanged.connect(self._update_frame_info)

        # --- 3. ANALYSIS ---
        sec_act = CollapsibleSection("3. Analysis")
        self.btn_run = QPushButton("▶  Run Analysis")
        self.btn_run.setStyleSheet(
            "QPushButton {"
            "  background: qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            "    stop:0 #4a72e0, stop:1 #3558b8);"
            "  color: white; font-weight: bold; font-size: 12px;"
            "  border: 1px solid #3050a0; border-radius: 5px; padding: 7px;"
            "  min-height: 28px;"
            "}"
            "QPushButton:hover {"
            "  background: qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            "    stop:0 #5a84f4, stop:1 #4468cc);"
            "}"
            "QPushButton:pressed  { background: #2a46a0; }"
            "QPushButton:disabled { background: #1e2130; color: #3e4260; border-color: #282c40; }"
        )
        self.btn_run.clicked.connect(self.start_analysis)
        self.btn_run.setEnabled(False)
        self.prog = QProgressBar()
        self.lbl_beats = QLabel("Beats detected: —")
        self.lbl_beats.setObjectName("badge_green")
        self.lbl_sync = QLabel("Sync index: —")
        self.lbl_sync.setObjectName("badge_blue")
        self.lbl_ncc = QLabel("NCC cluster score: —")
        self.lbl_ncc.setObjectName("badge_amber")
        self.lbl_emb = QLabel("Embedding score: —")
        self.lbl_emb.setObjectName("badge_orange")
        self.btn_show_traces = QPushButton("Show Metrics Panel")
        self.btn_show_traces.setObjectName("btn_ghost")
        self.btn_show_traces.clicked.connect(self._show_results_panel)
        self.btn_show_graph = QPushButton("Show Graph")
        self.btn_show_graph.setObjectName("btn_ghost")
        self.btn_show_graph.clicked.connect(self._show_graph_window)
        sec_act.body_layout.addWidget(self.btn_run)
        sec_act.body_layout.addWidget(self.prog)
        sec_act.body_layout.addWidget(self.lbl_beats)
        sec_act.body_layout.addWidget(self.lbl_sync)
        sec_act.body_layout.addWidget(self.lbl_ncc)
        sec_act.body_layout.addWidget(self.lbl_emb)
        sec_act.body_layout.addWidget(self.btn_show_traces)
        sec_act.body_layout.addWidget(self.btn_show_graph)

        # --- 4. GUIDED EXPORT ---
        sec_export = CollapsibleSection("4. Guided Export")
        self.btn_save_next = QPushButton("Verify")
        self.btn_save_next.setStyleSheet(
            "QPushButton {"
            "  background: qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            "    stop:0 #2a9d5c, stop:1 #1f7a45);"
            "  color: white; font-weight: bold; font-size: 12px;"
            "  border: 1px solid #1a6038; border-radius: 5px; padding: 7px;"
            "  min-height: 28px;"
            "}"
            "QPushButton:hover {"
            "  background: qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            "    stop:0 #38b36e, stop:1 #2a9d5c);"
            "}"
            "QPushButton:pressed  { background: #155d30; }"
            "QPushButton:disabled { background: #1e2130; color: #3e4260; border-color: #282c40; }"
        )
        self.btn_save_next.clicked.connect(self.save_and_next)
        self.btn_save_next.setEnabled(False)
        self.lbl_master_count = QLabel("Verified Cells: 0")
        self.lbl_master_count.setObjectName("badge_green")
        self.btn_export_master = QPushButton("Export to Excel")
        self.btn_export_master.setStyleSheet(
            "QPushButton {"
            "  background: qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            "    stop:0 #0ca678, stop:1 #087f5b);"
            "  color: white; font-weight: bold; font-size: 12px;"
            "  border: 1px solid #075e44; border-radius: 5px; padding: 7px;"
            "  min-height: 28px;"
            "}"
            "QPushButton:hover {"
            "  background: qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            "    stop:0 #12c78e, stop:1 #0ca678);"
            "}"
            "QPushButton:pressed  { background: #056040; }"
            "QPushButton:disabled { background: #1e2130; color: #3e4260; border-color: #282c40; }"
        )
        self.btn_export_master.clicked.connect(self.export_master_data)
        self.btn_export_master.setEnabled(False)
        sec_export.body_layout.addWidget(self.btn_save_next)
        sec_export.body_layout.addWidget(self.lbl_master_count)
        sec_export.body_layout.addWidget(self.btn_export_master)

        # --- 5. VSI CONVERTER (collapsed by default) ---
        sec_vsi = CollapsibleSection("5. VSI to TIFF Converter", expanded=False)
        self.btn_vsi = QPushButton("Convert VSI\nBatch...")
        self.btn_vsi.clicked.connect(self.convert_vsi_batch)
        self.lbl_vsi = QLabel("Idle")
        self.prog_vsi = QProgressBar()
        sec_vsi.body_layout.addWidget(self.btn_vsi)
        sec_vsi.body_layout.addWidget(self.lbl_vsi)
        sec_vsi.body_layout.addWidget(self.prog_vsi)

        # --- 6. LAYER CONTROLS ---
        sec_layers = CollapsibleSection("6. Layer Controls")
        preset_row = QHBoxLayout()
        preset_row.setSpacing(4)
        for label, slot in [("All On", self._layers_all_on),
                             ("Overlays", self._layers_overlays_only),
                             ("Raw Only", self._layers_raw_only)]:
            b = QPushButton(label)
            b.setStyleSheet("font-size: 10px; padding: 2px 5px; min-height: 20px;")
            b.clicked.connect(slot)
            preset_row.addWidget(b)
        sec_layers.body_layout.addLayout(preset_row)

        self._layer_ctrl_container = QWidget()
        self._layer_ctrl_layout = QVBoxLayout(self._layer_ctrl_container)
        self._layer_ctrl_layout.setContentsMargins(0, 4, 0, 0)
        self._layer_ctrl_layout.setSpacing(2)
        lbl_placeholder = QLabel("Run analysis to populate layers")
        lbl_placeholder.setStyleSheet("font-style: italic; font-size: 11px;")
        self._layer_ctrl_layout.addWidget(lbl_placeholder)
        sec_layers.body_layout.addWidget(self._layer_ctrl_container)

        self._all_sections = [sec_queue, sec_param, sec_act, sec_export]
        self._all_sections_all = [sec_queue, sec_param, sec_act, sec_export, sec_layers]

        self.layout.addWidget(sec_queue)
        self.layout.addWidget(sec_param)
        self.layout.addWidget(sec_act)
        self.layout.addWidget(sec_export)
        self.layout.addWidget(sec_layers)
        self.layout.addWidget(sec_vsi)
        self.layout.addStretch(1)

        vid = id(viewer)
        if vid in CalciumControls._results_docks:
            try:
                viewer.window.remove_dock_widget(CalciumControls._results_docks[vid])
            except Exception:
                pass
            del CalciumControls._results_docks[vid]

        self.results_widget = ResultsWidget(viewer, controls=self)
        _dock = viewer.window.add_dock_widget(
            self.results_widget, area='bottom', name='Traces & Metrics'
        )
        _dock.show()
        self._results_dock = _dock
        CalciumControls._results_docks[vid] = _dock

        # Connect CTA dock visibility → Traces & Metrics dock once the dock wrapper exists
        QTimer.singleShot(400, self._connect_dock_signals)
        QTimer.singleShot(500, lambda: self._apply_theme(self._theme))
        try:
            self.viewer.events.theme.connect(self._on_napari_theme_changed)
        except Exception:
            pass

    def closeEvent(self, event):
        # Remove the Traces & Metrics bottom dock
        vid = id(self.viewer)
        if vid in CalciumControls._results_docks:
            try:
                self.viewer.window.remove_dock_widget(CalciumControls._results_docks[vid])
            except Exception:
                pass
            del CalciumControls._results_docks[vid]

        # Unregister mouse callback
        try:
            self.viewer.mouse_drag_callbacks.remove(self.results_widget.on_click)
        except (ValueError, AttributeError, RuntimeError):
            pass

        # Close the detached graph window
        try:
            gw = getattr(self.results_widget, '_graph_window', None)
            if gw is not None:
                gw.close()
        except Exception:
            pass

        # Clear all CTA layers so napari returns to its default empty state
        try:
            self.viewer.layers.clear()
        except Exception:
            pass

        # Reset napari's native layer list and layer controls to their default styling
        try:
            qt_viewer = self.viewer.window._qt_viewer
            for attr in ('dockLayerList', 'dockLayerControls'):
                dock = getattr(qt_viewer, attr, None)
                if dock is not None:
                    dock.setStyleSheet("")
        except Exception:
            pass

        super().closeEvent(event)

    def _show_results_panel(self):
        if not hasattr(self, '_results_dock') or self._results_dock is None:
            self._recreate_results_dock()
            return
        try:
            self._results_dock.show()
            self._results_dock.raise_()
        except RuntimeError:
            self._recreate_results_dock()

    def _show_graph_window(self):
        if hasattr(self, 'results_widget'):
            self.results_widget._show_graph_popup()

    def _recreate_results_dock(self):
        vid = id(self.viewer)
        try:
            _dock = self.viewer.window.add_dock_widget(
                self.results_widget, area='bottom', name='Traces & Metrics'
            )
            _dock.show()
            self._results_dock = _dock
            CalciumControls._results_docks[vid] = _dock
        except Exception as e:
            QMessageBox.warning(self, "Panel Error", f"Could not restore Traces panel:\n{e}")

    # ------------------------------------------------------------------
    # Queue & file loading
    # ------------------------------------------------------------------

    def _on_mode_changed(self, text):
        self.lbl_val.setText(f"{text}:")
        self._update_frame_info()

    def _update_frame_info(self):
        if self.raw_stack is None:
            self.lbl_frames.setText("Frames: — | Duration: — s")
            self.lbl_frames.setStyleSheet("color: #90CAF9; font-size: 11px;")
            return
        T = self.raw_stack.shape[0]
        val = self.spin_val.value()
        src = getattr(self, '_fps_source', None)
        if self.combo_mode.currentText() == "FPS":
            fps = val
            dur = T / fps if fps > 0 else 0
            tag = f"  ✓ {src}" if src else "  (manual)"
            self.lbl_frames.setText(f"{T} frames · {fps:.2f} fps · {dur:.1f} s{tag}")
            color = "#4CAF50" if src else "#90CAF9"
        else:
            dur = val
            fps = T / dur if dur > 0 else 0
            self.lbl_frames.setText(f"{T} frames · {fps:.2f} fps (calc) · {dur:.1f} s")
            color = "#90CAF9"
        self.lbl_frames.setStyleSheet(f"color: {color}; font-size: 11px;")

    _STATE_COLORS = {
        'unprocessed': None,
        'analysed':    '#FFC107',
        'verified':    '#4CAF50',
    }

    def _set_file_status(self, path, status):
        self._file_states[path] = status
        color_hex = self._STATE_COLORS.get(status)
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            if item and item.data(Qt.ItemDataRole.UserRole) == path:
                if color_hex:
                    c = QColor(color_hex)
                    c.setAlpha(80)
                    item.setBackground(c)
                else:
                    item.setBackground(QColor(0, 0, 0, 0))
                break

    def add_files_to_queue(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Files", "", "Bio-Formats (*.tif *.tiff *.vsi)"
        )
        if files:
            for f in files:
                item = QListWidgetItem(os.path.basename(f))
                item.setData(Qt.ItemDataRole.UserRole, f)
                self.list_widget.addItem(item)
                self._file_states.setdefault(f, 'unprocessed')
            if self.list_widget.currentRow() == -1:
                self.list_widget.setCurrentRow(0)

    def on_queue_item_changed(self, current, previous):
        if not current:
            return
        self.load_file(current.data(Qt.ItemDataRole.UserRole))

    # ------------------------------------------------------------------
    # Per-file UI state persistence
    # ------------------------------------------------------------------

    def _snapshot_ui_state(self):
        if self.last_path is None:
            return
        if not hasattr(self, 'results_widget') or self.results_widget.results is None:
            return
        self._file_ui_state[self.last_path] = {
            'results':         self.results_widget.results,
            'bin_size':        self.results_widget.bin_size,
            'selected_coords': list(self.results_widget.selected_coords),
            'lbl_beats':       self.lbl_beats.text(),
            'lbl_sync':        self.lbl_sync.text(),
            'lbl_ncc':         self.lbl_ncc.text(),
            'lbl_emb':         self.lbl_emb.text(),
        }

    def _restore_ui_state(self, fname):
        state = self._file_ui_state[fname]
        results = state['results']
        bin_size = state['bin_size']
        s = bin_size
        scale = (s, s)
        translate = ((s - 1) / 2, (s - 1) / 2)

        self.lbl_beats.setText(state['lbl_beats'])
        self.lbl_sync.setText(state['lbl_sync'])
        self.lbl_ncc.setText(state['lbl_ncc'])
        self.lbl_emb.setText(state['lbl_emb'])
        self.prog.setValue(100)

        self.viewer.add_image(
            results['pulsatility_map'],
            name='Pulsatility', scale=scale, translate=translate, opacity=0.5,
            colormap='inferno', blending='additive', visible=False,
        )
        act_map = results['activation_map']
        if not np.all(np.isnan(act_map)):
            self.viewer.add_image(
                np.nan_to_num(act_map, nan=0.0),
                name='Wave Map', scale=scale, translate=translate, opacity=0.6,
                colormap='twilight_shifted', blending='additive',
            )
        self.viewer.add_labels(results['clu_map_hdbscan'], name='Clusters (HDBSCAN)',
                               scale=scale, translate=translate, opacity=0.45)
        self.viewer.add_labels(results['clu_map_ncc'],     name='Clusters (NCC)',
                               scale=scale, translate=translate, opacity=0.45)
        self.viewer.add_labels(results['clu_map_simclr'],  name='Clusters (SimCLR)',
                               scale=scale, translate=translate, opacity=0.45)
        pts = self.viewer.add_points(name='Selection', ndim=3, size=s * 2)
        pts.face_color = 'transparent'
        pts.edge_color = 'transparent'
        pts.mode = 'pan_zoom'

        self.processed_results = results
        self.btn_save_next.setEnabled(True)
        self.spin_bin.setValue(bin_size)
        self.results_widget.results = results
        self.results_widget.bin_size = bin_size
        self.results_widget.selected_coords = state['selected_coords']
        self.results_widget.refresh_ui()
        QTimer.singleShot(50, self._rebuild_layer_controls)

    def load_file(self, fname):
        try:
            self._snapshot_ui_state()

            self.viewer.layers.clear()
            self._rebuild_layer_controls()
            self.raw_stack = load_image(fname)

            if self.raw_stack.ndim == 2:
                self.raw_stack = self.raw_stack[np.newaxis, ...]

            self.viewer.add_image(self.raw_stack, name=os.path.basename(fname))
            self.last_path = fname
            self.lbl_current_file.setText(os.path.basename(fname))
            self.btn_run.setEnabled(True)

            self.processed_results = None
            self.lbl_beats.setText("Beats detected: —")
            self.lbl_sync.setText("Sync index: —")
            self.lbl_ncc.setText("NCC cluster score: —")
            self.lbl_emb.setText("Embedding score: —")
            if hasattr(self, 'results_widget'):
                self.results_widget.reset()

            # Verify only makes sense after analysis — re-enabled in on_analysis_done
            self.btn_save_next.setEnabled(False)

            T, H, W = self.raw_stack.shape
            timing = read_file_timing(fname)

            if timing['fps']:
                self.combo_mode.setCurrentText("FPS")
                self.spin_val.setValue(timing['fps'])
                self._fps_source = timing['source']
            else:
                self._fps_source = None
                is_fps = (self.combo_mode.currentText() == "FPS")
                val = self.spin_val.value()
                est_dur = T / max(val, 0.001) if is_fps else val
                if est_dur > 300 or est_dur < 1:
                    self.lbl_frames.setText(
                        f"No FPS in file metadata — current setting gives "
                        f"{est_dur:.0f}s for {T} frames. Please set FPS/Duration correctly!"
                    )
                    self.lbl_frames.setStyleSheet(
                        "color: #FF5722; font-size: 11px; font-weight: bold;"
                    )
                    self.spin_bin.setValue(16 if max(H, W) < 2048 else 32)
                    if fname in self._file_ui_state:
                        self._restore_ui_state(fname)
                    elif self.chk_auto.isChecked():
                        QMessageBox.warning(
                            self, "FPS Not Detected",
                            f"No FPS metadata found in:\n{os.path.basename(fname)}\n\n"
                            f"Current setting gives {est_dur:.0f}s for {T} frames, which looks wrong.\n\n"
                            f"Please set the correct FPS or Duration and click 'Run Analysis'."
                        )
                    return
                self._update_frame_info()

            self.spin_bin.setValue(16 if max(H, W) < 2048 else 32)
            self._update_frame_info()

            if fname in self._file_ui_state:
                self._restore_ui_state(fname)
            elif self.chk_auto.isChecked():
                self.start_analysis()

        except Exception as e:
            QMessageBox.critical(
                self, "Load Error",
                f"Could not load file.\n\nError: {e}\n\nDid you install aicsimageio?"
            )

    def remove_selected_file(self):
        row = self.list_widget.currentRow()
        if row < 0:
            return

        item = self.list_widget.item(row)
        path = item.data(Qt.ItemDataRole.UserRole) if item else None

        self.list_widget.takeItem(row)

        if path:
            fname = os.path.basename(path)
            self.master_results = [r for r in self.master_results if r.get('Filename') != fname]
            self.master_traces = [t for t in self.master_traces if t.get('Filename') != fname]
            self._results_cache = {k: v for k, v in self._results_cache.items() if k[0] != path}
            self._verified_paths.discard(path)
            self._file_states.pop(path, None)
            self._file_ui_state.pop(path, None)
            n_cells = len(self.master_results)
            n_files = len(self._verified_paths)
            self.lbl_master_count.setText(
                f"Verified Cells: {n_cells} across {n_files} file(s)" if n_cells else "Verified Cells: 0"
            )
            self.btn_export_master.setEnabled(n_cells > 0)

        if self.list_widget.count() == 0:
            self.viewer.layers.clear()
            self.raw_stack = None
            self.last_path = None
            self.btn_run.setEnabled(False)
            self.btn_save_next.setEnabled(False)
            if hasattr(self, 'results_widget'):
                self.results_widget.reset()

    def remove_all_files(self):
        if self.list_widget.count() == 0:
            return
        if QMessageBox.question(
            self, "Clear All Files",
            "Remove all files from the queue and clear all cached results?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        self.list_widget.clear()
        self._results_cache.clear()
        self._verified_paths.clear()
        self._file_states.clear()
        self._file_ui_state.clear()
        self.master_results.clear()
        self.master_traces.clear()
        self.raw_stack = None
        self.last_path = None
        self.btn_run.setEnabled(False)
        self.btn_save_next.setEnabled(False)
        self.lbl_master_count.setText("Verified Cells: 0")
        self.btn_export_master.setEnabled(False)
        self.viewer.layers.clear()
        if hasattr(self, 'results_widget'):
            self.results_widget.reset()

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------

    def start_analysis(self):
        if self.raw_stack is None:
            return

        is_fps = (self.combo_mode.currentText() == "FPS")
        self._last_params = {
            'binSize': self.spin_bin.value(),
            'model': self.combo_model.currentText(),
            'use_fps': is_fps,
            'val': self.spin_val.value(),
            'n_simclr_epochs': self.spin_epochs.value(),
        }

        cache_key = (
            self.last_path,
            self.spin_bin.value(),
            self.combo_model.currentText(),
            self.combo_mode.currentText(),
            round(self.spin_val.value(), 4),
            self.spin_epochs.value(),
        )

        if cache_key in self._results_cache:
            self.on_analysis_done(self._results_cache[cache_key])
            return

        self._pending_cache_key = cache_key
        self.btn_run.setEnabled(False)
        self.btn_save_next.setEnabled(False)
        self.prog.setValue(0)

        if self.last_path and not self._fps_source and is_fps:
            try:
                save_fps_sidecar(self.last_path, self.spin_val.value())
            except Exception:
                pass

        self.worker = AnalysisWorker(self.last_path, self._last_params)
        self.worker.progress.connect(self.prog.setValue)
        self.worker.finished.connect(self.on_analysis_done)
        self.worker.error.connect(lambda msg: QMessageBox.critical(self, "Analysis Error", msg))
        self.worker.start()

    def on_analysis_done(self, results):
        self.processed_results = results
        self.btn_run.setEnabled(True)
        self.btn_save_next.setEnabled(True)
        self.prog.setValue(100)

        if hasattr(self, '_pending_cache_key'):
            self._results_cache[self._pending_cache_key] = results
            del self._pending_cache_key

        _t = results['time']
        _dur = (_t[-1] - _t[0]) if len(_t) > 1 else 0
        _bpm = (results['beat_count'] / _dur * 60) if _dur > 0 else 0.0
        self.lbl_beats.setText(
            f"Beats detected: {results['beat_count']}  (~{_bpm:.0f} BPM)"
        )
        self.lbl_sync.setText(f"Sync index: {results['sync_index']:.3f}")

        ncc_score = results.get('ncc_score', None)
        emb_score = results.get('emb_score', None)
        self.lbl_ncc.setText(f"NCC cluster score: {ncc_score:.3f}" if ncc_score is not None else "NCC cluster score: —")
        self.lbl_emb.setText(f"Embedding score: {emb_score:.3f}"   if emb_score is not None else "Embedding score: —")

        if self.last_path and self._file_states.get(self.last_path) != 'verified':
            self._set_file_status(self.last_path, 'analysed')

        s = self.spin_bin.value()
        scale = (s, s)
        translate = ((s - 1) / 2, (s - 1) / 2)

        for name in ['Clusters (HDBSCAN)', 'Clusters (NCC)', 'Clusters (SimCLR)',
                     'Pulsatility', 'Wave Map', 'Selection']:
            if name in self.viewer.layers:
                self.viewer.layers.remove(name)

        self.viewer.add_image(
            results['pulsatility_map'],
            name='Pulsatility', scale=scale, translate=translate, opacity=0.5,
            colormap='inferno', blending='additive', visible=False,
        )

        act_map = results['activation_map']
        if not np.all(np.isnan(act_map)):
            self.viewer.add_image(
                np.nan_to_num(act_map, nan=0.0),
                name='Wave Map', scale=scale, translate=translate, opacity=0.6,
                colormap='twilight_shifted', blending='additive',
            )

        self.viewer.add_labels(results['clu_map_hdbscan'], name='Clusters (HDBSCAN)',
                               scale=scale, translate=translate, opacity=0.45)
        self.viewer.add_labels(results['clu_map_ncc'],     name='Clusters (NCC)',
                               scale=scale, translate=translate, opacity=0.45)
        self.viewer.add_labels(results['clu_map_simclr'],  name='Clusters (SimCLR)',
                               scale=scale, translate=translate, opacity=0.45)

        pts = self.viewer.add_points(name='Selection', ndim=3, size=s * 2)
        pts.face_color = 'transparent'
        pts.edge_color = 'transparent'
        pts.mode = 'pan_zoom'

        if hasattr(self, 'results_widget'):
            self.results_widget.set_data(results, s)
            if self.chk_auto.isChecked():
                self.results_widget.random_sample()
            QTimer.singleShot(50, self._rebuild_layer_controls)

    # ------------------------------------------------------------------
    # Export workflow
    # ------------------------------------------------------------------

    def save_and_next(self):
        if not self.last_path or not hasattr(self, 'results_widget'):
            return

        if self.processed_results is None:
            QMessageBox.warning(
                self, "No Analysis Results",
                "No analysis has been run for this file.\n"
                "Please run analysis before saving."
            )
            return

        if self.last_path in self._verified_paths:
            ans = QMessageBox.question(
                self, "Already Saved",
                f"{os.path.basename(self.last_path)} has already been saved to the export list.\n\n"
                "Save again? This will add duplicate rows to the export.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if ans == QMessageBox.StandardButton.No:
                return

        filename = os.path.basename(self.last_path)
        metrics = self.results_widget.get_current_metrics(filename)

        if not metrics:
            ans = QMessageBox.question(
                self, "No Points", "No points selected. Skip?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if ans == QMessageBox.StandardButton.No:
                return

        self.master_results.extend(metrics)
        traces = self.results_widget.get_current_traces(filename)
        self.master_traces.extend(traces)
        self._verified_paths.add(self.last_path)
        self._set_file_status(self.last_path, 'verified')
        n_cells = len(self.master_results)
        n_files = len(self._verified_paths)
        self.lbl_master_count.setText(f"Verified Cells: {n_cells} across {n_files} file(s)")
        self.btn_export_master.setEnabled(n_cells > 0)

        self.btn_save_next.setEnabled(False)

        row = self.list_widget.currentRow()
        if row < self.list_widget.count() - 1:
            self.list_widget.setCurrentRow(row + 1)
        else:
            QMessageBox.information(self, "Done", "Queue finished! Export Master Excel now.")

    def export_master_data(self):
        if not self.master_results:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Master", "Master_Results.xlsx", "Excel (*.xlsx)"
        )
        if not path:
            return
        try:
            metric_col_order = [
                'Filename', 'Cell', 'X (Binned)', 'Y (Binned)',
                'BPM', 'Amp', 'F0',
                'T_ON_ms', 'T10_ON', 'T50_ON', 'T90_ON',
                'T_OFF_ms', 'T10_OFF', 'T50_OFF', 'T90_OFF',
                'CD',
            ]
            df_metrics = pd.DataFrame(self.master_results)
            present = [c for c in metric_col_order if c in df_metrics.columns]
            df_metrics = df_metrics[present].round(3)

            with pd.ExcelWriter(path, engine='openpyxl') as writer:
                df_metrics.to_excel(writer, sheet_name='Metrics', index=False)

                if self.master_traces:
                    from collections import defaultdict
                    file_groups = defaultdict(list)
                    for tr in self.master_traces:
                        file_groups[tr['Filename']].append(tr)

                    all_same_length = len({len(tr['time']) for tr in self.master_traces}) == 1

                    if all_same_length:
                        time_ref = self.master_traces[0]['time']
                        df_traces = pd.DataFrame({'Time (s)': time_ref})
                        for tr in self.master_traces:
                            col_label = (
                                f"{os.path.splitext(tr['Filename'])[0]}"
                                f"_P{tr['Cell'].lstrip('P')}"
                                f"_Y{tr['Y']}X{tr['X']}"
                            )
                            df_traces[col_label] = tr['signal']
                    else:
                        max_len = max(len(tr['time']) for tr in self.master_traces)
                        df_traces = pd.DataFrame()
                        for fname, trs in file_groups.items():
                            stub = os.path.splitext(fname)[0]
                            time_col = list(trs[0]['time']) + [np.nan] * (max_len - len(trs[0]['time']))
                            df_traces[f"{stub}_Time(s)"] = time_col
                            for tr in trs:
                                col_label = (
                                    f"{stub}_P{tr['Cell'].lstrip('P')}"
                                    f"_Y{tr['Y']}X{tr['X']}"
                                )
                                sig = list(tr['signal']) + [np.nan] * (max_len - len(tr['signal']))
                                df_traces[col_label] = sig
                    df_traces.to_excel(writer, sheet_name='Traces', index=False)

            n_sheets = 2 if self.master_traces else 1
            QMessageBox.information(
                self, "Success",
                f"Exported {len(df_metrics)} cells to {n_sheets} sheet(s)."
            )
        except Exception as e:
            QMessageBox.critical(self, "Export Error", str(e))

    # ------------------------------------------------------------------
    # VSI conversion
    # ------------------------------------------------------------------

    def convert_vsi_batch(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Select VSI Files", "", "VSI (*.vsi)")
        if not files:
            return
        self.lbl_vsi.setText("Initializing...")
        self.btn_vsi.setEnabled(False)
        self.conv_worker = VsiConverterWorker(files)
        self.conv_worker.progress.connect(self.prog_vsi.setValue)
        self.conv_worker.status.connect(self.lbl_vsi.setText)
        self.conv_worker.error_signal.connect(
            lambda msg: QMessageBox.critical(self, "Conversion Error", msg)
        )
        self.conv_worker.finished.connect(self._on_conversion_done)
        self.conv_worker.start()

    def _toggle_collapse_all(self):
        any_open = any(s.is_expanded() for s in self._all_sections)
        for sec in self._all_sections:
            sec.set_expanded(not any_open)
        self._btn_collapse_all.setText(
            "Expand All" if any_open else "Collapse All"
        )

    # ------------------------------------------------------------------
    # Dock visibility sync
    # ------------------------------------------------------------------

    def _connect_dock_signals(self):
        """Find the dock wrapping CTA Controls and sync Traces & Metrics visibility with it."""
        p = self.parent()
        for _ in range(10):
            if p is None:
                break
            cls_name = type(p).__name__
            if cls_name in ('QtViewerDockWidget', 'QDockWidget'):
                try:
                    p.visibilityChanged.connect(self._on_cta_dock_visibility)
                except Exception:
                    pass
                return
            try:
                p = p.parent()
            except Exception:
                break

    def _on_cta_dock_visibility(self, visible):
        """When CTA Controls dock is hidden/shown, sync the Traces & Metrics dock."""
        dock = getattr(self, '_results_dock', None)
        if dock is None:
            return
        try:
            if visible:
                dock.show()
            else:
                dock.hide()
        except RuntimeError:
            pass

    # ------------------------------------------------------------------
    # Dark / Light theme
    # ------------------------------------------------------------------

    def _on_napari_theme_changed(self, event=None):
        theme = getattr(self.viewer, 'theme', 'dark')
        self._theme = theme
        self._apply_theme(theme)

    def _apply_header_theme(self, theme: str = 'dark'):
        if theme == 'light':
            bg  = 'qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #e8ecf8,stop:1 #dde3f5)'
            bdr = '#5c7cfa'
            tc  = '#1e2340'
            sc  = '#5060a0'
        else:
            bg  = 'qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #252840,stop:1 #1e2130)'
            bdr = '#5c7cfa'
            tc  = '#90caf9'
            sc  = '#5a6488'
        self._header_widget.setStyleSheet(
            f"QWidget {{ background: {bg}; border-bottom: 2px solid {bdr}; }}"
        )
        self.lbl_title.setStyleSheet(
            f"font-size: 13px; font-weight: 700; color: {tc}; "
            "letter-spacing: 0.5px; background: transparent; border: none;"
        )
        self.lbl_current_file.setStyleSheet(
            f"font-size: 10px; color: {sc}; background: transparent; border: none;"
        )

    def _apply_theme(self, theme: str = 'dark'):
        self._theme = theme
        self.setStyleSheet(_PANEL_STYLE_LIGHT if theme == 'light' else _PANEL_STYLE_DARK)
        self._apply_header_theme(theme)
        for sec in self._all_sections_all:
            sec.apply_theme(theme)
        if hasattr(self, 'results_widget'):
            self.results_widget.apply_theme(theme)
        self._rebuild_layer_controls()

    # ------------------------------------------------------------------
    # Layer Controls (section 6)
    # ------------------------------------------------------------------

    def _rebuild_layer_controls(self):
        while self._layer_ctrl_layout.count():
            item = self._layer_ctrl_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

        KNOWN = ('Pulsatility', 'Wave Map', 'Clusters (HDBSCAN)', 'Clusters (NCC)', 'Clusters (SimCLR)', 'Selection')
        present = [n for n in KNOWN if n in self.viewer.layers]

        if not present:
            lbl = QLabel("Run analysis to populate layers")
            lbl.setStyleSheet("font-style: italic; font-size: 11px;")
            self._layer_ctrl_layout.addWidget(lbl)
            return

        from qtpy.QtWidgets import QSlider
        for name in present:
            layer = self.viewer.layers[name]

            row = QWidget()
            row_lay = QHBoxLayout(row)
            row_lay.setContentsMargins(0, 1, 0, 1)
            row_lay.setSpacing(6)

            chk = QCheckBox(name)
            chk.setChecked(layer.visible)
            chk.toggled.connect(lambda v, n=name: self._set_layer_visible(n, v))
            row_lay.addWidget(chk, 1)

            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(int(layer.opacity * 100))
            slider.setFixedWidth(70)
            slider.setToolTip("Opacity")
            slider.valueChanged.connect(
                lambda v, n=name: self._set_layer_opacity(n, v / 100)
            )
            row_lay.addWidget(slider)

            self._layer_ctrl_layout.addWidget(row)

    def _set_layer_visible(self, name: str, visible: bool):
        if name in self.viewer.layers:
            self.viewer.layers[name].visible = visible

    def _set_layer_opacity(self, name: str, value: float):
        if name in self.viewer.layers:
            self.viewer.layers[name].opacity = value

    def _layers_all_on(self):
        for layer in self.viewer.layers:
            layer.visible = True
        self._rebuild_layer_controls()

    def _layers_overlays_only(self):
        raw_name = os.path.basename(self.last_path) if self.last_path else None
        for layer in self.viewer.layers:
            layer.visible = layer.name != raw_name
        self._rebuild_layer_controls()

    def _layers_raw_only(self):
        raw_name = os.path.basename(self.last_path) if self.last_path else None
        for layer in self.viewer.layers:
            layer.visible = layer.name == raw_name
        self._rebuild_layer_controls()

    def _on_conversion_done(self):
        self.btn_vsi.setEnabled(True)
        self.lbl_vsi.setText("Conversion Complete!")
        QMessageBox.information(self, "Done", "Batch conversion finished.")
