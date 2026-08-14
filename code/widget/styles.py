_PANEL_STYLE_DARK = """
QWidget { background: #1e2130; color: #dce1f0; font-size: 12px; }
QScrollArea, QScrollArea > QWidget > QWidget { background: #1e2130; border: none; }
QScrollBar:vertical {
    background: #181926; width: 6px; border-radius: 3px; margin: 0;
}
QScrollBar::handle:vertical { background: #404870; border-radius: 3px; min-height: 20px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }

QPushButton {
    background: #272b42; color: #c8d0ec; border: 1px solid #3a3e58;
    border-radius: 5px; padding: 5px 10px; min-height: 24px; font-size: 11px;
}
QPushButton:hover  { background: #343857; border-color: #5a6088; color: #e8ecff; }
QPushButton:pressed  { background: #1d2035; }
QPushButton:disabled { color: #3e4260; background: #1e2030; border-color: #282c40; }

QComboBox {
    background: #232640; border: 1px solid #3a3e58; border-radius: 4px;
    padding: 3px 8px; color: #c8d0ec; min-height: 22px;
}
QComboBox:hover { border-color: #5a6088; }
QComboBox::drop-down { border: none; width: 16px; }
QComboBox QAbstractItemView {
    background: #232640; border: 1px solid #3a3e58;
    selection-background-color: #3d4570; color: #c8d0ec; outline: none;
}

QSpinBox, QDoubleSpinBox {
    background: #232640; border: 1px solid #3a3e58; border-radius: 4px;
    padding: 3px 24px 3px 6px; color: #c8d0ec; min-height: 22px;
}
QSpinBox:hover, QDoubleSpinBox:hover { border-color: #5a6088; }
QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border; subcontrol-position: top right;
    width: 18px; background: #2a2e48;
    border-left: 1px solid #3a3e58; border-bottom: 1px solid #3a3e58;
    border-top-right-radius: 4px;
}
QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border; subcontrol-position: bottom right;
    width: 18px; background: #2a2e48;
    border-left: 1px solid #3a3e58;
    border-bottom-right-radius: 4px;
}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover { background: #3a3e60; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { width: 7px; height: 7px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { width: 7px; height: 7px; }

QListWidget {
    background: #171a2c; border: 1px solid #3a3e58; border-radius: 4px; padding: 2px;
}
QListWidget::item          { padding: 3px 6px; border-radius: 3px; }
QListWidget::item:selected { background: #3d4570; color: #ffffff; }
QListWidget::item:hover:!selected { background: #272b42; }

QProgressBar {
    background: #171a2c; border: 1px solid #3a3e58; border-radius: 5px;
    max-height: 8px; color: transparent;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #5c6bc0, stop:1 #42a5f5);
    border-radius: 5px;
}

QCheckBox { color: #8890b0; spacing: 6px; font-size: 11px; }
QCheckBox:hover { color: #c8d0ec; }
QCheckBox::indicator {
    width: 13px; height: 13px; border: 1px solid #3a3e58; border-radius: 3px; background: #232640;
}
QCheckBox::indicator:checked { background: #5c7cfa; border-color: #5c7cfa; }

QTableWidget {
    background: #171a2c; alternate-background-color: #1d2038; color: #c8d0ec;
    border: 1px solid #3a3e58; border-radius: 4px; gridline-color: #282c45;
    selection-background-color: #3d4570; selection-color: #ffffff;
}
QHeaderView::section {
    background: #232640; color: #90caf9; border: none;
    border-right: 1px solid #3a3e58; border-bottom: 2px solid #5c7cfa;
    font-weight: 600; font-size: 10px; padding: 4px 3px;
}
QHeaderView::section:hover { background: #2d3255; }

QSplitter::handle            { background: #3a3e58; }
QSplitter::handle:horizontal { width: 2px; }
QSplitter::handle:vertical   { height: 2px; }
QLabel { background: transparent; }

QSlider::groove:horizontal { height: 4px; border-radius: 2px; background: #2e3248; }
QSlider::handle:horizontal {
    width: 10px; height: 10px; margin: -3px 0; border-radius: 5px;
    background: #5c7cfa; border: none;
}
QSlider::sub-page:horizontal { background: #5c7cfa; border-radius: 2px; }

QLabel#badge_green {
    background: #1a2e1a; border: 1px solid #2e5c2e; border-radius: 8px;
    padding: 2px 8px; color: #69db7c; font-size: 11px; font-weight: 600;
}
QLabel#badge_blue {
    background: #1a1e3a; border: 1px solid #2e3a6e; border-radius: 8px;
    padding: 2px 8px; color: #74c0fc; font-size: 11px;
}
QLabel#badge_amber {
    background: #2e2200; border: 1px solid #5c4400; border-radius: 8px;
    padding: 2px 8px; color: #ffd43b; font-size: 11px;
}
QLabel#badge_orange {
    background: #2e1800; border: 1px solid #5c3000; border-radius: 8px;
    padding: 2px 8px; color: #ff9c44; font-size: 11px;
}
QPushButton#btn_danger {
    background: #2d1a1a; border: 1px solid #5c2020; color: #e57373;
    border-radius: 5px; padding: 5px 8px;
}
QPushButton#btn_danger:hover { background: #3d2020; border-color: #8c3030; color: #ff8a80; }
QPushButton#btn_danger:pressed { background: #1d0e0e; }
QPushButton#btn_ghost {
    font-size: 11px; color: #6870a0; border: 1px dashed #333650;
    background: #1a1d2e; border-radius: 4px;
}
QPushButton#btn_ghost:hover { color: #9090c0; border-color: #5060a0; background: #1e2138; }
"""

_PANEL_STYLE = _PANEL_STYLE_DARK

_PANEL_STYLE_LIGHT = """
QWidget { background: #f5f6fa; color: #1e2340; font-size: 12px; }
QScrollArea, QScrollArea > QWidget > QWidget { background: #f5f6fa; border: none; }
QScrollBar:vertical {
    background: #dde3f5; width: 6px; border-radius: 3px; margin: 0;
}
QScrollBar::handle:vertical { background: #a0aed0; border-radius: 3px; min-height: 20px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }

QPushButton {
    background: #e8ecf8; color: #2a3560; border: 1px solid #c0cce8;
    border-radius: 5px; padding: 5px 10px; min-height: 24px; font-size: 11px;
}
QPushButton:hover  { background: #d8e0f5; border-color: #7a8cc0; color: #1a2040; }
QPushButton:pressed  { background: #c8d4f0; }
QPushButton:disabled { color: #a0aec0; background: #edf0f8; border-color: #c8d4e8; }

QComboBox {
    background: #ffffff; border: 1px solid #c0cce8; border-radius: 4px;
    padding: 3px 8px; color: #2a3560; min-height: 22px;
}
QComboBox:hover { border-color: #7a8cc0; }
QComboBox::drop-down { border: none; width: 16px; }
QComboBox QAbstractItemView {
    background: #ffffff; border: 1px solid #c0cce8;
    selection-background-color: #d0daf8; color: #2a3560; outline: none;
}

QSpinBox, QDoubleSpinBox {
    background: #ffffff; border: 1px solid #c0cce8; border-radius: 4px;
    padding: 3px 24px 3px 6px; color: #2a3560; min-height: 22px;
}
QSpinBox:hover, QDoubleSpinBox:hover { border-color: #7a8cc0; }
QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border; subcontrol-position: top right;
    width: 18px; background: #e8ecf8;
    border-left: 1px solid #c0cce8; border-bottom: 1px solid #c0cce8;
    border-top-right-radius: 4px;
}
QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border; subcontrol-position: bottom right;
    width: 18px; background: #e8ecf8;
    border-left: 1px solid #c0cce8;
    border-bottom-right-radius: 4px;
}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover { background: #d8e0f5; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { width: 7px; height: 7px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { width: 7px; height: 7px; }

QListWidget {
    background: #ffffff; border: 1px solid #c0cce8; border-radius: 4px; padding: 2px;
}
QListWidget::item          { padding: 3px 6px; border-radius: 3px; }
QListWidget::item:selected { background: #d0daf8; color: #1a2040; }
QListWidget::item:hover:!selected { background: #e8ecf8; }

QProgressBar {
    background: #dde3f5; border: 1px solid #c0cce8; border-radius: 5px;
    max-height: 8px; color: transparent;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #5c6bc0, stop:1 #42a5f5);
    border-radius: 5px;
}

QCheckBox { color: #5060a0; spacing: 6px; font-size: 11px; }
QCheckBox:hover { color: #1e2340; }
QCheckBox::indicator {
    width: 13px; height: 13px; border: 1px solid #c0cce8; border-radius: 3px; background: #ffffff;
}
QCheckBox::indicator:checked { background: #5c7cfa; border-color: #5c7cfa; }

QTableWidget {
    background: #ffffff; alternate-background-color: #f0f4fc; color: #2a3560;
    border: 1px solid #c0cce8; border-radius: 4px; gridline-color: #dde5f5;
    selection-background-color: #d0daf8; selection-color: #1a2040;
}
QHeaderView::section {
    background: #e8ecf8; color: #3050a0; border: none;
    border-right: 1px solid #c0cce8; border-bottom: 2px solid #5c7cfa;
    font-weight: 600; font-size: 10px; padding: 4px 3px;
}
QHeaderView::section:hover { background: #d8e0f5; }

QSplitter::handle            { background: #c0cce8; }
QSplitter::handle:horizontal { width: 2px; }
QSplitter::handle:vertical   { height: 2px; }
QLabel { background: transparent; }

QSlider::groove:horizontal { height: 4px; border-radius: 2px; background: #c8d4e8; }
QSlider::handle:horizontal {
    width: 10px; height: 10px; margin: -3px 0; border-radius: 5px;
    background: #5c7cfa; border: none;
}
QSlider::sub-page:horizontal { background: #5c7cfa; border-radius: 2px; }

QLabel#badge_green {
    background: #e8f8ee; border: 1px solid #90d0a8; border-radius: 8px;
    padding: 2px 8px; color: #1a6e3a; font-size: 11px; font-weight: 600;
}
QLabel#badge_blue {
    background: #e8f0ff; border: 1px solid #90aef0; border-radius: 8px;
    padding: 2px 8px; color: #2050c0; font-size: 11px;
}
QLabel#badge_amber {
    background: #fff8e0; border: 1px solid #e0c060; border-radius: 8px;
    padding: 2px 8px; color: #7a5a00; font-size: 11px;
}
QLabel#badge_orange {
    background: #fff0e0; border: 1px solid #e0a060; border-radius: 8px;
    padding: 2px 8px; color: #7a3800; font-size: 11px;
}
QPushButton#btn_danger {
    background: #fde8e8; border: 1px solid #e0a0a0; color: #b03030;
    border-radius: 5px; padding: 5px 8px;
}
QPushButton#btn_danger:hover { background: #fcd0d0; border-color: #c06060; color: #8c2020; }
QPushButton#btn_danger:pressed { background: #f8c0c0; }
QPushButton#btn_ghost {
    font-size: 11px; color: #6070a0; border: 1px dashed #a0b0d0;
    background: #f0f4fc; border-radius: 4px;
}
QPushButton#btn_ghost:hover { color: #3050a0; border-color: #5070c0; background: #e8ecf8; }
"""
