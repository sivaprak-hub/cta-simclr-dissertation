"""CTA-SimCLR widget package."""

from .styles import _PANEL_STYLE, _PANEL_STYLE_DARK, _PANEL_STYLE_LIGHT
from .components import _screen_geom, VsiConverterWorker, CollapsibleSection, GraphWindow
from .results import ResultsWidget
from .controls import CalciumControls


def main():
    import napari
    viewer = napari.Viewer(title="Calcium Transient Analyzer — SimCLR Enhanced")
    ctrl = CalciumControls(viewer)
    viewer.window.add_dock_widget(ctrl, area='right', name='CTA Controls')
    napari.run()


__all__ = [
    '_PANEL_STYLE', '_PANEL_STYLE_DARK', '_PANEL_STYLE_LIGHT',
    '_screen_geom', 'VsiConverterWorker', 'CollapsibleSection', 'GraphWindow',
    'ResultsWidget', 'CalciumControls', 'main',
]
