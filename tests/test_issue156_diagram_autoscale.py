"""tests/test_issue156_diagram_autoscale.py

Issue #156: the diagrams (mechanism / target-vs-actual curves)
must show the complete data immediately; the initial axis ranges
may not be restricted to the "Soll" (target) series, otherwise
the plot is clipped until the user presses autoscale.
"""

from __future__ import annotations

import math

from analysis.curve_plotter import CurvePlotter


def _plotter() -> CurvePlotter:
    plotter = CurvePlotter(title="test")
    plotter.add_target_curve(
        tuple(math.radians(a) for a in (-10.0, 0.0, 10.0)),
        tuple(math.radians(a) for a in (-5.0, 0.0, 5.0)),
        label="Soll Zielkurve 1",
    )
    # the actual curve extends far beyond the target range
    plotter.add_actual_curve(
        tuple(math.radians(a) for a in (-40.0, 0.0, 40.0)),
        tuple(math.radians(a) for a in (-120.0, 0.0, 120.0)),
        label="Ist Zielkurve 1",
    )
    return plotter


def test_axis_ranges_cover_actual_curves_too():
    data = _plotter().build_data()
    x_range = data["curve_x_range"]
    y_range = data["curve_y_range"]
    assert x_range is not None and y_range is not None
    # the actual curve reaches +-120 deg output: the initial
    # y range must include it (plus padding), not stop at the
    # target's +-5 deg
    assert y_range[0] <= -120.0
    assert y_range[1] >= 120.0
    assert x_range[0] <= -40.0
    assert x_range[1] >= 40.0


def test_axis_ranges_are_padded_beyond_the_data():
    data = _plotter().build_data()
    y_range = data["curve_y_range"]
    assert y_range[0] < -120.0
    assert y_range[1] > 120.0


def test_empty_plot_has_no_range_and_autoranges():
    plotter = CurvePlotter(title="empty")
    data = plotter.build_data()
    assert data["curve_x_range"] is None
    assert data["curve_y_range"] is None


def test_template_uses_preset_ranges_with_all_series_fallback():
    html = _plotter().build_html()
    assert "curve_x_range" in html
    assert "curve_y_range" in html
    assert "axisRange" in html
    # the old Soll-only range helper is gone
    assert "targetRange" not in html
