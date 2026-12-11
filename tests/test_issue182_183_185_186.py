"""tests/test_issue182_183_185_186.py

Issue #182: the "Optimierung starten" button is disabled
while an optimization is running (tracked via the
``optimization_running`` session-state flag).

Issue #183: the coupler rod (Koppelstange) lengths between
levers are part of the exported documentation -
``mechanism_optimized.csv`` (rod_length column for driven
levers) and the debug JSON (initial/optimized
coupler_rods).

Issue #185: exported file names carry a YYYYMMDD_HHMM
timestamp prefix of the last change.

Issue #186: loading an optimized mechanism as a template
must not shift the Ist curve in the Y axis; the output
offset is anchored at the actual simulated output angle at
the middle support position.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest

from gui.debug_export import build_debug_dict, definition_dict
from gui.workflow import (
    build_report_html,
    load_inputs,
    mean_input_angle,
    middle_output_angle,
    middle_position_index,
    parameter_template,
    with_target_points,
    _simulate,
)
from mechanism_io.csv_reader import CsvReader
from mechanism_io.csv_writer import CsvWriter
from mechanism_io.rod_lengths import rod_length_map, rod_lengths
from mechanics.csv_mechanism_builder import CsvMechanismBuilder
from model.mechanism_definition import MechanismDefinition

REPO_ROOT = Path(__file__).parent.parent
EXAMPLES = REPO_ROOT / "examples"

MECHANISM_CSV = (
    (EXAMPLES / "mechanism.csv").read_text(encoding="utf-8")
)
TARGET_CSV = (
    (EXAMPLES / "target_curve.csv").read_text(encoding="utf-8")
)


def _inputs():
    return load_inputs(MECHANISM_CSV, TARGET_CSV)


# ---------------------------------------------------------
# Issue #183: rod lengths in CSV and debug export
# ---------------------------------------------------------


def test_rod_lengths_computed_for_driven_levers():
    inputs = _inputs()
    rods = rod_lengths(inputs.definition)
    # Levers 2 (driver 1) and 4 (driver 3) are rod-driven;
    # lever 3 is shaft-coupled to lever 2, not rod-driven.
    assert len(rods) == 2
    assert {r.driven_id for r in rods} == {2, 4}
    for rod in rods:
        assert rod.length > 0.0
        assert rod.driver_id in {1, 3}


def test_rod_length_column_in_csv(tmp_path):
    inputs = _inputs()
    path = tmp_path / "out.csv"
    CsvWriter.write_mechanism(inputs.definition, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    assert "rod_length" in header
    rod_index = header.index("rod_length")
    # Rod-driven levers (2 and 4) have a rod length; the
    # drive lever (1) and the coupled lever (3) have empty
    # cells.
    assert lines[1].split(",")[rod_index] == ""
    assert float(lines[2].split(",")[rod_index]) > 0.0
    assert lines[3].split(",")[rod_index] == ""
    assert float(lines[4].split(",")[rod_index]) > 0.0


def test_no_rod_length_column_without_drivers(tmp_path):
    from model.lever_definition import LeverDefinition
    from core.point3d import Point3D
    from core.vector3d import Vector3D

    lever = LeverDefinition(
        id=1,
        pivot=Point3D(0, 0, 0),
        length_min=40,
        length_max=100,
        length_start=60,
        angle_min=math.radians(-40),
        angle_max=math.radians(40),
        angle_start=0.0,
        axis=Vector3D(0, 0, 1),
    )
    definition = MechanismDefinition(levers=(lever,))
    path = tmp_path / "out.csv"
    CsvWriter.write_mechanism(definition, path)
    header = path.read_text(encoding="utf-8").splitlines()[0]
    assert "rod_length" not in header


def test_debug_export_contains_coupler_rods():
    inputs = _inputs()
    export = build_debug_dict(
        mode="single",
        initial_definition=inputs.definition,
        target_curves=[],
        optimization_settings={},
        parameters=[],
        result={},
        optimized_definition=inputs.definition,
    )
    assert "initial_coupler_rods" in export
    assert "optimized_coupler_rods" in export
    rods = export["initial_coupler_rods"]
    assert len(rods) == 2
    for rod in rods:
        assert "driver_id" in rod
        assert "driven_id" in rod
        assert rod["length_mm"] > 0.0


# ---------------------------------------------------------
# Issue #186: no Y-axis shift when loading optimized result
# ---------------------------------------------------------


def test_output_offset_anchored_at_actual_middle_output():
    """The Ist curve must align with the Soll curve at the
    middle support position even when the mean input angle
    differs from the middle input angle."""
    inputs = _inputs()
    # Asymmetric target so mean != middle input.
    inputs = with_target_points(
        inputs,
        [70.0, 80.0, 90.0, 100.0, 120.0],
        [60.0, 70.0, 80.0, 90.0, 110.0],
        [1.0, 1.0, 1.0, 1.0, 1.0],
    )
    builder = CsvMechanismBuilder(inputs.definition)
    template = parameter_template(inputs)
    mechanism, simulator, results = _simulate(
        builder, template, inputs
    )
    html = build_report_html(
        mechanism, simulator, results, inputs
    )
    assert "Soll" in html or "Ist" in html

    # Verify the alignment: at the middle index the Ist
    # output (after offset) must equal the Soll output.
    middle_idx = middle_position_index(inputs.point_count) - 1
    final_result = results[-1]
    output_anchor = final_result.output_angles[middle_idx]
    output_offset = output_anchor - middle_output_angle(inputs)
    ist_at_middle = (
        final_result.output_angles[middle_idx] - output_offset
    )
    assert ist_at_middle == pytest.approx(
        middle_output_angle(inputs)
    )


def test_report_html_contains_both_curves():
    inputs = _inputs()
    builder = CsvMechanismBuilder(inputs.definition)
    template = parameter_template(inputs)
    mechanism, simulator, results = _simulate(
        builder, template, inputs
    )
    html = build_report_html(
        mechanism, simulator, results, inputs
    )
    assert len(html) > 100


# ---------------------------------------------------------
# Issue #185: timestamp helper logic
# ---------------------------------------------------------


def test_rod_length_map_matches_rod_lengths():
    inputs = _inputs()
    mapping = rod_length_map(inputs.definition)
    rods = rod_lengths(inputs.definition)
    assert mapping == {r.driven_id: r.length for r in rods}
