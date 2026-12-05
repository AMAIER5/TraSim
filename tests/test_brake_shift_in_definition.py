"""tests/test_brake_shift_in_definition.py

The brake actuation (pivot shift) of an optimized mechanism is
stored INSIDE the mechanism definition: optional per-axis
``brake_shift_x/y/z`` CSV columns on the shifted lever pair.
A reloaded optimized mechanism.csv therefore carries its braked
state, the preview can rebuild it, and a new optimization starts
from the stored displacement.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gui.pivot_shift_workflow import (
    PivotShiftSettings,
    load_pivot_shift_inputs,
    pivot_shift_inputs_from_parts,
    pivot_shift_parameter_template,
    run_pivot_shift_optimization,
)
from mechanics.pivot_shift_builder import PivotShiftBuilder
from mechanism_io.csv_reader import CsvReader
from mechanism_io.csv_writer import CsvWriter
from optimization.csv_parameter_factory import (
    CsvParameterFactory,
)
from tests.pivot_shift_fixture import (
    PIVOT_SHIFT_MECHANISM_CSV,
    pivot_shift_mechanism_file,
)

EXAMPLES_DIR = Path(__file__).parent.parent / "examples"

MECHANISM = """id,length_min,length_max,length_start,angle_min,angle_max,angle_start,pivot_x,pivot_y,pivot_z,axis_x,axis_y,axis_z,driver,coupled,pivot_on,pivot_x_min,pivot_x_max,pivot_y_min,pivot_y_max
1,40,100,60,-12,12,0,-60,0,0,0,0,1,,3,,-75,-45,-15,10
2,40,200,100,-120,120,0,100,60,0,0,0,1,1,,,85,115,45,75
3,40,100,60,-30,30,0,-60,0,0,0,0,1,,1,,,,,
"""

TARGET_CURVE = """input_angle,output_angle
-10,-9
0,0
10,12
20,24
"""


def _definition_with_shift(tmp_path, shift=(3.0, -4.0, 25.0)):
    text = MECHANISM.rstrip("\n").splitlines()
    header = text[0] + ",brake_shift_x,brake_shift_y,brake_shift_z"
    rows = []
    for line in text[1:]:
        lever_id = int(line.split(",")[0])
        values = (
            ",".join(str(component) for component in shift)
            if lever_id in (1, 3)
            else ",,,"
        )
        rows.append(line + "," + values)
    path = tmp_path / "mechanism.csv"
    path.write_text(
        "\n".join([header, *rows]) + "\n",
        encoding="utf-8",
    )
    return path


def test_reader_parses_brake_shift_columns(tmp_path):
    definition = CsvReader.read_mechanism(
        _definition_with_shift(tmp_path),
    )
    assert definition.get_lever(1).brake_shift == (
        3.0,
        -4.0,
        25.0,
    )
    assert definition.get_lever(3).brake_shift == (
        3.0,
        -4.0,
        25.0,
    )
    assert definition.get_lever(2).brake_shift is None
    assert definition.get_lever(1).has_brake_shift
    assert not definition.get_lever(2).has_brake_shift


def test_reader_without_columns_keeps_none(tmp_path):
    path = tmp_path / "mechanism.csv"
    path.write_text(MECHANISM, encoding="utf-8")
    definition = CsvReader.read_mechanism(path)
    for lever in definition.levers:
        assert lever.brake_shift is None
        assert not lever.has_brake_shift


def test_reader_partial_shift_counts_missing_axes_as_zero(
    tmp_path,
):
    text = MECHANISM.rstrip("\n").splitlines()
    header = text[0] + ",brake_shift_x,brake_shift_y,brake_shift_z"
    rows = []
    for line in text[1:]:
        values = (
            "5,,7"
            if line.startswith("1,")
            else ",,,"
        )
        rows.append(line + "," + values)
    path = tmp_path / "mechanism.csv"
    path.write_text(
        "\n".join([header, *rows]) + "\n",
        encoding="utf-8",
    )
    definition = CsvReader.read_mechanism(path)
    assert definition.get_lever(1).brake_shift == (
        5.0,
        0.0,
        7.0,
    )


def test_writer_roundtrip_keeps_brake_shift(tmp_path):
    path = _definition_with_shift(tmp_path)
    original = CsvReader.read_mechanism(path)
    output = tmp_path / "out.csv"
    CsvWriter.write_mechanism(original, output)
    restored = CsvReader.read_mechanism(output)
    for before, after in zip(
        original.levers,
        restored.levers,
    ):
        assert after.brake_shift == before.brake_shift
        assert after.has_brake_shift == before.has_brake_shift
    assert "brake_shift_x" in output.read_text(
        encoding="utf-8",
    ).splitlines()[0]


def test_writer_omits_columns_without_brake_shift(tmp_path):
    path = tmp_path / "mechanism.csv"
    path.write_text(MECHANISM, encoding="utf-8")
    original = CsvReader.read_mechanism(path)
    output = tmp_path / "out.csv"
    CsvWriter.write_mechanism(original, output)
    header = output.read_text(encoding="utf-8").splitlines()[0]
    assert "brake_shift_x" not in header
    restored = CsvReader.read_mechanism(output)
    assert all(
        lever.brake_shift is None
        for lever in restored.levers
    )


def test_builder_definition_shift_and_build_braked(tmp_path):
    shift = (3.0, -4.0, 25.0)
    definition = CsvReader.read_mechanism(
        _definition_with_shift(tmp_path, shift),
    )
    builder = PivotShiftBuilder(
        definition,
        shift_lever_id=1,
    )
    assert builder.definition_shift == shift
    braked = builder.build_braked()
    explicit = builder.build(shift)
    for braked_lever, explicit_lever in zip(
        braked.levers,
        explicit.levers,
    ):
        assert braked_lever.lever.pivot == (
            explicit_lever.lever.pivot
        )


def test_builder_definition_shift_defaults_to_zero(tmp_path):
    path = tmp_path / "mechanism.csv"
    path.write_text(MECHANISM, encoding="utf-8")
    builder = PivotShiftBuilder(
        CsvReader.read_mechanism(path),
        shift_lever_id=1,
    )
    assert builder.definition_shift == (0.0, 0.0, 0.0)


def test_factory_starts_shift_at_stored_value(tmp_path):
    definition = CsvReader.read_mechanism(
        _definition_with_shift(tmp_path, (3.0, -4.0, 5.0)),
    )
    template = CsvParameterFactory.create_pivot_shift(
        definition,
        shift_lever_id=1,
    )
    values = template.values()
    assert values["lever.1.shift.x"] == pytest.approx(3.0)
    assert values["lever.1.shift.y"] == pytest.approx(-4.0)
    assert values["lever.1.shift.z"] == pytest.approx(5.0)


def test_factory_clamps_stored_shift_into_room(tmp_path):
    # stored shift.x = 100 exceeds the room [pivot_x_min -
    # pivot_x, pivot_x_max - pivot_x] = [-15, 15]
    definition = CsvReader.read_mechanism(
        _definition_with_shift(tmp_path, (100.0, 0.0, 0.0)),
    )
    template = CsvParameterFactory.create_pivot_shift(
        definition,
        shift_lever_id=1,
    )
    parameter = template.get("lever.1.shift.x")
    assert parameter.value == pytest.approx(15.0)


def test_factory_without_stored_shift_starts_at_zero(tmp_path):
    path = tmp_path / "mechanism.csv"
    path.write_text(MECHANISM, encoding="utf-8")
    template = CsvParameterFactory.create_pivot_shift(
        CsvReader.read_mechanism(path),
        shift_lever_id=1,
    )
    values = template.values()
    assert values["lever.1.shift.x"] == 0.0
    assert values["lever.1.shift.y"] == 0.0
    assert values["lever.1.shift.z"] == 0.0


def _inputs():
    mechanism = PIVOT_SHIFT_MECHANISM_CSV
    unbraked = (
        EXAMPLES_DIR / "target_curve_unbraked.csv"
    ).read_text(encoding="utf-8")
    braked = (
        EXAMPLES_DIR / "target_curve_braked.csv"
    ).read_text(encoding="utf-8")
    return load_pivot_shift_inputs(
        mechanism,
        unbraked,
        braked,
        motion_start_deg=-10.0,
        motion_travel_deg=20.0,
        motion_step_deg=2.0,
    )


def test_optimization_result_csv_carries_brake_shift(tmp_path):
    inputs = _inputs()
    template = pivot_shift_parameter_template(inputs)
    settings = PivotShiftSettings(
        population_size=10,
        children_count=8,
        selection_count=4,
        max_generations=3,
        stagnation_limit=5,
        workers=1,
        seed=42,
    )
    result = run_pivot_shift_optimization(
        inputs,
        template,
        settings,
    )
    assert result.mechanism_csv
    assert "brake_shift_x" in result.mechanism_csv.splitlines()[0]
    path = tmp_path / "mechanism.csv"
    path.write_text(result.mechanism_csv, encoding="utf-8")
    reloaded = CsvReader.read_mechanism(path)
    # the shifted pair carries the achieved displacement, so
    # the braked state is rebuildable from the CSV alone
    for lever_id in (1, 3):
        assert reloaded.get_lever(lever_id).brake_shift == (
            pytest.approx(result.shift_mm[0]),
            pytest.approx(result.shift_mm[1]),
            pytest.approx(result.shift_mm[2]),
        )
    builder = PivotShiftBuilder(
        reloaded,
        shift_lever_id=1,
    )
    assert builder.definition_shift == (
        pytest.approx(result.shift_mm[0]),
        pytest.approx(result.shift_mm[1]),
        pytest.approx(result.shift_mm[2]),
    )
    # a follow-up optimization starts from the stored shift
    next_inputs = pivot_shift_inputs_from_parts(
        reloaded,
        inputs.unbraked,
        inputs.braked,
        shift_lever_id=1,
        motion_start_deg=-10.0,
        motion_travel_deg=20.0,
        motion_step_deg=2.0,
        input_angles=inputs.input_angles,
    )
    next_template = pivot_shift_parameter_template(
        next_inputs,
    )
    values = next_template.values()
    assert values["lever.1.shift.x"] == pytest.approx(
        result.shift_mm[0]
    )


def test_issue180_brake_shift_survives_gui_table_roundtrip():
    """Issue #180: a ``brake_shift`` loaded from mechanism.csv
    must survive the GUI table round-trip
    (``with_mechanism_levers``) and a manual edit of the
    brake_shift cells must flow into the rebuilt definition."""
    import math

    from gui.workflow import load_inputs, with_mechanism_levers

    mechanism_with_shift = (
        MECHANISM.replace(
            "pivot_x_min,pivot_x_max,pivot_y_min,pivot_y_max\n",
            "pivot_x_min,pivot_x_max,pivot_y_min,pivot_y_max,"
            "brake_shift_x,brake_shift_y,brake_shift_z\n",
        ).replace(
            "1,40,100,60,-12,12,0,-60,0,0,0,0,1,,3,,-75,-45,-15,10\n",
            "1,40,100,60,-12,12,0,-60,0,0,0,0,1,,3,,"
            "-75,-45,-15,10,0.5,-5.0,17.0\n",
        )
    )
    inputs = load_inputs(mechanism_with_shift, TARGET_CURVE)
    assert inputs.definition.get_lever(1).brake_shift == (
        0.5,
        -5.0,
        17.0,
    )

    def to_rows(definition):
        return [
            {
                "id": lever.id,
                "length_min": lever.length_min,
                "length_max": lever.length_max,
                "length": lever.length_start,
                "angle_min": math.degrees(lever.angle_min),
                "angle_max": math.degrees(lever.angle_max),
                "angle": math.degrees(lever.angle_start),
                "pivot_x": lever.pivot.x,
                "pivot_y": lever.pivot.y,
                "pivot_z": lever.pivot.z,
                "axis_x": lever.axis.x,
                "axis_y": lever.axis.y,
                "axis_z": lever.axis.z,
                "driver": lever.driver,
                "coupled": lever.coupled,
                "pivot_on": lever.pivot_on,
                "pivot_x_min": lever.pivot_x_min,
                "pivot_x_max": lever.pivot_x_max,
                "pivot_y_min": lever.pivot_y_min,
                "pivot_y_max": lever.pivot_y_max,
                "brake_shift_x": (
                    lever.brake_shift[0]
                    if lever.brake_shift is not None
                    else None
                ),
                "brake_shift_y": (
                    lever.brake_shift[1]
                    if lever.brake_shift is not None
                    else None
                ),
                "brake_shift_z": (
                    lever.brake_shift[2]
                    if lever.brake_shift is not None
                    else None
                ),
            }
            for lever in definition.levers
        ]

    rows = to_rows(inputs.definition)
    rebuilt = with_mechanism_levers(inputs, rows)
    assert rebuilt.definition.get_lever(1).brake_shift == (
        0.5,
        -5.0,
        17.0,
    )

    # manual edit of the brake_shift cell (as the pivot shift
    # table in the GUI does) must reach the rebuilt definition
    rows[0]["brake_shift_x"] = 0.9
    edited = with_mechanism_levers(inputs, rows)
    assert edited.definition.get_lever(1).brake_shift == (
        0.9,
        -5.0,
        17.0,
    )


def test_issue180_preview_shows_braked_state_from_csv_shift():
    """Issue #180: the start-mechanism preview must rebuild the
    braked position from a brake_shift imported from
    mechanism.csv, so initial and optimized can be compared."""
    from gui.pivot_shift_workflow import (
        pivot_shift_preview,
    )

    mechanism_with_shift = (
        MECHANISM.replace(
            "pivot_x_min,pivot_x_max,pivot_y_min,pivot_y_max\n",
            "pivot_x_min,pivot_x_max,pivot_y_min,pivot_y_max,"
            "brake_shift_x,brake_shift_y,brake_shift_z\n",
        ).replace(
            "1,40,100,60,-12,12,0,-60,0,0,0,0,1,,3,,-75,-45,-15,10\n",
            "1,40,100,60,-12,12,0,-60,0,0,0,0,1,,3,,"
            "-75,-45,-15,10,0.5,-5.0,17.0\n",
        )
    )
    unbraked = (EXAMPLES_DIR / "target_curve_unbraked.csv").read_text(
        encoding="utf-8"
    )
    braked = (EXAMPLES_DIR / "target_curve_braked.csv").read_text(
        encoding="utf-8"
    )
    inputs = load_pivot_shift_inputs(
        mechanism_with_shift,
        unbraked,
        braked,
        shift_lever_id=1,
    )
    html = pivot_shift_preview(
        inputs,
        pivot_shift_parameter_template(inputs),
    )
    assert "gebremst" in html
