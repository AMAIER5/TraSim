"""tests/test_issue152_153.py

Issue #152: the exported mechanism_optimized.csv is written in
the CSV convention of the input files (German semicolon/comma
when any input file uses it, international otherwise) - also in
the two-curve modes (mixed brake, pivot shift).

Issue #153: the two target curves are named generically
("Zielkurve 1" / "Zielkurve 2", files curve1.csv / curve2.csv)
instead of "ungebremst" / "gebremst".
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gui.mixed_brake_workflow import (
    MixedBrakeSettings,
    load_mixed_brake_inputs,
    mixed_brake_parameter_template,
    run_mixed_brake_optimization,
)
from gui.pivot_shift_workflow import (
    PivotShiftSettings,
    load_pivot_shift_inputs,
    pivot_shift_parameter_template,
    pivot_shift_result_report,
    run_pivot_shift_optimization,
)
from mechanism_io.csv_convention import (
    GERMAN,
    INTERNATIONAL,
    output_convention_for,
)
from tests.pivot_shift_fixture import (
    PIVOT_SHIFT_MECHANISM_CSV,
    pivot_shift_mechanism_file,
)

EXAMPLES_DIR = Path(__file__).parent.parent / "examples"


def _to_german(text: str) -> str:
    """Convert an international example CSV to the German
    convention (semicolon delimiter, comma decimal)."""
    lines = text.rstrip("\n").splitlines()
    return (
        "\n".join(
            ";".join(
                cell.replace(".", ",") for cell in line.split(",")
            )
            for line in lines
        )
        + "\n"
    )


def _pivot_shift_csvs(german: bool):
    mechanism = PIVOT_SHIFT_MECHANISM_CSV
    unbraked = (
        EXAMPLES_DIR / "target_curve_unbraked.csv"
    ).read_text(encoding="utf-8")
    braked = (
        EXAMPLES_DIR / "target_curve_braked.csv"
    ).read_text(encoding="utf-8")
    if german:
        return (
            _to_german(mechanism),
            _to_german(unbraked),
            _to_german(braked),
        )
    return mechanism, unbraked, braked


def _mixed_csvs(german: bool):
    mechanism = (
        EXAMPLES_DIR / "mixed_brake_mechanism.csv"
    ).read_text(encoding="utf-8")
    unbraked = (
        EXAMPLES_DIR / "target_curve_unbraked.csv"
    ).read_text(encoding="utf-8")
    braked = (
        EXAMPLES_DIR / "target_curve_braked.csv"
    ).read_text(encoding="utf-8")
    if german:
        return (
            _to_german(mechanism),
            _to_german(unbraked),
            _to_german(braked),
        )
    return mechanism, unbraked, braked


# ----------------------------------------------------------------------
# Issue #152: export convention follows the input files
# ----------------------------------------------------------------------


def test_output_convention_for_any_german_input(tmp_path):
    german = tmp_path / "german.csv"
    german.write_text("a;b\n1;2,5\n", encoding="utf-8")
    intl = tmp_path / "intl.csv"
    intl.write_text("a,b\n1,2.5\n", encoding="utf-8")
    assert output_convention_for(german, intl) == GERMAN
    assert output_convention_for(intl) == INTERNATIONAL
    assert output_convention_for(intl, intl) == INTERNATIONAL


def test_pivot_shift_inputs_carry_output_convention():
    for german in (False, True):
        mechanism, unbraked, braked = _pivot_shift_csvs(german)
        inputs = load_pivot_shift_inputs(
            mechanism,
            unbraked,
            braked,
            motion_start_deg=-10.0,
            motion_travel_deg=20.0,
            motion_step_deg=2.0,
        )
        assert inputs.output_convention == (
            GERMAN if german else INTERNATIONAL
        )


def test_mixed_brake_inputs_carry_output_convention():
    for german in (False, True):
        mechanism, unbraked, braked = _mixed_csvs(german)
        inputs = load_mixed_brake_inputs(
            mechanism,
            unbraked,
            braked,
        )
        assert inputs.output_convention == (
            GERMAN if german else INTERNATIONAL
        )


def _assert_german_csv(text: str):
    header = text.splitlines()[0]
    assert ";" in header
    assert "," not in header
    # decimal commas in the data rows
    assert any(
        "," in line for line in text.splitlines()[1:]
    )


def test_pivot_shift_result_csv_uses_input_convention_german():
    mechanism, unbraked, braked = _pivot_shift_csvs(True)
    inputs = load_pivot_shift_inputs(
        mechanism,
        unbraked,
        braked,
        motion_start_deg=-10.0,
        motion_travel_deg=20.0,
        motion_step_deg=2.0,
    )
    settings = PivotShiftSettings(
        population_size=10,
        children_count=8,
        selection_count=4,
        max_generations=2,
        stagnation_limit=5,
        workers=1,
        seed=42,
    )
    result = run_pivot_shift_optimization(
        inputs,
        pivot_shift_parameter_template(inputs),
        settings,
    )
    assert result.mechanism_csv
    _assert_german_csv(result.mechanism_csv)


def test_pivot_shift_result_csv_uses_input_convention_intl():
    mechanism, unbraked, braked = _pivot_shift_csvs(False)
    inputs = load_pivot_shift_inputs(
        mechanism,
        unbraked,
        braked,
        motion_start_deg=-10.0,
        motion_travel_deg=20.0,
        motion_step_deg=2.0,
    )
    settings = PivotShiftSettings(
        population_size=10,
        children_count=8,
        selection_count=4,
        max_generations=2,
        stagnation_limit=5,
        workers=1,
        seed=42,
    )
    result = run_pivot_shift_optimization(
        inputs,
        pivot_shift_parameter_template(inputs),
        settings,
    )
    header = result.mechanism_csv.splitlines()[0]
    assert header.startswith("id,")


def test_mixed_brake_result_csv_uses_input_convention_german():
    mechanism, unbraked, braked = _mixed_csvs(True)
    inputs = load_mixed_brake_inputs(
        mechanism,
        unbraked,
        braked,
    )
    settings = MixedBrakeSettings(
        population_size=8,
        children_count=6,
        selection_count=3,
        max_generations=2,
        workers=1,
        seed=42,
    )
    result = run_mixed_brake_optimization(
        inputs,
        mixed_brake_parameter_template(inputs),
        settings,
    )
    assert result.mechanism_csv
    _assert_german_csv(result.mechanism_csv)


# ----------------------------------------------------------------------
# Issue #153: generic target curve naming
# ----------------------------------------------------------------------


def test_pivot_shift_report_uses_generic_curve_labels():
    html = pivot_shift_result_report(
        input_angles_deg=(-10.0, 0.0, 10.0),
        unbraked_target_deg=(-9.0, 0.0, 12.0),
        unbraked_actual_deg=(-9.0, 0.0, 12.0),
        braked_target_deg=(-25.0, 0.0, 30.0),
        braked_actual_deg=(-25.0, 0.0, 30.0),
    )
    assert "Soll Zielkurve 1" in html
    assert "Soll Zielkurve 2" in html
    assert "Ist Zielkurve 1" in html
    assert "Ist Zielkurve 2" in html
    assert "ungebremst" not in html
    assert "gebremst" not in html


def test_gui_uploaders_use_generic_curve_names():
    source = (
        Path(__file__).parent.parent / "gui" / "app.py"
    ).read_text(encoding="utf-8")
    assert "Zielkurve 1 (curve1.csv)" in source
    assert "Zielkurve 2 (curve2.csv)" in source
    assert "Zielkurve ungebremst" not in source
    assert "Zielkurve voll gebremst" not in source
