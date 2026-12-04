"""tests/test_curve_plotter.py

Tests for the HTML visualization module.
"""

from __future__ import annotations

import json
import math
import re

import pytest

from analysis.curve_plotter import (
    CurvePlotter,
    LeverPlotLine,
    MechanismPlotState,
    mechanism_states_from_results,
    target_input_angles,
)
from analysis.target_curve import TargetCurve
from core.point3d import Point3D
from mechanics.csv_mechanism_builder import (
    CsvMechanismBuilder,
)
from mechanism_io.csv_reader import CsvReader
from optimization.parameter_set import (
    ParameterSet,
)
from simulation.mechanism_simulator import (
    MechanismSimulator,
)
from simulation.point_motion import PointMotion
from simulation.stage_simulator import (
    StageSimulator,
)


def _build_mechanism(
    example_mechanism_csv,
):
    definition = CsvReader.read_mechanism(
        example_mechanism_csv,
    )
    return (
        CsvMechanismBuilder(definition).build(
            ParameterSet(()),
        ),
        definition,
    )


def test_lever_plot_line_stores_geometry():
    lever = LeverPlotLine(
        name="Lever 1",
        pivot=Point3D(0.0, 0.0, 0.0),
        end=Point3D(10.0, 0.0, 0.0),
        angle=math.radians(90),
        color="#000000",
    )
    assert lever.pivot.x == 0.0
    assert lever.end.x == 10.0
    assert lever.name == "Lever 1"


def test_mechanism_state_from_mechanism(
    example_mechanism_csv,
):
    mechanism, _ = _build_mechanism(
        example_mechanism_csv,
    )
    state = (
        MechanismPlotState.from_mechanism(
            mechanism,
            lever_angles={1: math.radians(30)},
            position_label="min",
            position_angle=math.radians(30),
        )
    )
    assert state.position_label == "min"
    assert len(state.levers) == 4
    assert math.degrees(
        state.levers[0].angle,
    ) == pytest.approx(30)
    assert state.levers[0].name == "Lever 1"
    assert state.levers[0].pivot == (
        Point3D(0.0, 0.0, 0.0)
    )


def test_mechanism_state_uses_reference_angles(
    example_mechanism_csv,
):
    mechanism, _ = _build_mechanism(
        example_mechanism_csv,
    )
    state = (
        MechanismPlotState.from_mechanism(
            mechanism,
            lever_angles={},
        )
    )
    assert all(
        lever.end.x > 0 or lever.end.y > 0
        for lever in state.levers
    )


def test_states_from_results_three_positions(
    simple_stage_csv,
):
    definition = CsvReader.read_mechanism(
        simple_stage_csv,
    )
    mechanism = CsvMechanismBuilder(
        definition,
    ).build(ParameterSet(()))
    motion = PointMotion(
        angles=(
            math.radians(-40),
            math.radians(0),
            math.radians(40),
        ),
    )
    simulator = MechanismSimulator(
        motion=motion,
        stage_simulator=StageSimulator(),
    )
    results = simulator.simulate(mechanism)
    assert all(
        result.success for result in results
    )
    min_state, mid_state, max_state = (
        mechanism_states_from_results(
            mechanism,
            results,
        )
    )
    labels = (
        min_state.position_label,
        mid_state.position_label,
        max_state.position_label,
    )
    assert labels == ("min", "mid", "max")
    assert math.degrees(
        min_state.position_angle,
    ) == pytest.approx(-40)
    assert math.degrees(
        mid_state.position_angle,
    ) == pytest.approx(0)
    assert math.degrees(
        max_state.position_angle,
    ) == pytest.approx(40)
    assert len(min_state.levers) == 2
    assert len(mid_state.levers) == 2
    assert len(max_state.levers) == 2
    assert min_state.levers[1].angle == (
        pytest.approx(
            results[0].output_angles[0],
        )
    )


def test_states_from_results_coupled_levers(
    example_coupled_drive_csv,
):
    definition = CsvReader.read_mechanism(
        example_coupled_drive_csv,
    )
    assert (
        definition.levers[2].coupled == 2
    )
    assert (
        definition.levers[3].driver == 3
    )
    mechanism = CsvMechanismBuilder(
        definition,
    ).build(ParameterSet(()))
    assert len(mechanism.stages) == 2
    motion = PointMotion(
        angles=(
            math.radians(70),
            math.radians(90),
            math.radians(110),
        ),
    )
    simulator = MechanismSimulator(
        motion=motion,
        stage_simulator=StageSimulator(),
    )
    results = simulator.simulate(mechanism)
    assert all(
        result.success for result in results
    )
    min_state, mid_state, max_state = (
        mechanism_states_from_results(
            mechanism,
            results,
        )
    )
    samples = {
        min_state: 0,
        mid_state: 1,
        max_state: 2,
    }
    for state, sample in samples.items():
        assert len(state.levers) == 4
        assert state.levers[1].angle == (
            pytest.approx(
                state.levers[2].angle,
            )
        )
        assert state.levers[3].angle == (
            pytest.approx(
                results[1].output_angles[
                    sample
                ],
            )
        )
    assert math.degrees(
        min_state.levers[3].angle,
    ) != pytest.approx(90)
    assert math.degrees(
        mid_state.levers[3].angle,
    ) == pytest.approx(90)
    assert math.degrees(
        max_state.levers[3].angle,
    ) != pytest.approx(90)


def test_states_from_results_requires_samples(
    example_mechanism_csv,
):
    try:
        mechanism_states_from_results(
            _build_mechanism(
                example_mechanism_csv,
            )[0],
            (),
        )
        assert False
    except ValueError:
        assert True


def test_plotter_build_data_degrees():
    plotter = CurvePlotter(title="Test")
    plotter.set_target_curve(
        TargetCurve.from_points(
            (math.radians(0), math.radians(90)),
            (math.radians(10), math.radians(80)),
        ),
    )
    plotter.add_actual_curve(
        (math.radians(0), math.radians(90)),
        (math.radians(12), math.radians(82)),
    )
    data = plotter.build_data()
    assert data["title"] == "Test"
    assert len(data["curves"]) == 2
    target_curve = data["curves"][0]
    assert target_curve["label"] == (
        "Soll-Ausgangskurve"
    )
    assert target_curve["output_angles"] == [
        10.0,
        80.0,
    ]
    actual_curve = data["curves"][1]
    assert actual_curve["label"] == (
        "Ist-Ausgangskurve"
    )
    assert actual_curve["output_angles"] == [
        pytest.approx(12.0),
        pytest.approx(82.0),
    ]


def test_target_input_angles_extracts_supports():
    target = TargetCurve.from_points(
        (math.radians(0), math.radians(90)),
        (math.radians(10), math.radians(80)),
    )
    angles = target_input_angles(target)
    assert math.degrees(angles[0]) == 0
    assert math.degrees(angles[1]) == 90


def test_set_target_curve_with_explicit_points():
    plotter = CurvePlotter()
    plotter.set_target_curve(
        TargetCurve.from_points(
            (math.radians(0), math.radians(90)),
            (math.radians(10), math.radians(80)),
        ),
        input_angles=(
            math.radians(0),
            math.radians(90),
        ),
        output_angles=(
            math.radians(10),
            math.radians(80),
        ),
    )
    data = plotter.build_data()
    assert data["curves"][0][
        "output_angles"
    ] == [10.0, 80.0]


def test_build_html_embeds_json():
    plotter = CurvePlotter(title="Test")
    plotter.set_target_curve(
        TargetCurve.from_points(
            (math.radians(0), math.radians(90)),
            (math.radians(10), math.radians(80)),
        ),
    )
    html = plotter.build_html()
    match = re.search(
        r'<script id="plot-data" '
        r'type="application/json">'
        r"(.*?)"
        r"</script>",
        html,
        re.S,
    )
    assert match is not None
    data = json.loads(match.group(1))
    assert data["title"] == "Test"
    assert len(data["curves"]) == 1


def test_write_creates_file(tmp_path):
    output = tmp_path / "result.html"
    plotter = CurvePlotter(title="Test")
    plotter.set_target_curve(
        TargetCurve.from_points(
            (math.radians(0), math.radians(90)),
            (math.radians(10), math.radians(80)),
        ),
    )
    path = plotter.write(output)
    assert path == output
    assert output.exists()
    content = output.read_text(
        encoding="utf-8",
    )
    assert "<!DOCTYPE html>" in content
    assert "lever-plot" in content
    assert "curve-plot" in content


def test_build_html_escapes_title():
    plotter = CurvePlotter(
        title='<script>"x"</script>',
    )
    html = plotter.build_html()
    assert "<script>" not in html.replace(
        '<script id="plot-data"',
        "",
    ).replace(
        '<script src="',
        "",
    ).replace(
        "<script>",
        "",
    )


def test_lever_colors_cycled(
    example_mechanism_csv,
):
    mechanism, _ = _build_mechanism(
        example_mechanism_csv,
    )
    state = (
        MechanismPlotState.from_mechanism(
            mechanism,
            lever_angles={},
        )
    )
    colors = [
        lever.color
        for lever in state.levers
    ]
    assert len(set(colors)) == 4


def test_mechanism_state_contains_rods(
    example_mechanism_csv,
):
    mechanism, _ = _build_mechanism(
        example_mechanism_csv,
    )
    state = (
        MechanismPlotState.from_mechanism(
            mechanism,
            lever_angles={},
        )
    )
    assert len(state.rods) == 3
    assert state.rods[0].name == "Koppelstange 1"
    for rod in state.rods:
        assert rod.length > 0


def test_rods_connect_lever_endpoints(
    example_mechanism_csv,
):
    mechanism, _ = _build_mechanism(
        example_mechanism_csv,
    )
    state = (
        MechanismPlotState.from_mechanism(
            mechanism,
            lever_angles={},
        )
    )
    levers = state.levers
    rods = state.rods
    assert rods[0].start == levers[0].end
    assert rods[0].end == levers[1].end
    assert rods[1].start == levers[1].end
    assert rods[1].end == levers[2].end


def test_build_data_contains_rods(
    example_mechanism_csv,
):
    mechanism, _ = _build_mechanism(
        example_mechanism_csv,
    )
    plotter = CurvePlotter()
    plotter.add_mechanism_state(
        MechanismPlotState.from_mechanism(
            mechanism,
            lever_angles={},
        )
    )
    data = plotter.build_data()
    rods = data["mechanism_states"][0]["rods"]
    assert len(rods) == 3
    assert rods[0]["name"] == "Koppelstange 1"
    assert "length" in rods[0]


@pytest.fixture
def coupled_drive_lever_csv(tmp_path):
    """
    Mechanism whose first lever drives the chain only
    through a torsion coupling (appears in no stage), as
    in issue #61.
    """
    path = tmp_path / "coupled_drive_lever.csv"
    path.write_text(
        """id,length_min,length_max,length_start,angle_min,angle_max,angle_start,pivot_x,pivot_y,pivot_z,axis_x,axis_y,axis_z,driver,coupled
1,50,150,50,60,120,90,0,0,0,0,0,1,,
2,50,150,60,60,120,90,100,0,0,0,0,1,,1
3,50,150,70,60,120,90,100,0,100,0,0,1,2,
4,50,150,70,60,120,90,200,0,100,0,0,1,3,
""",
        encoding="utf-8",
    )
    return path


def test_state_contains_levers_without_stage(
    coupled_drive_lever_csv,
):
    """Levers that appear in no stage are drawn (#61)."""
    mechanism, _ = _build_mechanism(
        coupled_drive_lever_csv,
    )
    assert mechanism.levers is not None
    assert len(mechanism.levers) == 4
    state = MechanismPlotState.from_mechanism(
        mechanism,
        lever_angles={},
    )
    assert len(state.levers) == 4
    assert state.levers[0].name == "Lever 1"


def test_coupled_lever_follows_partner_angle(
    coupled_drive_lever_csv,
):
    """A coupled lever is drawn at its partner's angle
    shifted by the constant coupling offset (#61)."""
    mechanism, _ = _build_mechanism(
        coupled_drive_lever_csv,
    )
    state = MechanismPlotState.from_mechanism(
        mechanism,
        lever_angles={2: math.radians(75)},
    )
    lever1 = state.levers[0]
    lever2 = state.levers[1]
    assert lever2.angle == pytest.approx(
        math.radians(75)
    )
    assert lever1.angle == pytest.approx(
        math.radians(75)
    )


def test_html_shows_curve_before_mechanism():
    """The transfer function is the upper diagram (#59)."""
    plotter = CurvePlotter(title="Test")
    plotter.set_target_curve(
        TargetCurve.from_points(
            (math.radians(0), math.radians(90)),
            (math.radians(10), math.radians(80)),
        ),
    )
    html = plotter.build_html()
    curve_pos = html.find('id="curve-plot"')
    lever_pos = html.find('id="lever-plot"')
    assert 0 <= curve_pos < lever_pos


def test_build_data_contains_zero_positions(
    example_mechanism_csv,
):
    mechanism, _ = _build_mechanism(
        example_mechanism_csv,
    )
    state = MechanismPlotState.from_mechanism(
        mechanism,
        lever_angles={},
    )
    plotter = CurvePlotter(title="Nullage")
    plotter.add_mechanism_state(state)
    data = plotter.build_data()
    levers = data["mechanism_states"][0][
        "levers"
    ]
    assert all(
        lever["zero_end"] is not None
        for lever in levers
    )
    for lever in levers:
        pivot = lever["pivot"]
        zero_end = lever["zero_end"]
        squared = (
            zero_end["x"] - pivot["x"]
        ) ** 2 + (
            zero_end["y"] - pivot["y"]
        ) ** 2
        assert squared > 0.0


def test_build_html_contains_zero_line_toggle(
    example_mechanism_csv,
):
    mechanism, _ = _build_mechanism(
        example_mechanism_csv,
    )
    state = MechanismPlotState.from_mechanism(
        mechanism,
        lever_angles={},
    )
    plotter = CurvePlotter(title="Nullage")
    plotter.add_mechanism_state(state)
    html = plotter.build_html()
    assert "toggle-zero-lines" in html
    assert "Nullage" in html


def test_curve_layout_ranges_follow_target_curve():
    """Issue #78: the axes of the transmission curve
    diagram follow the range of the target (Soll)
    curve, and the plotted values are rounded to one
    decimal place (Issue #77)."""
    import math

    plotter = CurvePlotter(
        title="Achsenbereiche",
    )
    plotter.add_target_curve(
        tuple(
            math.radians(angle)
            for angle in (-35.0, 0.0, 35.0)
        ),
        tuple(
            math.radians(angle)
            for angle in (-10.0, 0.0, 10.0)
        ),
    )
    plotter.add_actual_curve(
        tuple(
            math.radians(angle)
            for angle in (-35.0, 0.0, 35.0)
        ),
        tuple(
            math.radians(angle)
            for angle in (-12.0, 1.0, 9.0)
        ),
    )
    html = plotter.build_html()
    assert "axisRange" in html
    assert "curve_x_range" in html
    data = plotter.build_data()
    soll = [
        series
        for series in data["curves"]
        if series["label"].startswith("Soll")
    ][0]
    assert soll["input_angles"] == [-35.0, 0.0, 35.0]
    assert soll["output_angles"] == [
        -10.0,
        0.0,
        10.0,
    ]
