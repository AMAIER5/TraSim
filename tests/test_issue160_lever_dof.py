"""tests/test_issue160_lever_dof.py

Issue #160: the 3D mechanism diagram ("Hebel und Koppelstangen
in drei Positionen") gets an additional toggle switch that shows
each lever's degrees of freedom: the allowed angle range as a
circular segment plus the min/max lever length as arcs.
"""

from __future__ import annotations

import math

from analysis.curve_plotter import (
    CurvePlotter,
    LeverDof,
    lever_dof_map,
    mechanism_states_from_results,
)
from mechanics.csv_mechanism_builder import (
    CsvMechanismBuilder,
)
from mechanism_io.csv_reader import CsvReader
from optimization.parameter_set import ParameterSet
from simulation.mechanism_simulator import (
    MechanismSimulator,
)
from simulation.point_motion import PointMotion
from simulation.stage_simulator import StageSimulator


def _mechanism_and_definition(simple_stage_csv):
    definition = CsvReader.read_mechanism(
        simple_stage_csv,
    )
    mechanism = CsvMechanismBuilder(definition).build(
        ParameterSet(()),
    )
    return mechanism, definition


def _simulate(mechanism):
    simulator = MechanismSimulator(
        motion=PointMotion(
            angles=tuple(
                math.radians(angle)
                for angle in (-40.0, 0.0, 40.0)
            ),
        ),
        stage_simulator=StageSimulator(),
    )
    results = simulator.simulate(mechanism)
    assert all(result.success for result in results)
    return results


def test_lever_dof_map_covers_all_levers(simple_stage_csv):
    _, definition = _mechanism_and_definition(
        simple_stage_csv,
    )
    dof_map = lever_dof_map(definition)
    assert set(dof_map) == {
        lever.id for lever in definition.levers
    }
    lever1 = definition.get_lever(1)
    dof = dof_map[1]
    assert dof.angle_min == lever1.angle_min
    assert dof.angle_max == lever1.angle_max
    assert dof.length_min == lever1.length_min
    assert dof.length_max == lever1.length_max
    assert dof.axis == lever1.axis


def test_states_carry_dof_when_given(simple_stage_csv):
    mechanism, definition = _mechanism_and_definition(
        simple_stage_csv,
    )
    results = _simulate(mechanism)
    states = mechanism_states_from_results(
        mechanism,
        results,
        lever_dof=lever_dof_map(definition),
    )
    for state in states:
        for lever in state.levers:
            assert isinstance(lever.dof, LeverDof)


def test_states_without_dof_keep_none(simple_stage_csv):
    mechanism, _ = _mechanism_and_definition(
        simple_stage_csv,
    )
    states = mechanism_states_from_results(
        mechanism,
        _simulate(mechanism),
    )
    for state in states:
        for lever in state.levers:
            assert lever.dof is None


def test_payload_contains_dof_in_degrees(simple_stage_csv):
    mechanism, definition = _mechanism_and_definition(
        simple_stage_csv,
    )
    plotter = CurvePlotter(title="test")
    for state in mechanism_states_from_results(
        mechanism,
        _simulate(mechanism),
        lever_dof=lever_dof_map(definition),
    ):
        plotter.add_mechanism_state(state)
    data = plotter.build_data()
    first_lever = data["mechanism_states"][0]["levers"][0]
    dof = first_lever["dof"]
    assert dof is not None
    lever1 = definition.get_lever(1)
    assert dof["angle_min"] == math.degrees(lever1.angle_min)
    assert dof["angle_max"] == math.degrees(lever1.angle_max)
    assert dof["length_min"] == lever1.length_min
    assert dof["length_max"] == lever1.length_max
    assert dof["axis"] == [lever1.axis.x, lever1.axis.y, lever1.axis.z]


def test_html_contains_dof_toggle_and_traces(
    simple_stage_csv,
):
    mechanism, definition = _mechanism_and_definition(
        simple_stage_csv,
    )
    plotter = CurvePlotter(title="test")
    for state in mechanism_states_from_results(
        mechanism,
        _simulate(mechanism),
        lever_dof=lever_dof_map(definition),
    ):
        plotter.add_mechanism_state(state)
    html = plotter.build_html()
    assert 'id="toggle-dof"' in html
    assert "Freiheitsgrade der Hebel einblenden" in html
    assert "function dofTraces()" in html
    assert 'legendgroup: "dof"' in html
    assert "dofPoint" in html


def test_payload_without_dof_has_null(simple_stage_csv):
    mechanism, _ = _mechanism_and_definition(
        simple_stage_csv,
    )
    plotter = CurvePlotter(title="test")
    for state in mechanism_states_from_results(
        mechanism,
        _simulate(mechanism),
    ):
        plotter.add_mechanism_state(state)
    data = plotter.build_data()
    for state in data["mechanism_states"]:
        for lever in state["levers"]:
            assert lever["dof"] is None
