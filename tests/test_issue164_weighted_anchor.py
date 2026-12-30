"""tests/test_issue164_weighted_anchor.py

Issue #164: per-curve weights must prioritize the heavily
weighted curve.  Two parts:

1. ``BrakeCurveFitness`` scales each curve's contribution by
   its weight level (issue #105) - a candidate matching the
   weight-100 curve must score far better than one matching
   the weight-1 curve.
2. The output anchor (``_reference_output_angle``) is the
   UNBRAKED curve's middle output: the unbraked build sits in
   its start pose at the middle of the motion grid, so the
   anchored unbraked curve is pinned to this reference at the
   middle support point.  Mapping the reference onto the
   unbraked curve's own middle output pins that point to its
   target value; the braked curve's middle remains the free
   compromise of the single global output offset.
"""

from __future__ import annotations

import math

import pytest

from analysis.brake_curve_fitness import BrakeCurveFitness
from analysis.target_curve import TargetCurve
from gui.pivot_shift_workflow import (
    PivotShiftSettings,
    _reference_output_angle as _pivot_reference,
    load_pivot_shift_inputs,
    pivot_shift_parameter_template,
    run_pivot_shift_optimization,
)
from simulation.simulation_result import SimulationResult

MECHANISM = """id;length_min;length_max;length_start;angle_min;angle_max;angle_start;pivot_x;pivot_y;pivot_z;axis_x;axis_y;axis_z;ref_x;ref_y;ref_z;driver;coupled;pivot_on;pivot_x_min;pivot_x_max;pivot_y_min;pivot_y_max;pivot_z_min;pivot_z_max
1;50;100;73,05799607;95;300;133,651956;0;0;239;1;0;0;;;;;;;;;;;;
2;50;100;76,9929424;100;260;153,1432978;0;0;-261;1;0;0;;;;1;;;-1;1;-50;50;-311;-211
3;50;100;91,73216337;-90;90;11,8383644;0;0;-261;1;0;0;;;;;2;;-1;1;-50;50;-311;-211
4;50;100;62,09694189;-70;70;-5,795825305;0;-40;-1020;1;0;0;;;;3;;;;;;;;
5;50;100;92,07312009;60;300;147,4731758;-815;-40;-1020;1;0;0;;;;;4;;;;;;;
6;70;85;82;30;130;80;-850;-218;-4020;0;1;0;;;;5;;;;;;;;
"""

CURVE_1 = """input_angle;output_angle;weight
-35;-25;100
-30;-23;100
-25;-20;100
-20;-17;100
-10;-9;100
0;0;100
10;12;100
20;24;100
25;31;100
30;38;100
35;46;100
"""

CURVE_2 = """input_angle;output_angle;weight
-35;19;1
-30;27;1
-25;34;1
-20;40;1
-10;50;1
0;60;1
10;68;1
20;76;1
25;79;1
30;82;1
35;85;1
"""

CURVE_1_UNWEIGHTED = CURVE_1.replace(";100", ";1")
CURVE_2_UNWEIGHTED = CURVE_2  # already weight 1


def _curve(outputs, weight):
    return TargetCurve.from_points_strict(
        tuple(math.radians(a) for a in (-10.0, 0.0, 10.0)),
        tuple(math.radians(o) for o in outputs),
        tuple(weight for _ in outputs),
    )


def _result(outputs):
    return SimulationResult(
        input_angles=tuple(
            math.radians(a) for a in (-10.0, 0.0, 10.0)
        ),
        output_angles=tuple(math.radians(o) for o in outputs),
        success=True,
    )


def test_fitness_prioritizes_heavily_weighted_curve():
    curve_heavy = _curve([0.0, 0.0, 0.0], 100.0)
    curve_light = _curve([50.0, 50.0, 50.0], 1.0)
    hits_heavy = _result([0.0, 0.0, 0.0])
    hits_light = _result([50.0, 50.0, 50.0])
    fitness = BrakeCurveFitness(weights=(1.0, 1.0), max_weight=1.0)
    score_heavy = fitness.evaluate(
        [(hits_heavy, curve_heavy), (hits_heavy, curve_light)]
    )
    score_light = fitness.evaluate(
        [(hits_light, curve_heavy), (hits_light, curve_light)]
    )
    # matching the weight-100 curve must be much better
    assert score_heavy < score_light / 10.0


def test_anchor_is_unbraked_curve_middle_output():
    inputs = load_pivot_shift_inputs(
        MECHANISM,
        CURVE_1,
        CURVE_2,
        motion_start_deg=-35.0,
        motion_travel_deg=70.0,
        motion_step_deg=5.0,
    )
    anchor = _pivot_reference(inputs)
    # the anchor is the UNBRAKED curve's middle output (0 deg),
    # independent of the braked curve's middle (60 deg) and of
    # the per-curve weights (100 vs 1)
    assert math.degrees(anchor) == pytest.approx(
        0.0, abs=1e-9
    )


def test_anchor_ignores_braked_curve_and_weights():
    inputs = load_pivot_shift_inputs(
        MECHANISM,
        CURVE_1_UNWEIGHTED,
        CURVE_2_UNWEIGHTED,
        motion_start_deg=-35.0,
        motion_travel_deg=70.0,
        motion_step_deg=5.0,
    )
    # unweighted curves: still the unbraked middle (0 deg),
    # not the plain mean of both middles (30 deg)
    assert math.degrees(
        _pivot_reference(inputs)
    ) == pytest.approx(0.0, abs=1e-9)


def test_anchor_follows_the_unbraked_curve_when_swapped():
    ab = load_pivot_shift_inputs(
        MECHANISM,
        CURVE_1,
        CURVE_2,
        motion_start_deg=-35.0,
        motion_travel_deg=70.0,
        motion_step_deg=5.0,
    )
    ba = load_pivot_shift_inputs(
        MECHANISM,
        CURVE_2,
        CURVE_1,
        motion_start_deg=-35.0,
        motion_travel_deg=70.0,
        motion_step_deg=5.0,
    )
    # the anchor deliberately follows whichever curve is
    # loaded as the unbraked one: 0 deg vs 60 deg
    assert math.degrees(
        _pivot_reference(ab)
    ) == pytest.approx(0.0, abs=1e-9)
    assert math.degrees(
        _pivot_reference(ba)
    ) == pytest.approx(60.0, abs=1e-9)


def _pivot_run(curve2):
    inputs = load_pivot_shift_inputs(
        MECHANISM,
        CURVE_1,
        curve2,
        motion_start_deg=-35.0,
        motion_travel_deg=70.0,
        motion_step_deg=5.0,
    )
    settings = PivotShiftSettings(
        population_size=40,
        children_count=30,
        selection_count=10,
        max_generations=30,
        stagnation_limit=30,
        workers=1,
        seed=42,
    )
    return run_pivot_shift_optimization(
        inputs,
        pivot_shift_parameter_template(inputs),
        settings,
    )


def _mae_deg(actual, target):
    return sum(
        abs(a - b) for a, b in zip(actual, target)
    ) / len(actual)


def test_heavily_weighted_curve_is_matched_regardless_of_curve2():
    result_other = _pivot_run(CURVE_2)
    result_same = _pivot_run(CURVE_1)
    mae_other = _mae_deg(
        result_other.unbraked_actual_deg,
        result_other.unbraked_target_deg,
    )
    mae_same = _mae_deg(
        result_same.unbraked_actual_deg,
        result_same.unbraked_target_deg,
    )
    # the weight-100 curve must be matched well in BOTH runs
    assert mae_other < 5.0
    assert mae_same < 5.0
