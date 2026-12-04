"""tests/test_issue155_curve_order.py

Issue #155: the optimization result must not depend on the
ORDER in which the two target curves are uploaded.  The former
asymmetries were:

- the output anchor used only the FIRST curve's middle output
  (``_reference_output_angle``), biasing the solution toward
  curve 1 - now the symmetric mean of both curves,
- the motion support grid came from the first curve only -
  now the union of both curves' support grids.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from gui.mixed_brake_workflow import (
    _reference_output_angle as _mixed_reference,
    load_mixed_brake_inputs,
)
from gui.pivot_shift_workflow import (
    PivotShiftSettings,
    _reference_output_angle as _pivot_reference,
    load_pivot_shift_inputs,
    pivot_shift_parameter_template,
    run_pivot_shift_optimization,
)

EXAMPLES_DIR = Path(__file__).parent.parent / "examples"

# mechanism with a lever pair on a common pivot (levers 2 and 3),
# taken from the issue #145 test data (non-blocking example)
MECHANISM = """id;length_min;length_max;length_start;angle_min;angle_max;angle_start;pivot_x;pivot_y;pivot_z;axis_x;axis_y;axis_z;ref_x;ref_y;ref_z;driver;coupled;pivot_on;pivot_x_min;pivot_x_max;pivot_y_min;pivot_y_max;pivot_z_min;pivot_z_max
1;50;100;73,05799607;95;300;133,651956;0;0;239;1;0;0;;;;;;;;;;;;
2;50;100;76,9929424;100;260;153,1432978;0;0;-261;1;0;0;;;;1;;;-1;1;-50;50;-311;-211
3;50;100;91,73216337;-90;90;11,8383644;0;0;-261;1;0;0;;;;;2;;-1;1;-50;50;-311;-211
4;50;100;62,09694189;-70;70;-5,795825305;0;-40;-1020;1;0;0;;;;3;;;;;;;;
5;50;100;92,07312009;60;300;147,4731758;-815;-40;-1020;1;0;0;;;;;4;;;;;;;
6;70;85;82;30;130;80;-850;-218;-4020;0;1;0;;;;5;;;;;;;;
"""
MIXED_MECHANISM = (
    EXAMPLES_DIR / "mixed_brake_mechanism.csv"
).read_text(encoding="utf-8")

CURVE_A = """input_angle;output_angle
-35;-25
-30;-23
-25;-20
-20;-17
-10;-9
0;0
10;12
20;24
25;31
30;38
35;46
"""

CURVE_B = """input_angle;output_angle
-35;19
-30;27
-25;34
-20;40
-10;50
0;60
10;68
20;76
25;79
30;82
35;85
"""

# curves with DIFFERENT support grids (for the union test)
CURVE_A_WIDE = """input_angle;output_angle
-40;-30
-35;-25
-30;-23
-25;-20
-20;-17
-10;-9
0;0
10;12
20;24
25;31
30;38
35;46
40;55
"""


def _pivot_inputs(first, second):
    return load_pivot_shift_inputs(
        MECHANISM,
        first,
        second,
        motion_start_deg=-10.0,
        motion_travel_deg=20.0,
        motion_step_deg=2.0,
    )


def test_reference_anchor_is_order_independent_pivot():
    ab = _pivot_inputs(CURVE_A, CURVE_B)
    ba = _pivot_inputs(CURVE_B, CURVE_A)
    assert _pivot_reference(ab) == pytest.approx(
        _pivot_reference(ba)
    )
    # the anchor is the mean of both curves' middle outputs
    # (middle support of the 11-point grid is input 0 deg)
    mid_a = math.radians(0.0)
    mid_b = math.radians(60.0)
    assert _pivot_reference(ab) == pytest.approx(
        0.5 * (mid_a + mid_b)
    )


def test_reference_anchor_is_order_independent_mixed():
    ab = load_mixed_brake_inputs(
        MIXED_MECHANISM,
        CURVE_A,
        CURVE_B,
    )
    ba = load_mixed_brake_inputs(
        MIXED_MECHANISM,
        CURVE_B,
        CURVE_A,
    )
    assert _mixed_reference(ab) == pytest.approx(
        _mixed_reference(ba)
    )


def test_support_grid_is_union_of_both_curves():
    inputs = _pivot_inputs(CURVE_A_WIDE, CURVE_B)
    expected = tuple(
        math.radians(angle)
        for angle in (
            -40.0, -35.0, -30.0, -25.0, -20.0, -10.0,
            0.0, 10.0, 20.0, 25.0, 30.0, 35.0, 40.0,
        )
    )
    assert inputs.input_angles == pytest.approx(expected)
    # order-independent
    swapped = _pivot_inputs(CURVE_B, CURVE_A_WIDE)
    assert swapped.input_angles == pytest.approx(expected)


def test_mixed_support_grid_is_union_of_both_curves():
    ab = load_mixed_brake_inputs(
        MIXED_MECHANISM,
        CURVE_A_WIDE,
        CURVE_B,
    )
    ba = load_mixed_brake_inputs(
        MIXED_MECHANISM,
        CURVE_B,
        CURVE_A_WIDE,
    )
    assert ab.input_angles == pytest.approx(ba.input_angles)
    assert len(ab.input_angles) == 13


def _short_settings():
    return PivotShiftSettings(
        population_size=10,
        children_count=8,
        selection_count=4,
        max_generations=3,
        stagnation_limit=5,
        workers=1,
        seed=42,
    )


def _per_curve_errors(result, inputs, curve_a, curve_b):
    """Error of the best solution's two positions against
    each of the two target curves."""
    from analysis.brake_curve_fitness import BrakeCurveFitness
    from mechanics.pivot_shift_builder import PivotShiftBuilder
    from optimization.pivot_shift_optimizer import (
        PivotShiftOptimizer,
    )
    from optimization.parameter_set import ParameterSet
    from dataclasses import replace
    from simulation.mechanism_simulator import (
        MechanismSimulator,
    )
    from gui.pivot_shift_workflow import (
        _motion,
        _reference_output_angle,
    )

    optimizer = PivotShiftOptimizer(
        builder=PivotShiftBuilder(
            inputs.definition,
            shift_lever_id=inputs.shift_lever_id,
        ),
        simulator=MechanismSimulator(motion=_motion(inputs)),
        fitness=BrakeCurveFitness(
            weights=(1.0, 1.0),
            max_weight=1.0,
        ),
        definition=inputs.definition,
        targets=(curve_a, curve_b),
        shift_lever_id=inputs.shift_lever_id,
        anchor_output=True,
        reference_output_angle=_reference_output_angle(
            inputs,
        ),
    )
    template = pivot_shift_parameter_template(inputs)
    candidate = ParameterSet(
        parameters=tuple(
            replace(
                parameter,
                value=result.best_values[parameter.name],
            )
            for parameter in template.parameters
        )
    )
    shift = optimizer.shift_for(candidate)
    offset = optimizer._output_offset(candidate)
    unbraked = optimizer._cached_simulation(
        candidate,
        (0.0, 0.0, 0.0),
    )
    braked = optimizer._cached_simulation(candidate, shift)
    pos0 = optimizer._anchored_result(unbraked, offset)
    pos1 = optimizer._anchored_result(braked, offset)
    single = BrakeCurveFitness(weights=(1.0,), max_weight=0.0)
    return {
        "A": min(
            single.evaluate([(pos0, curve_a)]),
            single.evaluate([(pos1, curve_a)]),
        ),
        "B": min(
            single.evaluate([(pos0, curve_b)]),
            single.evaluate([(pos1, curve_b)]),
        ),
    }


def test_optimization_solution_is_order_independent():
    inputs_ab = _pivot_inputs(CURVE_A, CURVE_B)
    inputs_ba = _pivot_inputs(CURVE_B, CURVE_A)
    result_ab = run_pivot_shift_optimization(
        inputs_ab,
        pivot_shift_parameter_template(inputs_ab),
        _short_settings(),
    )
    result_ba = run_pivot_shift_optimization(
        inputs_ba,
        pivot_shift_parameter_template(inputs_ba),
        _short_settings(),
    )
    assert result_ab.best_score < float("inf")
    assert result_ba.best_score < float("inf")
    curve_a, curve_b = inputs_ab.unbraked, inputs_ab.braked
    errors_ab = _per_curve_errors(
        result_ab,
        inputs_ab,
        curve_a,
        curve_b,
    )
    errors_ba = _per_curve_errors(
        result_ba,
        inputs_ba,
        curve_a,
        curve_b,
    )
    # swapping the two curve files must not change WHICH curve
    # is matched well: each curve's achievable error is the
    # same in both orders (no systematic favoritism toward
    # the first-uploaded curve any more)
    assert errors_ab["A"] == pytest.approx(
        errors_ba["A"],
        rel=0.25,
    )
    assert errors_ab["B"] == pytest.approx(
        errors_ba["B"],
        rel=0.25,
    )
