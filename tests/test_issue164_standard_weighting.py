"""tests/test_issue164_standard_weighting.py

Issue #164 (standard mode follow-up): per-support-point weights
must also drive the GRADIENT (slope) deviation term, not only
the position error - otherwise the gradient term (GUI default
gradient_weight = 0.5) dilutes the point prioritization.
"""

from __future__ import annotations

import math

import pytest

from analysis.curve_fitness import (
    CurveFitness,
    gradient_deviation,
)
from analysis.target_curve import TargetCurve
from simulation.simulation_result import SimulationResult

INPUTS = tuple(math.radians(a) for a in (-20.0, -10.0, 0.0, 10.0, 20.0))
OUTPUTS = tuple(math.radians(o) for o in (0.0, 5.0, 10.0, 15.0, 20.0))
WEIGHTS = (1.0, 1.0, 100.0, 1.0, 1.0)


def _target(weights=WEIGHTS):
    return TargetCurve.from_points_strict(
        INPUTS,
        OUTPUTS,
        weights,
    )


def _outputs(values):
    return tuple(math.radians(v) for v in values)


def _result(values):
    return (
        SimulationResult(
            input_angles=INPUTS,
            output_angles=_outputs(values),
            success=True,
        ),
    )


def test_gradient_deviation_weights_segments_by_endpoint_weights():
    target = _target()
    # slope deviation only on the FIRST segment (light weights)
    light = gradient_deviation(
        target,
        INPUTS,
        _outputs((10.0, 5.0, 10.0, 15.0, 20.0)),
    )
    # slope deviation only on a MIDDLE segment (next to the
    # weight-100 point)
    heavy = gradient_deviation(
        target,
        INPUTS,
        _outputs((0.0, 5.0, 20.0, 25.0, 20.0)),
    )
    assert heavy > 10.0 * light


def test_gradient_deviation_unweighted_is_plain_mean():
    target = _target(weights=(1.0, 1.0, 1.0, 1.0, 1.0))
    light = gradient_deviation(
        target,
        INPUTS,
        _outputs((10.0, 5.0, 10.0, 15.0, 20.0)),
    )
    heavy = gradient_deviation(
        target,
        INPUTS,
        _outputs((0.0, 5.0, 20.0, 25.0, 20.0)),
    )
    # all segments weight 1: both single-segment deviations are
    # the plain mean 1/4
    assert light == pytest.approx(0.25)
    assert heavy == pytest.approx(0.5)


def test_gradient_deviation_non_discrete_unchanged():
    target = TargetCurve.from_points(INPUTS, OUTPUTS)
    deviation = gradient_deviation(
        target,
        INPUTS,
        _outputs((10.0, 5.0, 10.0, 15.0, 20.0)),
    )
    assert deviation == pytest.approx(0.25)


def test_standard_fitness_prioritizes_heavy_point_with_gradient():
    target = _target()
    # A hits the weight-100 middle point, misses the rest by 10 deg
    res_a = _result((10.0, 15.0, 10.0, 25.0, 30.0))
    # B misses the weight-100 middle point by 10 deg, hits the rest
    res_b = _result((0.0, 5.0, 20.0, 15.0, 20.0))
    for gradient_weight in (0.0, 0.5, 2.0):
        fitness = CurveFitness(
            target_curve=target,
            gradient_weight=gradient_weight,
        )
        assert fitness.evaluate(res_a) < fitness.evaluate(res_b)


def test_standard_fitness_without_weights_treats_points_equally():
    target = _target(weights=(1.0, 1.0, 1.0, 1.0, 1.0))
    # both miss exactly one point by the same amount (first vs
    # middle) -> equal fitness when all weights are 1
    res_a = _result((10.0, 5.0, 10.0, 15.0, 20.0))
    res_b = _result((0.0, 5.0, 20.0, 15.0, 20.0))
    fitness = CurveFitness(target_curve=target, gradient_weight=0.0)
    assert fitness.evaluate(res_a) == pytest.approx(
        fitness.evaluate(res_b)
    )
