"""
analysis/brake_curve_fitness.py

Fitness over multiple brake positions.

A candidate is evaluated over ALL (brake position, target curve)
pairs simultaneously:

    fitness = sum_k w_k * c_k * error_k
              + w_max * max_k error_k
              + blocking penalties
              + endpoint constraint term

where c_k is the target curve's own weight level (the mean of
its per-support-point weights, issue #105): point weights act
within their curve (the pair error is the weighted mean) AND
across curves, so a curve whose points all carry weight 2
contributes twice as much as a curve with weight 1.

The per-point deviation enters the pair error as
``abs(deviation) ** deviation_power`` (default power 1: mean
absolute error).  A power greater than 1 weights large
deviations overproportionally (power 2: mean squared error);
the pair error is always normalized by the sum of the point
weights, so curves without extra weights stay comparable.

The per-position errors use the established ErrorMetric/TransferCurve
machinery from analysis.error_metric.  The max term prevents the
optimizer from perfectly matching one brake position while discarding
another.

Blocking: if ANY (brake position, target curve) pair blocks or a
MechanismBuildError occurs, the whole candidate receives a hard
penalty.  The penalty logic reuses the constants from
analysis.curve_fitness; PENALTY_MAX_BLOCKING is re-exported here.

Endpoint constraint: the squared deviation of the output angle at the
maximum brake position (outermost position) from a prescribed end
angle is added, preventing the observed branch jump of the braked
curve.
"""
from __future__ import annotations

import logging

from analysis.curve_fitness import (
    PENALTY_INSUFFICIENT_POINTS,
    PENALTY_MAX_BLOCKING,
    _matched_pairs,
    gradient_deviation,
)
from analysis.endpoint_constraint import EndpointConstraint
from analysis.error_metric import ErrorMetric
from analysis.target_curve import (
    DiscreteTargetCurve,
    TargetCurve,
)
from analysis.transfer_curve import TransferCurve
from simulation.simulation_result import SimulationResult

logger = logging.getLogger(__name__)

__all__ = [
    "PENALTY_MAX_BLOCKING",
    "BrakeCurveFitness",
]


class BrakeCurveFitness:
    """
    Fitness across multiple (brake position, target curve) pairs.

    Each pair contributes a mean absolute error (via ErrorMetric)
    weighted by its per-position weight w_k.  With
    ``deviation_power`` > 1 the per-point deviation enters
    raised to that power instead, so large deviations weigh
    overproportionally (power 2: mean squared error).
    Additionally each target curve's own point-weight level
    scales its contribution across curves (issue #105): a
    ``DiscreteTargetCurve`` whose support points all carry
    weight 2 enters the fitness twice as strongly as one with
    weight 1 everywhere, while the per-point weights keep their
    relative effect within each curve.  The maximum error is
    added with weight w_max so no single brake position can be
    sacrificed.  Blocking in ANY pair yields a hard penalty for
    the entire candidate.
    """

    def __init__(
        self,
        *,
        weights: tuple[float, ...] | None = None,
        max_weight: float = 1.0,
        endpoint_constraint: EndpointConstraint | None = None,
        gradient_weight: float = 0.0,
        deviation_power: float = 1.0,
    ) -> None:
        """
        Parameters
        ----------
        weights:
            Per brake position weights w_k.  Defaults to 1 for
            every pair.  Must match the number of pairs at
            evaluation time when given.
        max_weight:
            Weight w_max of the max-error term.
        endpoint_constraint:
            Optional EndpointConstraint evaluated on the output
            angles of the maximum brake position (the last pair).
        gradient_weight:
            Weight of the slope-deviation term added to every
            non-blocking per-position error (same convention as
            the single-curve ``CurveFitness``).  0 disables it.
        deviation_power:
            Power applied to each per-point absolute deviation
            before averaging (1.0 = mean absolute error, 2.0 =
            mean squared error).  Values greater than 1 weight
            large deviations overproportionally.  Must be
            positive.
        """
        if deviation_power <= 0.0:
            raise ValueError(
                "deviation_power must be positive."
            )
        self._weights = weights
        self._max_weight = max_weight
        self._endpoint_constraint = endpoint_constraint
        self._gradient_weight = gradient_weight
        self._deviation_power = deviation_power
        self._cache: dict[tuple[float, ...], ErrorMetric] = {}

    @staticmethod
    def _curve_weight_scale(target: TargetCurve) -> float:
        """Cross-curve weight level of one target curve.

        The per-support-point weights of a
        ``DiscreteTargetCurve`` act within their curve (the
        pair error is the weighted mean); their mean
        additionally scales the curve's contribution when
        several curves are combined (issue #105).  Curves
        without per-point weights keep the neutral scale 1.
        """
        weights = getattr(target, "weights", None)
        if not weights:
            return 1.0
        return sum(weights) / len(weights)

    def _pair_errors(
        self,
        pairs: list[tuple[SimulationResult, TargetCurve]],
    ) -> list[float]:
        errors: list[float] = []
        for result, target in pairs:
            if len(result.input_angles) < 2:
                errors.append(PENALTY_INSUFFICIENT_POINTS)
                continue
            error = self._pair_error(target, result)
            if self._gradient_weight > 0.0:
                error += self._gradient_weight * gradient_deviation(
                    target,
                    result.input_angles,
                    result.output_angles,
                )
            errors.append(error)
        return errors

    def _pair_error(
        self,
        target: TargetCurve,
        result: SimulationResult,
    ) -> float:
        """Weighted mean powered error of one brake
        position against its target curve.

        A ``DiscreteTargetCurve`` is compared exclusively
        at its support points, each one weighted by its
        own fitness weight (issue #87: the second target
        curve must also be weightable).  Regular
        (interpolating) curves keep the plain mean
        absolute error via ``ErrorMetric`` when
        ``deviation_power`` is 1.  In both paths the
        per-point absolute deviation is raised to
        ``deviation_power`` before averaging, so large
        deviations weigh overproportionally for powers
        greater than 1.
        """
        if isinstance(target, DiscreteTargetCurve):
            pairs = _matched_pairs(
                target,
                result.input_angles,
                result.output_angles,
            )
            if len(pairs) < 2:
                return PENALTY_INSUFFICIENT_POINTS
            total = 0.0
            weight_total = 0.0
            for target_output, actual_output, weight in pairs:
                total += weight * abs(
                    actual_output - target_output
                ) ** self._deviation_power
                weight_total += weight
            if weight_total <= 0.0:
                return PENALTY_INSUFFICIENT_POINTS
            return total / weight_total
        transfer_curve = TransferCurve(
            input_angles=result.input_angles,
            output_angles=result.output_angles,
        )
        if self._deviation_power == 1.0:
            key = (id(target), transfer_curve.input_angles)
            if key not in self._cache:
                self._cache[key] = ErrorMetric(
                    target=target.sample(
                        transfer_curve.input_angles
                    )
                )
            return self._cache[key].calculate(transfer_curve)
        sampled = target.sample(transfer_curve.input_angles)
        deviations = [
            abs(actual - desired) ** self._deviation_power
            for actual, desired in zip(
                transfer_curve.output_angles,
                sampled.output_angles,
            )
        ]
        return sum(deviations) / len(deviations)

    @property
    def weights(
        self,
    ) -> tuple[float, ...] | None:
        """The configured per-position weights (None when the
        fitness defaults to 1 for every pair)."""
        return self._weights

    def evaluate(
        self,
        pairs: list[tuple[SimulationResult, TargetCurve]],
        *,
        weights: tuple[float, ...] | None = None,
    ) -> float:
        """
        Evaluate a candidate over all brake positions.

        Parameters
        ----------
        pairs:
            One (SimulationResult, TargetCurve) pair per brake
            position, ordered by increasing brake position; the
            last pair is the maximum brake position (outermost).
        weights:
            Optional per-pair weights overriding the configured
            ones for this call (used when only a subset of the
            brake positions could be evaluated, issue #111).
            Must match the number of pairs when given.

        Returns
        -------
        float
            Fitness value (lower is better).  Blocking in any pair
            results in fitness >= PENALTY_BASE.
        """
        if not pairs:
            raise ValueError(
                "At least one (simulation, target) pair is required."
            )

        if weights is None:
            weights = self._weights
        if weights is None:
            weights = tuple(1.0 for _ in pairs)
        if len(weights) != len(pairs):
            raise ValueError(
                "Number of weights must match number of pairs."
            )

        if any(not result.success for result, _ in pairs):
            logger.debug("Blocking brake position detected.")
            return PENALTY_MAX_BLOCKING

        errors = self._pair_errors(pairs)
        weighted_sum = sum(
            weight * self._curve_weight_scale(target) * error
            for (_, target), weight, error in zip(
                pairs,
                weights,
                errors,
            )
        )
        max_term = self._max_weight * max(errors)

        endpoint_term = 0.0
        if self._endpoint_constraint is not None:
            endpoint_term = self._endpoint_constraint.evaluate(
                pairs[-1][0].output_angles
            )

        fitness = weighted_sum + max_term + endpoint_term
        logger.debug("Brake curve fitness: %s", fitness)
        return fitness

    def __call__(
        self,
        pairs: list[tuple[SimulationResult, TargetCurve]],
    ) -> float:
        return self.evaluate(pairs)
