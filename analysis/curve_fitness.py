"""
analysis/curve_fitness.py

Fitness function for mechanism optimization.

Blocking mechanisms receive FINITE penalties based on:
- How early the blocking occurs (closer to start = worse)
- How many points are missing
- A finer gradient: the partial curve error over the
  successfully simulated points, which guides the optimizer
  toward non-blocking configurations even when the block
  position and missing-point count are identical.

CRITICAL: For multi-stage mechanisms, ALL stages must succeed.
If ANY stage blocks, the entire mechanism receives a penalty.
This prevents the optimizer from accepting solutions where
intermediate stages block but later stages still produce output.

The key insight: simulation is a tuple of SimulationResult, one per stage.
We must check ALL of them for blocking, not just the final stage.
"""

from __future__ import annotations

import logging

from analysis.error_metric import ErrorMetric
from analysis.target_curve import TargetCurve, DiscreteTargetCurve
from analysis.transfer_curve import TransferCurve
from core.tolerance import ANGLE_TOLERANCE
from optimization.fitness_function import FitnessFunction
from simulation.simulation_result import SimulationResult
from validation.stage_validation_result import (
    StageValidationResult,
)

logger = logging.getLogger(__name__)

# Penalty constants - ALL FINITE
# These ensure blocking mechanisms always score worse than non-blocking ones
PENALTY_BASE = 10000.0           # Minimum penalty for any blocking
PENALTY_MAX_BLOCKING = 100000.0  # Maximum penalty (blocking at motion start)
PENALTY_MISSING_POINT = 100.0   # Per missing point
PENALTY_INSUFFICIENT_POINTS = 100000.0  # Too few points for valid curve

# Weight of the partial-curve error term added to blocking penalties.
# The partial error is the mean absolute deviation of the successfully
# simulated output angles from the target curve, sampled at those same
# input angles.  Adding it gives the optimizer a smooth gradient inside
# the blocking region (where many candidates share an identical block
# position and point count) without disturbing the non-blocking regime,
# because the term is strictly additive on top of PENALTY_BASE.
PARTIAL_CURVE_WEIGHT = 50.0

# Default weight of the gradient (slope) deviation term added to
# the non-blocking fitness.  The position error alone can accept a
# curve whose supporting points match the target while the curve
# oscillates between them; comparing the slopes of consecutive
# segments penalises such shapes (issue #65).
GRADIENT_WEIGHT = 0.5


def _segment_slopes(
    input_angles: tuple[float, ...],
    output_angles: tuple[float, ...],
) -> tuple[float, ...]:
    """
    Slopes of the curve segments between consecutive points.
    """

    slopes: list[float] = []

    for index in range(
        1,
        len(input_angles),
    ):
        delta_input = (
            input_angles[index]
            - input_angles[index - 1]
        )

        if delta_input == 0.0:
            slopes.append(0.0)
            continue

        slopes.append(
            (
                output_angles[index]
                - output_angles[index - 1]
            )
            / delta_input
        )

    return tuple(slopes)


def gradient_deviation(
    target: TargetCurve,
    input_angles: tuple[float, ...],
    output_angles: tuple[float, ...],
) -> float:
    """
    Mean absolute deviation between the slopes of the actual
    and the target transfer curve.

    The slopes are compared segment by segment between
    consecutive (matched) support points, so a curve that hits
    every target point but zig-zags between them receives a
    positive deviation while a straight run through the points
    receives (nearly) zero.  Fewer than two points define no
    segment, so the deviation is zero in that case.

    For a ``DiscreteTargetCurve`` each segment is weighted by
    the mean of its two endpoint weights, so the gradient term
    respects the per-support-point weights like the position
    error does (issue #164).
    """

    if len(input_angles) < 2 or len(output_angles) < 2:
        return 0.0

    if len(input_angles) != len(output_angles):
        return 0.0

    point_weights: list[float] = []

    if isinstance(target, DiscreteTargetCurve):

        target_inputs: list[float] = []
        actual_outputs: list[float] = []
        target_outputs: list[float] = []

        for input_angle, actual_output in zip(
            input_angles,
            output_angles,
        ):
            index = target.support_index(
                input_angle,
            )

            if index is None:
                continue

            target_inputs.append(
                input_angle,
            )
            actual_outputs.append(
                actual_output,
            )
            target_outputs.append(
                target.output_angles[index],
            )
            # Issue #164: the gradient term must respect the
            # per-support-point weights as well, so a heavily
            # weighted point also dominates the slope deviation
            # of its adjacent segments.
            point_weights.append(
                target.weights[index],
            )

    else:

        target_inputs = list(input_angles)
        actual_outputs = list(output_angles)
        target_outputs = list(
            target.sample(
                tuple(input_angles),
            ).output_angles,
        )
        point_weights = [
            1.0 for _ in target_inputs
        ]

    if len(target_inputs) < 2:
        return 0.0

    actual_slopes = _segment_slopes(
        tuple(target_inputs),
        tuple(actual_outputs),
    )

    target_slopes = _segment_slopes(
        tuple(target_inputs),
        tuple(target_outputs),
    )

    # each segment is weighted by the mean of its two endpoint
    # weights
    total = 0.0
    weight_total = 0.0

    for index, (actual_slope, target_slope) in enumerate(
        zip(
            actual_slopes,
            target_slopes,
        )
    ):
        segment_weight = (
            point_weights[index]
            + point_weights[index + 1]
        ) / 2.0
        total += segment_weight * abs(
            actual_slope - target_slope
        )
        weight_total += segment_weight

    if weight_total <= 0.0:
        return 0.0

    return total / weight_total


def partial_curve_error(
    target: TargetCurve,
    input_angles: tuple[float, ...],
    output_angles: tuple[float, ...],
) -> float:
    """
    Mean absolute error of a partial output against the target.

    Used inside the blocking region to provide a finer gradient:
    among blocking candidates that block at the same position with
    the same number of points, the one whose partial output is closer
    to the target scores better.

    Fewer than two points cannot define a curve, so the error is
    zero (no gradient is available in that case).

    For a non-interpolating ``DiscreteTargetCurve`` only the input
    angles that coincide with a support point are compared; every
    other angle is ignored.  This keeps the comparison at the
    prescribed support points and never uses interpolation between
    them.
    """

    if len(input_angles) < 2 or len(output_angles) < 2:
        return 0.0

    if len(input_angles) != len(output_angles):
        return 0.0

    pairs = _matched_pairs(
        target,
        input_angles,
        output_angles,
    )

    if len(pairs) < 2:
        return 0.0

    total = 0.0
    weight_total = 0.0
    for target_output, actual_output, weight in pairs:
        total += weight * abs(actual_output - target_output)
        weight_total += weight

    if weight_total <= 0.0:
        return 0.0

    return total / weight_total


def _matched_pairs(
    target: TargetCurve,
    input_angles: tuple[float, ...],
    output_angles: tuple[float, ...],
) -> list[tuple[float, float, float]]:
    """
    Triples of (target_output, actual_output, weight) used for
    comparison.

    For a regular ``TargetCurve`` (defined everywhere) every
    simulated input angle is compared, sampling the target at the
    simulated input angles exactly as before; the weight is 1.

    For a ``DiscreteTargetCurve`` only the input angles that
    coincide (within tolerance) with a support point contribute;
    the target output is taken directly from that support point,
    so no interpolation between support points is ever used.  The
    weight is the support point's fitness weight (default 1).
    """

    if isinstance(target, DiscreteTargetCurve):

        pairs: list[tuple[float, float, float]] = []

        for input_angle, actual_output in zip(
            input_angles,
            output_angles,
        ):
            index = target.support_index(input_angle)

            if index is None:
                continue

            pairs.append(
                (
                    target.output_angles[index],
                    actual_output,
                    target.weights[index],
                )
            )

        return pairs

    target_curve = target.sample(input_angles)

    return [
        (target_output, actual_output, 1.0)
        for target_output, actual_output in zip(
            target_curve.output_angles,
            output_angles,
        )
    ]


class CurveFitness(FitnessFunction):
    """
    Fitness with position-based blocking penalties and a finer
    gradient inside the blocking region.

    For multi-stage mechanisms: ALL stages must succeed.
    Blocking in ANY stage results in penalty.

    Penalty formula for blocking (with finer gradient):
        fitness = PENALTY_BASE +
                  (PENALTY_MAX_BLOCKING - PENALTY_BASE) * (1 - normalized_block_position) +
                  missing_points * PENALTY_MISSING_POINT +
                  PARTIAL_CURVE_WEIGHT * partial_curve_error

    Where normalized_block_position is the FIRST blocking position,
    normalized across the motion range:
        - 0.0 at motion start -> MAXIMUM penalty (PENALTY_MAX_BLOCKING)
        - 1.0 at motion end -> MINIMUM penalty (PENALTY_BASE)

    The partial-curve error term (``finer_gradient``) compares the
    successfully simulated output angles of the final stage against
    the target curve.  It is strictly additive, so it can only
    increase a blocking fitness; it never breaks the guarantee that
    blocking fitness >= PENALTY_BASE and non-blocking fitness
    < PENALTY_BASE.  Setting ``finer_gradient=False`` disables the
    term, collapsing the blocking penalty to the plain position +
    missing-point model.

    Guarantees:
        - Non-blocking: fitness < PENALTY_BASE (10000)
        - Blocking: fitness >= PENALTY_BASE
        - Earlier blocking = higher fitness = worse
        - All blocking mechanisms can be ranked against each other
    """

    def __init__(
        self,
        *,
        target_curve: TargetCurve,
        motion_start: float = 0.0,
        motion_range: float = 1.0,
        finer_gradient: bool = True,
        gradient_weight: float = GRADIENT_WEIGHT,
    ) -> None:
        """
        Parameters
        ----------
        target_curve : TargetCurve
            Desired input/output relationship
        motion_start : float
            Start of motion range in radians (for position-based penalty)
        motion_range : float
            Total motion range in radians (end - start, for normalization)
        finer_gradient : bool
            When True (default), add a partial-curve error term to
            blocking penalties so the optimizer gets a smoother gradient
            inside the blocking region.  Set False for the plain
            position + missing-point penalty.
        gradient_weight : float
            Weight of the slope-deviation term in the non-blocking
            fitness (issue #65).  Besides the point-wise absolute
            error, the mean absolute deviation between the slopes
            of consecutive support-point segments and the target
            slopes is added, scaled by this weight.  Set to 0.0 to
            restore the purely point-wise fitness.
        """
        self._target_curve = target_curve
        self._motion_start = motion_start
        self._motion_range = motion_range
        self._finer_gradient = finer_gradient
        self._gradient_weight = gradient_weight
        self._cache: dict[tuple[float, ...], ErrorMetric] = {}

    def evaluate(
        self,
        simulation: tuple[SimulationResult, ...],
        validation: tuple[StageValidationResult, ...] | None = None,
    ) -> float:
        """
        Evaluate a simulated mechanism.

        The simulation parameter is a TUPLE of SimulationResult objects,
        one for each stage in the mechanism. For a multi-stage mechanism,
        ALL stages must succeed (not block) for the mechanism to be valid.

        Optional stage validation results (one per stage) refine the
        blocking detection: the simulation samples only a finite set of
        input angles, so it can miss a block that occurs between support
        points.  A stage is therefore treated as blocking when EITHER the
        simulation reports a block OR the validation reports a failure
        inside the stage's traversed input interval.  Validation failures
        outside that interval are ignored: the validation sweeps the
        stage's complete build-space lever-angle segment, large parts of
        which are never traversed during the target motion (issue #71).
        When a validation failure is relevant, its
        ``failed_at_input_angle`` is preferred over the simulation's
        ``blocked_at`` because it locates the block more precisely.

        Returns
        -------
        float
            Fitness value (lower is better)
            - Non-blocking (all stages succeed): < 10000
            - Blocking (any stage fails): >= 10000 (earlier blocking = higher)
        """
        if not simulation:
            raise ValueError("Simulation must contain at least one stage.")

        # --- CHECK ALL STAGES FOR BLOCKING ---
        # CRITICAL: We must check EVERY stage, not just the final one
        # If ANY stage blocks, the entire mechanism is invalid.
        #
        # Blocking is detected from BOTH sources:
        #   - simulation: a stage's SimulationResult.success is False
        #   - validation: a stage's StageValidationResult.valid is False
        #
        # The simulation only checks the support points of the target
        # curve, so a stage that blocks between support points can still
        # report success.  The validation samples the full stage input
        # range and therefore closes that gap using information that is
        # already computed during mechanism construction.
        #
        # The validation sweeps the stage's complete build-space
        # lever-angle segment, which is typically much wider than the
        # interval the stage actually traverses during the target
        # motion (issue #71): a stage whose output lever segment is
        # 60..300 deg can easily fail the full sweep while the motion
        # only uses a fraction of it.  A validation failure therefore
        # only counts as a block when it happens inside the stage's
        # traversed input interval (first to last simulated input
        # angle of the preceding stage, extended by one simulation
        # step so a block just past the last sampled support point is
        # still caught).
        all_success = True
        earliest_block_angle = None
        min_points = float('inf')

        for index, result in enumerate(simulation):
            stage_blocked = not result.success

            validation_result = (
                validation[index]
                if validation is not None and index < len(validation)
                else None
            )

            if validation_result is not None and not validation_result.valid:
                if self._validation_failure_in_traversed_range(
                    simulation,
                    index,
                    validation_result,
                ):
                    stage_blocked = True

            if stage_blocked:
                all_success = False

                # Prefer the validation's failed input angle when it
                # lies inside the traversed range: it is sampled more
                # finely than the simulation's support points and
                # therefore locates the block more precisely.
                block_angle = None
                validation_angle = (
                    validation_result.failed_at_input_angle
                    if validation_result is not None
                    and self._validation_failure_in_traversed_range(
                        simulation,
                        index,
                        validation_result,
                    )
                    and validation_result.failed_at_input_angle is not None
                    else None
                )
                if validation_angle is not None:
                    block_angle = validation_angle
                elif result.blocked_at is not None:
                    block_angle = result.blocked_at

                if block_angle is not None:
                    if earliest_block_angle is None or block_angle < earliest_block_angle:
                        earliest_block_angle = block_angle
                # Track minimum points across all stages
                if len(result.input_angles) < min_points:
                    min_points = len(result.input_angles)

        # --- ANY STAGE BLOCKED: APPLY PENALTY ---
        if not all_success:
            calculated_points = int(min_points)

            # Position-based penalty (earlier = worse)
            if earliest_block_angle is not None and self._motion_range > 0:
                # Normalize block position: 0.0 at start, 1.0 at end
                normalized_pos = max(0.0, min(1.0,
                    (earliest_block_angle - self._motion_start) / self._motion_range))
                # Invert: blocking at start (pos=0) -> max penalty, at end (pos=1) -> min penalty
                blocking_penalty = (PENALTY_MAX_BLOCKING - PENALTY_BASE) * (1.0 - normalized_pos)
            else:
                # Unknown block position: use maximum penalty
                blocking_penalty = PENALTY_MAX_BLOCKING - PENALTY_BASE

            # Missing points penalty (encourages more complete simulations)
            expected_points = 11  # Standard for comparison
            missing_penalty = max(0, expected_points - calculated_points) * PENALTY_MISSING_POINT

            # Finer gradient: partial curve error over the successfully
            # simulated points of the final stage.  This rewards mechanisms
            # whose partial output is closer to the target, giving the
            # optimizer a smooth gradient inside the blocking region.  The
            # term is strictly additive, so it cannot pull a blocking
            # fitness below PENALTY_BASE.
            partial_term = 0.0
            if self._finer_gradient:
                final_result = simulation[-1]
                partial_error = partial_curve_error(
                    self._target_curve,
                    final_result.input_angles,
                    final_result.output_angles,
                )
                partial_term = PARTIAL_CURVE_WEIGHT * partial_error

            fitness = PENALTY_BASE + blocking_penalty + missing_penalty + partial_term

            logger.debug(
                "Blocking detected in stage: earliest_at=%s, points=%d, fitness=%s",
                earliest_block_angle, calculated_points, fitness
            )

            return fitness

        # --- ALL STAGES SUCCESSFUL: EVALUATE CURVE FIT ---
        # Only if ALL stages succeeded do we evaluate the curve fit.
        #
        # For a non-interpolating DiscreteTargetCurve the fitness is the
        # mean absolute error of the overall transfer curve: the original
        # support-point inputs (simulation[0].input_angles) are compared
        # against the final stage outputs (simulation[-1].output_angles),
        # and the target is sampled only at those support points.  No
        # interpolation between support points is used.  This keeps the
        # established single-stage behaviour (where simulation[0] ==
        # simulation[-1]) and extends it correctly to chained stages:
        # the support points flow through the kinematic chain as the
        # first-stage inputs, and the last-stage outputs are matched to
        # the target at those same support points.
        final_result = simulation[-1]

        if isinstance(self._target_curve, DiscreteTargetCurve):
            first_result = simulation[0]

            if len(first_result.input_angles) < 2:
                return PENALTY_INSUFFICIENT_POINTS

            pairs = _matched_pairs(
                self._target_curve,
                first_result.input_angles,
                final_result.output_angles,
            )

            if len(pairs) < 2:
                return PENALTY_INSUFFICIENT_POINTS

            total = 0.0
            weight_total = 0.0
            for target_output, actual_output, weight in pairs:
                total += weight * abs(actual_output - target_output)
                weight_total += weight

            if weight_total <= 0.0:
                return PENALTY_INSUFFICIENT_POINTS

            curve_fitness = total / weight_total

            gradient_term = 0.0
            if self._gradient_weight > 0.0:
                gradient_term = self._gradient_weight * gradient_deviation(
                    self._target_curve,
                    first_result.input_angles,
                    final_result.output_angles,
                )
                curve_fitness += gradient_term

            logger.debug(
                "Non-blocking discrete solution: fitness=%s (gradient term=%s)",
                curve_fitness,
                gradient_term,
            )

            return curve_fitness

        result = final_result  # Final stage result (legacy path)

        if len(result.input_angles) < 2:
            return PENALTY_INSUFFICIENT_POINTS

        transfer_curve = TransferCurve(
            input_angles=result.input_angles,
            output_angles=result.output_angles,
        )

        key = transfer_curve.input_angles
        if key not in self._cache:
            self._cache[key] = ErrorMetric(target=self._target_curve.sample(key))

        curve_fitness = self._cache[key].calculate(transfer_curve)

        if self._gradient_weight > 0.0:
            curve_fitness += self._gradient_weight * gradient_deviation(
                self._target_curve,
                result.input_angles,
                result.output_angles,
            )

        logger.debug("Non-blocking solution: fitness=%s", curve_fitness)

        return curve_fitness

    @staticmethod
    def _traversed_input_range(
        simulation: tuple[SimulationResult, ...],
        stage_index: int,
    ) -> tuple[float, float] | None:
        """
        Input angle interval a stage actually traversed during
        the simulation.

        The input angles of a stage are the output angles produced
        by the preceding stage, so the traversed interval of stage
        ``stage_index`` is derived from that stage's simulated
        output angles.  For the first stage the motion is external
        and its own simulated input angles describe the interval.
        """

        source = (
            simulation[stage_index - 1]
            if stage_index > 0
            else simulation[stage_index]
        )

        if stage_index > 0:
            angles = source.output_angles
        else:
            angles = source.input_angles

        if len(angles) == 0:
            return None

        return (
            min(angles),
            max(angles),
        )

    def _validation_failure_in_traversed_range(
        self,
        simulation: tuple[SimulationResult, ...],
        stage_index: int,
        validation_result: StageValidationResult,
    ) -> bool:
        """
        Whether a validation failure happened inside the stage's
        traversed input interval and therefore describes a block
        the target motion actually runs into.

        The validator sweeps the stage's complete build-space
        lever-angle segment.  Failures outside the traversed
        interval concern configurations the target motion never
        reaches; treating them as blocking produced false
        positives (issue #71).  Without a failure angle the
        failure cannot be located, so the conservative choice is
        to treat it as blocking.
        """

        if validation_result.valid:
            return False

        failed_at = validation_result.failed_at_input_angle

        if failed_at is None:
            return True

        traversed = self._traversed_input_range(
            simulation,
            stage_index,
        )

        if traversed is None:
            return True

        low, high = traversed

        margin = self._motion_step(simulation)

        return (
            low - margin - ANGLE_TOLERANCE
            <= failed_at
            <= high + margin + ANGLE_TOLERANCE
        )

    @staticmethod
    def _motion_step(
        simulation: tuple[SimulationResult, ...],
    ) -> float:
        """
        Sampling step of the simulated motion, used as the
        margin when deciding whether a validation failure lies
        inside the traversed interval.
        """

        for result in simulation:
            angles = result.input_angles
            if len(angles) >= 2:
                return abs(
                    angles[1] - angles[0]
                )

        return 0.0

    def __call__(
        self,
        transfer_curve: TransferCurve,
    ) -> float:
        """
        Backwards-compatible interface.

        For a non-interpolating ``DiscreteTargetCurve`` the mean
        absolute error is computed only at the transfer-curve input
        angles that coincide with a support point, without
        interpolating between support points.
        """
        if isinstance(self._target_curve, DiscreteTargetCurve):

            pairs = _matched_pairs(
                self._target_curve,
                transfer_curve.input_angles,
                transfer_curve.output_angles,
            )

            if len(pairs) < 2:
                return PENALTY_INSUFFICIENT_POINTS

            total = 0.0
            weight_total = 0.0
            for target_output, actual_output, weight in pairs:
                total += weight * abs(actual_output - target_output)
                weight_total += weight

            if weight_total <= 0.0:
                return PENALTY_INSUFFICIENT_POINTS

            fitness = total / weight_total

            if self._gradient_weight > 0.0:
                fitness += self._gradient_weight * gradient_deviation(
                    self._target_curve,
                    transfer_curve.input_angles,
                    transfer_curve.output_angles,
                )

            return fitness

        key = transfer_curve.input_angles
        if key not in self._cache:
            self._cache[key] = ErrorMetric(target=self._target_curve.sample(key))

        return self._cache[key].calculate(transfer_curve)
