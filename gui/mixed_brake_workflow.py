"""gui/mixed_brake_workflow.py

End-to-end workflow for the MIXED BRAKE (mixer) mode:
mechanism CSV with a ``pivot_on`` mixer lever, two base target
curves (unbraked / fully braked), an evenly spaced brake grid
(0/25/50/75/100 % brake travel) with blended derivative target
curves, the soft minimum transmission angle criterion and the
evolutionary optimization over ALL brake positions.

The module is independent of any particular UI framework;
``gui/app.py`` (Streamlit) is a thin layer on top of it and the
unit tests exercise the workflow directly.

User I/O angles are in DEGREES, internal calculations use
RADIANS.
"""

from __future__ import annotations

import math
import multiprocessing
import random
import tempfile
from dataclasses import (
    dataclass,
    field,
)
from functools import partial
from pathlib import Path
from collections.abc import Callable

from analysis.brake_curve_fitness import (
    BrakeCurveFitness,
)
from analysis.brake_grid import (
    BrakeGridSettings,
    blend_target_curves,
    make_brake_grid,
)
from analysis.curve_plotter import (
    CurvePlotter,
    MechanismPlotState,
    lever_dof_map,
    mechanism_states_from_results,
)
from analysis.endpoint_constraint import (
    EndpointConstraint,
)
from analysis.target_curve import TargetCurve
from analysis.transmission_angle import (
    TransmissionAngleConstraint,
    min_transmission_angle,
)
from core.point3d import Point3D
from gui.workflow import (
    OptimizationStopped,
    WorkflowError,
    _drive_lever_id,
    _output_lever_id,
    _text_to_temp_file,
)
from mechanism_io.csv_convention import (
    INTERNATIONAL,
    CsvConvention,
    output_convention_for,
)
from mechanics.mixed_brake_builder import (
    MechanismBuildError,
    MixedBrakeBuilder,
)
from mechanism_io.csv_reader import CsvReader
from mechanism_io.csv_writer import CsvWriter
from model.mechanism_definition import (
    MechanismDefinition,
)
from optimization.csv_parameter_factory import (
    CsvParameterFactory,
)
from optimization.evolution_engine import (
    EvolutionEngine,
)
from optimization.mixed_brake_optimizer import (
    MixedBrakeOptimizer,
    brake_angle_parameter_name,
)
from optimization.parameter import Parameter
from optimization.parameter_mutation import (
    ParameterMutation,
)
from optimization.parameter_set import ParameterSet
from optimization.population_factory import (
    PopulationFactory,
)
from optimization.reproduction import Reproduction
from simulation.mechanism_simulator import (
    MechanismSimulator,
)
from simulation.motion_provider import (
    MotionProvider,
)
from simulation.motion_range import MotionRange
from simulation.point_motion import PointMotion

__all__ = [
    "MixedBrakeInputs",
    "MixedBrakeResult",
    "MixedBrakeSettings",
    "MixedBrakeState",
    "build_mixed_brake_grid",
    "build_mixed_brake_state",
    "load_mixed_brake_inputs",
    "mixed_brake_parameter_template",
    "mixed_brake_preview",
    "run_mixed_brake_optimization",
]


@dataclass(frozen=True, slots=True)
class MixedBrakeSettings:
    """Settings of the mixed brake optimization."""

    population_size: int = 40
    children_count: int = 40
    selection_count: int = 12
    mutation_strength: float = 0.03
    max_generations: int = 40
    stagnation_limit: int = 20
    stagnation_tolerance: float = 1e-8
    target_fitness: float = 0.005
    brake_positions: int = 5
    transmission_angle_deg: float = 20.0
    transmission_weight: float = 1.0
    brake_effect_weight: float = 1.0
    gradient_weight: float = 0.0
    workers: int = 0
    seed: int = 42


@dataclass(frozen=True, slots=True)
class MixedBrakeInputs:
    """Parsed and validated mixed brake inputs."""

    definition: MechanismDefinition
    unbraked: TargetCurve
    braked: TargetCurve
    motion_start_deg: float
    motion_travel_deg: float
    motion_step_deg: float
    brake_min_deg: float
    brake_max_deg: float
    input_angles: (
        tuple[float, ...] | None
    ) = None
    output_convention: (
        CsvConvention | None
    ) = None

    """
    ``input_angles`` is the motion support grid (radians)
    taken from the support points of the unbraked target
    curve when that curve is discrete (GUI mixed brake
    mode).  When ``None`` (e.g. after
    ``load_mixed_brake_inputs`` with an interpolating
    curve), the motion falls back to the evenly spaced
    ``MotionRange`` built from the ``motion_*_deg`` fields.

    ``output_convention`` is the CSV convention of the input
    files (issue #152): the exported mechanism.csv is written
    in the same convention as the inputs.  ``None`` falls back
    to the international convention.
    """


@dataclass(frozen=True, slots=True)
class MixedBrakeResult:
    """Outcome of a completed mixed brake optimization."""

    best_score: float
    stop_reason: str
    generations: int
    brake_positions_deg: tuple[float, ...]
    fitness_history: tuple[float, ...]
    best_values: dict[str, float]
    html: str
    min_transmission_angle_deg: float = field(
        default=0.0,
    )
    optimized_definition: (
        MechanismDefinition | None
    ) = None
    mechanism_csv: str = ""


@dataclass(frozen=True, slots=True)
class MixedBrakeState:
    """Visualization state of one brake position."""

    brake_fraction: float
    brake_angle_deg: float
    input_angles_deg: tuple[float, ...]
    target_deg: tuple[float, ...]
    actual_deg: tuple[float, ...]
    states: tuple[
        MechanismPlotState,
        MechanismPlotState,
        MechanismPlotState,
    ]


@dataclass(frozen=True, slots=True)
class _MixedBrakeGrid:
    """Grid of one blended target curve and one
    simulated mechanism state per brake position."""

    fractions: tuple[float, ...]
    brake_positions_deg: tuple[float, ...]
    input_angles_deg: tuple[float, ...]
    targets_deg: (
        tuple[tuple[float, ...], ...]
    )
    states: (
        tuple[MixedBrakeState | None, ...]
    )
    min_transmission_angle_deg: float


def load_mixed_brake_inputs(
    mechanism_csv: str,
    unbraked_csv: str,
    braked_csv: str,
    *,
    motion_start_deg: float = -10.0,
    motion_travel_deg: float = 20.0,
    motion_step_deg: float = 2.0,
) -> MixedBrakeInputs:
    """Load and validate the mixed brake inputs from CSV
    text.

    Raises WorkflowError with a user-facing message
    on invalid input.
    """
    try:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            mechanism_path = _text_to_temp_file(
                directory,
                "mechanism.csv",
                mechanism_csv,
            )
            unbraked_path = _text_to_temp_file(
                directory,
                "target_curve_unbraked.csv",
                unbraked_csv,
            )
            braked_path = _text_to_temp_file(
                directory,
                "target_curve_braked.csv",
                braked_csv,
            )
            return _load_mixed_brake_inputs(
                mechanism_path,
                unbraked_path,
                braked_path,
                motion_start_deg=motion_start_deg,
                motion_travel_deg=motion_travel_deg,
                motion_step_deg=motion_step_deg,
            )
    except WorkflowError:
        raise
    except Exception as error:
        raise WorkflowError(
            f"Eingabedatei konnte nicht gelesen "
            f"werden: {error}",
        ) from error


def mixed_brake_inputs_from_parts(
    definition: MechanismDefinition,
    unbraked: TargetCurve,
    braked: TargetCurve,
    *,
    motion_start_deg: float = -10.0,
    motion_travel_deg: float = 20.0,
    motion_step_deg: float = 2.0,
    output_convention: (
        CsvConvention | None
    ) = None,
) -> MixedBrakeInputs:
    """Build mixed brake inputs from an (edited)
    mechanism definition and the two base target
    curves.

    Raises WorkflowError when the definition does not
    contain at least one mixer lever with pivot_on, or
    when the pivot_on levers do not share the same
    adjusting lever.
    """
    mixers = [
        lever
        for lever in definition.levers
        if lever.pivot_on is not None
    ]
    if len(mixers) < 1:
        raise WorkflowError(
            "Der Mischer-Modus ben\u00f6tigt mindestens einen "
            "Hebel mit pivot_on (Mischerhebel); "
            f"gefunden: {len(mixers)}."
        )
    reference_ids = {
        lever.pivot_reference.lever_id
        for lever in mixers
    }
    if len(reference_ids) != 1:
        raise WorkflowError(
            "Alle Hebel mit pivot_on m\u00fcssen auf denselben "
            "Verstellhebel verweisen; gefunden: "
            f"{sorted(reference_ids)}."
        )
    mixer = mixers[0]
    brake = definition.get_lever(
        mixer.pivot_reference.lever_id
    )
    # Issue #155: the support grid is the union of both
    # curves' grids, independent of the upload order.
    support_angles = _union_support(
        getattr(unbraked, "input_angles", None),
        getattr(braked, "input_angles", None),
    )
    return MixedBrakeInputs(
        definition=definition,
        unbraked=unbraked,
        braked=braked,
        motion_start_deg=motion_start_deg,
        motion_travel_deg=motion_travel_deg,
        motion_step_deg=motion_step_deg,
        input_angles=support_angles,
        brake_min_deg=math.degrees(
            brake.angle_start
        ),
        brake_max_deg=math.degrees(
            brake.resolved_brake_position
        ),
        output_convention=output_convention,
    )


def _load_mixed_brake_inputs(
    mechanism_path,
    unbraked_path,
    braked_path,
    *,
    motion_start_deg: float,
    motion_travel_deg: float,
    motion_step_deg: float,
) -> MixedBrakeInputs:
    try:
        definition = CsvReader.read_mechanism(
            mechanism_path,
        )
        mixers = [
            lever
            for lever in definition.levers
            if lever.pivot_on is not None
        ]
        if len(mixers) < 1:
            raise WorkflowError(
                "Der Mischer-Modus benötigt mindestens einen "
                "Hebel mit pivot_on (Mischerhebel); "
                f"gefunden: {len(mixers)}."
            )
        reference_ids = {
            lever.pivot_reference.lever_id
            for lever in mixers
        }
        if len(reference_ids) != 1:
            raise WorkflowError(
                "Alle Hebel mit pivot_on müssen auf "
                "denselben Verstellhebel verweisen; gefunden: "
                f"{sorted(reference_ids)}."
            )
        mixer = mixers[0]
        brake = definition.get_lever(
            mixer.pivot_reference.lever_id
        )
        unbraked = TargetCurve.from_csv_strict(
            unbraked_path,
        )
        braked = TargetCurve.from_csv_strict(
            braked_path,
        )
    except WorkflowError:
        raise
    except Exception as error:
        raise WorkflowError(
            f"Eingabedatei konnte nicht gelesen "
            f"werden: {error}",
        ) from error
    return MixedBrakeInputs(
        definition=definition,
        unbraked=unbraked,
        braked=braked,
        motion_start_deg=motion_start_deg,
        motion_travel_deg=motion_travel_deg,
        motion_step_deg=motion_step_deg,
        # Issue #155: union of both curves' support grids,
        # independent of the upload order.
        input_angles=_union_support(
            getattr(unbraked, "input_angles", None),
            getattr(braked, "input_angles", None),
        ),
        brake_min_deg=math.degrees(
            brake.angle_start
        ),
        brake_max_deg=math.degrees(
            brake.resolved_brake_position
        ),
        # Issue #152: the exported mechanism.csv uses the
        # convention of the input files.
        output_convention=output_convention_for(
            mechanism_path,
            unbraked_path,
            braked_path,
        ),
    )


def mixed_brake_parameter_template(
    inputs: MixedBrakeInputs,
) -> ParameterSet:
    """Editable optimization parameter template of the
    mixer mechanism.

    In addition to the standard CSV parameters, the
    brake lever's fully braked position is exposed as
    its own optimizable parameter (issue #127): its
    bounds are the brake lever's admissible angle
    segment ``[angle_min, angle_max]``; its start value is
    the lever's dedicated ``brake_position`` attribute when
    one is set (issue #127: separate initial values for the
    braked and unbraked brake lever position), otherwise the
    legacy fallback ``angle_max``.  The optimizer can
    therefore place the 100 % braking position freely inside
    the admissible segment instead of always pinning it to
    the maximum allowed value.
    """
    template = CsvParameterFactory.create(
        inputs.definition,
    )
    brake = inputs.definition.get_lever(
        _brake_lever_id(inputs.definition),
    )
    parameters = tuple(template.parameters) + (
        Parameter(
            name=brake_angle_parameter_name(
                brake.id,
            ),
            minimum=brake.angle_min,
            maximum=brake.angle_max,
            value=brake.resolved_brake_position,
        ),
    )
    return ParameterSet(
        parameters=parameters,
    )


def _motion_range(
    inputs: MixedBrakeInputs,
) -> MotionRange:
    return MotionRange(
        start_angle=math.radians(
            inputs.motion_start_deg
        ),
        max_angle=math.radians(
            inputs.motion_travel_deg
        ),
        step=math.radians(
            inputs.motion_step_deg
        ),
    )


def _motion(
    inputs: MixedBrakeInputs,
) -> MotionProvider:
    """Motion provider of the mixed brake workflow.

    When the (unbraked) target curve contributed its
    support points (``input_angles``), the mechanism is
    simulated exactly on those support points via
    ``PointMotion``.  This keeps the blended target
    curves consistent with a discrete target curve,
    which is only defined at its support points
    (issue #84: evaluating it on the fixed default
    -10..+10 deg grid raised a ValueError).

    The support angles are anchored at the drive
    lever's start angle, mirroring the normal
    workflow (``anchored_input_angles``): the drive
    lever sits at its start angle when the virtual
    drive shaft is at the MEAN of all prescribed
    input values and every support point keeps its
    angular distance to that mean.

    Otherwise the evenly spaced ``MotionRange`` from
    the ``motion_*_deg`` fields is used as before.
    """
    if inputs.input_angles is None:
        return _motion_range(inputs)
    return PointMotion(
        angles=_anchored_support_angles(inputs),
    )


def _anchored_support_angles(
    inputs: MixedBrakeInputs,
) -> tuple[float, ...]:
    """Support-point input angles (radians) shifted so
    that the drive lever sits at its start angle
    when the virtual drive shaft is at the MEAN of
    all prescribed input values (same convention as
    the normal workflow's ``anchored_input_angles``).

    The shift is the initial angular offset between
    the drive shaft and the start lever; the
    displayed initial angle of the start lever is
    the mean of the prescribed values (e.g. 0 deg).

    If that shift would move any support point outside
    the admissible lever-angle segment of the drive
    lever (the simulation blocks such input angles),
    the shift is clamped so the whole support range
    stays inside [angle_min, angle_max]."""
    angles = inputs.input_angles
    middle = sum(angles) / len(angles)
    drive = inputs.definition.get_lever(
        _drive_lever_id(inputs.definition),
    )
    offset = drive.angle_start - middle
    lowest = min(angles)
    highest = max(angles)
    lower_bound = drive.angle_min - lowest
    upper_bound = drive.angle_max - highest
    if lower_bound <= upper_bound:
        offset = min(
            max(offset, lower_bound),
            upper_bound,
        )
    else:
        offset = (lower_bound + upper_bound) / 2.0
    return tuple(angle + offset for angle in angles)


def _middle_support_index(
    angles: tuple[float, ...],
) -> int:
    """Zero-based index of the middle support position
    (same round-half-up convention as the normal
    workflow's ``middle_position_index``)."""
    return int(math.floor(len(angles) / 2 + 0.5)) - 1


def _union_support(
    *grids: tuple[float, ...] | None,
) -> tuple[float, ...] | None:
    """Sorted union of the given support grids (issue #155:
    the motion grid must not depend on which of the two
    target curves was uploaded first).  ``None`` when no
    grid is available at all."""
    combined: set[float] = set()
    for grid in grids:
        if grid is not None:
            combined.update(grid)
    if not combined:
        return None
    return tuple(sorted(combined))


def _curve_weight_level(
    curve: TargetCurve,
) -> float:
    """Mean per-support-point weight of a curve (1.0 when the
    curve carries no weights); used as the curve's weight level
    (issue #164)."""
    weights = getattr(curve, "weights", None)
    if not weights:
        return 1.0
    return sum(weights) / len(weights)


def _middle_output(
    curve: TargetCurve,
    fallback_support: tuple[float, ...],
) -> float:
    """Raw target output of one curve at the middle of ITS
    OWN support grid (radians); a strict (discrete) curve is
    only defined at its support points, so the middle of a
    foreign grid must not be used."""
    grid = getattr(curve, "input_angles", None)
    if not grid:
        grid = fallback_support
    grid = tuple(grid)
    return curve.evaluate(
        grid[_middle_support_index(grid)]
    )


def _reference_output_angle(
    inputs: MixedBrakeInputs,
) -> float:
    """Anchor the output lever's start angle is mapped onto
    (radians): the WEIGHTED mean of both target curves' raw outputs,
    weighted by each curve's weight level (issue #164: a heavily
    weighted curve dominates the anchor)
    at their respective middle support positions (issue
    #155: the mean is symmetric, so swapping the two curve
    files no longer biases the optimization toward the
    first curve).  Both curves stay in the same raw
    frame, so the data-side difference (e.g. 60 deg at
    input 0) is preserved."""
    support = inputs.input_angles
    if support is None:
        motion = _motion_range(inputs)
        support = tuple(angle for angle in motion)
    # Issue #164: weight-aware anchor - each curve's middle
    # output is weighted by its own weight level, so a heavily
    # weighted curve dominates the anchor (still symmetric in
    # the curve order, issue #155).
    unbraked_weight = _curve_weight_level(inputs.unbraked)
    braked_weight = _curve_weight_level(inputs.braked)
    middle_unbraked = _middle_output(inputs.unbraked, support)
    middle_braked = _middle_output(inputs.braked, support)
    total_weight = unbraked_weight + braked_weight
    if total_weight <= 0.0:
        return 0.5 * (middle_unbraked + middle_braked)
    return (
        unbraked_weight * middle_unbraked
        + braked_weight * middle_braked
    ) / total_weight


def _output_offset(
    inputs: MixedBrakeInputs,
    definition: MechanismDefinition,
) -> float:
    """Anchor offset (radians) between the output
    lever's start angle and the raw reference output
    of the unbraked target curve."""
    output_angle = definition.get_lever(
        _output_lever_id(definition),
    ).angle_start
    return output_angle - _reference_output_angle(
        inputs,
    )


def _endpoint_constraint(
    inputs: MixedBrakeInputs,
    brake_positions: tuple[float, ...],
) -> EndpointConstraint:
    """Endpoint constraint in the anchored target
    frame: at the maximum brake position the output
    at the last motion point must reach the raw
    braked curve value there (0 deg for the shipped
    example, whose braked curve returns to zero)."""
    del brake_positions
    support = inputs.input_angles
    if support is None:
        support = tuple(
            angle for angle in _motion_range(inputs)
        )
    # Issue #128: the endpoint constraint must not
    # overrule the target curve's own weighting.  Its
    # weight therefore follows the braked curve's weight
    # share of its LAST support point (the very point the
    # constraint enforces):  a low weight keeps the term
    # small, the old fixed 1.0 dominated per-point
    # weights and pulled the result towards the maximum
    # input angle regardless of the weights.
    braked_weights = getattr(
        inputs.braked,
        "weights",
        None,
    )
    if braked_weights:
        endpoint_weight = (
            braked_weights[-1]
            / sum(braked_weights)
        )
    else:
        endpoint_weight = 1.0
    return EndpointConstraint(
        end_angle=inputs.braked.evaluate(
            support[-1],
        ),
        weight=endpoint_weight,
    )

def _blended_targets(
    inputs: MixedBrakeInputs,
    fractions: tuple[float, ...],
    input_angles: tuple[float, ...],
) -> tuple[TargetCurve, ...]:
    """One blended target curve per brake fraction,
    defined on the (anchored) motion angles.

    When the base curves are discrete (mixed brake
    GUI mode), they are evaluated on their own
    support points (issue #84: they cannot be
    evaluated on an arbitrary motion grid) and the
    blended outputs are then placed on the motion
    angles, mirroring the anchoring of the normal
    workflow.  The blended curves also blend the
    base curves' per-support-point weights the same
    way as their outputs (issue #87: the second
    target curve must also be weightable): the
    weight of a support point at brake fraction f is
    (1 - f) * unbraked weight + f * braked weight.
    Otherwise ``blend_target_curves`` evaluates the
    interpolating base curves directly on the
    motion angles as before.
    """
    support = inputs.input_angles
    if support is None:
        return blend_target_curves(
            inputs.unbraked,
            inputs.braked,
            fractions,
            input_angles=input_angles,
        )
    try:
        outputs = tuple(
            tuple(
                (1.0 - fraction)
                * inputs.unbraked.evaluate(angle)
                + fraction
                * inputs.braked.evaluate(angle)
                for angle in support
            )
            for fraction in fractions
        )
    except ValueError as error:
        raise WorkflowError(
            "Die Zielkurven m\u00fcssen auf denselben "
            "St\u00fctzstellen definiert sein: "
            f"{error}",
        ) from error
    unbraked_weights = getattr(
        inputs.unbraked,
        "weights",
        None,
    )
    braked_weights = getattr(
        inputs.braked,
        "weights",
        None,
    )
    if (
        unbraked_weights is not None
        and braked_weights is not None
    ):
        blended_weights = tuple(
            tuple(
                (1.0 - fraction) * unbraked
                + fraction * braked
                for unbraked, braked in zip(
                    unbraked_weights,
                    braked_weights,
                )
            )
            for fraction in fractions
        )
    else:
        blended_weights = tuple(
            None for _ in fractions
        )
    return tuple(
        TargetCurve.from_points_strict(
            input_angles=input_angles,
            output_angles=values,
            weights=weights,
        )
        for values, weights in zip(
            outputs,
            blended_weights,
        )
    )


def _brake_lever_id(
    definition: MechanismDefinition,
) -> int:
    """Id of the adjusting (brake) lever that carries the
    mixer pivot: the pivot_on reference of a mixer lever."""
    mixer = next(
        lever
        for lever in definition.levers
        if lever.pivot_on is not None
    )
    return mixer.pivot_reference.lever_id


def _braked_blocks_but_unbraked_works(
    grid: _MixedBrakeGrid,
) -> bool:
    """True when the unbraked (first) brake position is
    buildable and non-blocking but the fully braked (last)
    position blocks (issue #115)."""
    return (
        bool(grid.states)
        and grid.states[0] is not None
        and grid.states[-1] is None
    )


def _fully_braked_position_works(
    definition: MechanismDefinition,
    beta: float,
    motion: MotionProvider,
) -> bool:
    """True when the mechanism builds and simulates
    without blocking at the brake lever angle ``beta``."""
    try:
        builder = MixedBrakeBuilder(definition)
        mechanism = builder.build(beta)
    except MechanismBuildError:
        return False
    results = MechanismSimulator(
        motion=motion,
    ).simulate(mechanism)
    if len(results) == 0:
        return False
    return all(
        result.success for result in results
    )


def _brake_grid_position(
    brake_min_deg: float,
    brake_max_deg: float,
    *,
    position_count: int = 2,
) -> float:
    """Brake lever angle (degrees) of the fully braked
    grid position, computed exactly like the brake grids
    the reports build from a definition (issue #130).

    Testing a candidate fully braked position through
    this pathway (degrees, re-imported to radians)
    guarantees the later rebuilt grid evaluates the very
    same angle; the blocking boundary of the fully braked
    position is so thin that the conversion round-trip
    otherwise flips the blocking verdict.
    """
    grid = BrakeGridSettings(
        brake_min_deg=brake_min_deg,
        brake_max_deg=brake_max_deg,
        position_count=position_count,
    )
    return grid.brake_positions_deg[-1]


def _reduce_brake_travel_to_largest_non_blocking(
    definition: MechanismDefinition,
    *,
    motion: MotionProvider,
    steps: int = 25,
) -> MechanismDefinition:
    """Reduce the fully braked position (issue #115) to
    the LARGEST brake lever angle inside the current
    travel that still builds and simulates without
    blocking.

    The old behaviour moved the fully braked position all
    the way onto the unbraked reference (``angle_start``),
    which
    silently degenerated the whole mixed mechanism:
    braked and unbraked position coincided, while the
    reported brake positions still claimed a full grid
    (issue #130: "same lever values although the brake
    lever has clearly different positions").  Only when
    no larger brake position works at all does the
    travel collapse onto ``angle_start`` (the degenerate
    but non-blocking worst case of issue #115).

    Every candidate braked end is checked through the
    same degrees-based brake grid pathway that the
    reports and the rebuilt result grid use, so the
    reduced definition and every later grid agree on
    whether the braked position blocks.

    Only called when the unbraked position is buildable
    and non-blocking, so ``angle_start`` lies inside the
    admissible segment and stays a valid braked position.
    The reduction writes the dedicated ``brake_position``
    attribute (issue #127) and leaves the ``angle_max``
    optimization bound untouched.
    """
    from dataclasses import replace

    brake_id = _brake_lever_id(definition)
    brake = definition.get_lever(brake_id)
    start_deg = math.degrees(brake.angle_start)
    end_deg = math.degrees(
        brake.resolved_brake_position,
    )
    travel_deg = end_deg - start_deg
    if travel_deg <= 0.0:
        return definition
    reduced_deg = start_deg
    for index in range(steps, 0, -1):
        candidate_deg = (
            start_deg
            + travel_deg * index / steps
        )
        position_deg = _brake_grid_position(
            start_deg,
            candidate_deg,
        )
        if _fully_braked_position_works(
            definition,
            math.radians(position_deg),
            motion,
        ):
            reduced_deg = candidate_deg
            break
    levers = []
    for lever in definition.levers:
        if lever.id == brake_id:
            # The degrees-based grid round trip can move the
            # reduced position a few ulps below the unbraked
            # reference; clamp it so the brake travel never
            # becomes negative.
            lever = replace(
                lever,
                brake_position=max(
                    math.radians(reduced_deg),
                    lever.angle_start,
                ),
            )
        levers.append(lever)
    return MechanismDefinition(tuple(levers))



def _parameter_definition(
    inputs: MixedBrakeInputs,
    parameters: ParameterSet,
) -> MechanismDefinition:
    """Apply optimization parameters (length, angle,
    pivot) onto the input definition."""
    from dataclasses import replace

    values = parameters.values()
    levers = []
    for lever in inputs.definition.levers:
        levers.append(
            replace(
                lever,
                length_start=values.get(
                    f"lever.{lever.id}.length",
                    lever.length_start,
                ),
                angle_start=values.get(
                    f"lever.{lever.id}.angle",
                    lever.angle_start,
                ),
                pivot=(
                    Point3D(
                        x=values.get(
                            f"lever.{lever.id}.pivot.x",
                            lever.pivot.x,
                        ),
                        y=values.get(
                            f"lever.{lever.id}.pivot.y",
                            lever.pivot.y,
                        ),
                        z=values.get(
                            f"lever.{lever.id}.pivot.z",
                            lever.pivot.z,
                        ),
                    )
                    if lever.pivot_on is None
                    else lever.pivot
                ),
            )
        )
    definition = MechanismDefinition(tuple(levers))
    # Issue #127: apply the optimized fully braked
    # position of the brake lever, too, so the reported
    # mechanism and its brake grid match the candidate
    # the optimizer actually scored best.
    brake_id = _brake_lever_id(inputs.definition)
    brake_angle = values.get(
        brake_angle_parameter_name(brake_id),
    )
    if brake_angle is not None:
        # Issue #127: the optimized braked position is persisted
        # in the dedicated ``brake_position`` attribute, so the
        # ``angle_max`` optimization bound stays untouched and the
        # next run starts from the optimized braked position.
        brake = definition.get_lever(brake_id)
        brake_angle = max(
            min(
                brake_angle,
                brake.angle_max,
            ),
            brake.angle_min,
        )
        brake_angle = max(
            brake_angle,
            brake.angle_start,
        )
        levers = [
            replace(
                lever,
                brake_position=(
                    brake_angle
                    if lever.id == brake_id
                    else lever.brake_position
                ),
            )
            for lever in definition.levers
        ]
        definition = MechanismDefinition(tuple(levers))
    return definition


def build_mixed_brake_grid(
    inputs: MixedBrakeInputs,
    definition: MechanismDefinition,
    *,
    position_count: int = 5,
    motion: MotionProvider | None = None,
) -> _MixedBrakeGrid:
    """Build the mechanism for every brake position of
    the evenly spaced brake grid and simulate it over
    the motion range.

    Positions whose mechanism cannot be built (for
    example because a candidate is not mountable there)
    yield a ``None`` entry in ``states`` instead of
    raising, so reports can still show the remaining
    positions.

    The brake grid follows from the angle range of the
    PASSED definition's brake lever (``angle_start``
    unbraked up to ``angle_max`` fully braked), so reports
    of an optimized candidate show the brake lever
    positions the optimizer actually chose (issue #118).
    """
    brake = definition.get_lever(
        _brake_lever_id(definition)
    )
    brake_min_deg = math.degrees(brake.angle_start)
    brake_max_deg = math.degrees(
        brake.resolved_brake_position,
    )
    if (
        brake_max_deg < brake_min_deg
        and brake_min_deg - brake_max_deg <= 1.0e-9
    ):
        # Float noise: an optimized start angle can sit a few
        # ulps beyond the brake position; that means no brake
        # travel, not an inverted grid.
        brake_max_deg = brake_min_deg
    grid = BrakeGridSettings(
        brake_min_deg=brake_min_deg,
        brake_max_deg=brake_max_deg,
        position_count=position_count,
    )
    if motion is None:
        motion = _motion(inputs)
    input_angles = tuple(
        angle for angle in motion
    )
    targets = _blended_targets(
        inputs,
        grid.fractions,
        input_angles=input_angles,
    )
    builder = MixedBrakeBuilder(definition)
    simulator = MechanismSimulator(motion=motion)
    output_offset = _output_offset(
        inputs,
        definition,
    )
    targets_deg = tuple(
        tuple(
            math.degrees(angle)
            for angle in target.sample(
                input_angles,
            ).output_angles
        )
        for target in targets
    )
    states: list[MixedBrakeState | None] = []
    minimum_deg = float("inf")
    input_deg = tuple(
        round(math.degrees(angle), 1)
        for angle in input_angles
    )
    for (
        fraction,
        beta_deg,
        target_deg,
    ) in zip(
        grid.fractions,
        grid.brake_positions_deg,
        targets_deg,
    ):
        try:
            mechanism = builder.build(
                math.radians(beta_deg)
            )
            results = simulator.simulate(
                mechanism
            )
        except MechanismBuildError:
            states.append(None)
            continue
        if not results or not all(
            result.success
            for result in results
        ):
            states.append(None)
            continue
        minimum_deg = min(
            minimum_deg,
            math.degrees(
                min_transmission_angle(
                    mechanism
                )
            ),
        )
        states.append(
            MixedBrakeState(
                brake_fraction=fraction,
                brake_angle_deg=beta_deg,
                input_angles_deg=input_deg,
                target_deg=target_deg,
                actual_deg=tuple(
                    round(
                        math.degrees(
                            angle - output_offset
                        ),
                        1,
                    )
                    for angle in results[
                        -1
                    ].output_angles
                ),
                states=mechanism_states_from_results(
                    mechanism,
                    results,
                    lever_dof=lever_dof_map(definition),
                ),
            )
        )
    return _MixedBrakeGrid(
        fractions=grid.fractions,
        brake_positions_deg=(
            grid.brake_positions_deg
        ),
        input_angles_deg=input_deg,
        targets_deg=targets_deg,
        states=tuple(states),
        min_transmission_angle_deg=(
            minimum_deg
        ),
    )


def build_mixed_brake_state(
    inputs: MixedBrakeInputs,
    parameters: ParameterSet,
    *,
    brake_fraction: float,
    position_count: int = 5,
    motion: MotionProvider | None = None,
) -> MixedBrakeState:
    """Simulate one brake position of a (candidate)
    parameter set.

    ``brake_fraction`` is the brake travel in [0, 1]
    (0 % = unbraked, 100 % = fully braked); it is
    snapped onto the evenly spaced brake grid.

    Raises WorkflowError with a user-facing message
    when the mechanism cannot be built or simulated
    for the requested position.
    """
    if not 0.0 <= brake_fraction <= 1.0:
        raise WorkflowError(
            "Die Bremsstellung muss zwischen 0 % "
            "und 100 % liegen."
        )
    grid = build_mixed_brake_grid(
        inputs,
        _parameter_definition(
            inputs,
            parameters,
        ),
        position_count=position_count,
        motion=motion,
    )
    count = len(grid.fractions)
    index = int(
        min(
            max(
                round(
                    brake_fraction
                    * (count - 1)
                ),
                0,
            ),
            count - 1,
        )
    )
    state = grid.states[index]
    if state is None:
        raise WorkflowError(
            "Die Mechanik kann f\u00fcr die gew\u00e4hlte "
            "Bremsstellung nicht aufgebaut werden "
            "(Geometrie unzul\u00e4ssig oder blockiert)."
        )
    return state


def _brake_position_report(
    grid: _MixedBrakeGrid,
    *,
    title: str,
) -> str:
    """HTML report showing all blended target curves
    and actual curves plus the mechanism snapshots of
    the middle brake position.

    The blended target curve of EVERY brake position is
    drawn, even when the mechanism cannot be built there:
    the target curve exists independently of the mechanism,
    and hiding it made a result look empty whenever the
    optimized mechanism was only buildable at a subset of
    the brake positions (issue #113).  Only the actual
    curve is limited to the buildable positions."""
    plotter = CurvePlotter(title=title)
    middle = len(grid.fractions) // 2
    middle_state = (
        grid.states[middle]
        if grid.states
        else None
    )
    if middle_state is None:
        # The middle brake position may be unbuildable while
        # others are not (issue #113); show the snapshots of
        # the first buildable position instead of none.
        middle_state = next(
            (
                state
                for state in grid.states
                if state is not None
            ),
            None,
        )
    input_rad = tuple(
        math.radians(angle)
        for angle in grid.input_angles_deg
    )
    for fraction, target_deg in zip(
        grid.fractions,
        grid.targets_deg,
    ):
        plotter.add_target_curve(
            input_rad,
            tuple(
                math.radians(angle)
                for angle in target_deg
            ),
            label=(
                f"Soll Bremse "
                f"{100 * fraction:.0f} %"
            ),
        )
    for state in grid.states:
        if state is None:
            continue
        fraction = state.brake_fraction
        plotter.add_actual_curve(
            input_rad,
            tuple(
                math.radians(angle)
                for angle in state.actual_deg
            ),
            label=(
                f"Bremse "
                f"{100 * fraction:.0f} %"
            ),
        )
    if middle_state is not None:
        for state in middle_state.states:
            plotter.add_mechanism_state(
                state
            )
    return plotter.build_html()


def single_brake_position_report(
    title: str,
    state: MixedBrakeState,
    *,
    show_actual: bool = True,
) -> str:
    """HTML report of one brake position (issue #96:
    the degree values of the state are converted to
    radians for the plotter, so the diagram shows
    the usual degree axes)."""
    plotter = CurvePlotter(title=title)
    input_angles_rad = tuple(
        math.radians(angle)
        for angle in state.input_angles_deg
    )
    plotter.add_target_curve(
        input_angles_rad,
        tuple(
            math.radians(angle)
            for angle in state.target_deg
        ),
        label=(
            f"Soll Bremse "
            f"{100 * state.brake_fraction:.0f} %"
        ),
    )
    if show_actual:
        plotter.add_actual_curve(
            input_angles_rad,
            tuple(
                math.radians(angle)
                for angle in state.actual_deg
            ),
            label=(
                f"Bremse "
                f"{100 * state.brake_fraction:.0f} %"
            ),
        )
    for snapshot in state.states:
        plotter.add_mechanism_state(snapshot)
    return plotter.build_html()


def mixed_brake_preview(
    inputs: MixedBrakeInputs,
    template: ParameterSet | None = None,
    *,
    position_count: int = 5,
) -> str:
    """Simulate the start mechanism over all brake
    positions and return the HTML preview report."""
    if template is None:
        template = (
            mixed_brake_parameter_template(inputs)
        )
    grid = build_mixed_brake_grid(
        inputs,
        _parameter_definition(
            inputs,
            template,
        ),
        position_count=position_count,
    )
    if all(
        state is None
        for state in grid.states
    ):
        raise WorkflowError(
            "Die Mechanik kann f\u00fcr keine "
            "Bremsstellung aufgebaut werden; "
            "bitte die Parameter pr\u00fcfen."
        )
    return _brake_position_report(
        grid,
        title=(
            "TraSim \u2014 Mischer-Vorschau "
            "(Startmechanismus)"
        ),
    )


def _mixed_evaluator_factory(
    inputs: MixedBrakeInputs,
    settings: MixedBrakeSettings,
    brake_positions: tuple[float, ...],
    targets: tuple[TargetCurve, ...],
) -> Callable[[ParameterSet], float]:
    """Build a fresh mixed brake evaluator in the
    calling process.

    In parallel mode this runs once per worker
    process as the pool initializer's
    ``evaluator_factory`` (issue #86).  It must live
    at module level so Windows spawn can pickle it.
    """
    builder = MixedBrakeBuilder(
        inputs.definition,
    )
    motion = _motion(inputs)
    simulator = MechanismSimulator(
        motion=motion,
    )
    fitness = BrakeCurveFitness(
        weights=tuple(
            1.0 for _ in brake_positions
        ),
        max_weight=1.0,
        endpoint_constraint=(
            _endpoint_constraint(
                inputs,
                brake_positions,
            )
        ),
        gradient_weight=(
            settings.gradient_weight
        ),
    )
    constraint = TransmissionAngleConstraint(
        minimum_angle=math.radians(
            settings.transmission_angle_deg,
        ),
        weight=settings.transmission_weight,
    )
    return MixedBrakeOptimizer(
        builder=builder,
        simulator=simulator,
        fitness=fitness,
        definition=inputs.definition,
        brake_positions=brake_positions,
        targets=targets,
        transmission_angle_constraint=(
            constraint
        ),
        anchor_output=True,
        reference_output_angle=(
            _reference_output_angle(inputs)
        ),
        brake_effect_weight=(
            settings.brake_effect_weight
        ),
    ).evaluate


def run_mixed_brake_optimization(
    inputs: MixedBrakeInputs,
    template: ParameterSet,
    settings: MixedBrakeSettings | None = None,
    progress=None,
    on_best: (
        Callable[[int, dict[str, float]], None]
        | None
    ) = None,
) -> MixedBrakeResult:
    """Run the mixed brake optimization.

    ``progress(generation, best_score)`` is called once per
    generation so UIs can show live progress.
    ``on_best(generation, values)`` is called whenever the
    best candidate improves, with the generation number
    and the best candidate's parameter values (internal
    units); UIs use it to persist intermediate results so
    a user stop still yields the best values found so far
    (issue #93).

    When the best solution is non-blocking at the unbraked
    position but blocks at the fully braked position, the
    brake lever travel of the returned optimized definition
    is reduced to 0 deg, so the generated solution can never
    block in the braked position (issue #115).

    The brake lever's ``angle`` parameter is a real
    optimization degree of freedom: every candidate is
    evaluated on the brake grid re-derived from its own
    brake lever angle range, and the reported
    ``brake_positions_deg`` are those of the optimized
    definition (issue #118).

    Raises WorkflowError with a user-facing message when the
    optimization cannot produce a result.
    """
    if settings is None:
        settings = MixedBrakeSettings()
    grid = BrakeGridSettings(
        brake_min_deg=inputs.brake_min_deg,
        brake_max_deg=inputs.brake_max_deg,
        position_count=settings.brake_positions,
    )
    brake_positions = make_brake_grid(grid)
    motion = _motion(inputs)
    input_angles = tuple(angle for angle in motion)
    targets = _blended_targets(
        inputs,
        grid.fractions,
        input_angles=input_angles,
    )
    builder = MixedBrakeBuilder(
        inputs.definition,
    )
    simulator = MechanismSimulator(
        motion=motion,
    )

    worker_count = settings.workers
    if worker_count <= 0:
        worker_count = multiprocessing.cpu_count()
    worker_count = max(1, worker_count)

    evaluator_factory = partial(
        _mixed_evaluator_factory,
        inputs,
        settings,
        brake_positions,
        targets,
    )
    fitness = BrakeCurveFitness(
        weights=tuple(
            1.0 for _ in brake_positions
        ),
        max_weight=1.0,
        endpoint_constraint=(
            _endpoint_constraint(
                inputs,
                brake_positions,
            )
        ),
        gradient_weight=(
            settings.gradient_weight
        ),
    )
    constraint = TransmissionAngleConstraint(
        minimum_angle=math.radians(
            settings.transmission_angle_deg
        ),
        weight=settings.transmission_weight,
    )
    optimizer = MixedBrakeOptimizer(
        builder=builder,
        simulator=simulator,
        fitness=fitness,
        definition=inputs.definition,
        brake_positions=brake_positions,
        targets=targets,
        transmission_angle_constraint=constraint,
        anchor_output=True,
        reference_output_angle=(
            _reference_output_angle(inputs)
        ),
        brake_effect_weight=(
            settings.brake_effect_weight
        ),
    )
    rng = random.Random(settings.seed)
    population = PopulationFactory(
        random_generator=rng,
        initial_spread=0.1,
    ).create(
        template,
        size=settings.population_size,
    )
    engine = EvolutionEngine(
        population=population,
        evaluator=(
            optimizer.evaluate
            if worker_count == 1
            else None
        ),
        evaluator_factory=(
            evaluator_factory
            if worker_count > 1
            else None
        ),
        workers=worker_count,
        selection_count=settings.selection_count,
        reproduction=Reproduction(
            mutation=ParameterMutation(
                strength=(
                    settings.mutation_strength
                ),
                random_generator=rng,
            ),
            random_generator=rng,
        ),
        target_fitness=settings.target_fitness,
        max_generations=settings.max_generations,
        stagnation_limit=settings.stagnation_limit,
        stagnation_tolerance=(
            settings.stagnation_tolerance
        ),
    )
    engine.evaluate_population()
    # Record the initial population's best before it is
    # read: without this update the fitness history starts
    # with the engine's initial ``inf`` and reports a
    # blocked (infinite) generation-0 result even when the
    # optimization starts from a non-blocking mechanism
    # (issue #124).
    engine.update_best()
    valid = sum(
        score < float("inf")
        for score in engine.scores.values()
    )
    if valid == 0:
        engine.close()
        raise WorkflowError(
            "Keine gültigen Startkandidaten — "
            "die Mechanik ist im Suchraum "
            "unzulässig. Bitte Parameterbereiche "
            "erweitern.",
        )
    history: list[float] = [engine.best_score]
    generations = 0
    last_best_score = engine.best_score
    for generation in engine.run(
        children_count=settings.children_count,
    ):
        generations += 1
        history.append(engine.best_score)
        if (
            on_best is not None
            and engine.best_score
            < last_best_score
        ):
            last_best_score = engine.best_score
            on_best(
                generations,
                engine.best_candidate.values(),
            )
        if progress is not None:
            try:
                progress(
                    generations,
                    engine.best_score,
                )
            except OptimizationStopped:
                engine.stop_reason = (
                    "stopped_by_user"
                )
                break
    engine.close()
    best = engine.best_candidate
    if best is None:
        raise WorkflowError(
            "Die Optimierung hat keinen "
            "Kandidaten erzeugt.",
        )
    optimized_definition = (
        _parameter_definition(
            inputs,
            best,
        )
    )
    result_grid = build_mixed_brake_grid(
        inputs,
        optimized_definition,
        position_count=(
            settings.brake_positions
        ),
        motion=motion,
    )
    for _ in range(3):
        if not _braked_blocks_but_unbraked_works(result_grid):
            break
        # Issue #115: the best solution is non-blocking at the
        # unbraked position, but blocks (unbuildable or
        # simulation block) at the fully braked position.
        # Such a solution must not be generated: the brake
        # lever travel is reduced to the largest non-blocking
        # position (issue #130; only if none works at all to
        # 0 deg, the degenerate worst case of issue #115).
        # The loop repeats in the unlikely case that the
        # rebuilt grid still blocks on the boundary of the
        # floating-point grid conversions.
        optimized_definition = (
            _reduce_brake_travel_to_largest_non_blocking(
                optimized_definition,
                motion=motion,
            )
        )
        # Issue #130: the reported brake positions, states and
        # the HTML report must always match the FINAL
        # optimized definition, so the result pages never show
        # a braked position the definition does not have.
        result_grid = build_mixed_brake_grid(
            inputs,
            optimized_definition,
            position_count=(
                settings.brake_positions
            ),
            motion=motion,
        )
    html = _brake_position_report(
        result_grid,
        title=(
            "TraSim \u2014 Mischer-Optimierung "
            "(beste Geometrie)"
        ),
    )
    min_angle_deg = (
        result_grid.min_transmission_angle_deg
    )
    with tempfile.TemporaryDirectory() as temp:
        mechanism_path = (
            Path(temp) / "mechanism.csv"
        )
        CsvWriter.write_mechanism(
            optimized_definition,
            mechanism_path,
            # Issue #152: export in the convention of the
            # input files.
            convention=(
                inputs.output_convention
                if inputs.output_convention is not None
                else INTERNATIONAL
            ),
        )
        mechanism_csv = mechanism_path.read_text(
            encoding="utf-8",
        )
    return MixedBrakeResult(
        best_score=engine.best_score,
        stop_reason=(
            engine.stop_reason or ""
        ),
        generations=generations,
        brake_positions_deg=(
            result_grid.brake_positions_deg
        ),
        fitness_history=tuple(history),
        best_values=best.values(),
        html=html,
        min_transmission_angle_deg=(
            min_angle_deg
        ),
        optimized_definition=(
            optimized_definition
        ),
        mechanism_csv=mechanism_csv,
    )
