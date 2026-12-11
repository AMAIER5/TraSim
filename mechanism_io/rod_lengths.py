"""mechanism_io/rod_lengths.py

Compute the coupler rod (Koppelstange) lengths between
levers of a mechanism definition.

Issue #183: the length of every rod connecting a driver
lever's endpoint to a driven lever's endpoint is part of
the documentation (mechanism_optimized.csv, debug.json)
so the optimized solution can be rebuilt in CAD systems.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.point3d import Point3D
from mechanics.lever import Lever
from model.lever_definition import LeverDefinition
from model.mechanism_definition import (
    MechanismDefinition,
)


@dataclass(frozen=True, slots=True)
class RodLength:
    """One coupler rod between two levers.

    ``driver_id`` is the lever whose endpoint drives the rod,
    ``driven_id`` the lever whose endpoint is driven.
    ``length`` is the reference distance (mm) at the
    mechanism's start pose (``angle_start``).
    """

    driver_id: int
    driven_id: int
    length: float


def _resolved_pivot(
    definition: MechanismDefinition,
    lever: LeverDefinition,
    definitions: dict[int, LeverDefinition],
) -> Point3D:
    """Pivot of ``lever`` with ``pivot_on`` references resolved
    onto the endpoint of the referenced lever at its start
    angle (same resolution as the mechanism builders)."""
    if lever.pivot_on is None:
        return lever.pivot
    parent = definitions[lever.pivot_reference.lever_id]
    return Lever(
        pivot=parent.pivot,
        axis=parent.axis,
        length=parent.length_start,
        reference_direction=parent.reference_direction,
    ).end_position(parent.angle_start)


def rod_lengths(
    definition: MechanismDefinition,
) -> tuple[RodLength, ...]:
    """Coupler rod lengths of every driven lever, computed at
    the reference pose (``angle_start`` of each lever)."""
    definitions = {lever.id: lever for lever in definition.levers}
    rods: list[RodLength] = []
    for lever in definition.levers:
        if lever.driver is None:
            continue
        driver = definitions[lever.driver]
        input_endpoint = Lever(
            pivot=_resolved_pivot(definition, driver, definitions),
            axis=driver.axis,
            length=driver.length_start,
            reference_direction=driver.reference_direction,
        ).end_position(driver.angle_start)
        output_endpoint = Lever(
            pivot=_resolved_pivot(definition, lever, definitions),
            axis=lever.axis,
            length=lever.length_start,
            reference_direction=lever.reference_direction,
        ).end_position(lever.angle_start)
        rods.append(
            RodLength(
                driver_id=driver.id,
                driven_id=lever.id,
                length=(output_endpoint - input_endpoint).norm(),
            )
        )
    return tuple(rods)


def rod_length_map(
    definition: MechanismDefinition,
) -> dict[int, float]:
    """Mapping driven lever id -> rod length (mm)."""
    return {rod.driven_id: rod.length for rod in rod_lengths(definition)}
