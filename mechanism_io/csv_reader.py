"""
mechanism_io/csv_reader.py

Read simulation and mechanism definitions from CSV files.

Angles in CSV are in DEGREES and are automatically converted to radians.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from core.point3d import Point3D
from core.vector3d import Vector3D
from mechanism_io.csv_convention import (
    CsvConvention,
    INTERNATIONAL,
    detect_convention,
    open_reader,
)
from model.lever_definition import (
    LeverDefinition,
    parse_pivot_reference,
)
from model.mechanism_definition import MechanismDefinition
from model.simulation_config import SimulationConfig

class CsvReader:
    """
    CSV reader for simulation and mechanism definitions.

    Note: All angle values in CSV files are interpreted as DEGREES
    and automatically converted to radians internally.

    Both CSV conventions are supported: the international
    convention (comma as column separator, dot as decimal
    separator) and the German convention (semicolon as
    column separator, comma as decimal separator).  The
    convention of a file is detected from its first line:
    a semicolon in the header selects the German
    convention.  The convention of the file read last is
    available via ``last_convention``.
    """

    last_convention: CsvConvention = INTERNATIONAL

    @staticmethod
    def read_simulation(
        path: str | Path,
    ) -> SimulationConfig:
        """
        Read simulation configuration from CSV.

        All angle values (motion_start, motion_end,
        motion_step) are in DEGREES.
        """
        convention = detect_convention(path)
        values: dict[str, str] = {}

        with Path(path).open(
            "r",
            newline="",
            encoding="utf-8-sig",
        ) as file:
            reader = open_reader(
                file,
                convention=convention,
            )

            for row in reader:
                values[row["parameter"]] = row["value"]

        # Convert angle values from degrees to radians
        motion_start = math.radians(
            convention.parse_float(
                values["motion_start"]
            )
        )
        motion_end = math.radians(
            convention.parse_float(
                values["motion_end"]
            )
        )
        motion_step = math.radians(
            convention.parse_float(
                values["motion_step"]
            )
        )

        return SimulationConfig(
            population_size=int(
                convention.parse_float(
                    values["population_size"]
                )
            ),
            children_per_generation=int(
                convention.parse_float(
                    values[
                        "children_per_generation"
                    ]
                )
            ),
            generations=int(
                convention.parse_float(
                    values["generations"]
                )
            ),
            target_error=convention.parse_float(
                values["target_error"]
            ),
            mutation_rate=convention.parse_float(
                values["mutation_rate"]
            ),
            elite_size=int(
                convention.parse_float(
                    values["elite_size"]
                )
            ),
            motion_start=motion_start,
            motion_end=motion_end,
            motion_step=motion_step,
        )

    @staticmethod
    def read_mechanism(
        path: str | Path,
    ) -> MechanismDefinition:
        """
        Read mechanism definition from CSV.

        All angle values (angle_min, angle_max, angle_start) are in DEGREES.
        """
        convention = detect_convention(path)
        CsvReader.last_convention = convention
        levers: list[LeverDefinition] = []

        with Path(path).open(
            "r",
            newline="",
            encoding="utf-8-sig",
        ) as file:
            reader = open_reader(
                file,
                convention=convention,
            )

            for row in reader:
                levers.append(
                    CsvReader._parse_lever(
                        row,
                        convention,
                    )
                )

        return MechanismDefinition(
            tuple(levers)
        )

    @staticmethod
    def _parse_lever(
        row: dict[str, str],
        convention: CsvConvention = INTERNATIONAL,
    ) -> LeverDefinition:
        """
        Parse one lever definition.

        All angle values are converted from DEGREES to RADIANS.
        """
        coupled = CsvReader._parse_optional_int(row.get("coupled", ""))
        driver = CsvReader._parse_optional_int(row.get("driver", ""))
        pivot_on = CsvReader._parse_optional_pivot_on(
            row.get("pivot_on", "")
        )
        # Issue #127: the fully braked position of a brake lever
        # as its own optional column (degrees).  Absent or empty
        # cells keep the legacy fallback (angle_max).
        brake_position = (
            CsvReader._parse_optional_float(
                row.get("brake_angle", ""),
                convention,
            )
        )
        if brake_position is not None:
            brake_position = math.radians(brake_position)

        # Coupled has priority over driver
        if coupled is not None:
            driver = None

        reference_direction = (
            CsvReader._parse_optional_vector(row, convention)
        )

        lever = LeverDefinition(
            id=int(row["id"]),

            length_min=convention.parse_float(
                row["length_min"]
            ),
            length_max=convention.parse_float(
                row["length_max"]
            ),
            length_start=convention.parse_float(
                row["length_start"]
            ),

            # Convert angles from degrees to radians.
            # Angles are lever angles measured relative to the
            # lever's reference_direction about its axis.
            angle_min=math.radians(
                convention.parse_float(row["angle_min"])
            ),
            angle_max=math.radians(
                convention.parse_float(row["angle_max"])
            ),
            angle_start=math.radians(
                convention.parse_float(row["angle_start"])
            ),

            pivot=Point3D(
                x=convention.parse_float(row["pivot_x"]),
                y=convention.parse_float(row["pivot_y"]),
                z=convention.parse_float(row["pivot_z"]),
            ),

            axis=Vector3D(
                x=convention.parse_float(row["axis_x"]),
                y=convention.parse_float(row["axis_y"]),
                z=convention.parse_float(row["axis_z"]),
            ),

            reference_direction=reference_direction,

            driver=driver,
            coupled=coupled,
            pivot_on=pivot_on,
            pivot_x_min=CsvReader._parse_optional_float(
                row.get("pivot_x_min"),
                convention,
            ),
            pivot_x_max=CsvReader._parse_optional_float(
                row.get("pivot_x_max"),
                convention,
            ),
            pivot_y_min=CsvReader._parse_optional_float(
                row.get("pivot_y_min"),
                convention,
            ),
            pivot_y_max=CsvReader._parse_optional_float(
                row.get("pivot_y_max"),
                convention,
            ),
            pivot_z_min=CsvReader._parse_optional_float(
                row.get("pivot_z_min"),
                convention,
            ),
            pivot_z_max=CsvReader._parse_optional_float(
                row.get("pivot_z_max"),
                convention,
            ),
            brake_position=brake_position,
            brake_shift_x=CsvReader._parse_optional_float(
                row.get("brake_shift_x"),
                convention,
            ),
            brake_shift_y=CsvReader._parse_optional_float(
                row.get("brake_shift_y"),
                convention,
            ),
            brake_shift_z=CsvReader._parse_optional_float(
                row.get("brake_shift_z"),
                convention,
            ),
        )
        # Eagerly validate the optional pivot limits so an
        # inconsistent CSV fails at read time with the lever
        # id in the message.
        for axis, pair in zip(
            ("x", "y", "z"),
            lever.pivot_limits,
        ):
            minimum, maximum = pair
            value = getattr(lever.pivot, axis)
            if (
                minimum is not None
                and value < minimum
            ) or (
                maximum is not None
                and value > maximum
            ):
                raise ValueError(
                    f"lever {lever.id}: pivot {axis} value "
                    f"{value} violates its limits "
                    f"({minimum}, {maximum})"
                )
        return lever

    @staticmethod
    def _parse_optional_pivot_on(
        value: str | None,
    ) -> str | None:
        """
        Parse the optional ``pivot_on`` column.

        Empty or missing cells become ``None`` (fixed pivot);
        any other value is validated against the
        ``lever_id`` reference format.  The old
        ``lever_id@angle_deg`` syntax is rejected
        explicitly (see ``parse_pivot_reference``).
        """
        if value is None or value.strip() == "":
            return None
        parse_pivot_reference(value)
        return value.strip()

    @staticmethod
    def _parse_optional_float(
        value: str | None,
        convention: CsvConvention = INTERNATIONAL,
    ) -> float | None:
        """Parse an optional float value (empty CSV cells
        and missing columns become None) in the file's
        convention (issue #167: a German decimal comma in
        the pivot-shift columns must not break the
        import)."""
        if value is None or value.strip() == "":
            return None
        return convention.parse_float(value)

    @staticmethod
    def _parse_optional_int(
        value: str | None,
    ) -> int | None:
        """
        Parse optional integer values.

        Empty CSV cells become None.
        """
        if value is None or value.strip() == "":
            return None

        return int(value)

    @staticmethod
    def _parse_optional_vector(
        row: dict[str, str],
        convention: CsvConvention = INTERNATIONAL,
    ) -> Vector3D | None:
        """
        Parse an optional reference direction from the
        ``ref_x``/``ref_y``/``ref_z`` columns.

        When all three columns are absent or empty the lever
        selects its reference direction automatically.
        """
        keys = ("ref_x", "ref_y", "ref_z")

        present = {
            key: row.get(key)
            for key in keys
            if row.get(key) is not None
            and row.get(key, "").strip() != ""
        }

        if not present:
            return None

        if len(present) != len(keys):
            raise ValueError(
                "reference direction requires all "
                "of ref_x, ref_y, ref_z."
            )

        return Vector3D(
            x=convention.parse_float(present["ref_x"]),
            y=convention.parse_float(present["ref_y"]),
            z=convention.parse_float(present["ref_z"]),
        )