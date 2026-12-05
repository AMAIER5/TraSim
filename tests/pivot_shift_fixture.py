"""tests/pivot_shift_fixture.py

Shared pivot-shift example mechanism (issue #172: the file
``examples/pivot_shift_mechanism.csv`` was removed together
with the GUI example loader, so the tests keep the content
here).
"""

from __future__ import annotations

from pathlib import Path

PIVOT_SHIFT_MECHANISM_CSV = (
    "id,length_min,length_max,length_start,"
    "angle_min,angle_max,angle_start,"
    "pivot_x,pivot_y,pivot_z,axis_x,axis_y,axis_z,"
    "driver,coupled,pivot_on,"
    "pivot_x_min,pivot_x_max,pivot_y_min,pivot_y_max\n"
    "1,40,100,60,-12,12,0,-60,0,0,0,0,1,,3,,"
    "-75,-45,-15,10\n"
    "2,40,200,100,-120,120,0,100,60,0,0,0,1,1,,,"
    "85,115,45,75\n"
    "3,40,100,60,-30,30,0,-60,0,0,0,0,1,,1,,,,,\n"
)


def pivot_shift_mechanism_file(directory: Path) -> Path:
    """Write the example mechanism CSV into ``directory``
    and return its path."""
    path = Path(directory) / "pivot_shift_mechanism.csv"
    path.write_text(
        PIVOT_SHIFT_MECHANISM_CSV,
        encoding="utf-8",
    )
    return path
