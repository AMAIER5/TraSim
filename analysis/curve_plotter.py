"""analysis/curve_plotter.py

HTML visualization of simulation results.

The plotter produces a self-contained HTML document
with two diagrams:

1. A three-dimensional diagram showing every lever of
   the mechanism as a line in three positions: at the
   minimum, the middle and the maximum drive angle of
   the first (driving) lever.  The coupling rods
   connecting the levers are drawn as lines between
   the lever endpoints; torsion shafts between coupled
   levers are not drawn.
2. A two-dimensional diagram showing the desired
   output curve (Soll) and the achieved output curve
   (Ist) over the drive angle.

All angles are passed in radians (internal unit) and
converted to degrees for display.  Lengths are shown
in millimetres.

The diagrams are rendered with Plotly.js from an
embedded JSON data block; no Python plotting library
is required.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from analysis.target_curve import (
    DiscreteTargetCurve,
    TargetCurve,
)
from core.point3d import Point3D
from mechanics.mechanism import Mechanism

# Line colors used for the levers in the 3D diagram.
# Levers without an explicit color cycle through this
# list.
LEVER_COLORS: tuple[str, ...] = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
)

# Line colors used for the actual output curves in the
# 2D diagram.  Curves without an explicit color cycle
# through this list.
CURVE_COLORS: tuple[str, ...] = (
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#bcbd22",
)


@dataclass(frozen=True, slots=True)
class LeverPlotLine:
    """
    One lever drawn as a line from pivot to endpoint.

    ``angle`` is the lever angle in radians, measured
    relative to the lever's reference direction.
    """

    name: str
    pivot: Point3D
    end: Point3D
    angle: float
    color: str
    zero_end: Point3D | None = None


@dataclass(frozen=True, slots=True)
class RodPlotLine:
    """
    One coupling rod drawn as a line between the
    endpoints of two levers.
    """

    name: str
    start: Point3D
    end: Point3D
    length: float


@dataclass(frozen=True, slots=True)
class BoxPlot:
    """
    One rectangular room drawn as a wireframe box in
    the 3D diagram (issue #140: the shift room of the
    displaced pair pivot of a pivot-shift mechanism).
    """

    name: str
    minimum: Point3D
    maximum: Point3D
    color: str = "#f59e0b"


@dataclass(frozen=True, slots=True)
class MechanismPlotState:
    """
    Snapshots of all levers of a mechanism at one
    drive angle of the first (driving) lever.

    ``position_label`` describes the meaning of the
    snapshot (``"min"``, ``"mid"`` or ``"max"``),
    ``position_angle`` is the drive angle of the
    first lever in radians.
    """

    position_label: str
    position_angle: float
    levers: tuple[LeverPlotLine, ...]
    rods: tuple[RodPlotLine, ...] = ()

    @classmethod
    def from_mechanism(
        cls,
        mechanism: Mechanism,
        *,
        lever_angles: dict[int, float],
        lever_names: (
            dict[int, str] | None
        ) = None,
        lever_colors: (
            dict[int, str] | None
        ) = None,
        position_label: str = "",
        position_angle: float = 0.0,
    ) -> MechanismPlotState:
        """
        Create a snapshot from a mechanism.

        ``lever_angles`` maps lever ids to lever angles
        in radians.  Lever ids follow the mechanism's
        lever list (CSV order), which matches the stage
        chain order of chain mechanisms.  Levers
        without an entry are drawn at their reference
        angle, except levers that are torsion-coupled
        to a lever with a known angle: their angle is
        derived from the coupling (constant angle
        offset between the coupled levers).
        """
        names = lever_names or {}
        colors = lever_colors or {}
        ordered_levers = _ordered_levers(mechanism)
        resolved: dict[int, float] = dict(lever_angles)
        coupling: dict[int, int] = {}
        for index, entry in enumerate(ordered_levers):
            if entry.coupled_to is not None:
                coupling[index + 1] = entry.coupled_to
                coupling[entry.coupled_to] = index + 1
        for lever_id in coupling:
            if lever_id in resolved:
                continue
            partner_id = coupling[lever_id]
            partner = resolved.get(partner_id)
            if partner is None:
                continue
            resolved[lever_id] = (
                partner
                + ordered_levers[
                    lever_id - 1
                ].reference_angle
                - ordered_levers[
                    partner_id - 1
                ].reference_angle
            )
        levers: list[LeverPlotLine] = []
        endpoints: dict[int, Point3D] = {}
        for index, entry in enumerate(ordered_levers):
            lever_id = index + 1
            angle = resolved.get(
                lever_id,
                entry.reference_angle,
            )
            end = entry.lever.end_position(angle)
            endpoints[lever_id] = end
            levers.append(
                LeverPlotLine(
                    name=names.get(
                        lever_id,
                        f"Lever {lever_id}",
                    ),
                    pivot=entry.lever.pivot,
                    end=end,
                    angle=angle,
                    color=colors.get(
                        lever_id,
                        LEVER_COLORS[
                            (lever_id - 1)
                            % len(LEVER_COLORS)
                        ],
                    ),
                    zero_end=(
                        entry.lever.end_position(
                            0.0,
                        )
                    ),
                ),
            )
        rods = _stage_rods(
            mechanism,
            endpoints,
        )
        return cls(
            position_label=position_label,
            position_angle=position_angle,
            levers=tuple(levers),
            rods=tuple(rods),
        )


@dataclass(frozen=True, slots=True)
class _OrderedLever:
    """
    A lever of the mechanism together with the lever
    angle of its stage reference position.

    ``coupled_to`` is the one-based index of the lever
    this lever is torsion-coupled to, or ``None``.
    """

    lever: Lever
    reference_angle: float
    coupled_to: int | None = None


def _ordered_levers(
    mechanism: Mechanism,
) -> tuple[_OrderedLever, ...]:
    """
    Return all levers of a mechanism.

    When the mechanism carries its full lever list
    (``Mechanism.levers``), that list is used so levers
    that appear in no stage (for example a drive lever
    that is only torsion-coupled to the first stage's
    input lever) are included.  Otherwise the levers
    are derived from the stages in chain order.
    """
    if mechanism.levers is not None:
        return tuple(
            _OrderedLever(
                lever=entry.lever,
                reference_angle=(
                    entry.reference_angle
                ),
                coupled_to=entry.coupled_to,
            )
            for entry in mechanism.levers
        )
    result: list[_OrderedLever] = []
    seen: set[int] = set()
    for stage in mechanism.stages:
        for lever, angle in (
            (
                stage.input_lever,
                stage.input_angle,
            ),
            (
                stage.output_lever,
                stage.output_angle,
            ),
        ):
            if id(lever) in seen:
                continue
            seen.add(id(lever))
            result.append(
                _OrderedLever(
                    lever=lever,
                    reference_angle=angle,
                ),
            )
    return tuple(result)


def _stage_rods(
    mechanism: Mechanism,
    endpoints: dict[int, Point3D],
) -> list[RodPlotLine]:
    """
    Coupling rods of the mechanism for one snapshot.

    Every stage contributes one rod from the endpoint
    of its input lever to the endpoint of its output
    lever.  Torsion shafts between coupled levers are
    not drawn.
    """
    ordered_levers = _ordered_levers(mechanism)
    lever_ids: dict[int, int] = {
        id(entry.lever): index + 1
        for index, entry in enumerate(
            ordered_levers,
        )
    }
    rods: list[RodPlotLine] = []
    for index, stage in enumerate(
        mechanism.stages,
        start=1,
    ):
        input_id = lever_ids[
            id(stage.input_lever)
        ]
        output_id = lever_ids[
            id(stage.output_lever)
        ]
        rods.append(
            RodPlotLine(
                name=(
                    f"Koppelstange {index}"
                ),
                start=endpoints[input_id],
                end=endpoints[output_id],
                length=stage.rod_length,
            ),
        )
    return rods


@dataclass(frozen=True, slots=True)
class CurvePlotSeries:
    """
    One input/output angle series of the 2D diagram.

    All angles are in radians and are converted to
    degrees when the HTML document is written.
    """

    input_angles: tuple[float, ...]
    output_angles: tuple[float, ...]
    label: str
    color: str


class CurvePlotter:
    """
    Collects visualization data and writes an HTML
    document with two diagrams.

    Usage
    -----
    1. Add the mechanism states (three positions of
       all levers) with ``add_mechanism_state``.
    2. Add the target curve and one or more actual
       curves with ``set_target_curve`` and
       ``add_actual_curve``.
    3. Write the document with ``write``.
    """

    def __init__(
        self,
        *,
        title: str = "TraSim \u2014 Ergebnis",
    ) -> None:
        self._title = title
        self._mechanism_states: list[
            MechanismPlotState
        ] = []
        self._target_curves: list[
            CurvePlotSeries
        ] = []
        self._actual_curves: list[
            CurvePlotSeries
        ] = []
        self._boxes: list[BoxPlot] = []

    def add_mechanism_state(
        self,
        state: MechanismPlotState,
    ) -> None:
        """
        Add one mechanism snapshot to the 3D diagram.
        """
        self._mechanism_states.append(state)

    def add_box(
        self,
        box: BoxPlot,
    ) -> None:
        """
        Add one wireframe box (a spatial room) to the
        3D diagram.
        """
        self._boxes.append(box)

    def set_target_curve(
        self,
        target: (
            TargetCurve
            | DiscreteTargetCurve
        ),
        *,
        input_angles: (
            tuple[float, ...] | None
        ) = None,
        output_angles: (
            tuple[float, ...] | None
        ) = None,
    ) -> None:
        """
        Set the desired output curve (Soll).

        Accepts an interpolating ``TargetCurve`` or a
        non-interpolating ``DiscreteTargetCurve``.  The
        support points of the curve are plotted; for a
        ``TargetCurve`` built with ``from_points`` or
        ``from_csv`` they are recovered automatically,
        alternatively they can be passed explicitly
        with ``input_angles``/``output_angles``.
        """
        if (
            input_angles is None
            or output_angles is None
        ):
            if isinstance(
                target,
                DiscreteTargetCurve,
            ):
                input_angles = (
                    target.input_angles
                )
                output_angles = (
                    target.output_angles
                )
            else:
                input_angles = (
                    target_input_angles(target)
                )
                sampled = target.sample(
                    input_angles,
                )
                output_angles = (
                    sampled.output_angles
                )
        series = CurvePlotSeries(
            input_angles=input_angles,
            output_angles=output_angles,
            label="Soll-Ausgangskurve",
            color="#2ca02c",
        )
        self._target_curves = [series]

    def add_target_curve(
        self,
        input_angles: tuple[float, ...],
        output_angles: tuple[float, ...],
        *,
        label: str = "Soll-Ausgangskurve",
        color: str = "#2ca02c",
    ) -> None:
        """
        Add one additional desired output curve (Soll).

        Labels starting with ``"Soll"`` are drawn as
        dotted target curves in the 2D diagram.
        """
        self._target_curves.append(
            CurvePlotSeries(
                input_angles=input_angles,
                output_angles=output_angles,
                label=label,
                color=color,
            ),
        )

    def add_actual_curve(
        self,
        input_angles: tuple[float, ...],
        output_angles: tuple[float, ...],
        *,
        label: str = "Ist-Ausgangskurve",
        color: str | None = None,
    ) -> None:
        """
        Add one achieved output curve (Ist).
        """
        index = len(self._actual_curves)
        self._actual_curves.append(
            CurvePlotSeries(
                input_angles=input_angles,
                output_angles=output_angles,
                label=label,
                color=color
                or CURVE_COLORS[
                    index % len(CURVE_COLORS)
                ],
            ),
        )

    # ---------------------------------------------------------
    # HTML generation
    # ---------------------------------------------------------

    def build_data(self) -> dict:
        """
        Return the visualization data as a JSON
        serializable dictionary.  All angles are
        converted to degrees.
        """
        mechanism_states: list[dict] = []
        for state in self._mechanism_states:
            levers = [
                {
                    "name": lever.name,
                    "pivot": _point(
                        lever.pivot,
                    ),
                    "end": _point(lever.end),
                    "angle": math.degrees(
                        lever.angle,
                    ),
                    "color": lever.color,
                    "zero_end": (
                        _point(lever.zero_end)
                        if lever.zero_end
                        is not None
                        else None
                    ),
                }
                for lever in state.levers
            ]
            rods = [
                {
                    "name": rod.name,
                    "start": _point(rod.start),
                    "end": _point(rod.end),
                    "length": rod.length,
                }
                for rod in state.rods
            ]
            mechanism_states.append(
                {
                    "position_label": (
                        state.position_label
                    ),
                    "position_angle": (
                        math.degrees(
                            state.position_angle,
                        )
                    ),
                    "levers": levers,
                    "rods": rods,
                }
            )
        boxes = [
            {
                "name": box.name,
                "min": _point(box.minimum),
                "max": _point(box.maximum),
                "color": box.color,
            }
            for box in self._boxes
        ]
        curve_payloads = [
            _series_payload(series)
            for series in (
                self._curve_series()
            )
            if series is not None
        ]
        return {
            "title": self._title,
            "mechanism_states": mechanism_states,
            "boxes": boxes,
            "initial_camera": (
                self._initial_camera()
            ),
            "curves": curve_payloads,
            # Issue #156: the initial axis ranges cover ALL
            # curve series (target AND actual), so the complete
            # diagram is visible without pressing autoscale.
            "curve_x_range": _axis_range(
                curve_payloads,
                "input_angles",
            ),
            "curve_y_range": _axis_range(
                curve_payloads,
                "output_angles",
            ),
        }

    def _curve_series(
        self,
    ) -> list[CurvePlotSeries | None]:
        return [
            *self._target_curves,
            *self._actual_curves,
        ]

    # ---------------------------------------------------------
    # Initial 3D camera (issue #147)
    # ---------------------------------------------------------

    def _scene_points(self) -> list[Point3D]:
        """All 3D points drawn in the lever diagram (lever
        pivots, lever ends, zero-position ends, rod
        endpoints and box corners)."""
        points: list[Point3D] = []
        for state in self._mechanism_states:
            for lever in state.levers:
                points.append(lever.pivot)
                points.append(lever.end)
                if lever.zero_end is not None:
                    points.append(lever.zero_end)
            for rod in state.rods:
                points.append(rod.start)
                points.append(rod.end)
        for box in self._boxes:
            points.append(box.minimum)
            points.append(box.maximum)
        return points

    @staticmethod
    def _axis_spans(
        points: list[Point3D],
    ) -> dict[str, float]:
        """Min-max span per axis over the given points."""
        spans = {"x": 0.0, "y": 0.0, "z": 0.0}
        if not points:
            return spans
        for axis in spans:
            values = [
                getattr(point, axis)
                for point in points
            ]
            spans[axis] = max(values) - min(values)
        return spans

    @staticmethod
    def _unit_vector(
        axis: str,
        scale: float = 1.0,
    ) -> dict[str, float]:
        return {
            "x": scale if axis == "x" else 0.0,
            "y": scale if axis == "y" else 0.0,
            "z": scale if axis == "z" else 0.0,
        }

    def _initial_camera(self) -> dict:
        """Initial camera of the 3D mechanism diagram
        (issue #147): the axis with the largest min-max
        span is used as the HORIZONTAL axis on screen.  The
        smallest span becomes the screen-up direction and
        the remaining axis the view direction, so the
        largest axis lies exactly horizontal in the initial
        view (the user can still rotate freely)."""
        spans = self._axis_spans(
            self._scene_points(),
        )
        # Descending span; stable sort keeps x/y/z order on
        # ties, which yields the conventional default view.
        order = sorted(
            ("x", "y", "z"),
            key=lambda axis: spans[axis],
            reverse=True,
        )
        depth_axis = order[1]
        up_axis = order[2]
        return {
            "up": self._unit_vector(up_axis),
            "eye": self._unit_vector(
                depth_axis,
                1.8,
            ),
            "center": {
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
            },
        }

    def build_html(self) -> str:
        """
        Return the complete HTML document.
        """
        payload = self.build_data()
        return _HTML_TEMPLATE.format(
            title=_escape(self._title),
            data_json=json.dumps(
                payload,
                ensure_ascii=False,
            ),
        )

    def write(
        self,
        filename: str | Path,
    ) -> Path:
        """
        Write the HTML document to disk.
        """
        path = Path(filename)
        parent = path.parent
        if str(parent):
            parent.mkdir(
                parents=True,
                exist_ok=True,
            )
        path.write_text(
            self.build_html(),
            encoding="utf-8",
        )
        return path


def target_input_angles(
    target: TargetCurve,
) -> tuple[float, ...]:
    """
    Extract the support input angles of a target curve
    created with ``TargetCurve.from_points`` or
    ``TargetCurve.from_csv``.

    The input angles are recovered from the closure of
    the interpolation function.
    """
    closure = getattr(
        target.function,
        "__closure__",
        None,
    )
    if closure is not None:
        for cell in closure:
            value = cell.cell_contents
            if (
                isinstance(value, tuple)
                and len(value) >= 2
                and isinstance(
                    value[0],
                    float,
                )
            ):
                return value
    raise ValueError(
        "Cannot extract support points from the "
        "target curve; pass input_angles and "
        "output_angles explicitly."
    )


def mechanism_states_from_results(
    mechanism: Mechanism,
    results: tuple,
    *,
    position_labels: (
        tuple[str, str, str]
    ) = ("min", "mid", "max"),
    lever_names: (
        dict[int, str] | None
    ) = None,
    lever_colors: (
        dict[int, str] | None
    ) = None,
) -> tuple[
    MechanismPlotState,
    MechanismPlotState,
    MechanismPlotState,
]:
    """
    Create the three standard snapshots (minimum, middle
    and maximum drive angle of the first lever) from a
    complete stage simulation.

    ``results`` is the tuple returned by
    ``MechanismSimulator.simulate``:  the input lever of
    every stage is drawn at the stage's input angle and
    the output lever at the stage's output angle, so the
    mapping also works for mechanisms that are not a
    pure chain (for example a coupled lever that drives
    a following stage).  Levers that appear in no stage
    keep their reference angle.  The three positions are
    taken from the first sample, the sample closest to
    the middle of the drive range and the last sample
    of the simulation.

    Raises ``ValueError`` when the simulation contains no
    samples.
    """
    if not results:
        raise ValueError(
            "No simulation results available."
        )
    input_angles = results[0].input_angles
    if not input_angles:
        raise ValueError(
            "Simulation contains no samples; the "
            "mechanism is blocked."
        )
    first = 0
    last = len(input_angles) - 1
    middle_angle = (
        input_angles[first]
        + input_angles[last]
    ) / 2.0
    middle = min(
        range(len(input_angles)),
        key=lambda index: abs(
            input_angles[index] - middle_angle
        ),
    )
    lever_ids = {
        id(entry.lever): index + 1
        for index, entry in enumerate(
            _ordered_levers(mechanism),
        )
    }
    drive_id = lever_ids[
        id(mechanism.stages[0].input_lever)
    ]
    states: list[MechanismPlotState] = []
    for label, sample in (
        (position_labels[0], first),
        (position_labels[1], middle),
        (position_labels[2], last),
    ):
        lever_angles: dict[int, float] = {}
        for stage, result in zip(
            mechanism.stages,
            results,
        ):
            input_id = lever_ids[
                id(stage.input_lever)
            ]
            output_id = lever_ids[
                id(stage.output_lever)
            ]
            lever_angles.setdefault(
                input_id,
                result.input_angles[
                    sample
                ],
            )
            lever_angles[output_id] = (
                result.output_angles[
                    sample
                ]
            )
        states.append(
            MechanismPlotState.from_mechanism(
                mechanism,
                lever_angles=lever_angles,
                lever_names=lever_names,
                lever_colors=lever_colors,
                position_label=label,
                position_angle=(
                    lever_angles[drive_id]
                ),
            ),
        )
    return (
        states[0],
        states[1],
        states[2],
    )


def _point(
    point: Point3D,
) -> dict:
    return {
        "x": point.x,
        "y": point.y,
        "z": point.z,
    }


def _axis_range(
    payloads: list[dict],
    key: str,
) -> list[float] | None:
    """Min/max range (with a small padding) over one angle
    column of ALL curve series, or ``None`` when no series
    carries values (the plot then autoranges)."""
    values = [
        value
        for payload in payloads
        for value in payload[key]
        if value is not None
    ]
    if not values:
        return None
    low = min(values)
    high = max(values)
    pad = 0.05 * (high - low) if high > low else 0.5
    return [low - pad, high + pad]


def _series_payload(
    series: CurvePlotSeries,
) -> dict:
    return {
        "label": series.label,
        "color": series.color,
        "input_angles": [
            round(math.degrees(angle), 1)
            for angle in series.input_angles
        ],
        "output_angles": [
            round(math.degrees(angle), 1)
            for angle in series.output_angles
        ],
    }


def _escape(
    text: str,
) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8">
<title>{title}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<style>
body {{
    font-family: "Segoe UI", Arial, sans-serif;
    margin: 0;
    padding: 24px;
    background: #f5f6f8;
    color: #1f2937;
}}
h1 {{
    font-size: 1.5rem;
    margin: 0 0 4px 0;
}}
h2 {{
    font-size: 1.15rem;
    margin: 28px 0 8px 0;
}}
p {{
    margin: 0 0 12px 0;
    color: #4b5563;
}}
#toggle-zero-lines {{
    margin: 4px 0 8px 0;
    padding: 6px 14px;
    border: 1px solid #e5e7eb;
    border-radius: 6px;
    background: #ffffff;
    color: #1f2937;
    cursor: pointer;
}}
.plot-container {{
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 8px;
    padding: 8px;
}}
#lever-plot {{
    width: 100%;
    height: 720px;
}}
#curve-plot {{
    width: 100%;
    height: 560px;
}}
</style>
</head>
<body>
<h1 id="title"></h1>
<p>
Hebeldarstellung in drei Positionen (minimaler / mittlerer /
maximaler Antriebswinkel des ersten Hebels) mit Koppelstangen
sowie Soll- und Ist-&Uuml;bertragungskurve.
Winkel in Grad, L&auml;ngen in Millimetern.
</p>

<h2>Soll- und Ist-Kurve</h2>
<div class="plot-container">
    <div id="curve-plot"></div>
</div>

<h2>Hebel und Koppelstangen in drei Positionen (3D)</h2>
<button id="toggle-zero-lines" type="button">Nullage der Winkeldefinitionen einblenden</button>
<div class="plot-container">
    <div id="lever-plot"></div>
</div>

<script id="plot-data" type="application/json">{data_json}</script>
<script>
"use strict";

const data = JSON.parse(
    document.getElementById("plot-data").textContent
);

document.getElementById(
    "title"
).textContent = data.title;

const POSITION_DASH = {{
    "min": "solid",
    "mid": "dot",
    "max": "dash"
}};

const ROD_COLOR = "#7f7f7f";
const ZERO_LINE_COLOR = "#f4a6a6";

function leverTraces() {{
    const traces = [];
    for (const state of data.mechanism_states) {{
        const dash = POSITION_DASH[state.position_label] || "solid";
        for (const rod of state.rods || []) {{
            traces.push({{
                type: "scatter3d",
                mode: "lines",
                x: [rod.start.x, rod.end.x],
                y: [rod.start.y, rod.end.y],
                z: [rod.start.z, rod.end.z],
                name: rod.name + " (" + state.position_label + ")",
                legendgroup: rod.name,
                showlegend: state.position_label === "min",
                line: {{
                    color: ROD_COLOR,
                    width: 6,
                    dash: dash
                }},
                hovertemplate: rod.name +
                    "<br>L&auml;nge: " + rod.length.toFixed(1) + " mm" +
                    "<extra></extra>"
            }});
        }}
        for (const lever of state.levers) {{
            traces.push({{
                type: "scatter3d",
                mode: "lines",
                x: [lever.pivot.x, lever.end.x],
                y: [lever.pivot.y, lever.end.y],
                z: [lever.pivot.z, lever.end.z],
                name: lever.name + " (" + state.position_label + ")",
                legendgroup: lever.name,
                showlegend: state.position_label === "min",
                line: {{
                    color: lever.color,
                    width: 10,
                    dash: dash
                }},
                hovertemplate: lever.name +
                    "<br>Position: " + state.position_label +
                    "<br>Winkel: " + lever.angle.toFixed(1) + " &deg;" +
                    "<extra></extra>"
            }});
            traces.push({{
                type: "scatter3d",
                mode: "markers",
                x: [lever.pivot.x],
                y: [lever.pivot.y],
                z: [lever.pivot.z],
                name: lever.name + " pivot",
                legendgroup: lever.name,
                showlegend: false,
                marker: {{
                    color: lever.color,
                    size: 5,
                    symbol: "circle"
                }},
                hovertemplate: "Drehpunkt " + lever.name +
                    "<extra></extra>"
            }});
            if (
                lever.zero_end !== null
                && lever.zero_end !== undefined
                && state.position_label === "min"
            ) {{
                traces.push({{
                    type: "scatter3d",
                    mode: "lines",
                    x: [lever.pivot.x, lever.zero_end.x],
                    y: [lever.pivot.y, lever.zero_end.y],
                    z: [lever.pivot.z, lever.zero_end.z],
                    name: "Nullage " + lever.name,
                    legendgroup: "zero-lines",
                    showlegend: state.position_label === "min",
                    visible: false,
                    line: {{
                        color: ZERO_LINE_COLOR,
                        width: 4,
                        dash: "dash"
                    }},
                    hovertemplate: "Nullage " + lever.name +
                        "<extra></extra>"
                }});
            }}
        }}
    }}
    return traces;
}}

function boxTraces() {{
    const traces = [];
    for (const box of data.boxes || []) {{
        const x0 = box.min.x, x1 = box.max.x;
        const y0 = box.min.y, y1 = box.max.y;
        const z0 = box.min.z, z1 = box.max.z;
        const corners = [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0],
            [x0, y1, z0], [x0, y0, z1], [x1, y0, z1],
            [x1, y1, z1], [x0, y1, z1]
        ];
        const edges = [
            [0, 1], [1, 2], [2, 3], [3, 0],
            [4, 5], [5, 6], [6, 7], [7, 4],
            [0, 4], [1, 5], [2, 6], [3, 7]
        ];
        const xs = [], ys = [], zs = [];
        for (const [a, b] of edges) {{
            xs.push(corners[a][0], corners[b][0], null);
            ys.push(corners[a][1], corners[b][1], null);
            zs.push(corners[a][2], corners[b][2], null);
        }}
        traces.push({{
            type: "scatter3d",
            mode: "lines",
            x: xs, y: ys, z: zs,
            name: box.name,
            legendgroup: box.name,
            showlegend: true,
            line: {{
                color: box.color,
                width: 4
            }},
            hovertemplate: box.name + "<extra></extra>"
        }});
    }}
    return traces;
}}

function leverLayout() {{
    // Issue #147: the initial camera is computed from the
    // data spans (data.initial_camera): the axis with the
    // largest min-max span lies horizontally on screen, the
    // smallest span is the screen-up direction and the
    // remaining axis is the view direction.
    const camera = data.initial_camera || {{
        up: {{ x: 0, y: 0, z: 1 }},
        eye: {{ x: 1.25, y: 1.25, z: 0.8 }}
    }};
    return {{
        margin: {{ t: 16, r: 16, b: 16, l: 16 }},
        legend: {{ itemsizing: "constant" }},
        scene: {{
            aspectmode: "data",
            camera: camera,
            xaxis: {{ title: "X [mm]" }},
            yaxis: {{ title: "Y [mm]" }},
            zaxis: {{ title: "Z [mm]" }}
        }}
    }};
}}

function curveTraces() {{
    const traces = [];
    for (const series of data.curves) {{
        const isTarget = series.label.indexOf("Soll") === 0;
        traces.push({{
            type: "scatter",
            mode: isTarget ? "lines+markers" : "lines+markers",
            x: series.input_angles,
            y: series.output_angles,
            name: series.label,
            line: {{
                color: series.color,
                width: 3,
                dash: isTarget ? "dot" : "solid"
            }},
            marker: {{
                color: series.color,
                size: isTarget ? 9 : 6
            }},
            hovertemplate: "%{{x:.1f}}&deg; &rarr; %{{y:.1f}}&deg;" +
                "<extra>" + series.label + "</extra>"
        }});
    }}
    return traces;
}}

function axisRange(rangeKey, index) {{
    // Issue #156: the initial range comes from the server
    // (data.curve_x_range / data.curve_y_range) and covers ALL
    // curve series (Soll and Ist), so the full diagram is
    // visible immediately without pressing autoscale.
    const preset = data[rangeKey];
    if (preset) {{
        return preset;
    }}
    let min = null;
    let max = null;
    for (const series of data.curves) {{
        for (const value of series[index]) {{
            if (value === null || isNaN(value)) {{
                continue;
            }}
            if (min === null || value < min) {{
                min = value;
            }}
            if (max === null || value > max) {{
                max = value;
            }}
        }}
    }}
    if (min === null || max === null) {{
        return undefined;
    }}
    const pad = 0.05 * (max - min);
    return [min - pad, max + pad];
}}

function curveLayout() {{
    return {{
        margin: {{ t: 16, r: 24, b: 48, l: 64 }},
        legend: {{ orientation: "h", y: -0.18 }},
        xaxis: {{
            title: {{ text: "Eingangswinkel [&deg;]" }},
            zeroline: false,
            range: axisRange("curve_x_range", "input_angles")
        }},
        yaxis: {{
            title: {{ text: "Ausgangswinkel [&deg;]" }},
            zeroline: false,
            range: axisRange("curve_y_range", "output_angles")
        }}
    }};
}}

const leverTracesData = leverTraces().concat(
    boxTraces()
);

Plotly.newPlot(
    "lever-plot",
    leverTracesData,
    leverLayout(),
    {{ responsive: true }}
);

const toggleZeroButton = document.getElementById(
    "toggle-zero-lines"
);
let zeroLinesVisible = false;

const zeroLineIndices = [];
for (
    let index = 0;
    index < leverTracesData.length;
    index += 1
) {{
    if (
        leverTracesData[index].legendgroup
        === "zero-lines"
    ) {{
        zeroLineIndices.push(index);
    }}
}}

toggleZeroButton.addEventListener("click", function () {{
    zeroLinesVisible = !zeroLinesVisible;
    const visibility = zeroLinesVisible ? true : false;
    if (zeroLineIndices.length > 0) {{
        Plotly.restyle(
            "lever-plot",
            {{ visible: visibility }},
            zeroLineIndices
        );
    }}
    toggleZeroButton.textContent = zeroLinesVisible
        ? "Nullage der Winkeldefinitionen ausblenden"
        : "Nullage der Winkeldefinitionen einblenden";
}});

Plotly.newPlot(
    "curve-plot",
    curveTraces(),
    curveLayout(),
    {{ responsive: true }}
);
</script>
</body>
</html>
"""
