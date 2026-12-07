"""Typed centerline interfaces; units and parent provenance are explicit."""
from dataclasses import dataclass
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional, Tuple, Sequence
import numpy as np


@dataclass(frozen=True)
class Axis:
    axis_id: str
    parent_axis_id: Optional[str]
    points: np.ndarray
    root_type: str
    label: str
    parent_arc_length: Optional[float]
    attachment_source: str


@dataclass(frozen=True)
class Architecture:
    identity: str
    source_kind: str
    coordinate_unit: str
    coordinate_frame: str
    axes: Tuple[Axis, ...]
    node_position: Optional[np.ndarray] = None
    node_parent: Optional[np.ndarray] = None
    axis_node_offsets: Optional[np.ndarray] = None
    axis_node_ids: Optional[np.ndarray] = None


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_parent_graph(ids: Sequence[str], parents: Sequence[Optional[str]],
                        label: str) -> None:
    require(len(ids) == len(set(ids)), "{}: duplicate IDs".format(label))
    parent_by_id = dict(zip(ids, parents))
    require(sum(parent is None for parent in parents) == 1,
            "{}: expected exactly one root axis/node".format(label))
    for child, parent in parent_by_id.items():
        require(parent is None or parent in parent_by_id,
                "{}: missing parent {} for {}".format(label, parent, child))
        require(parent != child, "{}: self ancestry for {}".format(label, child))
    state = {}
    for axis_id in ids:
        trail = []
        current = axis_id
        while current is not None and state.get(current, 0) == 0:
            state[current] = 1
            trail.append(current)
            current = parent_by_id[current]
        require(current is None or state[current] != 1,
                "{}: ancestry cycle at {}".format(label, current))
        for item in trail:
            state[item] = 2


def load_opensimroot_rsml(path: Path) -> Architecture:
    document = ET.parse(str(path)).getroot()
    if document.tag != "rsml" or document.findtext("./metadata/unit") != "cm":
        raise ValueError("expected OpenSimRoot RSML in centimeters")
    if document.findtext("./metadata/software") != "OpenSimRoot":
        raise ValueError("RSML software provenance is not OpenSimRoot")
    plants = document.findall("./scene/plant")
    if not plants:
        raise ValueError("RSML has no plants")
    axes = []
    for plant_index, plant in enumerate(plants):
        def visit(element: ET.Element, parent: Optional[str]) -> None:
            source_id = element.get("id")
            if not source_id:
                raise ValueError("RSML root has no identifier")
            axis_id = "plant{}:{}".format(plant_index, source_id)
            points = np.asarray([
                [float(point.attrib[key]) for key in ("x", "y", "z")]
                for point in element.findall("./geometry/polyline/point")
            ], dtype=np.float64).reshape((-1, 3))
            if len(points) == 0 or not np.all(np.isfinite(points)):
                raise ValueError("RSML axis has missing or nonfinite coordinates")
            label = element.get("label", "")
            axes.append(Axis(
                axis_id=axis_id, parent_axis_id=parent, points=points,
                root_type=label, label=label, parent_arc_length=None,
                attachment_source="RSML nesting; physical attachment unverified",
            ))
            for child in element.findall("./root"):
                visit(child, axis_id)
        for root in plant.findall("./root"):
            visit(root, None)
    if not axes:
        raise ValueError("RSML has no root axes")
    return Architecture(
        identity=path.stem, source_kind="opensimroot_rsml",
        coordinate_unit="cm", coordinate_frame="OpenSimRoot exported RSML x,y,z",
        axes=tuple(axes),
    )


def inspect_axis_graph(architecture: Architecture) -> dict:
    """Validate a possibly multi-basal axis forest; report, never repair, gaps."""
    axes = architecture.axes
    by_id = {axis.axis_id: axis for axis in axes}
    if len(by_id) != len(axes):
        raise ValueError("duplicate axis identifiers")
    roots = []
    zero_edges = 0
    segments = 0
    for axis in axes:
        if axis.parent_axis_id is None:
            roots.append(axis.axis_id)
        elif axis.parent_axis_id not in by_id:
            raise ValueError("missing parent axis: " + axis.parent_axis_id)
        if axis.points.ndim != 2 or axis.points.shape[1] != 3 or not len(axis.points):
            raise ValueError("invalid axis points")
        if not np.all(np.isfinite(axis.points)):
            raise ValueError("nonfinite axis points")
        lengths = np.linalg.norm(np.diff(axis.points, axis=0), axis=1)
        segments += len(lengths)
        zero_edges += int(np.count_nonzero(lengths == 0))
    if not roots:
        raise ValueError("axis ancestry has no root")
    for axis in axes:
        seen = set()
        current = axis.axis_id
        while current is not None:
            if current in seen:
                raise ValueError("axis ancestry cycle at " + current)
            seen.add(current)
            current = by_id[current].parent_axis_id
    return {
        "axis_count": len(axes), "basal_axis_count": len(roots),
        "nested_axis_count": len(axes) - len(roots),
        "within_axis_segment_count": segments, "zero_length_segment_count": zero_edges,
        "physical_parent_attachments_verified": False,
    }
