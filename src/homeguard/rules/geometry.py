"""
2-D normalised geometry helpers for the behavior rule engine.

Design rationale:
- Pure Python, zero external geometry dependencies (no Shapely needed).
- All coordinates are normalised [0, 1] relative to frame dimensions.
- Uses the bounding-box bottom-center ("foot-point") as the person anchor,
  because where a person stands determines zone membership and line crossing.
"""

from __future__ import annotations

from collections.abc import Sequence

Point2D = tuple[float, float]


def bbox_anchor(bbox: tuple[float, float, float, float]) -> Point2D:
    """Return the bottom-center (foot-point) of a (x1, y1, x2, y2) bbox."""
    x1, _y1, x2, y2 = bbox
    return ((x1 + x2) * 0.5, y2)


def point_in_polygon(point: Point2D, polygon: Sequence[Sequence[float]]) -> bool:
    """Return True if point (x, y) lies inside polygon using ray casting."""
    if len(polygon) < 3:
        return False

    px, py = point
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i][0], polygon[i][1]
        xj, yj = polygon[j][0], polygon[j][1]
        intersects = ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) if (yj - yi) != 0 else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _ccw(a: Point2D, b: Point2D, c: Point2D) -> float:
    """Signed area * 2 (cross product AB × AC)."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(a1: Point2D, a2: Point2D, b1: Point2D, b2: Point2D) -> bool:
    """Return True if line segment a1-a2 intersects segment b1-b2."""
    d1 = _ccw(b1, b2, a1)
    d2 = _ccw(b1, b2, a2)
    d3 = _ccw(a1, a2, b1)
    d4 = _ccw(a1, a2, b2)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True
    return False


def crossed_line_in_direction(
    prev_pt: Point2D,
    curr_pt: Point2D,
    line_points: Sequence[Sequence[float]],
    direction: str = "",
) -> bool:
    """Return True if movement prev_pt → curr_pt crosses line in the configured direction.

    Supported directions:
      - "" (empty): any crossing
      - "top_to_bottom": curr_pt.y > prev_pt.y
      - "bottom_to_top": curr_pt.y < prev_pt.y
      - "left_to_right": curr_pt.x > prev_pt.x
      - "right_to_left": curr_pt.x < prev_pt.x
    """
    if len(line_points) != 2:
        return False

    b1: Point2D = (line_points[0][0], line_points[0][1])
    b2: Point2D = (line_points[1][0], line_points[1][1])
    if not segments_intersect(prev_pt, curr_pt, b1, b2):
        return False

    dx = curr_pt[0] - prev_pt[0]
    dy = curr_pt[1] - prev_pt[1]
    dir_clean = direction.strip().lower()
    if not dir_clean:
        return True
    if dir_clean == "top_to_bottom":
        return dy > 0.0
    if dir_clean == "bottom_to_top":
        return dy < 0.0
    if dir_clean == "left_to_right":
        return dx > 0.0
    if dir_clean == "right_to_left":
        return dx < 0.0
    return True
