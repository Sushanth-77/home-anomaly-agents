"""homeguard.rules — deterministic behavior rule engine and normalised 2-D geometry."""

from homeguard.rules.engine import BehaviorRuleEngine, RuleConfig, RuleHit
from homeguard.rules.geometry import (
    Point2D,
    bbox_anchor,
    crossed_line_in_direction,
    point_in_polygon,
    segments_intersect,
)

__all__ = [
    "BehaviorRuleEngine",
    "RuleConfig",
    "RuleHit",
    "Point2D",
    "bbox_anchor",
    "point_in_polygon",
    "segments_intersect",
    "crossed_line_in_direction",
]
