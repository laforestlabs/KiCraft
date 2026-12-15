"""Compiler-owned, rigid board geometry shared by leaf routing and composition."""

from dataclasses import dataclass

from shapely.geometry import Polygon, box

from .geometry import rotate_component_in_place
from .types import Point


@dataclass(frozen=True)
class FixedBoard:
    shape: str
    outline: list[tuple[float, float]]
    positions: dict[str, tuple[float, float, float]]

    @classmethod
    def from_config(cls, cfg):
        spec = cfg.get("fixed_board")
        return cls(**spec) if spec else None

    def bounds(self) -> tuple[Point, Point]:
        x0, y0, x1, y1 = Polygon(self.outline).bounds
        return Point(x0, y0), Point(x1, y1)

    def apply(self, state):
        """Set the reviewed poses prior to legality checking and routing."""
        self._require_refs(state.components)
        for ref, (x, y, rotation) in self.positions.items():
            component = state.components[ref]
            rotate_component_in_place(component, rotation - component.rotation)
            dx, dy = x - component.pos.x, y - component.pos.y
            component.pos = Point(x, y)
            if component.body_center is not None:
                component.body_center = Point(component.body_center.x + dx, component.body_center.y + dy)
            for pad in component.pads:
                pad.pos = Point(pad.pos.x + dx, pad.pos.y + dy)
            component.locked = True
        state.board_outline = self.bounds()
        polygon = Polygon(self.outline)
        for ref, component in state.components.items():
            tl, br = component.physical_bbox()
            if not polygon.covers(box(tl.x, tl.y, br.x, br.y)):
                raise ValueError(f"fixed board courtyard lies outside its contour: {ref}")

    def offset(self, components) -> Point:
        """Only board-wide translation may change the approved pose frame."""
        self._require_refs(components)
        ref, (x, y, _) = next(iter(self.positions.items()))
        origin = components[ref].pos
        dx, dy = origin.x - x, origin.y - y
        for ref, (x, y, rotation) in self.positions.items():
            component = components[ref]
            if (abs(component.pos.x - x - dx) > .015 or abs(component.pos.y - y - dy) > .015
                    or abs((component.rotation - rotation + 180) % 360 - 180) > .01):
                raise ValueError(f"fixed board placement changed at {ref}")
        return Point(dx, dy)

    def translated_outline(self, components):
        offset = self.offset(components)
        return [(x + offset.x, y + offset.y) for x, y in self.outline]

    def _require_refs(self, components):
        if self.positions.keys() != components.keys():
            raise ValueError("fixed board layout no longer owns the complete electrical leaf")
