"""World coordinates are in metres (NED), absolute yaw in degrees."""
from __future__ import annotations

from dataclasses import dataclass

Point = tuple[float, float, float]


@dataclass(frozen=True)
class Source:
    capture: int
    camera: str
    position: Point
    yaw: float
    pixel: tuple[int, int]
    size: tuple[int, int]
    fov: float
    depth: float


@dataclass(frozen=True)
class Support:
    id: str
    query: str
    center: Point
    low: Point
    high: Point
    sources: tuple[Source, ...]
    score: float
    cells: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class Goal:
    id: str
    support: Support
    source: Source
    purpose: str
    path: tuple[Point, ...]
    yaw: float
    camera: str
    complete: bool
    deficit: float
    cost: float
    conditions: dict


@dataclass(frozen=True)
class Primitive:
    action: str
    value: float = 0.0
