"""SOPAN 附录 8 的观测几何层。世界坐标沿用 SimpleUAV 的 NED 米制坐标。

复现约定：体素中心以出生点为原点，垂向缓存到出生点上下 100 m，
水平域外多存 5 m 以检查边界附近障碍。缓存外均视为未知。移动中心线
只能穿过已观测自由体素，已知障碍以体素盒和加安全余量的机体盒做碰撞检查。
这层不替代执行器的实时深度保护。
"""

from collections import deque
import math

import numpy as np

from lightning_vln.core.geometry import rays, rotation, vector
from lightning_vln.core.types import Observation, View


CELL = 0.5
DOMAIN = 50.0
MOVES = ((1, 0), (-1, 0), (0, 1), (0, -1))
_MARGIN = 0.2 + 0.1 + 0.05  # safety, depth clearance, surface padding
HORIZONTAL = 0.8 + _MARGIN
VERTICAL = 0.4 + _MARGIN
# 机体中心到障碍体素中心的 Minkowski 盒半径（单位为格）。
_RADIUS = np.array((HORIZONTAL, HORIZONTAL, VERTICAL)) / CELL + 0.5
_HALF = np.array((110, 110, 200))
_SHAPE = tuple(2 * _HALF + 1)
_FREE, _HIT = 1, 4  # 0 未知，1 自由，4/3/2 为仍需 3/2/1 次自由观测的占据格。


def _carve(votes: np.ndarray, origin: np.ndarray, view: View, hits: list):
    """沿每条有效深度射线穿过的 x/y/z 格面更新内部。坐标单位为格，格面为整数。"""
    valid = np.isfinite(view.depth) & (view.depth > 0)
    if not valid.any():
        return
    directions = rays(view)[valid] @ rotation(view.quaternion).T
    depth = view.depth[valid].astype(float) / CELL
    shape = np.asarray(votes.shape)
    if ((origin < 0) | (origin >= shape)).any():
        return
    votes[tuple(origin.astype(int))] = _FREE
    # 远景仍提供域内自由证据，但不得在裁剪面上生成虚假障碍。
    with np.errstate(divide="ignore", invalid="ignore"):
        exit_at = np.where(directions == 0, np.inf,
                           (np.where(directions > 0, shape, 0) - origin) / directions)
    stop = np.minimum(depth, exit_at.min(axis=1))
    actual = stop == depth
    ends = origin + directions[actual] * depth[actual, None]
    hits.append(np.floor(ends[((ends >= 0) & (ends < shape)).all(axis=1)]).astype(int))

    # 逐轴遍历穿过的格面，取交点沿射线前进极小距离后的格子。分块限制临时内存。
    for axis in range(3):
        component = directions[:, axis]
        first = np.where(component > 0, math.floor(origin[axis]) + 1, math.floor(origin[axis]))
        offset = np.abs(first - origin[axis])
        count = np.maximum(0, np.ceil(np.abs(component) * stop - offset - 1e-8)).astype(int)
        active = np.flatnonzero(count)
        for batch in range(0, len(active), 4096):
            indices = active[batch:batch + 4096]
            n = count[indices]
            ids = np.repeat(indices, n)
            k = np.arange(len(ids)) - np.repeat(n.cumsum() - n, n)
            distance = (offset[ids] + k) / np.abs(component[ids]) + 1e-9
            x, y, z = ((origin[j] + directions[ids, j] * distance).astype(int).clip(0, shape[j]-1)
                       for j in range(3))
            votes[x, y, z] = _FREE


class Grid:
    def __init__(self, spawn):
        self.spawn = vector(spawn, 3).copy()
        self._cells = np.zeros(_SHAPE, dtype=np.uint8)
        self._capture = None
        self._captures = 0
        self._tree = None
        self._plane_cache = None
        self._occupied = 0

    def _coord(self, p):
        """连续格坐标。整数表示体素中心。"""
        return (np.asarray(p) - self.spawn) / CELL + _HALF

    def update(self, capture: int, obs: Observation):
        if self._capture == capture:
            return
        if self._capture is not None and capture < self._capture:
            raise ValueError("几何层仅接受按时间顺序输入的观测")
        votes = np.zeros_like(self._cells)
        hits = []
        for view in obs.views.values():
            _carve(votes, self._coord(view.position) + 0.5, view, hits)
        for indices in hits:
            votes[tuple(indices.T)] = _HIT
        free = votes == _FREE
        old = self._cells[free]
        self._cells[free] = np.where(old > _FREE, old - 1, _FREE)
        self._cells[votes == _HIT] = _HIT
        self._occupied = int(np.count_nonzero(self._cells > _FREE))
        self._captures += 1
        self._capture = capture
        self._tree = None
        self._plane_cache = None

    def stats(self):
        return {"captures": self._captures, "free": int(np.count_nonzero(self._cells == _FREE)),
                "occupied": self._occupied, "cell_m": CELL}

    def _line(self, a, b, exclude_end=False):
        """逐格遍历中心线。相交的格面决定采样位置，不使用固定步长抽样。"""
        start = self._coord(a) + 0.5
        end = self._coord(b) + 0.5
        if (np.minimum(start, end) < 0).any() or (np.maximum(start, end) >= _SHAPE).any():
            return np.array([0], dtype=np.uint8)
        delta = end - start
        lo, hi = np.floor(np.minimum(start, end)), np.floor(np.maximum(start, end))
        fractions = [(np.arange(lo[j] + 1, hi[j] + 1) - start[j]) / delta[j]
                     for j in range(3) if hi[j] > lo[j]]
        cuts = np.unique(np.concatenate(([0., 1.], *fractions)))
        mid = start + (cuts[1:] + cuts[:-1])[:, None] * (delta / 2)
        indices = np.vstack((start, mid, end)).astype(int)
        if exclude_end:
            indices = indices[np.any(indices != indices[-1], axis=1)]
        return self._cells[tuple(indices.T)]

    def sight(self, a, b):
        values = self._line(a, b, exclude_end=True)
        if (values > _FREE).any():
            return "known_blocked"
        if (values == 0).any():
            return "unknown_cells_remaining"
        return "no_known_blocker_unverified"

    def _near(self, lo, hi):
        first = np.maximum(0, np.ceil(lo).astype(int))
        last = np.minimum(_SHAPE, np.floor(hi).astype(int) + 1)
        box = self._cells[tuple(slice(i, j) for i, j in zip(first, last))]
        return np.argwhere(box > _FREE) + first

    def clearance(self, p, cap=3.0):
        """距膨胀障碍的最短距离。S7 在 3 m 以上收益相同，默认截断到此距离。"""
        if not self._occupied:
            return None
        q = self._coord(p)
        r = _RADIUS + cap / CELL
        points = self._near(q - r, q + r)
        if not len(points):
            return cap
        gap = np.maximum(np.abs(points - q) - _RADIUS, 0)
        return min(cap, float(np.linalg.norm(gap, axis=1).min() * CELL))

    def clear(self, a, b) -> bool:
        """任意三维线段（包括零长度）的已知自由检查和连续扫掠盒检测。"""
        x, y = self._coord(a), self._coord(b)
        low, high = np.minimum(x, y), np.maximum(x, y)
        if (low[:2] < _HALF[:2] - DOMAIN / CELL).any() or (high[:2] > _HALF[:2] + DOMAIN / CELL).any():
            return False
        if (self._line(a, b) != _FREE).any():
            return False
        points = self._near(low - _RADIUS, high + _RADIUS)
        if not len(points):
            return True
        delta = y - x
        axes = np.flatnonzero(delta)
        if not len(axes):
            return False
        # 平行轴已由 _near 的包围盒过滤，其余各轴求入射与出射时间交集。
        dt = (points[:, axes] - x[axes]) / delta[axes]
        radius = _RADIUS[axes] / np.abs(delta[axes])
        entry = np.maximum(0, (dt - radius).max(axis=1))
        leave = np.minimum(1, (dt + radius).min(axis=1))
        return not (entry <= leave).any()

    def _plane(self, start):
        """给定高度和机体相对格心的偏移，批量计算可通行节点及未知格。"""
        key = tuple(start)
        if self._plane_cache is not None and self._plane_cache[0] == key:
            return self._plane_cache[1]
        pos = self._coord(start)
        center = np.floor(pos + 0.5).astype(int)
        offset = pos - center
        z = center[2]
        if (np.abs(pos[:2] - _HALF[:2]) > DOMAIN / CELL).any() or not 0 <= z < _SHAPE[2]:
            return None
        # 每个四邻域边长恰为一格，扫掠盒等于两端膨胀盒的并集。
        low = np.ceil(offset - _RADIUS).astype(int)
        high = np.floor(offset + _RADIUS).astype(int)
        band = self._cells[:, :, max(0, z + low[2]):z + high[2] + 1]
        occupied = (band > _FREE).any(axis=2)
        allowed = self._cells[:, :, z] == _FREE
        x, y = np.indices(allowed.shape)
        allowed &= ((np.abs(x + offset[0] - _HALF[0]) <= DOMAIN / CELL)
                    & (np.abs(y + offset[1] - _HALF[1]) <= DOMAIN / CELL))
        for dx in range(low[0], high[0] + 1):
            for dy in range(low[1], high[1] + 1):
                allowed &= ~np.roll(occupied, (-dx, -dy), (0, 1))
        result = (int(center[0]), int(center[1])), allowed, self._cells[:, :, z] == 0
        self._plane_cache = key, result
        return result

    def can_step(self, start, x: int, y: int) -> bool:
        """仅供从已通过检查的水平四邻居走一格；x/y 是相对起点的格数。"""
        layer = self._plane(start)
        if layer is None:
            return False
        (i, j), allowed, _ = layer
        i, j = i + x, j + y
        return (0 <= i < _SHAPE[0] and 0 <= j < _SHAPE[1]
                and bool(allowed[layer[0]] and allowed[i, j]))

    def _reachable(self, start):
        start = tuple(float(f) for f in start)
        if self._tree is not None and self._tree[0] == start:
            return self._tree
        layer = self._plane(start)
        if layer is None or not layer[1][layer[0]]:
            return start, {}, []
        origin, allowed, unknown = layer
        queue = deque([origin])
        parent, boundary = {origin: None}, []
        while queue:
            x, y = queue.popleft()
            frontier = False
            for dx, dy in MOVES:
                q = x + dx, y + dy
                if unknown[q]:
                    frontier = True
                elif allowed[q] and q not in parent:
                    parent[q] = (x, y)
                    queue.append(q)
            if frontier:
                boundary.append((x, y))
        self._tree = start, parent, boundary
        return self._tree

    @staticmethod
    def _point(start, origin, p):
        return (start[0] + (p[0] - origin[0]) * CELL,
                start[1] + (p[1] - origin[1]) * CELL, start[2])

    def frontier_stats(self, start):
        """Diagnostics only. Never turn an unknown or blocked point into a goal."""
        start, parent, boundary = self._reachable(start)
        layer = self._plane(start)
        if layer is None:
            return dict(reachable=0, unknown_in_domain=None, permitted_boundaries=0)
        origin, allowed, unknown = layer
        offset = self._coord(start)[:2] - origin
        x, y = np.indices(unknown.shape)
        inside = ((np.abs(x+offset[0]-_HALF[0]) <= DOMAIN / CELL)
                  & (np.abs(y+offset[1]-_HALF[1]) <= DOMAIN / CELL))
        adjacent = np.logical_or.reduce([np.roll(unknown, shift, (0, 1)) for shift in MOVES])
        return dict(reachable=len(parent), unknown_in_domain=int((inside & unknown).sum()),
                    permitted_boundaries=int((adjacent & allowed).sum()))

    def frontiers(self, start):
        start, parent, boundary = self._reachable(start)
        if not parent:
            return []
        origin = next(iter(parent))
        return [self._point(start, origin, p) for p in boundary if p != origin]

    def path(self, start, end):
        """当前高度四邻域最短路。非格点终点额外检查最后一段。"""
        start, parent, _ = self._reachable(start)
        if not parent or not math.isclose(start[2], end[2], abs_tol=1e-7):
            return []
        origin = next(iter(parent))
        q = tuple(np.floor(self._coord(end)[:2] + 0.5).astype(int))
        if q not in parent:
            return []
        path = []
        while q is not None:
            path.append(self._point(start, origin, q))
            q = parent[q]
        path.reverse()
        if math.dist(path[-1], end) > 1e-7:
            if not self.clear(path[-1], end):
                return []
            path.append(tuple(end))
        return path
