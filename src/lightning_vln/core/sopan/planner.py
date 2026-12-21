"""SOPAN 附录 8.1–8.2 的区域调查分配、局部观测条件与有界搜索。"""

import heapq
import math
from dataclasses import dataclass
from itertools import product, zip_longest

from ..geometry import rotation
from ..types import VIEWS
from .types import Goal, Source, Support


def _heading(view):
    x, y, _ = rotation(view.quaternion)[:, 0]
    return math.atan2(y, x) if math.hypot(x, y) > 1e-8 else None


def _turn(point, target, heading):
    dx, dy = target[0] - point[0], target[1] - point[1]
    if heading is None or math.hypot(dx, dy) < 1e-8:
        return 0.
    return math.remainder(math.atan2(dy, dx) - heading, 2 * math.pi)


def face_yaw(obs, endpoint, target, camera="front"):
    """按安装朝向估计机身偏航角，NED 绝对角度。"""
    angle = (_heading(obs.views["front"]) or 0.) + _turn(
        endpoint, target, _heading(obs.views[camera]))
    return math.remainder(math.degrees(angle), 360.)


def _focal(width, fov):
    return width / (2 * math.tan(math.radians(fov) / 2))


@dataclass(frozen=True)
class _Camera:
    name: str
    heading: float | None
    offset: tuple
    axes: list
    focal: float
    width: int
    height: int

    def project(self, p, x, turn):
        # 将观测到的整个相机刚体绕机身旋转，保留相机偏移、俯仰和滚转。
        c, s = math.cos(turn), math.sin(turn)
        a, b, z = self.offset
        o = (p[0] + c*a - s*b, p[1] + s*a + c*b, p[2] + z)
        dx, dy, dz = x[0] - o[0], x[1] - o[1], x[2] - o[2]
        a, b = c*dx + s*dy, c*dy - s*dx
        depth, right, down = (i*a + j*b + k*dz for i, j, k in self.axes)
        if depth <= 0:
            return None
        scale = self.focal / depth
        if abs(right*scale) > .47*self.width or abs(down*scale) > .47*self.height:
            return None
        pixel = ((self.width-1)/2 + right*scale, (self.height-1)/2 + down*scale)
        return o, scale, pixel


def _rig(obs):
    for name, view in obs.views.items():
        h, w = view.depth.shape
        offset = tuple(map(float, view.position - obs.position))
        yield _Camera(name, _heading(view), offset, rotation(view.quaternion).T.tolist(),
                      _focal(w, view.fov), w, h)


@dataclass(frozen=True)
class _Prediction:
    deficit: float
    turn: float
    camera: str
    facts: dict


class _Conditions:
    """以固定的一次来源实拍为基准，所有进展段沿用同一个 S2 分母。"""

    def __init__(self, obs, support, source, purpose):
        self.rig = list(_rig(obs))
        x = support.center
        self.x, self.purpose = x, purpose
        # §8.3 物体复核的尺度新颖性为 1.25。以观测边界盒八角检查取景。
        inspection = support.query == "object" and purpose in ("scale", "view")
        self.ratio = 1.25 if inspection else 1.2
        self.corners = tuple(product(*zip(support.low, support.high))) if inspection else ()
        self.a0 = _focal(source.size[0], source.fov) / source.depth
        self.r0 = math.dist(source.position, x)
        dx, dy = source.position[0] - x[0], source.position[1] - x[1]
        self.bearing = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-8 else None

    def evaluate(self, grid, p, actual_camera=None):
        # S2–S4。论文未列出偏航样本，取保持航向和将相机水平朝向支撑点。
        x, r0 = self.x, self.r0
        side = max(0., .7 * math.dist(p, x) - math.dist(p[:2], x[:2]))
        best = None
        for cam in self.rig:
            if actual_camera and cam.name != actual_camera:
                continue
            face = 0. if actual_camera else _turn(p, x, cam.heading)
            for turn in ((0., face) if face else (0.,)):
                projected = cam.project(p, x, turn)
                if projected is None:
                    continue
                if any(cam.project(p, q, turn) is None for q in self.corners):
                    continue
                o, scale, pixel = projected
                ratio, distance = scale / self.a0, math.dist(o, x)
                dx, dy = o[0] - x[0], o[1] - x[1]
                angle = 0.
                if self.bearing is not None and math.hypot(dx, dy) > 1e-8:
                    angle = abs(math.remainder(math.atan2(dy, dx) - self.bearing, 2*math.pi))
                if self.purpose == "scale":
                    deficit = r0 * max(0., self.ratio - ratio) + side
                elif self.purpose == "view":
                    deficit = (r0 * max(0., math.radians(25) - angle) + side
                               + max(0., .7*r0 - distance, distance - 1.3*r0))
                else:
                    deficit = 0.  # 区域调查以线索定向，无局部增益要求。
                key = (deficit, abs(turn), VIEWS.get(cam.name, cam.name))
                if best is None or key < best[0]:
                    best = (key, cam.name, turn, o, ratio, distance, angle, pixel)
        if best is None:
            return None
        key, camera, turn, origin, ratio, distance, angle, pixel = best
        # S5 在选定相机后才查遮挡，未知视线不可记为已经看见。
        sight = grid.sight(origin, x) if grid is not None else None
        deficit = key[0] + (r0 if sight == "known_blocked" else 0.)
        return _Prediction(deficit, turn, camera,
                           dict(scale_ratio=ratio, range_m=distance,
                                angle_deg=math.degrees(angle), sight=sight, pixel=pixel))

    def guides(self, start):
        # 论文未指定引导点的精确放置。以参考方向为起点，等分目标距离环。
        radius = self.r0 / (self.ratio if self.purpose == "scale" else 1.)
        radius = math.sqrt(max(0., radius**2 - (start[2] - self.x[2])**2))
        for i in range(12):
            a = (self.bearing or 0.) + i * math.pi / 6
            yield (round((self.x[0] + radius * math.cos(a) - start[0]) * 2),
                   round((self.x[1] + radius * math.sin(a) - start[1]) * 2))


def measure(obs, goal: Goal) -> dict:
    """实际机位和请求相机的投影条件。返回空值表示未投进有效视场。"""
    conditions = _Conditions(obs, goal.support, goal.source, goal.purpose)
    pred = conditions.evaluate(None, tuple(map(float, obs.position)), goal.camera)
    if pred is None:
        return {}
    facts = dict(pred.facts, camera=goal.camera, deficit=pred.deficit)
    del facts["sight"]
    u, v = map(round, facts["pixel"])
    depth = float(obs.views[goal.camera].depth[v, u])
    facts["pixel_depth_m"] = depth if math.isfinite(depth) and depth > 0 else None
    return facts


def _goal(obs, support, source, purpose, path, prediction, cost, identifier):
    length = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
    turn = math.degrees(prediction.turn)
    yaw = math.remainder(math.degrees(_heading(obs.views["front"]) or 0.) + turn, 360.)
    conditions = dict(prediction.facts, length_m=length, translations=math.ceil(length / 10),
                      turn_deg=turn, turns=math.ceil(max(0., abs(turn)-1e-6) / 90))
    return Goal(id=identifier, support=support, source=source, purpose=purpose,
                path=tuple(path), yaw=yaw, camera=prediction.camera,
                complete=prediction.deficit == 0., deficit=prediction.deficit,
                cost=cost, conditions=conditions)


def local_goal(grid, obs, support: Support, purpose: str, source: Source | None = None,
               *, vertical=False) -> Goal | None:
    """S2–S7。独立语义调查固定高度，仅 §8.3 物体检查可请求局部垂向移动。"""
    if purpose not in ("view", "scale"):
        raise ValueError("local investigation requires scale or view")
    source = source or next(iter(support.sources), None)
    if source is None or not source.depth > 0:
        return None
    conditions = _Conditions(obs, support, source, purpose)
    if conditions.r0 == 0. or (purpose == "view" and conditions.bearing is None):
        return None
    start = tuple(map(float, obs.position))
    guides = tuple(conditions.guides(start))

    def point(k):
        return start[0] + k[0]/2, start[1] + k[1]/2, start[2] + k[2]/2

    def heuristic(k):
        return min(abs(a-k[0]) + abs(b-k[1]) for a, b in guides)

    origin = (0, 0, 0)
    can_step = None if vertical else getattr(grid, "can_step", None)
    queue = [(heuristic(origin), 0, origin)]
    steps, parents = {origin: 0}, {}
    best = initial = None
    expanded, limit = 0, 4096
    while queue and expanded < limit:
        _, neg, k = heapq.heappop(queue)
        if steps[k] != -neg:
            continue
        expanded += 1
        p = point(k)
        pred = conditions.evaluate(grid, p)
        if k == origin:
            initial = pred
        elif pred and math.dist(p, start) >= 1.:
            complete = pred.deficit == 0.
            if complete or (initial and initial.deficit - pred.deficit >= .5):
                clearance = grid.clearance(p)
                penalty = 1. if clearance is None else max(0., 1. - clearance/3.)**2
                key = (not complete, pred.deficit, steps[k]/2 + 3.*penalty)
                if best is None or key < best[0]:
                    best = (key, k, pred)
                if complete:
                    limit = min(limit, expanded + 64)

        a, b, c = k
        neighbors = [(a+1, b, c), (a-1, b, c), (a, b+1, c), (a, b-1, c)]
        if vertical and math.dist(p[:2], support.center[:2]) <= 22.:
            neighbors.extend((a, b, h) for h in (c-1, c+1) if abs(h) <= 12)
        g = steps[k] + 1
        for n in neighbors:
            if g >= steps.get(n, math.inf):
                continue
            q = point(n)
            if can_step is not None:
                if not can_step(start, n[0], n[1]):
                    continue
            elif not grid.clear(q, q) or not grid.clear(p, q):
                continue
            parents[n], steps[n] = k, g
            heapq.heappush(queue, (g + heuristic(n), -g, n))
    if best is None:
        return None
    key, k, pred = best
    route = [point(k)]
    while k != origin:
        k = parents[k]
        route.append(point(k))
    return _goal(obs, support, source, purpose, route[::-1], pred, key[2],
                 f"{purpose}-{support.id}")


def _regional(grid, obs, regions, excluded):
    # 各查询内按响应排名，逐轮取各概念的下一条线索。
    pools = [sorted((s for s in supports if s.sources and (s.id, "region") not in excluded),
                    key=lambda s: -s.score) for supports in regions.values()]
    cues = [s for row in zip_longest(*pools) for s in row if s is not None][:6]
    if not cues:
        return
    start = tuple(map(float, obs.position))
    endpoints = grid.frontiers(start)
    bins = set()
    for i, cue in enumerate(cues):
        source = cue.sources[0]
        conditions = _Conditions(obs, cue, source, "region")
        options = sorted((math.dist(cue.center[:2], p[:2]), p) for p in endpoints)
        assigned = 0
        for distance, p in options:
            if distance > 16.:
                break
            cell = (math.floor(p[0]/4), math.floor(p[1]/4))
            if cell in bins or p == start:
                continue
            path = grid.path(start, p)
            if len(path) < 2:
                continue
            pred = conditions.evaluate(grid, p)
            if pred is None:
                turn = _turn(p, cue.center, _heading(obs.views["front"]))
                pred = _Prediction(0., turn, "front", {"sight": "outside_fov"})
            bins.add(cell)
            assigned += 1
            cost = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
            yield _goal(obs, cue, source, "region", path, pred, cost,
                        f"region-{cue.id}-{i+1}-{assigned}")
            if assigned == 2:
                break


def _preference(goal):
    n = goal.conditions.get("translations")
    factor = 1. if n is None else 1. - .1 * n / (4 + n)
    # 余弦响应线性移到非负区间，避免负响应随航程增长反而排名上升。
    return (1. + goal.support.score) * factor


def menu(grid, obs, regions: dict[str, list[Support]], local: list[Support],
         excluded: set[tuple[str, str]]) -> list[Goal]:
    """8.1 保留最强可调查局部支撑和区域替代选项，由模型选 ID 或弃权。"""
    regional = sorted(_regional(grid, obs, regions, excluded), key=_preference, reverse=True)
    options, retained = [], set()
    for support in sorted(local, key=lambda s: -s.score):
        if support.id in retained:
            continue
        purposes = [p for p in ("scale", "view") if (support.id, p) not in excluded]
        if not purposes or not support.sources:
            continue
        retained.add(support.id)
        for purpose in purposes:
            goal = local_goal(grid, obs, support, purpose)
            if goal:
                options.append(goal)
        if len(retained) == 3:
            break
    selected = regional[:2]
    if options:
        strongest = options[0].support.id
        ranked = sorted(options, key=_preference, reverse=True)
        first = next(g for g in ranked if g.support.id == strongest)
        selected.append(first)
        selected.extend([g for g in ranked if g is not first][:2])
    return sorted(selected, key=_preference, reverse=True)
