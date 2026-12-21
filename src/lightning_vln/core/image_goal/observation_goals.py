"""从实拍线索构造可供选择的取景航点和到达朝向。这里不判读参考图。"""
from dataclasses import dataclass
import math

import numpy as np

from lightning_vln.core.geometry import rays, rotation, valid_depth

from .candidates import _clear, travel_options
from .framing import _reframe, framing_options
from .marks import _pixel, render_marks
from .stage1 import Photo
from .stage1_ascent import prepare_ascents
from .stage1_marks import _recovery


def yaw(direction):
    return math.degrees(math.atan2(direction[1], direction[0]))


def wrap(deg):
    return (deg + 180.) % 360. - 180.


def _needs_turn(target, current):
    # 与 AirSimWorld.face 的执行精度一致，避免发布控制器已经认为到达的朝向。
    return abs(wrap(target - current)) > 5.


def heading(deg):
    a = math.radians(deg)
    return np.array([math.cos(a), math.sin(a), 0.])


def front_yaw(obs):
    return yaw(rotation(obs.views["front"].quaternion)[:, 0])


@dataclass
class Frame(Photo):
    front: float


@dataclass
class Support:
    photo: Frame
    xy: list
    bearing: np.ndarray
    point: np.ndarray | None

    @classmethod
    def measure(cls, photo, xy):
        view = photo.view
        h, w = view.depth.shape
        x, y = xy
        x, y = min(w - 1, x * w // 1000), min(h - 1, y * h // 1000)
        ray = rotation(view.quaternion) @ rays(view)[y, x]
        d = view.depth[y, x]
        point = view.position + ray * d if valid_depth(d, 100.) else None
        return cls(photo, xy, ray, point)

    def direction(self, position):
        return self.point - position if self.point is not None else self.bearing

    def describe(self):
        return dict(**self.photo.source(), xy=self.xy, ray_ned=self.bearing.round(5).tolist(),
                    surface_ned_m=None if self.point is None else self.point.round(3).tolist())


def _project(obs, end, facing, support):
    """刚性相机组随偏航旋转。只报告视锥包含性，未来遮挡、对应关系仍未知。"""
    c, s, _ = heading(facing - front_yaw(obs))
    turn = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    cameras = []
    for name, view in obs.views.items():
        origin = end + turn @ (view.position - obs.position)
        x, y, z = rotation(view.quaternion).T @ turn.T @ support.direction(origin)
        h, w = view.depth.shape
        half = x * math.tan(math.radians(view.fov / 2))
        if x > 0 and abs(y) <= half and abs(z) <= half * h / w:
            cameras.append(name)
    return cameras


def _along_ray(obs, support, limits, failed):
    """没有量程时，允许沿射线改变观察范围，不把方向当成三维坐标。"""
    forward = support.bearing.copy()
    forward[2] = 0.
    norm = np.linalg.norm(forward)
    if norm < 1e-6:
        return framing_options(obs, None, limits, failed, "partial", False)
    forward /= norm
    right = np.array([-forward[1], forward[0], 0.])
    directions = [*_reframe(forward, right), ("closer", "", forward),
                  ("parallax", "", right), ("parallax", "", -right)]
    options = []
    for kind, _, direction in directions:
        unit = direction / np.linalg.norm(direction)
        for scale in (1., .5, .25):
            goal = obs.position + unit * (scale * limits.max_step_len)
            if _clear(obs, goal, limits, failed):
                options.append(dict(kind=kind, xyz=goal.tolist()))
                break
    return options


def _around(obs, support, limits, failed):
    if support.point is None:
        return _along_ray(obs, support, limits, failed)
    options = framing_options(obs, support.point, limits, failed, "partial", False)
    options.extend(o for o in framing_options(obs, support.point, limits, failed, "too_far", False)
                   if o["kind"] == "closer")
    return options


def _revisit(obs, photo, limits, failed):
    offset = photo.position - obs.position
    distance = np.linalg.norm(offset)
    if distance > limits.arrival:
        end = obs.position + offset * min(1., limits.max_step_len / distance)
        if (_clear(obs, end, limits, failed)
                and any(_pixel(v, end, v.depth.shape[::-1]) is not None for v in obs.views.values())):
            return dict(kind="revisit", xyz=end.tolist())


def _purpose(kind):
    return {"reframe": "expand", "closer": "inspect", "orbit": "change_view",
            "parallax": "change_view", "revisit": "revisit"}.get(kind, "explore")


def _goal(obs, end, facing, purpose, key, support=None, *, mark=None, turn=False):
    delta = end - obs.position
    distance = float(np.linalg.norm(delta))
    row = dict(task=key, purpose=purpose, mark=mark, move_m=round(distance, 2),
               arrival_yaw_deg=round(wrap(facing), 2), actions=2 if mark and turn else 1)
    if mark:
        row.update(delta_ned_m=delta.round(2).tolist(), flight_yaw_deg=round(
            yaw(delta) if np.linalg.norm(delta[:2]) > .05 else front_yaw(obs), 2))
    if support is not None:
        ray = support.direction(end)
        row.update(in_fov=_project(obs, end, facing, support),
                   basis="measured_surface" if support.point is not None else "bearing_only")
        if support.point is not None:
            before = support.direction(obs.position)
            d = float(np.linalg.norm(ray))
            row.update(range_m=round(d, 2),
                       scale_ratio=round(float(np.linalg.norm(before)) / d, 3) if d else None,
                       bearing_change_deg=round(wrap(yaw(ray) - yaw(before)), 1))
    return row


def construct(obs, tasks, revisit, trail, limits, failed, next_mark, remaining, interrupted):
    """同一 W 可服务多个问题。先投影一次，再为每个可见航点展开不同朝向和用途。"""
    start = obs.position
    current = front_yaw(obs)
    rows, proposals = [], []
    if revisit is not None:
        item = _revisit(obs, revisit, limits, failed)
        if item:
            proposals.append(dict(item, task="history"))
        elif np.linalg.norm(revisit.position - start) <= limits.arrival:
            if _needs_turn(revisit.front, current):
                rows.append(_goal(obs, start, revisit.front, "revisit", "history"))
        else:
            # 旧机位若落在身后或当前通道不通，先提供朝向来路的取景动作，不能盲飞。
            back = revisit.position - start
            if np.linalg.norm(back[:2]) > 1e-6 and _needs_turn(yaw(back), current):
                rows.append(_goal(obs, start, yaw(back), "revisit", "history"))
    for key, support in tasks.items():
        if support is None:
            continue
        proposals.extend(dict(item, task=key) for item in _around(obs, support, limits, failed))
        ray = support.direction(start)
        if np.linalg.norm(ray[:2]) > 1e-6 and _needs_turn(yaw(ray), current):
            rows.append(_goal(obs, start, yaw(ray), "reorient", key, support))
    free = travel_options(obs, limits, failed, "explore") + _recovery(obs, trail, limits, failed)
    proposals.extend(dict(o, task="search") for o in free)
    proposals = prepare_ascents(obs, proposals, limits, failed, interrupted=interrupted)
    # 同一端点共享编号。未画出的端点不能通过另一条相似射线的编号执行。
    unique = {}
    for item in proposals:
        point = tuple(np.round(item["xyz"], 7))
        if point not in unique:
            unique[point] = dict(waypoint_id=f"W{next_mark}", xyz=item["xyz"],
                                 kind=item["kind"], uses=[])
            next_mark += 1
        use = (item["task"], _purpose(item["kind"]))
        if use not in unique[point]["uses"]:
            unique[point]["uses"].append(use)
    pins = [(key, s.photo.camera, s.xy) for key, s in tasks.items()
            if s is not None and s.photo.view is obs.views[s.photo.camera]]
    locations = {}
    images, visible = render_marks(obs, list(unique.values()), pins=pins, locations=locations)
    for item in visible:
        end = np.asarray(item["xyz"])
        delta = end - start
        flight = yaw(delta) if np.linalg.norm(delta[:2]) > .05 else current
        for key, purpose in item["uses"]:
            support = tasks.get(key)
            mark = item["waypoint_id"]
            direct = _goal(obs, end, flight, purpose, key, support, mark=mark)
            rows.append(direct)
            if remaining < 2:
                continue
            if key == "history":
                aim = revisit.front
            elif support is not None:
                ray = support.direction(end)
                if np.linalg.norm(ray[:2]) < 1e-6:
                    continue
                aim = yaw(ray)
            else:
                continue
            if _needs_turn(aim, flight):
                rows.append(_goal(obs, end, aim, purpose, key, support, mark=mark, turn=True))
    for offset in (-90., 90., 180.):
        rows.append(_goal(obs, start, current + offset, "scan", "search"))
    for row in rows:
        if row["mark"]:
            # 飞行方向和抵达后朝向可能不同。保持 NED 航点，同时明确标记所在相机和机体相对方向。
            row["mark_camera"] = locations[row["mark"]]
            delta = np.asarray(row["delta_ned_m"])
            forward, right = heading(current), heading(current + 90.)
            row["forward_m"] = round(float(delta @ forward), 2)
            row["right_m"] = round(float(delta @ right), 2)
    return images, visible, rows, next_mark
