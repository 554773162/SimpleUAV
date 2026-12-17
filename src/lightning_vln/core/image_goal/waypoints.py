"""用已观测点云估计换视角的收益。候选仅通过当前帧的直线段预检。"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from lightning_vln.core.geometry import rotation, segment_clear
from lightning_vln.core.types import Observation

if TYPE_CHECKING:
    from .mapping import Instance


def coverage_span(angles) -> float:
    """历史任意两视线的最大水平夹角，跨 ±180° 时仍取短弧。"""
    a = np.asarray(list(angles), dtype=float)
    return float(np.abs((a[:, None] - a + 180) % 360 - 180).max(initial=0))


def _bearing(v):
    return math.atan2(v[1], v[0])


def _offsets(delta, step, guard):
    distance = np.linalg.norm(delta)
    forward = delta / distance
    az = _bearing(delta)
    right = np.array([-math.sin(az), math.cos(az), 0.0])
    down = np.array([0., 0., 1.])
    length = min(step, max(guard, 0.75 * distance))
    for name, lateral in (("left", -right), ("right", right)):
        yield name, length * lateral
        yield name + "-short", length * 0.5 * lateral
        yield name + "-near", length * (0.8 * lateral + 0.6 * forward)
        yield name + "-up", length * (0.9 * lateral - 0.4 * down)
        yield name + "-down", length * (0.9 * lateral + 0.4 * down)
    if distance > guard:
        yield "near", min(step, distance - guard) * forward
    if delta[2] > guard and np.linalg.norm(delta[:2]) > 1e-5:
        yield "down", min(step, delta[2] - guard) * down


def _projection(points, owners, target_id, origin, axes, view):
    """按相机实际宽高比和 FOV 将已知表面投到小栅格，估算遮挡与前后景重叠。"""
    h, w = view.depth.shape
    width, height = 48, max(1, round(48 * h / w))
    # 先按原相机的视锥裁剪。小栅格高度取整时不能改变垂直视场。
    fx = width / (2 * math.tan(math.radians(view.fov) / 2))
    fy = fx * (height * w) / (width * h)
    x, y, z = ((points - origin) @ axes).T
    keep = (x > 1e-5) & (abs(y) * fx < x * width / 2) & (abs(z) * fy < x * height / 2)
    ids, depth = owners[keep], x[keep]
    target = ids == target_id
    if not target.any():
        return None
    u = (y[keep] * fx / depth + width / 2).astype(int).clip(0, width - 1)
    v = (z[keep] * fy / depth + height / 2).astype(int).clip(0, height - 1)
    pixel = u + v * width
    surface = np.full(width * height, np.inf)
    np.minimum.at(surface, pixel[target], depth[target])
    cells = np.isfinite(surface)
    other = np.full_like(surface, np.inf)
    np.minimum.at(other, pixel[~target], depth[~target])
    hidden = cells & (other < surface)
    blockers = np.unique(ids[hidden[pixel] & (depth == other[pixel])])
    visible = cells & ~hidden
    box = None
    if visible.any():
        row, col = np.nonzero(visible.reshape(height, width))
        box = [int(1000 * col.min() // width), int(1000 * row.min() // height),
               math.ceil(1000 * (col.max() + 1) / width), math.ceil(1000 * (row.max() + 1) / height)]
    in_frame = target.sum() / np.count_nonzero(owners == target_id)
    return dict(visible_area_fraction=float(visible.mean()),
                visible_bbox=box, visibility_fraction=float(in_frame * visible.sum() / cells.sum()),
                separation_fraction=float(np.isinf(other[cells]).mean()),
                occluder_ids=blockers.tolist())


def _best_view(obs, xyz, target, points, owners, *, align):
    # 假设前相机朝机头，悬停时仅改变偏航。相机间旋转、平移均来自实测位姿。
    body_yaw = _bearing(rotation(obs.views["front"].quaternion)[:, 0])
    options = []
    for camera, view in obs.views.items():
        axes = rotation(view.quaternion)
        turn = 0.
        if align and np.linalg.norm(axes[:2, 0]) > 1e-5:
            turn = _bearing(target.center - xyz) - _bearing(axes[:, 0])
        c, s = math.cos(turn), math.sin(turn)
        yaw = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        origin = xyz + yaw @ (view.position - obs.position)
        stats = _projection(points, owners, target.id, origin, yaw @ axes, view)
        if stats:
            stats.update(camera=camera, yaw_deg=(math.degrees(body_yaw + turn) + 180) % 360 - 180)
            options.append((stats, origin))
    return max(options, key=lambda p: p[0]["visible_area_fraction"], default=(None, None))


def observation_waypoints(obs: Observation, instances: dict[int, Instance], target_id: int,
                          need: str, *, max_step: float, radius: float, clearance: float,
                          max_depth: float) -> list[dict]:
    """生成可选观察位。负 ID 仅为无深度区域的假设射线点，不参与身份确认。"""
    if need not in {"depth", "occlusion", "top", "front", "scale", "overlap", "verify"}:
        raise ValueError("unknown observation need")
    target = instances.get(target_id)
    if target is None or not len(target.points) or "front" not in obs.views:
        return []
    delta = target.center - obs.position
    distance = np.linalg.norm(delta)
    if distance < 1e-5 or not 0 < max_step < math.inf:
        return []
    points = np.concatenate([i.points for i in instances.values()])
    owners = np.repeat(list(instances), [len(i.points) for i in instances.values()])
    current, current_origin = _best_view(obs, obs.position, target, points, owners, align=False)
    blocked = set(current["occluder_ids"]) if current else set()
    history = list(target.coverage)
    # 视差以当前可见相机的光心为准。看不见时仅估算位移视差，不增加观测覆盖。
    current_ray = -delta
    if current and current["visibility_fraction"]:
        current_ray = current_origin - target.center
        if np.linalg.norm(current_ray[:2]) >= max(.2, abs(current_ray[2]) * .25):
            history.append(math.degrees(_bearing(current_ray)))
    result = []
    guard = radius + clearance
    relative = points[owners >= 0] - obs.position
    for name, offset in _offsets(delta, max_step, guard + 0.5):
        end = obs.position + offset
        path_m = float(np.linalg.norm(offset))
        if path_m < 1e-5 or (need == "front" and name in {"near", "down"}):
            continue
        if not segment_clear(obs, end, radius, clearance, max_depth)[0]:
            continue
        # 当前帧视场之外的已知障碍同样不可穿过。
        direction = offset / path_m
        along = np.clip(relative @ direction, 0, path_m)
        if np.any(np.linalg.norm(relative - along[:, None] * direction, axis=1) <= guard):
            continue
        view, origin = _best_view(obs, end, target, points, owners, align=True)
        if not view or (target_id >= 0 and not view["visibility_fraction"]):
            continue
        ray = origin - target.center
        azimuth = math.degrees(_bearing(ray))
        parallax = math.degrees(math.atan2(np.linalg.norm(np.cross(current_ray, ray)), current_ray @ ray))
        angle = min((abs((azimuth - a + 180) % 360 - 180) for a in history), default=parallax)
        if np.linalg.norm(ray[:2]) < max(.2, abs(ray[2]) * .25):
            angle = 0.
        # Instance.coverage 只保留小数点后两位，舍入误差不能算作新视角。
        if need == "front" and angle < .01:
            continue
        novelty = min(angle / 60., 1.)
        visible, separated = view["visibility_fraction"], view["separation_fraction"]
        approach = max(0., (distance - np.linalg.norm(end - target.center)) / max_step)
        # 透明的启发式分数仅辅助排序，最终由模型选择 waypoint_id。
        benefit = {"scale": approach, "depth": math.sin(math.radians(parallax)), "front": novelty,
                   "occlusion": visible, "overlap": (separated + novelty) / 2,
                   "top": np.linalg.norm(ray[:2]) / max(np.linalg.norm(ray), 1e-5),
                   "verify": (novelty + separated + visible) / 3}[need]
        gain = 0.6 * benefit + 0.2 * visible + 0.2 * novelty - 0.1 * path_m / max_step
        result.append(dict(waypoint_id=f"obs-{target_id}-{name}", xyz=end.tolist(),
                           path_m=path_m, feasible=True, estimated_gain=round(float(gain), 5),
                           angle_increment_deg=float(angle), parallax_deg=parallax, nominal=target_id < 0,
                           cleared_occluder_ids=sorted(blocked.difference(view["occluder_ids"])),
                           **view))
    return sorted(result, key=lambda r: -r["estimated_gain"])
