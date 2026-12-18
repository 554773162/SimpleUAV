"""围绕实例采样换视角位移，每条射线只保留一个通过通行预检的航点。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from lightning_vln.core.geometry import segment_clear
from lightning_vln.core.types import Observation

if TYPE_CHECKING:
    from .mapping import Instance


def _offsets(delta, step, guard):
    distance = np.linalg.norm(delta)
    forward = delta / distance
    horizontal = np.linalg.norm(delta[:2])
    right = (np.array([-delta[1], delta[0], 0.]) / horizontal
             if horizontal > 1e-5 else np.array([0., 1., 0.]))
    down = np.array([0., 0., 1.])
    length = min(step, max(guard, 0.75 * distance))
    for lateral in (-right, right):
        yield length * lateral
        yield length * (0.8 * lateral + 0.6 * forward)
        yield length * (0.9 * lateral - 0.4 * down)
        yield length * (0.9 * lateral + 0.4 * down)
    # 正向进近交给 approach。正下方的实体也不生成沿原视线的下降点。
    if delta[2] > guard and horizontal > 1e-5:
        yield min(step, delta[2] - guard) * down


def observation_waypoints(obs: Observation, instances: dict[int, Instance], target_id: int,
                          *, max_step: float, radius: float, clearance: float,
                          max_depth: float) -> list[dict]:
    """仅检查当前深度和已测障碍。到达后的观测由四路相机实拍。"""
    target = instances.get(target_id)
    if target is None or not len(target.points) or not 0 < max_step < np.inf:
        return []
    delta = target.center - obs.position
    if not np.isfinite(delta).all() or np.linalg.norm(delta) < 1e-5:
        return []

    # 负 ID 是未测距区域的假设位置，不写入实际障碍点集。
    measured = [obj.points for i, obj in instances.items() if i >= 0]
    relative = np.concatenate(measured) - obs.position if measured else np.empty((0, 3))
    guard = radius + clearance
    result = []
    for offset in _offsets(delta, max_step, guard + 0.5):
        for move in (offset, offset / 2):
            end = obs.position + move
            if not segment_clear(obs, end, radius, clearance, max_depth)[0]:
                continue
            length = float(np.linalg.norm(move))
            direction = move / length
            along = np.clip(relative @ direction, 0, length)
            if np.any(np.linalg.norm(relative - along[:, None] * direction, axis=1) <= guard):
                continue
            result.append(dict(xyz=end.tolist(), path_m=length))
            break
    return result
