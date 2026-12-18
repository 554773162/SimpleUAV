"""在相同取景条件下，比较已测地标点云在各个观察位置的投影尺寸。"""
import math

import numpy as np

from lightning_vln.core.geometry import rotation


def _project(points, origin, orientation, size, focal):
    local = (points - origin) @ orientation
    if not np.isfinite(local).all() or np.any(local[:, 0] <= .01):
        return None
    # 相机局部轴依次为前、右、下。像素中心在 i + 0.5，边界截断时无法比较完整尺度。
    uv = local[:, 1:] / local[:, :1] * focal + size / 2
    return uv if ((uv >= 0) & (uv < size)).all() else None


def projected_scale_changes(scene, obs, camera, bbox, axis, anchor, marks) -> dict[str, float]:
    """返回候选投影跨度 / 当前跨度。只比较可关联的多机位点云，不预测未来遮挡。"""
    if (scene is None or camera not in obs.views or camera not in scene.current_labels
            or axis not in ("width", "height") or anchor is None or not marks):
        return {}
    view = obs.views[camera]
    labels = scene.current_labels[camera]
    size = np.array(view.depth.shape[::-1])
    box = np.asarray(bbox, dtype=float)
    if (labels.shape != view.depth.shape or box.shape != (4,) or not (0 < view.fov < 180)
            or not ((box[:2] > 0) & (box[2:] < 1000) & (box[:2] < box[2:])).all()):
        return {}
    focal = size[0] / (2 * math.tan(math.radians(view.fov) / 2))
    matrix = rotation(view.quaternion)
    anchor = np.asarray(anchor, dtype=float)
    if anchor.shape != (3,):
        return {}
    pixel = _project(anchor[None], view.position, matrix, size, focal)
    if pixel is None:
        return {}
    x, y = pixel[0].astype(int)
    x0, y0 = np.floor(box[:2] * size / 1000).astype(int)
    x1, y1 = np.ceil(box[2:] * size / 1000).astype(int)
    key = int(labels[y, x])
    if (not (x0 <= x < x1 and y0 <= y < y1) or not scene.observed_now(key)
            or not np.isclose(view.depth[y, x], np.linalg.norm(anchor - view.position))):
        return {}
    # 锚点的实测掩码与参照框互为多数，排除小遮挡物、局部构件与大片背景。
    inside = np.count_nonzero(labels[y0:y1, x0:x1] == key)
    if 2 * inside <= max((x1-x0) * (y1-y0), np.count_nonzero(labels == key)):
        return {}
    obj = scene.instances[key]
    if len(np.unique(obj.cameras, axis=0)) < 2 or len(obj.points) < 2:
        return {}
    current = _project(obj.points, view.position, matrix, size, focal)
    if current is None:
        return {}
    u, v = current.astype(int).T
    if np.any(labels[v, u] != key):
        return {}
    index = 0 if axis == "width" else 1
    span = np.ptp(current[:, index])
    start = anchor - obs.position
    if span < 1 or np.linalg.norm(start[:2]) < 1e-6:
        return {}
    changes = {}
    for mark in marks:
        end = np.asarray(mark["xyz"], dtype=float)
        delta = anchor - end
        if not np.isfinite(delta).all() or np.linalg.norm(delta[:2]) < 1e-6:
            continue
        # 虚拟相机随绕行方位一起转动，保留安装偏移、俯仰和内参。它不控制实际机头。
        yaw = math.atan2(delta[1], delta[0]) - math.atan2(start[1], start[0])
        c, s = math.cos(yaw), math.sin(yaw)
        turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        origin = end + turn @ (view.position - obs.position)
        projected = _project(obj.points, origin, turn @ matrix, size, focal)
        if projected is not None:
            candidate_span = np.ptp(projected[:, index])
            if candidate_span >= 1:
                changes[mark["waypoint_id"]] = float(candidate_span / span)
    return changes
