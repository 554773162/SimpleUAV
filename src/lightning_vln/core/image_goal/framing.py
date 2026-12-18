"""整图取景动作。只使用已共视的空间参照，不绑定目标实例。"""
import math

import numpy as np

from lightning_vln.core.geometry import destination, ground_bbox, horizontal_goal, rays, rotation, valid_depth, vector

from .candidates import _clear


def landmark_point(obs, camera: str, bbox: list[int]) -> np.ndarray | None:
    """用对应相机的当前框、径向深度和实测位姿定位一个可见表面。"""
    if camera not in obs.views:
        return None
    try:
        return ground_bbox(obs.views[camera], bbox)
    except (ValueError, TypeError):
        return None


def landmark_center(view, bbox):
    """对可比较的完整跨度，取框中心像素的真实射线，避免径向深度分位数使绕行中心偏向一侧。"""
    h, w = view.depth.shape
    x0, y0, x1, y1 = bbox
    x, y = int((x0 + x1) * w / 2000), int((y0 + y1) * h / 2000)
    depth = view.depth[y, x]
    if not valid_depth(depth, 100.):
        return None
    return view.position + rotation(view.quaternion) @ (rays(view)[y, x] * depth)


def _parallax(obs):
    """无有效地标距离时只沿当前侧相机方向换视角，不推算地标位置。"""
    for camera, side in (("left", "左"), ("right", "右")):
        if camera not in obs.views:
            continue
        try:
            lateral = horizontal_goal(obs.views[camera], (490, 490, 510, 510), obs.position, 1.)
        except ValueError:
            continue
        direction = lateral - obs.position
        yield "parallax", f"向{side}侧移，比较前后景相对变化", direction
        yield "parallax", f"向{side}斜上方移动，复查布局", direction + [0., 0., -.4]


def _reframe(forward, right):
    """优先提供退出局部构图的方向，保留侧相机可见的斜后航点。"""
    up = np.array([0., 0., -1.])
    yield "reframe", "沿远离地标的方向拉远取景", -forward
    yield "reframe", "拉远并抬高视点，扩大取景范围", -forward + .4 * up
    for side, lateral in (("左", -right), ("右", right)):
        outward = lateral - .5 * forward
        yield "reframe", f"相对地标向{side}外侧拉远，尝试恢复同框", outward
        yield "reframe", f"相对地标向{side}外侧爬升，查看整体布局", outward + .4 * up


def _orbit_step(forward, lateral, radius, change, length):
    """取短弦端点。沿半径修正部分取景误差，其余位移留给变方位。"""
    dr = min(change, length / 2)
    # 短半径处避免长弦直接切过参照，向外时允许多走径向分量。
    length = min(length, radius / 2 + max(dr, 0.))
    dr = max(dr, -length / 2)
    if dr < 0:
        # 缩短弦线，使沿途距离也不会先越过所需半径再折返。
        length = min(length, math.sqrt(-dr * (2 * radius + dr)))
    # |radius * forward - step|² = (radius + dr)²。
    inward = (length**2 - dr * (2 * radius + dr)) / (2 * radius)
    # 向内分量至多占一半，避免退化成直线进近或落在前侧相机的接缝。
    inward = min(inward, length / 2)
    return inward * forward + math.sqrt(max(0., length**2 - inward**2)) * lateral


def framing_options(obs, anchor: np.ndarray | None, limits, failed, relation: str,
                    fragmented: bool, *, target_radius_m: float | None = None) -> list[dict]:
    """输出带取景效果的短段候选，最终仍需在当前图中画出标记才能选择。"""
    options = []
    step = limits.max_step_len

    def propose(kind, effect, offset):
        for length in (step, step / 2, step / 4):
            point = obs.position + offset(length)
            if _clear(obs, point, limits, failed):
                options.append(dict(action="match_view", kind=kind, effect=effect, xyz=point.tolist()))
                break

    def linear(moves):
        for kind, effect, direction in moves:
            unit = direction / np.linalg.norm(direction)
            propose(kind, effect, lambda length: length * unit)

    if anchor is not None:
        delta = vector(anchor, 3) - obs.position
        radius = math.hypot(delta[0], delta[1])
    if anchor is None or radius < 1e-6:
        linear(_parallax(obs))
        return options

    forward = np.array([delta[0], delta[1], 0.]) / radius
    right = np.array([-forward[1], forward[0], 0.])
    widen = fragmented or relation == "too_close"
    guided = (target_radius_m is not None and math.isfinite(target_radius_m) and target_radius_m > 0
              and not (widen and target_radius_m <= radius))
    change = 0.
    if guided:
        # 仅水平取景，不将光轴深度直接当成航点半径。近距离保留原控制器的退让距离。
        change = max(target_radius_m, min(radius, limits.target_standoff)) - radius
        if abs(change) <= limits.arrival:
            change = 0.
        elif change > 0:
            propose("reframe", "拉远到更接近参考构图的观察范围",
                    lambda length: -forward * min(length, change))
        else:
            propose("closer", "缩短水平距离，使地标大小更接近参考图",
                    lambda length: forward * min(length, -change))
    elif widen:
        linear(_reframe(forward, right))
    elif relation == "too_far":
        propose("closer", "缩短取景距离，辨别布局细节",
                lambda length: destination(obs.position, anchor, limits.target_standoff, length) - obs.position)

    adjustment = "拉远" if change > 0 else "靠近" if change < 0 else "保持水平距离"
    for side, lateral in (("左", -right), ("右", right)):
        def chord(length):
            return _orbit_step(forward, lateral, radius, change, length)

        propose("orbit", f"向{side}绕行并{adjustment}，调整参考取景方位", chord)
        if change > 0:
            # 正后方可能没有相机，给两侧相机提供同时改变高度的拉远选择。
            def rise(length):
                offset = chord(length / math.hypot(1., .4))
                offset[2] = -.4 * np.linalg.norm(offset)
                return offset

            propose("reframe", f"向{side}外侧拉远并抬高视点，恢复同框", rise)
    if not guided and not widen and relation != "too_far":
        linear(_reframe(forward, right))
    return options
