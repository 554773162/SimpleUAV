"""整图取景动作。只使用已共视的空间参照，不绑定目标实例。"""
import math

import numpy as np

from lightning_vln.core.geometry import destination, ground_bbox, horizontal_goal, vector

from .candidates import _clear


def landmark_point(obs, camera: str, bbox: list[int]) -> np.ndarray | None:
    """用对应相机的当前框、径向深度和实测位姿定位一个可见表面。"""
    if camera not in obs.views:
        return None
    try:
        return ground_bbox(obs.views[camera], bbox)
    except (ValueError, TypeError):
        return None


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


def framing_options(obs, anchor: np.ndarray | None, limits, failed, relation: str,
                    fragmented: bool) -> list[dict]:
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
    if widen:
        linear(_reframe(forward, right))
    elif relation == "too_far":
        propose("closer", "缩短取景距离，辨别布局细节",
                lambda length: destination(obs.position, anchor, limits.target_standoff, length) - obs.position)

    for side, lateral in (("左", -right), ("右", right)):
        def chord(length):
            # 短弦终点与已测地标表面保持同一水平距离，缩短航段时重新计算。
            length = min(length, radius / 2)
            inward = length / (2 * radius)
            return length * (inward * forward + math.sqrt(1 - inward**2) * lateral)

        propose("orbit", f"相对地标向{side}绕行，保持水平距离并改变方位", chord)
    if not widen and relation != "too_far":
        linear(_reframe(forward, right))
    return options
