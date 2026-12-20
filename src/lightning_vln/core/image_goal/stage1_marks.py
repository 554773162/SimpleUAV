"""独立取景实验的飞行候选。由调用者统一编号、投影和去重。"""
import numpy as np

from lightning_vln.core.geometry import rotation
from lightning_vln.core.motion_options import repeated_direction

from .candidates import _clear, travel_options
from .framing import _reframe, framing_options
from .marks import _pixel
from .recovery import recovery_options


def _recovery(obs, trail, limits, failed):
    def available(point):
        return not repeated_direction(obs.position, np.asarray(point), failed)

    # recovery_options 只取第一个可通行的来路。先排除受阻方向，再检查斜升候选。
    trail = [point for point in trail if available(point)]
    return [opt for opt in recovery_options(obs, trail, limits, "move") if available(opt["xyz"])]


def _orbit(obs, anchor, limits, failed, global_view):
    arcs = []
    if anchor is not None:
        arcs = [opt for opt in framing_options(obs, anchor, limits, failed, "partial", False)
                if opt["kind"] == "orbit"]
    # 绕行基线取决于全局实拍的光轴。转头只会改变可见通道，不改变这个基准。
    if global_view is not None:
        forward = rotation(global_view.quaternion)[:2, 0]
        norm = np.linalg.norm(forward)
        if norm >= 1e-6:
            right = np.array([-forward[1], forward[0], 0.]) / norm
            for direction in (-right, right):
                for scale in (1., .5, .25):
                    goal = obs.position + direction * (scale * limits.max_step_len)
                    if _clear(obs, goal, limits, failed):
                        arcs.append(dict(kind="parallax", xyz=goal.tolist()))
                        break
            return arcs
    # 下视全局照没有可用的水平光轴，沿当前两侧相机提供平移。
    return arcs + framing_options(obs, None, limits, failed, "partial", False)


def _reframe_by_view(obs, view, limits, failed):
    """只使用保留照片的世界系水平朝向，不假设远景的实际距离。"""
    forward = rotation(view.quaternion)[:, 0]
    forward[2] = 0.
    norm = np.linalg.norm(forward)
    if norm < 1e-6:
        return
    forward /= norm
    right = np.array([-forward[1], forward[0], 0.])
    for kind, _, direction in _reframe(forward, right):
        unit = direction / np.linalg.norm(direction)
        for scale in (1., .5, .25):
            goal = obs.position + unit * (scale * limits.max_step_len)
            if not any(_pixel(v, goal, v.depth.shape[::-1]) is not None for v in obs.views.values()):
                continue
            if _clear(obs, goal, limits, failed):
                yield dict(kind=kind, xyz=goal.tolist())
                break


def stage_options(phase, obs, anchor, trail, limits, failed, *, global_view=None, fallback_view=None):
    """anchor 只提供当前观察区域的临时方向和距离，不需要共视报告或实体标注。"""
    if phase not in ("local", "global", "orbit", "review"):
        raise ValueError(f"未知观察阶段 {phase}")

    options = []
    if phase == "orbit":
        options = _orbit(obs, anchor, limits, failed, global_view)
    elif phase != "local":
        if phase == "global" and anchor is None and fallback_view is not None:
            framing = _reframe_by_view(obs, fallback_view, limits, failed)
        else:
            framing = framing_options(obs, anchor, limits, failed, "partial", False)
            if phase == "global":
                framing = [opt for opt in framing if opt["kind"] == "reframe"]
        options.extend(_recovery(obs, trail, limits, failed))
        options.extend(framing)
    if phase != "orbit":
        options.extend(travel_options(obs, limits, failed, "explore"))

    return [dict(action="move", kind=opt["kind"], xyz=opt["xyz"]) for opt in options]
