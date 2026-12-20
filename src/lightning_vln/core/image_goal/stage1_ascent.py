"""在画 Mark 前按实际控制步长复查斜升方向。执行时仍逐帧检查。"""
import numpy as np

from lightning_vln.core.geometry import segment_clear, vector

from .candidates import _clear


def prepare_ascents(obs, options, limits, failed, *, interrupted=False):
    """上轮爬升被保护中断时先试缓坡。两种斜率都必须通过相同的深度保护。"""
    ready = []
    for option in options:
        if option["kind"] not in ("ascent", "reframe") or option["xyz"][2] >= obs.position[2]:
            ready.append(option)
            continue

        goal = vector(option["xyz"], 3)
        delta = goal - obs.position
        length = np.linalg.norm(delta)
        if length > limits.max_step_len + 1e-6 or np.linalg.norm(delta[:2]) < 1e-6:
            continue
        # 前瞻截面随航段长度变化。完整航段通过，首个短控制步仍可能超出视场。
        step = min(limits.speed * limits.control_dt, length)
        for slope in ((.5, 1.) if interrupted else (1., .5)):
            direction = delta * [1., 1., slope]
            direction /= np.linalg.norm(direction)
            point = goal if slope == 1. else obs.position + length * direction
            if not _clear(obs, point, limits, failed):
                continue
            first = obs.position + step * direction
            if segment_clear(obs, first, limits.radius, limits.clearance)[0]:
                ready.append(option if slope == 1. else dict(option, xyz=point.tolist(), reduced_slope=True))
                break
    return ready
