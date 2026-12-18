"""由实际相机与深度产生可执行运动。模型通过本轮的 W 编号选择，不提供隐含排序。"""

import numpy as np

from lightning_vln.core.agent import movement_goal
from lightning_vln.core.geometry import horizontal_goal, segment_clear
from lightning_vln.core.motion_options import repeated_direction


def _clear(obs, point, limits, failed):
    return (np.linalg.norm(point - obs.position) > limits.arrival
            and not repeated_direction(obs.position, point, failed)
            and segment_clear(obs, point, limits.radius, limits.clearance)[0])


def travel_options(obs, limits, failed, action):
    """只在当前有观测的射线上保留一个可行位置。"""
    options = []
    for name, view in obs.views.items():
        for u in ((500,) if name == "down" else (200, 500, 800)):
            if name == "down":
                direction = np.array([0., 0., 1.])
            else:
                try:
                    direction = horizontal_goal(view, (u-10, 450, u+10, 550), obs.position, 1.) - obs.position
                except ValueError:
                    continue
            for scale in (1., .5, .25):
                goal = obs.position + scale * limits.max_step_len * direction
                if _clear(obs, goal, limits, failed):
                    item = dict(action=action, xyz=goal.tolist())
                    if action == "explore":
                        sector = {"front": "前方", "left": "左侧", "right": "右侧", "down": "下方"}[name]
                        reach = "沿开阔方向扩大搜索范围" if scale == 1. else "短移到可见通道内再观察"
                        item.update(kind="explore", effect=f"向{sector}{reach}")
                    options.append(item)
                    break
    return options


def approach_options(obs, point, limits, failed):
    """先尝试 SimpleUAV 的三维进近，受阻再试等高进近。"""
    for mode in ("approach", "horizontal_approach"):
        end = movement_goal(obs.position, point, mode, limits)
        for goal in (end, (end + obs.position) / 2):
            if _clear(obs, goal, limits, failed):
                return [dict(action="approach", xyz=goal.tolist())]
    return []
