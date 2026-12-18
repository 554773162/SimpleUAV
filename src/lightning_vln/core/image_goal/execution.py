"""执行经校验的世界航点。沿用短段飞行控制，建图不占用深度避障线程。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from lightning_vln.core.agent import move_straight
from lightning_vln.core.geometry import segment_clear, vector


@dataclass
class Action:
    action: str
    reason: str
    xyz: list | None = None
    target_id: int | None = None
    waypoint_id: str | None = None


def flight(world, obs, decision, limits, motion, trajectory, update):
    goal = vector(decision.xyz, 3)
    distance = np.linalg.norm(goal-obs.position)
    if distance > limits.max_step_len + 1e-6:
        raise ValueError("航点超过单段上限")
    if distance <= limits.arrival:
        result = dict(status="reached", position_ned_m=obs.position.tolist(),
                      travel_m=0., goal_ned_m=goal.tolist())
    else:
        clear, reason = segment_clear(obs, goal, limits.radius, limits.clearance)
        if not clear:
            return dict(status=reason, position_ned_m=obs.position.tolist(),
                        travel_m=0., goal_ned_m=goal.tolist())
        # 单线程保持相机帧处理顺序。航段结束后制动，再等待剩余建图任务。
        with ThreadPoolExecutor(max_workers=1) as worker:
            pending = []

            def submit(frame):
                pending.append(worker.submit(update, frame))

            result = move_straight(world, goal, limits, motion, trajectory,
                                   on_observation=submit if update is not None else None)
        for future in pending:
            future.result()
        result["mapped_control_frames"] = len(pending)
    if world.collided():
        result["status"] = "collision"
    return result
