"""执行经校验的世界航点。沿用短段飞行控制，建图不占用深度避障线程。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math

import numpy as np

from lightning_vln.core.agent import hold_after_motion, move_straight, write_jsonl
from lightning_vln.core.geometry import segment_clear, vector


@dataclass
class Action:
    action: str
    reason: str
    xyz: list | None = None
    yaw_deg: float | None = None
    target_id: int | None = None
    waypoint_id: str | None = None


def flight(world, obs, decision, limits, motion, trajectory, update):
    goal = vector(decision.xyz, 3)
    distance = np.linalg.norm(goal-obs.position)
    if distance > limits.max_step_len + 1e-6:
        raise ValueError("航点超过单段上限")
    if not math.isfinite(decision.yaw_deg) or abs(decision.yaw_deg) > 180:
        raise ValueError("无效偏航角")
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
    if result["status"] == "reached" and not world.collided():
        start = world.position()
        yaw = math.radians(decision.yaw_deg)
        try:
            if not world.face(start + 10*np.array([math.cos(yaw), math.sin(yaw), 0.])):
                result["status"] = "yaw_not_reached"
        finally:
            hold_after_motion(world)
        position = world.position()
        write_jsonl(trajectory, dict(event="observation_yaw", position_ned_m=position.tolist()))
        result["travel_m"] += float(np.linalg.norm(position-start))
        result["position_ned_m"] = position.tolist()
        if np.linalg.norm(position-goal) > limits.arrival:
            result["status"] = "position_not_reached"
    if world.collided():
        result["status"] = "collision"
    return result
