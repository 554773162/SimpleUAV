"""SOPAN 附录 9.1 的飞行原语，使用 SimpleUAV 的 NED 和实际控制器。

论文限定动作、幅度、计步和物理反馈，没有给出折线路径转原语的算法。
此处选经检查可直达的最远路径节点，再对准最近的前/左/右轴。
半格到点容差、AirSim 的 5° 转向容差、SimpleUAV 的控制周期是复现约定。
"""
from __future__ import annotations

import math
import time
from numbers import Real

import numpy as np

from lightning_vln.core.agent import Limits, hold_after_motion
from lightning_vln.core.geometry import rotation, segment_clear, vector
from lightning_vln.core.sopan.grid import CELL, HORIZONTAL
from lightning_vln.core.sopan.types import Goal, Primitive
from lightning_vln.core.types import Observation


_AXES = {"forward": 0, "left": -90, "right": 90}
_VERTICAL = {"up": -1, "down": 1}
_TURNS = {"turn_left": -1, "turn_right": 1}
_BOUNDS = {**dict.fromkeys(_AXES, 10), **dict.fromkeys(_VERTICAL, 3),
           **dict.fromkeys(_TURNS, 90), "stop": 0}
_POSITION = CELL / 2
_YAW = 5.0


def _heading(obs):
    front = rotation(obs.views["front"].quaternion)[:, 0]
    if np.linalg.norm(front[:2]) < .1:
        raise ValueError("无法由前视相机确定水平航向")
    return math.degrees(math.atan2(front[1], front[0]))


def _difference(want, have):
    return (want - have + 180) % 360 - 180


def _horizontal(degrees):
    a = math.radians(degrees)
    return np.array([math.cos(a), math.sin(a), 0.])


def _turn(delta):
    return Primitive("turn_left" if delta < 0 else "turn_right", min(90., abs(delta)))


def arrived(obs: Observation, goal: Goal) -> bool:
    """检查实际位置和机头朝向，不能用控制器返回成功代替实测到达。"""
    return (bool(goal.path) and math.dist(obs.position, goal.path[-1]) <= _POSITION
            and abs(_difference(goal.yaw, _heading(obs))) <= _YAW)


def primitive(obs: Observation, goal: Goal, grid) -> Primitive | None:
    """每次最多返回一个动作。无安全动作与已经到位均返回 None，不代发 Stop。"""
    if not goal.path or not math.isfinite(goal.yaw):
        return None
    if math.dist(obs.position, goal.path[-1]) > _POSITION:
        return follow(obs, goal.path, grid)
    delta = _difference(goal.yaw, _heading(obs))
    if abs(delta) > _YAW and grid.clear(obs.position, obs.position):
        return _turn(delta)
    return None


def follow(obs: Observation, path, grid) -> Primitive | None:
    """从已检查的路线取得单步动作。不为无语义的前沿路线附加终点转向。"""
    start = vector(obs.position, 3)
    yaw = _heading(obs)
    if not path or math.dist(start, path[-1]) <= _POSITION or not grid.clear(start, start):
        return None

    # 保留同一任务的旧路线时，跳过已走过的节点，避免倒退到起点。
    nearest = min(range(len(path)), key=lambda i: math.dist(start, path[i]))
    for target in reversed(path[nearest:]):
        diff = vector(target, 3) - start
        distance = float(np.linalg.norm(diff))
        if distance <= _POSITION:
            continue
        horizontal = float(np.linalg.norm(diff[:2]))
        if horizontal <= _POSITION and abs(diff[2]) > 1e-6:
            dz = float(np.clip(diff[2], -3, 3))
            if grid.clear(start, start + [0., 0., dz]):
                return Primitive("up" if dz < 0 else "down", abs(dz))
            continue
        bearing = math.degrees(math.atan2(diff[1], diff[0]))
        step = min(horizontal, 10.)
        # 检查整段捷径。不可穿越路线拐角处的未观测格或已知障碍。
        if not grid.clear(start, start + [diff[0], diff[1], 0.]):
            continue
        action = min(_AXES, key=lambda key: abs(_difference(bearing, yaw + _AXES[key])))
        error = _difference(bearing, yaw + _AXES[action])
        if abs(error) > _YAW:
            return _turn(error)
        # 实际平移严格沿机体轴，转向容差导致的偏差也要单独检查。
        if grid.clear(start, start + _horizontal(yaw + _AXES[action]) * step):
            return Primitive(action, step)
    return None


def _validate(command):
    value = command.value
    if (command.action not in _BOUNDS or isinstance(value, bool)
            or not isinstance(value, Real) or not math.isfinite(value)
            or not (0 <= value <= _BOUNDS[command.action])
            or (command.action != "stop" and value == 0)):
        raise ValueError("无效的 SOPAN 飞行原语或幅度")


def _translate(world, command, grid, trace):
    """只下发一个方向的速度。每个周期均核查实拍深度和地图扫掠体。"""
    limits = Limits()
    began = time.monotonic()
    axis = None
    commands = 0
    # 既限定挂钟时间，也限定已请求的控制时间。
    while (time.monotonic() - began < limits.motion_timeout
           and commands * limits.control_dt < limits.motion_timeout):
        if world.collided():
            return "collision", commands
        live = world.observe(with_rgb=False)
        pos = vector(live.position, 3)
        trace.append(pos.tolist())
        if world.collided():
            return "collision", commands
        if axis is None:
            start = pos.copy()
            if command.action in _VERTICAL:
                axis = np.array([0., 0., _VERTICAL[command.action]])
            else:
                axis = _horizontal(_heading(live) + _AXES[command.action])
            if not grid.clear(start, start + axis * command.value):
                return "grid_blocked", commands
        remaining = command.value - float(np.dot(pos - start, axis))
        if remaining <= min(.1, command.value / 2):
            return "reached", commands
        seconds = min(limits.control_dt, remaining / limits.speed)
        end = pos + axis * (limits.speed * seconds)
        if not grid.clear(pos, end):
            return "grid_blocked", commands
        # 无上视相机。只有全段和下一控制短段均已有自由空间测量时，
        # 才允许上升豁免朝上投影覆盖，仍保留四路实时近障检查。
        clear, reason = segment_clear(live, end, .8, HORIZONTAL - .8,
                                      blind_up=command.action == "up")
        if not clear:
            return reason, commands
        world.advance(axis * limits.speed, seconds)
        commands += 1
        trace.append(vector(world.position(), 3).tolist())
    return "motion_timeout", commands


def execute(world, obs: Observation, command: Primitive, grid) -> dict:
    """执行一个计步原语，包括失败时的制动和部分位移轨迹。"""
    _validate(command)
    trace = [vector(obs.position, 3).tolist()]
    commands = 0
    try:
        if world.collided():
            reason = "collision"
        elif command.action == "stop":
            reason = "stop"
        elif command.action in _TURNS:
            before = world.observe(with_rgb=False)
            trace.append(vector(before.position, 3).tolist())
            requested = _heading(before) + _TURNS[command.action] * command.value
            if world.collided() or not grid.clear(before.position, before.position):
                reason = "grid_blocked"
            else:
                commands = 1
                turned = world.face(before.position + 10 * _horizontal(requested))
                reason = "reached" if turned else "yaw_not_reached"
        else:
            reason, commands = _translate(world, command, grid, trace)
    finally:
        hold_after_motion(world)
    if command.action in _TURNS and reason == "reached" and not world.collided():
        end = world.observe(with_rgb=False)
        trace.append(vector(end.position, 3).tolist())
        if abs(_difference(requested, _heading(end))) > _YAW:
            reason = "yaw_not_reached"
    trace.append(vector(world.position(), 3).tolist())
    if world.collided():
        reason = "collision"
    status = {"collision": "collision", "stop": "stop", "reached": "executed"}.get(reason, "blocked")
    return {"status": status, "reason": reason, "position_ned_m": trace[-1],
            "travel_m": sum(map(math.dist, trace, trace[1:])), "trajectory": trace,
            "control_commands": commands}
