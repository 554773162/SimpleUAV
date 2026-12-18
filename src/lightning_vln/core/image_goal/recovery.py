"""整图导航的原地取景与受阻脱困。"""
import numpy as np

from lightning_vln.core.agent import hold_after_motion, write_jsonl
from lightning_vln.core.geometry import rays, rotation, segment_clear, vector

from .marks import _pixel


def recovery_options(obs, trail, limits, action):
    """来路也要重新通过本帧深度检查。每条可见射线只发布一个航点。"""
    options, seen = [], set()

    def offer(delta, kind, effect):
        distance = np.linalg.norm(delta)
        if distance <= limits.arrival:
            return False
        direction = delta / distance
        ray = tuple(direction.round(10))
        if ray in seen:
            return False
        for scale in (1., .5, .25):
            length = min(distance, limits.max_step_len) * scale
            if length <= limits.arrival:
                break
            goal = obs.position + direction * length
            if not any(_pixel(v, goal, v.depth.shape[::-1]) is not None for v in obs.views.values()):
                continue
            if segment_clear(obs, goal, limits.radius, limits.clearance)[0]:
                options.append(dict(action=action, xyz=goal.tolist(), kind=kind, effect=effect))
                seen.add(ray)
                return True
        return False

    for position in reversed(trail):
        if offer(vector(position, 3) - obs.position, "backtrack", "朝最近可通行的来路回退，恢复先前取景"):
            break

    # 没有朝上的相机。只选相机上半幅能覆盖并且确实增加高度的斜向射线。
    for name, view in obs.views.items():
        if name == "down":
            continue
        h, w = view.depth.shape
        matrix = rotation(view.quaternion)
        for col in (w // 2, 3 * w // 10, 7 * w // 10):
            direction = matrix @ rays(view)[h // 3, col]
            if direction[2] < 0:
                offer(direction * limits.max_step_len, "ascent", "沿当前可见通道斜向升高，扩大取景")
    return options


def _in_view(view, delta):
    """按相机实际姿态和宽高比判断方向是否在视锥内，深度缺失不等于背向。"""
    x, y, z = rotation(view.quaternion).T @ delta
    height, width = view.depth.shape
    extent = x * np.tan(np.deg2rad(view.fov / 2))
    return x > 0 and abs(y) <= extent and abs(z) <= extent * height / width


def _turn_direction(obs, trail):
    front = rotation(obs.views["front"].quaternion)
    forward = front[:, 0].copy()
    forward[2] = 0.
    if np.linalg.norm(forward) < 1e-6:
        forward = np.array([front[1, 1], -front[0, 1], 0.])
    forward /= np.linalg.norm(forward)
    for position in reversed(trail):
        delta = vector(position, 3) - obs.position
        delta[2] = 0.
        if np.linalg.norm(delta) <= .05:
            continue
        # 只在来路位于后方或超出水平视场时朝它转身。前方已受阻时要查看盲区。
        if delta @ forward < 0 or not any(_in_view(v, delta) for v in obs.views.values()):
            return delta / np.linalg.norm(delta), "trail"
        break
    return -forward, "rear"


def scan_heading(obs, layout) -> tuple[np.ndarray, str]:
    """用框的水平角范围尝试同框，否则查看机后。是否真正同框由下轮实拍判断。"""
    rear = _turn_direction(obs, [])
    rows = [row for row in layout["observed_element_camera_map"] if row["cameras"]]
    if len({row["name"] for row in rows}) < 2:
        return rear
    bearings = []
    for row in rows:
        name = row["cameras"][0]
        if not row["bbox"] or name == "down" or name not in obs.views:
            return rear
        view = obs.views[name]
        h, w = view.depth.shape
        x0, y0, x1, y1 = row["bbox"]
        scale = np.tan(np.deg2rad(view.fov / 2))
        matrix = rotation(view.quaternion)
        for x in (x0, x1):
            for y in (y0, y1):
                north, east, _ = matrix @ [1., (x / 500 - 1) * scale, (y / 500 - 1) * scale * h / w]
                if np.hypot(north, east) < 1e-6:
                    return rear
                bearings.append(np.arctan2(east, north))

    # 去掉圆周上最大的空隙，剩余的最短覆盖弧允许跨越 ±180°。
    angles = np.sort(bearings)
    gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
    gap = int(np.argmax(gaps))
    span = 2 * np.pi - gaps[gap]
    if span > np.deg2rad(obs.views["front"].fov):
        return rear
    center = angles[gap] - span / 2
    heading = np.array([np.cos(center), np.sin(center), 0.])
    # 沿用 AirSimWorld.face 的 5° 转向精度，不重复申请已满足的朝向。
    if heading @ (-rear[0]) >= np.cos(np.deg2rad(5.)):
        return rear
    return heading, "joint_frame"


def _turn(world, direction, toward, trajectory, success):
    start = world.position().copy()
    try:
        if world.collided():
            status = "collision"
        else:
            status = success if world.face(start + direction) else "yaw_not_reached"
        after_yaw = world.position().copy()
        if trajectory is not None:
            write_jsonl(trajectory, dict(event="after_yaw", position_ned_m=after_yaw.tolist()))
    finally:
        hold_after_motion(world)
    if world.collided():
        status = "collision"
    end = world.position()
    if trajectory is not None:
        write_jsonl(trajectory, dict(event="after_braking", position_ned_m=end.tolist()))
    drift = np.linalg.norm(after_yaw - start) + np.linalg.norm(end - after_yaw)
    return dict(status=status, position_ned_m=end.tolist(), travel_m=float(drift), turn_toward=toward)


def turn_for_scan(world, obs, heading, purpose, trajectory):
    """主动扫描只调整水平朝向，下一轮重新获取四路观测。"""
    return _turn(world, heading, purpose, trajectory, "scan_turned")


def turn_for_visibility(world, obs, trail, trajectory):
    """无可见平移航点时只原地转向并制动，下一轮重取四路观测。"""
    direction, toward = _turn_direction(obs, trail)
    return _turn(world, direction, toward, trajectory, "recovery_turned")
