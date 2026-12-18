"""在身份判读之前，独立维护现场取景证据和短期观测。"""
from collections import deque

import numpy as np

from .framing import landmark_center, landmark_point
from .scale import estimate_scale


def compare_layout(layout, obs, ref_size, ref_fov):
    """单项对应可共视。多路各见一部分，不等于任何一路真正恢复了原构图。"""
    observations = [r for r in layout["observed_element_camera_map"] if r["cameras"]]
    cameras = [set(r["cameras"]) for r in observations]
    common = set.intersection(*cameras) if cameras else set()
    view = layout["view"]
    if cameras and not any(view in group for group in cameras):
        view = observations[0]["cameras"][0]
    fragmented = len(cameras) >= 2 and not common
    aligned = (layout["relative_azimuth_and_scale"] == "aligned" and len(cameras) >= 2
               and layout["view"] in common)
    counts = {name: sum(name in group for group in cameras) for name in obs.views}
    evidence = dict(scene_shared=bool(cameras), fragmented=fragmented,
                    can_align=aligned, shared_view=view, camera_counts=counts,
                    common_cameras=sorted(common))
    # 同名匹配，不依赖数组顺序。优先选指定相机中具备可比跨度的参照。
    refs = {r["name"]: r["ref_bbox"] for r in layout["ref_elements"]}
    fallback = None
    reason = "no_measurable_landmark"
    for row in sorted(observations, key=lambda item: item["cameras"][0] != view):
        if not row["bbox"]:
            continue
        camera = row["cameras"][0]
        if camera not in obs.views:
            continue
        point = landmark_center(obs.views[camera], row["bbox"])
        why = "missing_center_depth"
        if point is not None:
            scale, why = estimate_scale(obs, point, row, refs[row["name"]], ref_size, ref_fov,
                                        layout["relative_azimuth_and_scale"], fragmented)
            if scale is not None:
                evidence["framing_landmark"] = row["name"]
                return evidence, point, scale
        if fallback is None:
            # 中心无效时仍可使用原有前景测距作定性绕行参照，不拿别处的深度估计尺度。
            fallback = landmark_point(obs, camera, row["bbox"])
            if fallback is not None:
                evidence["framing_landmark"] = row["name"]
                reason = why
    evidence["scale_fallback"] = reason
    return evidence, fallback, None


class SceneMemory:
    """缓存未标记的四路 RGB-D 和实测相机位姿，独立于共视门控。"""

    def __init__(self, window):
        self.frames = deque(maxlen=window)
        self.trail = deque(maxlen=32)
        self.distributions = deque(maxlen=4)
        self.anchor = None
        self.scan_position = None
        self.search_steps = self.stalled = self.turns = self.invalid = 0

    def remember(self, step, obs, status):
        self.frames.append((step, obs))
        if not self.trail or np.linalg.norm(obs.position - self.trail[-1]) > .05:
            self.trail.append(obs.position.copy())
        self.invalid = self.invalid + 1 if status == "invalid_decision_or_depth" else 0
        if status in ("reached", "initial", "scan_turned"):
            self.stalled = self.turns = 0
        else:
            self.stalled += 1

    def photos(self, best):
        """只回传真实图像。当前四路与原图另行输入，合计最多 13 张。"""
        result = [("历史共视实拍，仅供取景比较", best.rgb)] if best is not None else []
        prior = list(self.frames)[:-1]
        if prior:
            index, obs = prior[-1]
            result.extend((f"历史实拍 第{index}轮 {name}", v.rgb)
                          for name, v in obs.views.items() if v is not best)
        if len(prior) > 1:
            index, obs = prior[0]
            for name, view in obs.views.items():
                if view is not best and len(result) < 8:
                    result.append((f"较早实拍 第{index}轮 {name}", view.rgb))
        return result

    def recovery_trigger(self, visible, shared, search_budget):
        if self.stalled >= 2:
            return "no_progress"
        if len(visible) < 2:
            return "few_marks"
        if not shared and self.search_steps >= search_budget:
            return "search_budget"
        return None
