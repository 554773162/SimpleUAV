"""按地图 ID 累积证据。空间约束由执行器核查，不能由模型传入布尔值放行。"""
from dataclasses import dataclass, field, replace

import numpy as np

from lightning_vln.core.evidence import can_stop
from lightning_vln.core.geometry import ground_bbox
from lightning_vln.core.types import VIEWS


@dataclass
class Hypothesis:
    appearance: str = "unknown"
    ownership: str = "unknown"
    conflict: str = ""
    status: str = "inspecting"
    history: list = field(default_factory=list)
    crops: list = field(default_factory=list)

    @property
    def gaps(self):
        return [k for k in ("appearance", "ownership") if getattr(self, k) == "unknown"]

    def record(self, response, step, crop):
        if self.conflict:
            raise ValueError("已拒绝的实体不能沿用旧证据重新绑定")
        # 遮挡或缺失不抹去同一实体已有的外观证据。原图归属每次重判。
        if response["appearance"] != "unknown":
            self.appearance = response["appearance"]
        self.ownership = response["ownership"]
        self.conflict = response["conflict"].strip()
        self.status = {"bind": "inspecting", "reject": "rejected", "defer": "deferred"}[response["action"]]
        self.history = (self.history + [dict(step=step, **response)])[-4:]
        if crop:
            self.crops = (self.crops + [crop])[-2:]

    def summary(self, history_size=2):
        return dict(status=self.status, appearance=self.appearance, ownership=self.ownership,
                    conflict=self.conflict, gaps=self.gaps, recent=self.history[-history_size:])


@dataclass
class Proposal:
    instance_id: int
    xyz: np.ndarray
    timestamps: dict
    step: int


def location(instance, position):
    delta = instance.center - position
    return dict(id=instance.id, center=instance.center.tolist(), extent=instance.extent.tolist(),
                relative_ned_m=delta.tolist(), distance_m=float(np.linalg.norm(delta)),
                coverage_deg=instance.coverage, risk=bool(instance.risk))


def current_surface(scene, key, obs):
    """从本帧已关联的掩码取实测框，沿用 SimpleUAV 的前景深度采样。"""
    if not scene.observed_now(key):
        return None
    for name, bbox in scene.current_boxes.get(key, {}).items():
        view = obs.views[name]
        # 框内可能有其他更近的物体，避免把遮挡物的距离用于停止。
        depth = np.where(scene.current_labels[name] == key, view.depth, np.nan)
        try:
            return ground_bbox(replace(view, depth=depth), bbox)
        except ValueError:
            continue
    return None


def audit(instance, hypothesis, obs, proposal, step, *, surface, limits):
    """原方法接受一次 stop 即登记当前位置。相同实例在新观测中再次申请才可终止。"""
    confirmed = (hypothesis.status == "inspecting" and not hypothesis.gaps and not hypothesis.conflict)
    distance = None if surface is None else float(np.linalg.norm(surface - obs.position))
    candidate = dict(groundable=surface is not None, grounded_distance_m=distance,
                     match="confirmed" if confirmed else "uncertain")
    eligible = can_stop(candidate, min(5., limits.stop_distance))
    reasons = []
    if not eligible:
        if not confirmed:
            reasons.append("identity_incomplete_or_conflicting")
        if surface is None:
            reasons.append("no_current_surface")
        elif distance > min(5., limits.stop_distance):
            reasons.append("too_far")
    pending = proposal is not None and proposal.instance_id == instance.id
    if pending:
        if step <= proposal.step or not all(
                k in obs.views and k in proposal.timestamps and obs.views[k].timestamp > proposal.timestamps[k]
                for k in VIEWS):
            reasons.append("need_fresh_frame")
        if np.linalg.norm(proposal.xyz - obs.position) > limits.arrival:
            reasons.append("moved_since_request")
    return dict(id=instance.id, stage="confirm" if pending else "propose",
                grounded_distance_m=distance, evidence=hypothesis.summary(),
                stop_allowed=eligible and not reasons, blockers=reasons)
