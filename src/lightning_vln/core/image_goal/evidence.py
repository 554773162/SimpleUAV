"""按地图 ID 累积证据。空间约束由执行器核查，不能由模型传入布尔值放行。"""
from dataclasses import dataclass, field

import numpy as np

from .waypoints import coverage_span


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


def observation_need(hypothesis, geometry, *, baseline, stop_distance):
    """按尚缺证据建议观察目的，不修改证据或批准任何动作。"""
    if hypothesis.conflict:
        return None
    if not geometry["observed_now"]:
        # 不可见可能源于转向、出画、深度无效等，不能直接推断存在遮挡。
        return "verify"
    if geometry["risk"] and geometry["span_deg"] < baseline:
        return "front"
    if "appearance" in hypothesis.gaps and geometry["distance_m"] > stop_distance:
        return "scale"
    if "ownership" in hypothesis.gaps:
        return "overlap"
    if "appearance" in hypothesis.gaps:
        return "verify"
    return None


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


def audit(instance, hypothesis, obs, proposal, step, *, fresh, unstable, exhausted, baseline, limits):
    here = location(instance, obs.position)
    span = coverage_span(instance.coverage)
    arrived = bool(proposal and proposal.instance_id == instance.id and step > proposal.step
                   and np.linalg.norm(proposal.xyz - obs.position) <= limits.arrival
                   and all(v.timestamp > proposal.timestamps.get(name, -1) for name, v in obs.views.items()))
    missing_side = bool(instance.risk and span < baseline)
    reasons = []
    if not arrived:
        reasons.append("need_proposed_arrival_and_fresh_frame")
    if not fresh:
        reasons.append("instance_not_observed_now")
    if here["distance_m"] > min(5., limits.stop_distance):
        reasons.append("too_far")
    if hypothesis.gaps or hypothesis.conflict or hypothesis.status != "inspecting":
        reasons.append("identity_incomplete_or_conflicting")
    if not exhausted:
        if unstable:
            reasons.append("structure_changed")
        if missing_side:
            reasons.append("need_lateral_view")
    return dict(**here, span_deg=span, proposed_arrival=arrived, fresh=bool(fresh),
                unstable=bool(unstable), evidence=hypothesis.summary(), budget_fallback=exhausted,
                side_required=arrived and missing_side and not exhausted,
                stop_allowed=not reasons, blockers=reasons)
