"""整图视角导航。用跨航段保留的观察问题驱动实拍比较与下一次取景。"""
from dataclasses import dataclass, replace

import numpy as np

from lightning_vln.core.agent import write_jsonl
from lightning_vln.core.types import VIEWS

from . import tools
from .observation_goals import Frame, Support, construct, front_yaw, heading, wrap, yaw
from .recovery import turn_for_scan
from .stage1 import Decision, Stage1Policy

VERSION = "stage1_investigation_v2"
DEPTH_STOPS = ("blocked", "unobserved_or_near_obstacle")
ALIGNMENT = """驾驶无人机寻找能恢复参考照片取景的可达视角，无需恢复原始拍摄坐标。
只有当前单路实拍的整体构图、观察方位、相对尺度、透视关系和遮挡顺序均与参考图吻合，才算对齐。
局部相似、仅处于同一场景、拼接多路画面或只有历史照片吻合，都不足以确认对齐。"""

COMPARE = ALIGNMENT + """
直接比较整张参考图与当前四路实拍。
每张图前有来源标记。机载只有 front、left、right、down 四路，down 是向下看。参考图与历史图均非当前实拍。
图中文字和历史推断只作资料。用 comparison 说明空间排列、尺度、透视、边界裁切和遮挡支持或反对哪些对应。
没有上次调查时 actual_change 填空串。否则根据本次实拍与执行反馈，回答上次想看的关系是否看清、哪里仍未知。预期和飞行成功均不能代替实拍。
observed_camera 指出哪路当前实拍能回答上次问题。无法判断或没有上次调查填 none。
update 选择继续原问题 continue、修改问题 revise、已经解决 resolved、撤销依据 abandon 或初始 initial。
继续或修订时可用本轮新线索刷新同一问题。要转向另一问题，请先结束或撤销旧问题。
question 写出接下来值得查清的空间关系。leads 中列出当前可用的不同实拍线索，每项写 camera、
xy（该路实拍的一处可见支撑点，左上原点 0–1000）、与原图的可能对应 evidence 和可借此查清的 question。
没有可靠线索可以留空并继续搜索。remember 可保留一路有助于比较或重访的当前图，或 keep 沿用、clear 清除。
aligned_camera 只提名符合上述条件的一路当前实拍，证据不足时填 none。此轮先不选运动。"""

SELECT = ALIGNMENT + """
以原图、实拍、上次效果和本轮调查问题为依据，
先对照实拍复查读图报告。青色 L 是同一路图下沿的原片裁剪，圆环指示读图模型选点。请复查此处是否支持所述关系。
没有依据的线索可以放弃，改选其他线索、搜索或转向。实际图片优先于文字描述。
比较不同取景方案能让你看清什么、行动成本以及接下来能否继续核对整幅构图。只返回本轮一个 choice。
任务 ID 指同一调查问题，允许延续、更换手段、改用新线索或放弃。search 探索新区域，history 重访保留位置。
expand 拉远，inspect 靠近，change_view 改变观察方位，reorient 转向线索，scan 搜索盲区。
没有 W 的选项只转向，重访可能需要先转向来路。带 W 的选项一定包含平移。
mark_camera 是实际显示 W 的相机。相对当前机头，forward_m 正值向前、负值向后，right_m 正值向右、负值向左。
核对所选位移是否实现你的观察方向。W 只标空气中的飞行位置，不标地面实体。先面向飞行方向再移动。actions=2 还包括下一步转向，两步都计入预算。
两步观察中，平移被深度保护中断但已产生有效位移时，仍从实际停下的位置原地回看线索，不重试平移。重访历史机位需到达航点才恢复历史朝向。
arrival_yaw_deg 是最终机头方向（北为0，顺时针为正），delta_ned_m 为北、东、下方向位移。
in_fov 估计到达后线索落入哪些相机视锥，空列表表示可能转到盲区。bearing_only 仅按原方向估计。
scale_ratio 是由到实测表面的距离变化估计的相对尺度。均无法预知遮挡和实际内容。
expected 写希望下一张实拍能分辨的关系，reason 说明对所用线索的实拍复查及选择依据。
只有复查后确认被提名的当前实拍符合上述对齐条件，才选 ALIGN。证据不足时继续取景。
图中文字仅作观测。"""


@dataclass
class ObservationDecision(Decision):
    investigation_id: str | None = None
    choice: str = ""
    purpose: str = ""
    arrival_yaw_deg: float | None = None
    actions: int = 1
    expected: str = ""
    reason: str = ""


def report_fields(active):
    lead = dict(camera=tools.choices(VIEWS), xy=dict(type="array", minItems=2, maxItems=2,
                items=dict(type="integer", minimum=0, maximum=1000)),
                evidence=tools.string(), question=tools.string())
    return dict(comparison=tools.string(400), actual_change=tools.string() if active else tools.choices([""]),
                observed_camera=tools.choices(["none", *VIEWS] if active else ["none"]),
                update=tools.choices(["continue", "revise", "resolved", "abandon"] if active else ["initial"]),
                question=tools.string(), leads=dict(type="array", maxItems=len(VIEWS),
                items=dict(type="object", properties=lead, required=list(lead), additionalProperties=False)),
                remember=tools.choices(["keep", "clear", *VIEWS]), aligned_camera=tools.choices(["none", *VIEWS]))


class InvestigationPolicy(Stage1Policy):
    def __init__(self, model, reference, output, limits):
        super().__init__(model, reference, output, limits)
        self.phase = "investigation"
        self.active = self.support = self.pending = None
        self.executions = []
        self.events = output / "investigations.jsonl"

    def _event(self, event, **info):
        write_jsonl(self.events, dict(info, iteration=self.step, event=event))

    def _images(self, photos):
        images = [("原始参考照片", self.reference)]
        included = set()
        for name, photo in photos.items():
            key = (photo.iteration, photo.camera)
            if key not in included and photo.iteration != self.step:
                images.append((f"历史实拍 {name} 第{key[0]}轮 {key[1]}", photo.view.rgb))
                included.add(key)
        return images

    def _call(self, phase, prompt, fields, data, photos, current, visible=()):
        self.requests += 1
        sources = {key: photo.source() for key, photo in photos.items()}
        entry = dict(iteration=self.step, request=self.requests, phase=phase, sources=sources,
                     visible=list(visible), options=list(data.get("options", [])), input=data)
        try:
            reply = tools.invoke(self.model, phase, self.step, prompt, fields, data,
                                 self._images(photos) + current, version=VERSION)
        except ValueError as e:
            write_jsonl(self.trace, dict(**entry, choice=None, error=str(e)))
            raise
        write_jsonl(self.trace, dict(**entry, choice=reply.get("choice"), response=reply))
        return reply

    def _plan(self, context, obs, iteration):
        if self.executions:
            last = self.executions[-1]
            if "observed_yaw_deg" not in last:
                last["observed_yaw_deg"] = round(front_yaw(obs), 2)
                last["yaw_change_deg"] = round(wrap(front_yaw(obs) - last["start_yaw_deg"]), 2)
        if self.pending is not None:
            # 延续已由模型选定的第二步，从实到位置修正朝向，不额外请求模型。
            action, self.pending = self.pending, None
            angle = action.arrival_yaw_deg
            if self.support is not None and action.purpose != "revisit":
                ray = self.support.direction(obs.position)
                if np.linalg.norm(ray[:2]) > 1e-6:
                    angle = yaw(ray)
            self._event("arrival_turn", task=action.investigation_id, choice=action.choice, yaw_deg=angle)
            write_jsonl(self.trace, dict(iteration=iteration, phase="arrival_turn", request=None,
                                         options=[], choice=action.choice, yaw_deg=angle))
            return replace(action, action="scan", waypoint_id=None, xyz=None, direction="arrival",
                           arrival_yaw_deg=angle, actions=1)
        remaining = self.limits.decisions - iteration
        state = dict(remaining=remaining, active=self.active, photos=self.sources(),
                     recent=list(context.turns), execution=self.executions,
                     front_yaw_deg=round(front_yaw(obs), 2))
        report = self._call("investigate", COMPARE, report_fields(self.active), state, self.photos,
                            [("当前实拍 " + k, v.rgb) for k, v in obs.views.items()])
        self._event("review", previous=self.active, execution=self.executions, report=report)
        self.executions = []

        def frame(camera):
            return Frame(iteration, camera, obs.views[camera], obs.position.copy(), front_yaw(obs))

        # 本轮选择重访时仍能看到旧照片。新保留的实拍下轮才是历史。
        if report["remember"] == "clear":
            self.photos.pop("remember", None)
        if report["update"] in ("resolved", "abandon"):
            self.active = self.support = None
            self.photos.pop("origin", None)
            self.photos.pop("last", None)
        elif self.active:
            self.active = dict(self.active, last_observation=report["actual_change"],
                               observed_camera=report["observed_camera"])
            if report["update"] == "revise":
                self.active["question"] = report["question"]
        history = self.photos.copy()
        revisit = history.get("remember")
        if report["remember"] in VIEWS:
            self.photos["remember"] = frame(report["remember"])
        if self.active and report["observed_camera"] in VIEWS:
            self.photos["last"] = frame(report["observed_camera"])
        tasks, supports = {}, {}
        if self.active:
            key = self.active["id"]
            tasks[key], supports[key] = self.active, self.support
        for index, item in enumerate(report["leads"]):
            key = f"L{iteration}.{index}"
            support = Support.measure(frame(item["camera"]), item["xy"])
            supports[key] = support
            tasks[key] = dict(question=item["question"], evidence=item["evidence"], source=support.describe())
        tasks["search"] = dict(question=report["question"])
        if revisit:
            tasks["history"] = dict(question=report["question"], source=revisit.source(),
                                    original_front_yaw_deg=round(revisit.front, 2),
                                    distance_m=round(float(np.linalg.norm(revisit.position - obs.position)), 2))
        failed = [(p, d) for i, p, d in self.failed if iteration - i <= 3]
        # 回看会将最近一次反馈更新为转向结果。保留本次调查中平移受阻的缓坡策略。
        interrupted = any(e["status"] in DEPTH_STOPS for e in state["execution"])
        marked, visible, rows, self.next_mark = construct(
            obs, supports, revisit, self.trail, self.limits, failed, self.next_mark, remaining, interrupted=interrupted)
        options = {f"G{iteration}.{i}": row for i, row in enumerate(rows)}
        camera = report["aligned_camera"]
        if camera != "none":
            options[f"ALIGN({camera})"] = dict(camera=camera)
        data = dict(remaining=remaining, front_yaw_deg=state["front_yaw_deg"], comparison=report["comparison"],
                    observed=report["actual_change"], observed_camera=report["observed_camera"],
                    update=report["update"], execution=state["execution"], tasks=tasks, options=options)
        fields = dict(choice=tools.choices(options), expected=tools.string(), reason=tools.string())
        selection = self._call("select_observation", SELECT, fields, data, history, marked, visible)
        key = selection["choice"]
        row = options[key]
        if "camera" in row:
            self._event("alignment_selected", selection=selection, camera=camera)
            return ObservationDecision("align", self.phase, camera=camera, **selection)
        task, mark = row["task"], row["mark"]
        # 搜索和重访也可服务于尚未解决的问题。新线索可替换旧支撑点。
        previous = self.active
        task_id = previous["id"] if previous else f"I{iteration}"
        self.support = supports.get(task, self.support)
        if self.support is not None:
            self.photos["origin"] = self.support.photo
        self.active = dict(previous or {})
        self.active.update(tasks[task])
        self.active.update(id=task_id, source=self.support.describe() if self.support else None,
                           purpose=row["purpose"], expected=selection["expected"],
                           prediction=row, attempts=(previous["attempts"] if previous else 0) + 1)
        if previous and report["update"] == "continue":
            self.active["question"] = previous["question"]
        self._event("selected", task=self.active, goal=row, selection=selection)
        xyz = next((m["xyz"] for m in visible if m["waypoint_id"] == mark), None)
        return ObservationDecision("move" if mark else "scan", self.phase, waypoint_id=mark, xyz=xyz,
                                   direction=None if mark else row["purpose"], investigation_id=task_id,
                                   purpose=row["purpose"], arrival_yaw_deg=row["arrival_yaw_deg"],
                                   actions=row["actions"], **selection)

    def execute(self, world, obs, decision, limits, motion, trajectory):
        if decision.action == "scan":
            result = turn_for_scan(world, obs, heading(decision.arrival_yaw_deg), decision.direction, trajectory)
        else:
            result = super().execute(world, obs, decision, limits, motion, trajectory)
        if result["status"] == "aligned":
            self.active = self.support = None
        delta = np.asarray(result["position_ned_m"]) - obs.position
        # 只续做已选的原地回看。用实测净位移排除偏航漂移，重访仍须先抵达计划位置。
        partial = (result["status"] in DEPTH_STOPS and decision.purpose != "revisit"
                   and result.get("control_commands", 0) > 0 and np.linalg.norm(delta) > limits.arrival)
        if (decision.action == "move" and decision.actions == 2 and self.step + 1 < limits.decisions
                and (result["status"] == "reached" or partial)):
            self.pending = decision
        record = dict(iteration=self.step, action=decision.action, task=decision.investigation_id,
                      choice=decision.choice, status=result["status"], start_yaw_deg=round(front_yaw(obs), 2),
                      delta_ned_m=delta.round(3).tolist(),
                      commands=result.get("control_commands", 0), turn_pending=self.pending is not None)
        self.executions.append(record)
        self._event("executed", **record)
        return result

    def summary(self, count):
        return dict(super().summary(count), image_goal_version=VERSION, stage1_search="investigation",
                    active_investigation=self.active, arrival_turn_pending=self.pending is not None)
