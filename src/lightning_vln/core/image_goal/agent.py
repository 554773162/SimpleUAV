"""双门控 Image-Goal 策略，使用 SimpleUAV 的回合循环、模拟器及运动保护。"""
from collections import deque
from dataclasses import asdict
from io import BytesIO
import json

import numpy as np
from PIL import Image

from lightning_vln.core.agent import NavigationHooks, run_agent, write_jsonl
from lightning_vln.core.motion_options import repeated_direction

from . import tools
from .calibration import calibrate, include_observations
from .candidates import approach_options, travel_options
from .evidence import Hypothesis, Proposal, audit, current_surface, location
from .execution import Action, flight
from .framing import framing_options
from .mapping import InstanceMap
from .marks import render_marks
from .recovery import recovery_options, scan_heading, turn_for_scan, turn_for_visibility
from .scale_projection import projected_scale_changes
from .scene import SceneMemory, compare_layout
from .variants import method
from .waypoints import observation_waypoints


class History:
    def __init__(self, instruction, size):
        self.turns = deque(maxlen=size)
        self.feedback = {"status": "initial"}

    def record(self, obs, decision, feedback):
        self.feedback = feedback
        action = decision.action if decision else None
        record = dict(action=action, status=feedback["status"])
        if "position_ned_m" in feedback:
            delta = np.asarray(feedback["position_ned_m"]) - obs.position
            record.update(displacement_ned_m=delta.round(3).tolist(), height_change_m=round(-float(delta[2]), 3))
        if decision and action in ("approach", "observe", "stop"):
            record["reason"] = decision.reason
        self.turns.append(record)


class ImageGoalPolicy:
    """一个回合一个实例。仅接收参考 RGB、真实观测和执行反馈。"""

    def __init__(self, model, reference, output, limits, *, segmenter=None, ref_fov=None,
                 alignment_budget=6, verification_budget=3, variant="full", scene_window=20, search_budget=6,
                 stage1_search=None):
        self.investigation = None
        if stage1_search is not None:
            if stage1_search != "investigation" or variant != "full":
                raise ValueError("完整导航仅 full 可选 investigation")
            from .investigation import InvestigationPolicy
            self.investigation = InvestigationPolicy(model, reference, output, limits)
        self.model, self.reference, self.output, self.limits = model, reference, output, limits
        self.variant, self.method = variant, method(variant)
        self.first_binding = None
        self.ref_fov = ref_fov
        self.ref_size = None
        self.scan = None
        self.alignment_budget, self.verification_budget = alignment_budget, verification_budget
        self.memory = SceneMemory(scene_window)
        self.search_budget = search_budget
        self.next_mark = 1
        self.map = InstanceMap(segmenter=segmenter) if self.method.mapping else None
        self.mapping = False
        self.aligned = self.best = None
        self.pose_view = None
        self.align_steps = self.rounds = self.revisions = self.frames = 0
        self.observation_attempts = self.observation_arrivals = 0
        self.fallback = False
        self.hypotheses = {}
        self.target = self.proposal = self.calibration = None
        self.changes = deque(maxlen=128)
        # 校准会清空待处理变化。保留独立的只读窗口供模型回查飞行中的分裂和退役。
        self.recent_changes = deque(maxlen=64)
        self.change_count = 0
        self.failures = deque(maxlen=8)
        self.step = 0
        self.trace = output / "tools.jsonl"

    @property
    def failed(self):
        # repeated_direction 另行核对实际起点的局部距离。失败仅屏蔽接下来三轮。
        return [(origin, direction) for step, origin, direction in self.failures if self.step - step <= 3]

    def log(self, event, **data):
        write_jsonl(self.trace, dict(iteration=self.step, event=event, **data))

    def integrate(self, obs):
        events = self.map.update(obs)
        self.frames += 1
        self.changes.extend(events)
        if events:
            self.change_count += len(events)
            self.recent_changes.extend(dict(frame=self.frames, **event) for event in events)
            self.log("map_update", frame=self.frames, changes=events)

    def _call(self, phase, prompt, fields, data, extra=(), *, exchange=None, photos=None):
        images = [("原始参考照片", self.reference), *extra]
        images += photos or [("当前相机 " + name, v.rgb) for name, v in self.obs.views.items()]
        reply = tools.invoke(self.model, phase, self.step, prompt, fields, self.state | data, images,
                             exchange=exchange)
        if phase == "scene":
            effect = data["mark_effects"].get(reply["waypoint_id"], {})
            self.log(phase, call=reply, mark_kind=effect.get("kind"))
        else:
            self.log(phase, call=reply)
        return reply

    def _mark(self, options):
        # 每次发布新的一组 W 编号，避免上一帧或重新绑定前的编号指向另一位置。
        for item in options:
            item["waypoint_id"] = f"W{self.next_mark}"
            self.next_mark += 1
        photos, visible = render_marks(self.obs, options)
        self.log("marks", visible=visible)
        return photos, {w["waypoint_id"]: w for w in visible}

    def _move(self, response, choices, target):
        mark = response["waypoint_id"]
        selected = choices[mark]
        return Action(response["action"], response["reason"], selected["xyz"], target, mark)

    def _start_mapping(self):
        if self.method.mapping and not self.mapping:
            cached = list(self.memory.frames)[:-1] if not self.method.late_mapping else []
            self.mapping = True
            self.log("mapping_started", replayed_frames=len(cached), replayed_steps=[i for i, _ in cached])
            for _, frame in cached:
                self.integrate(frame)
            self.integrate(self.obs)

    def _finish_scene(self, view, fallback=False):
        self.aligned, self.fallback = view, fallback
        self.log("alignment", fallback=fallback, timestamp=int(view.timestamp))
        self._start_mapping()
        self.memory.frames.clear()

    def _scene_options(self, relation, fragmented, can_align, scale):
        memory = self.memory
        shared = self.best is not None
        action = "match_view" if shared else "explore"

        def propose():
            if shared:
                return framing_options(self.obs, memory.anchor, self.limits, self.failed, relation, fragmented,
                                       target_radius_m=scale.target_radius_m if scale is not None else None)
            return travel_options(self.obs, self.limits, self.failed, action)

        photos, visible = self._mark(propose())
        trigger = memory.recovery_trigger(visible, shared, self.search_budget)
        if trigger and not can_align:
            memory.search_steps = 0
            self.failures.clear()
            escape = recovery_options(self.obs, memory.trail, self.limits, action)
            # 先画回退和抬高航点。重置的只是历史方向屏蔽，仍然逐段过深度保护。
            options = escape if escape and trigger != "few_marks" else escape + propose()
            photos, visible = self._mark(options)
            self.log("recovery", trigger=trigger, marks=list(visible), stalled=memory.stalled)
        return photos, visible, action, trigger if not can_align else None

    def _scene(self):
        memory = self.memory
        memory.remember(self.step, self.obs, self.state["last_status"])
        if memory.invalid >= 3:
            self.log("recovery", trigger="invalid_reports", stalled=memory.stalled)
            return Action("scene_stalled", "连续三轮取景报告或动作无效，保持悬停并结束失败回合")
        history = memory.photos(self.best)
        report = self._call("layout", tools.LAYOUT, tools.layout_args(),
                            dict(recent_camera_counts=list(memory.distributions)), history)
        if self.ref_size is None:
            with Image.open(BytesIO(self.reference)) as ref:
                self.ref_size = ref.size
        evidence, anchor, scale = compare_layout(report, self.obs, self.ref_size, self.ref_fov)
        self.log("scene_evidence", **evidence)
        memory.distributions.append(dict(step=self.step, counts=evidence["camera_counts"]))
        if evidence["scene_shared"]:
            if scale is not None:
                self.log("reference_scale", status="estimated", **asdict(scale))
            else:
                self.log("reference_scale", status="unavailable", reason=evidence["scale_fallback"])
            if not self.method.late_mapping:
                self._start_mapping()
            candidate = self.obs.views[evidence["shared_view"]]
            if self.best is None or report["prefer_current"]:
                self.best = candidate
            memory.anchor = anchor

        # 在共视之前，独立的搜索预算负责触发重新取景，绝不伪造对齐。
        can_align = evidence["can_align"]
        if self.best is not None and self.align_steps >= self.alignment_budget:
            if not can_align:
                return self._finish_scene(self.best, fallback=True)
            # 本轮布局报告已确认同框，预算不再允许新移动。不给模型发布会被丢弃的 W。
            photos, visible, action, trigger = None, {}, "match_view", None
        else:
            photos, visible, action, trigger = self._scene_options(
                report["relative_azimuth_and_scale"], evidence["fragmented"], can_align, scale)
        # 转身后至少给新画面一次选点机会，旧停滞计数不能覆盖刚恢复的通道。
        if not can_align and (not visible or memory.stalled >= 4 + 2 * memory.turns):
            if memory.turns >= 2:
                if self.best is not None:
                    return self._finish_scene(self.best, fallback=True)
                return Action("scene_stalled", "多次重取景仍无可执行航段，结束失败回合")
            memory.turns += 1
            if self.best is not None:
                self.align_steps += 1
            return Action("recovery_turn", "原地转向查看来路或盲区，再以新深度规划")

        marks = {action: list(visible)} if visible else {}
        effects = {key: dict(kind=item["kind"], effect=item["effect"]) for key, item in visible.items()}
        if scale is not None and self.mapping:
            changes = projected_scale_changes(self.map, self.obs, scale.camera, scale.bbox,
                                               scale.axis, anchor, list(visible.values()))
            for key, ratio in changes.items():
                effects[key]["projected_size"] = scale.projected_size(ratio)
            if changes:
                self.log("scale_projection", span_ratios=changes)

        # 原地扫描不更改相机位置，不使用平移 Mark，也不替代调整距离的动作。
        self.scan = None
        if not can_align and (memory.scan_position is None or
                              np.linalg.norm(self.obs.position - memory.scan_position) > self.limits.arrival):
            self.scan = scan_heading(self.obs, report)
        data = dict(**evidence, layout=report, mapping=self.mapping, match_steps=self.align_steps,
                    scale_hint=scale.hint() if scale else dict(status="unavailable"),
                    scan_purpose=self.scan[1] if self.scan else None,
                    recovery=trigger, marks=marks, mark_effects=effects)
        response = self._call("scene", tools.SCENE, tools.scene_args(marks, can_align, self.scan is not None),
                              data, history, photos=photos)
        if response["action"] == "align":
            return self._finish_scene(self.obs.views[report["view"]])
        if self.best is not None:
            self.align_steps += 1
        else:
            memory.search_steps += 1
        if response["action"] == "scan":
            return Action("scan", response["reason"])
        return self._move(response, visible, None)

    def _regions(self, retry_pose):
        # 未做整图导航的对照组每轮使用当前前视图作视觉中介，不能声称已经对齐。
        anchor = self.aligned or self.obs.views["front"]
        extra, regions = [], []
        mode, info = "live", {}
        if self.method.calibration:
            fov = self.ref_fov or anchor.fov
            c = calibrate(self.reference, self.pose_view or anchor, self.map.instances, fov)
            if retry_pose and c.mode != "pnp":
                for name, view in self.obs.views.items():
                    if view is (self.pose_view or anchor):
                        continue
                    trial = calibrate(self.reference, view, self.map.instances, fov)
                    if trial.mode == "pnp" and trial.regions:
                        self.pose_view, c = view, trial
                        self.log("pose_recovered", camera=name, timestamp=int(view.timestamp))
                        break
            self.calibration = c
            mode, info, regions = c.mode, c.diagnostics, c.regions
            info["viewpoint"] = ("current_front" if self.aligned is None else
                                 "best_available" if self.fallback else "aligned")
            if self.aligned is not None:
                caption = "预算内最匹配的实拍帧" if self.fallback else "已对齐实拍帧"
                extra.append((caption, self.aligned.rgb))
            extra.append(("编号叠加图 " + info["overlay_frame"], c.overlay))

        # 即使配准成功，投影也可能漏掉从侧面才清晰的新实例。
        include_observations(regions, self.map, include_history=self.method.calibration)
        if self.method.calibration:
            self.revisions += 1
            overlay = f"calibration-{self.revisions:04d}.jpg"
            (self.output / overlay).write_bytes(c.overlay)
            self.log("calibration", mode=mode, diagnostics=info, regions=regions, overlay=overlay)
        else:
            self.log("live_regions", regions=regions)
        return regions, mode, info, extra

    def _visual_evidence(self, ids, previous):
        """为已有绑定、分裂/新增候选以及绑定前的多视角观测保留最多六个图像位置。"""
        children = [i for e in reversed(self.changes) for i in e.get("children", [])]
        recent = [e["id"] for e in reversed(self.changes) if e["kind"] == "new"]
        hidden = [i for i in reversed(ids) if not self.map.observed_now(i)]
        keys = [i for i in dict.fromkeys([previous, *children, *hidden, *recent, *ids]) if i in ids]
        photos = []
        for key in keys:
            if key == previous or key in children or key in hidden or key in recent:
                photos.append((f"最近一次实拍裁剪 ID {key}", self.map.instances[key].crop))
            if len(photos) >= 3:
                break
        for index in range(3):
            for key in keys:
                crops = self.map.instances[key].view_crops
                if index < len(crops):
                    photos.append((f"历史机位 {index+1} 裁剪 ID {key}", crops[index]))
                    if len(photos) == 6:
                        return photos
        return photos

    def _identify(self, *, retry_pose=False):
        previous = self.target
        regions, mode, info, extra = self._regions(retry_pose)
        ids = [r["id"] for r in regions if r["id"] not in self.hypotheses
               or not self.hypotheses[r["id"]].conflict]
        locked = None if self.method.dynamic_binding else self.first_binding
        if locked is not None:
            ids = [locked] if locked in ids else []
        # 模型参数不合法时保持上次成功提交的绑定，并交给主循环重新观察。
        target = None
        if ids:
            extra.extend(self._visual_evidence(ids, previous))
            data = dict(mode=mode, diagnostics=info, regions=regions, previous_id=previous,
                        entities=[r for r in self.map.summary() if r["id"] in ids],
                        outcomes=self._outcomes(), changes=list(self.changes)[-24:])
            prompt = tools.identification_prompt(self.method.calibration, locked)
            result = self._call("identify", prompt, tools.identify_args(ids), data, extra)
            key = result["id"]
            if key:
                item = self.map.instances[key]
                item.label, item.description = result["label"], result["description"]
                h = self.hypotheses.setdefault(key, Hypothesis())
                h.record(result, self.step)
                if result["action"] == "bind":
                    target = key
                    if self.first_binding is None:
                        self.first_binding = key
        self.target = target
        if previous != self.target:
            self.proposal = None
        self.log("binding", previous_id=previous, current_id=self.target, candidates=ids,
                 revision=self.revisions, outcomes=self._outcomes())

    def _outcomes(self):
        return {i: h.summary() for i, h in self.hypotheses.items() if i in self.map.instances}

    def _describe(self, key):
        obj = self.map.instances[key]
        result = tools.invoke(self.model, "describe", self.step, tools.DESCRIBE,
                              dict(label=tools.string(60), description=tools.string()),
                              {"id": key}, [(f"实拍裁剪 ID {key}", obj.crop)])
        obj.label, obj.description = result["label"], result["description"]
        return dict(id=key, **result)

    def _audit(self):
        if self.target is None:
            return None
        check = audit(self.map.instances[self.target], self.hypotheses[self.target], self.obs,
                      self.proposal, self.step, surface=self.surface, limits=self.limits)
        if not self.method.provisional_stop:
            check["stage"] = "direct"
        return check

    def _inspect_evidence(self, key, check):
        item = self.map.instances[key]
        h = self.hypotheses.get(key) or Hypothesis(status="unexamined")
        result = dict(id=key, bound=key == self.target, evidence=h.summary(history_size=4),
                      observed_now=self.map.observed_now(key), observations=item.observations)
        if key == self.target:
            result.update(stop_stage=check["stage"], stop_blockers=check["blockers"])
        return result

    def _can_observe(self):
        return self.method.active_observation and self.rounds < self.verification_budget

    def _navigation_marks(self, focus):
        options = []
        self.surface = None
        if self.target is not None:
            self.surface = current_surface(self.map, self.target, self.obs)
            point = self.surface if self.surface is not None else self.map.instances[self.target].center
            options += approach_options(self.obs, point, self.limits, self.failed)
        if not self.method.viewpoint and self.target is None and focus is None:
            options += travel_options(self.obs, self.limits, self.failed, "explore")
        elif self._can_observe() and focus is not None:
            candidates = observation_waypoints(
                self.obs, self.map.instances, focus, max_step=self.limits.max_step_len,
                radius=self.limits.radius, clearance=self.limits.clearance, max_depth=self.map.max_depth)
            options += [dict(w, action="observe") for w in candidates
                        if w["path_m"] > self.limits.arrival and not repeated_direction(
                            self.obs.position, np.asarray(w["xyz"]), self.failed)]
        elif self._can_observe():
            options += travel_options(self.obs, self.limits, self.failed, "observe")
        photos, visible = self._mark(options)
        marks = {}
        for key, opt in visible.items():
            marks.setdefault(opt["action"], []).append(key)
        return photos, visible, marks

    def _navigate(self):
        result, focus, inspected = None, None, None
        photos, visible, marks = self._navigation_marks(focus)
        exchange = []
        query_budget = 4
        for turn in range(query_budget + 1):
            check = self._audit()
            remaining = self.verification_budget - self.rounds if self.method.active_observation else 0
            allowed = list(marks)
            if check and check["stop_allowed"]:
                allowed.append("stop")
            if not allowed and not self.map.instances:
                raise ValueError("本帧没有实例或可见航点，保持悬停重新观察")
            if turn < query_budget:
                allowed += ["query_map", "map_changes"]
                if self.method.calibration:
                    allowed.append("recalibrate")
                if self.map.instances:
                    allowed += ["localize", "describe", "inspect_evidence"]
                    if remaining > 0:
                        allowed.append("plan_observation")
                if self.target:
                    allowed.append("defer")
            if not allowed:
                raise ValueError("当前没有可见且通过预检的航点，保持悬停")
            state = dict(binding=self.target, audit=check, remaining_verifications=remaining,
                         observation_id=focus, marks=marks, map_ids=list(self.map.instances),
                         previous_result=result, allowed_actions=allowed, outcomes=self._outcomes())
            self.log("audit", binding=self.target, audit=check, allowed=allowed, remaining=remaining)
            extra = []
            if self.calibration:
                extra.append(("校准叠加图 " + self.calibration.diagnostics["overlay_frame"], self.calibration.overlay))
            if inspected is not None:
                item = self.map.instances[inspected]
                extra.append((f"最近一次实拍裁剪 ID {inspected}", item.crop))
                extra.extend((f"历史机位 {i} 裁剪 ID {inspected}", crop)
                             for i, crop in enumerate(item.view_crops, 1))
                inspected = None
            response = self._call("navigate", tools.navigation_prompt(allowed, self.method.provisional_stop),
                                  tools.action_args(allowed, self.map.instances, marks), state, extra,
                                  exchange=exchange, photos=photos)
            action, key = response["action"], response["id"]
            if action in ("observe", "approach", "explore"):
                return self._move(response, visible, focus if action == "observe" else self.target)
            if action == "stop":
                return Action("stop", response["reason"], target_id=self.target)
            if action == "plan_observation":
                focus = key
                photos, visible, marks = self._navigation_marks(focus)
                result = dict(id=key, observation_marks=marks.get("observe", []))
                if not result["observation_marks"]:
                    focus = None
                    photos, visible, marks = self._navigation_marks(focus)
                    result["fallback"] = "no_focused_view_showing_current_directions"
            elif action == "localize":
                result = location(self.map.instances[key], self.obs.position)
            elif action == "describe":
                result = self._describe(key)
            elif action == "query_map":
                result = self.map.summary()
            elif action == "map_changes":
                result = dict(mapped_frames=self.frames, map_ids=list(self.map.instances),
                              changes=list(self.recent_changes), mapping=self.map.diagnostics(),
                              omitted_events=self.change_count - len(self.recent_changes))
            elif action == "inspect_evidence":
                inspected = key
                result = self._inspect_evidence(key, check)
            elif action == "recalibrate":
                self._identify(retry_pose=True)
                focus, result = None, self.calibration.regions
                photos, visible, marks = self._navigation_marks(focus)
            elif action == "defer":
                self.hypotheses[self.target].status = "deferred"
                self.target = self.proposal = None
                focus, result = None, self._outcomes()
                photos, visible, marks = self._navigation_marks(focus)
            self.log("tool_result", action=action, result=result)
        raise ValueError("本次工具查询预算已用尽")

    def scene_step(self, context, observation, iteration):
        self.step, self.obs = iteration, observation
        self.state = dict(step=iteration, recent=list(context.turns),
                          last_status=context.feedback["status"], last_error=context.feedback.get("error"))
        if self.mapping:
            self.integrate(observation)
        if not self.method.viewpoint:
            self._start_mapping()
        elif self.aligned is None:
            if self.investigation is not None:
                return self.investigation.decide(context, observation, iteration)
            # 不把此前的语言猜测、工具报错文本或场景名称送回取景模型。
            self.state.pop("last_error")
            return self._scene()
        return None

    def decide(self, context, observation, iteration):
        move = self.scene_step(context, observation, iteration)
        if move is not None:
            return move
        if self.proposal and np.linalg.norm(self.proposal.xyz - observation.position) > self.limits.arrival:
            self.proposal = None
        self.hypotheses = {i: h for i, h in self.hypotheses.items() if i in self.map.instances}
        self._identify(retry_pose=bool(context.turns and context.turns[-1]["action"] == "observe"))
        try:
            return self._navigate()
        finally:
            self.changes.clear()

    def execute(self, world, obs, decision, limits, motion, trajectory):
        if self.investigation is not None and self.aligned is None:
            result = self.investigation.execute(world, obs, decision, limits, motion, trajectory)
            if result["status"] == "aligned":
                self.next_mark = self.investigation.next_mark
                # 用被选中的本轮实拍立即开始融合。标记对齐并不终止完整任务。
                self._finish_scene(obs.views[decision.camera])
                result["status"] = "view_aligned"
            return result
        if decision.action == "scan":
            self.memory.scan_position = obs.position.copy()
            heading, purpose = self.scan
            self.scan = None
            self.log("scan", purpose=purpose)
            return turn_for_scan(world, obs, heading, purpose, trajectory)
        if decision.action == "recovery_turn":
            return turn_for_visibility(world, obs, self.memory.trail, trajectory)
        if decision.action == "scene_stalled":
            return dict(status="collision" if world.collided() else "scene_stalled",
                        position_ned_m=world.position().tolist(), travel_m=0.)
        if decision.action == "stop":
            check = self._audit()
            position = world.position()
            status = "stop_rejected"
            if world.collided():
                status = "collision"
            elif (check and check["stop_allowed"] and self.target == decision.target_id
                  and np.linalg.norm(self.surface - position) <= min(5., limits.stop_distance)):
                if not self.method.provisional_stop:
                    status = "stop"
                elif self.proposal is None:
                    # 原 SimpleUAV 已接受的 STOP 位置即拟停位，不产生新航点。
                    self.proposal = Proposal(self.target, position.copy(),
                                             {k: v.timestamp for k, v in obs.views.items()}, self.step)
                    status = "stop_proposed"
                elif np.linalg.norm(self.proposal.xyz - position) <= limits.arrival:
                    status = "stop"
            self.log("stop_request", status=status, binding=self.target, position=position.tolist())
            return dict(status=status, position_ned_m=position.tolist(), audit=check)
        self.proposal = None
        result = flight(world, obs, decision, limits, motion, trajectory,
                        self.integrate if self.mapping else None)
        if result["status"] in ("blocked", "unobserved_or_near_obstacle", "motion_timeout"):
            origin = np.asarray(result["position_ned_m"])
            delta = np.asarray(decision.xyz)-origin
            if np.linalg.norm(delta) > limits.arrival:
                self.failures.append((self.step, origin, delta/np.linalg.norm(delta)))
        if decision.action == "observe":
            self.observation_attempts += 1
        if decision.action == "observe" and result["status"] == "reached":
            self.observation_arrivals += 1
            self.rounds = min(self.rounds + 1, self.verification_budget)
        return result

    def summary(self, count):
        if self.mapping:
            # 末段飞行也可能让旧实例退役，决策预算用尽时不会再有下一次判读。
            if self.target is not None and self.target not in self.map.instances:
                self.log("binding", previous_id=self.target, current_id=None, candidates=[],
                         revision=self.revisions, reason="retired_at_episode_end")
                self.target = self.proposal = None
            snapshot = dict(coordinates="world_ned_m", instances=self.map.summary(),
                            mapping=self.map.diagnostics(), evidence=self._outcomes())
            (self.output / "instance-map.json").write_text(
                json.dumps(snapshot, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
            arrays = {}
            for key, item in self.map.instances.items():
                arrays[f"points_{key}"] = item.points
                arrays[f"features_{key}"] = item.features
                for index, crop in enumerate([item.crop, *item.view_crops]):
                    arrays[f"crop_{key}_{index}"] = np.frombuffer(crop, dtype=np.uint8)
            np.savez_compressed(self.output / "instance-map.npz", **arrays)
        extra = {}
        if self.investigation is not None:
            extra = dict(stage1_search="investigation", stage1_requests=self.investigation.requests,
                         alignment=self.investigation.alignment, stage1=self.investigation.summary(count))
        return dict(**extra, image_goal_version=tools.VERSION, variant=self.variant, mapped_frames=self.frames,
                    alignment_fallback=self.fallback, calibration_revisions=self.revisions,
                    observation_attempts=self.observation_attempts, observation_arrivals=self.observation_arrivals,
                    verification_rounds=self.rounds, bound_instance_id=self.target)


def run_image_goal(world, model, reference, output, limits, *, segmenter=None, ref_fov=None,
                   alignment_budget=6, verification_budget=3, variant="full", scene_window=20, search_budget=6,
                   stage1_search=None):
    policy = ImageGoalPolicy(model, reference, output, limits, segmenter=segmenter, ref_fov=ref_fov,
                             alignment_budget=alignment_budget, verification_budget=verification_budget,
                             variant=variant, scene_window=scene_window, search_budget=search_budget,
                             stage1_search=stage1_search)
    if not policy.method.mapping:
        from .baseline import run_baseline
        return run_baseline(world, model, reference, output, limits,
                            viewpoint=policy if policy.method.viewpoint else None)
    hooks = NavigationHooks(context_factory=History, execute_decision=policy.execute, summary_fields=policy.summary,
                            terminal_statuses=("stop", "collision", "scene_stalled"))
    return run_agent(world, policy, "", output, limits, hooks=hooks)
