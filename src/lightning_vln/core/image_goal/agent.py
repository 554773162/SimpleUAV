"""双门控 Image-Goal 策略，使用 SimpleUAV 的回合循环、模拟器及运动保护。"""
from collections import deque
import json

import numpy as np

from lightning_vln.core.agent import NavigationHooks, run_agent, write_jsonl
from lightning_vln.core.motion_options import repeated_direction

from . import tools
from .calibration import calibrate, live_regions
from .candidates import approach_options, travel_options
from .evidence import Hypothesis, Proposal, audit, current_surface, location
from .execution import Action, flight
from .mapping import InstanceMap
from .marks import render_marks
from .waypoints import observation_waypoints


class History:
    def __init__(self, instruction, size):
        self.turns = deque(maxlen=size)
        self.feedback = {"status": "initial"}

    def record(self, obs, decision, feedback):
        self.feedback = feedback
        self.turns.append(dict(action=decision.action if decision else None,
                               reason=decision.reason if decision else None, status=feedback["status"]))


class ImageGoalPolicy:
    """一个回合一个实例。仅接收参考 RGB、真实观测和执行反馈。"""

    def __init__(self, model, reference, output, limits, *, segmenter=None, ref_fov=None,
                 alignment_budget=6, verification_budget=3):
        self.model, self.reference, self.output, self.limits = model, reference, output, limits
        self.ref_fov = ref_fov
        self.alignment_budget, self.verification_budget = alignment_budget, verification_budget
        self.next_mark = 1
        self.map = InstanceMap(segmenter=segmenter)
        self.mapping = False
        self.aligned = self.best = None
        self.pose_view = None
        self.align_steps = self.rounds = self.revisions = self.frames = 0
        self.observation_attempts = self.observation_arrivals = 0
        self.fallback = False
        self.hypotheses = {}
        self.target = self.proposal = self.calibration = None
        self.changes = []
        # 校准会清空待处理变化。保留独立的只读窗口供模型回查飞行中的分裂和退役。
        self.recent_changes = deque(maxlen=64)
        self.change_count = 0
        self.failed = deque(maxlen=8)
        self.step = 0
        self.trace = output / "tools.jsonl"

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

    def _scene(self):
        photos, visible = self._mark(travel_options(self.obs, self.limits, self.failed, "explore"))
        ids = list(visible)
        data = dict(mapping=self.mapping, match_steps=self.align_steps,
                    marks={"explore": ids, "match_view": ids})
        extra = [("此前最匹配的共视照片", self.best.rgb)] if self.best else []
        response = self._call("scene", tools.SCENE, tools.scene_args(ids), data, extra, photos=photos)
        if response["scene_shared"]:
            if not self.mapping:
                self.mapping = True
                self.log("mapping_started")
                self.integrate(self.obs)
            candidate = self.obs.views[response["view"]]
            if self.best is None or response["prefer_current"]:
                self.best = candidate
            if response["action"] == "align":
                self.aligned = candidate
        if self.mapping and self.aligned is None:
            if self.align_steps >= self.alignment_budget:
                self.fallback = True
                self.aligned = self.best
            else:
                self.align_steps += 1
        if self.aligned is None:
            self.changes.clear()
            if not visible:
                raise ValueError("没有可见的探索航点，保持悬停重新观察")
            return self._move(response, visible, None)
        self.log("alignment", fallback=self.fallback, timestamp=int(self.aligned.timestamp))
        return None

    def _identify(self, *, retry_pose=False):
        previous = self.target
        anchor = self.pose_view or self.aligned
        fov = self.ref_fov or self.aligned.fov
        c = calibrate(self.reference, anchor, self.map.instances, fov)
        if retry_pose and c.mode != "pnp":
            # 侧视或进近后可取得更可靠的特征支撑。仅接受通过几何核验的位姿。
            for name, view in self.obs.views.items():
                if view is anchor:
                    continue
                trial = calibrate(self.reference, view, self.map.instances, fov)
                if trial.mode == "pnp" and trial.regions:
                    self.pose_view = view
                    c = trial
                    self.log("pose_recovered", camera=name, timestamp=int(view.timestamp))
                    break
        self.calibration = c
        # 弱配准不排除刚刚从侧面分离出来的区域。保留其来源，不能冒充原图重投影。
        if c.mode != "pnp":
            seen = {r["id"] for r in c.regions}
            for name, view in self.obs.views.items():
                for region in live_regions(view, self.map.instances):
                    if region["id"] not in seen and self.map.observed_now(region["id"]):
                        seen.add(region["id"])
                        c.regions.append(dict(region, camera=name))
        self.revisions += 1
        overlay = f"calibration-{self.revisions:04d}.jpg"
        (self.output / overlay).write_bytes(c.overlay)
        self.log("calibration", mode=c.mode, diagnostics=c.diagnostics, regions=c.regions, overlay=overlay)
        ids = [r["id"] for r in c.regions if r["id"] not in self.hypotheses
               or not self.hypotheses[r["id"]].conflict]
        self.target = None
        if ids:
            extra = [("已对齐实拍帧", self.aligned.rgb),
                     ("编号叠加图 " + c.diagnostics["overlay_frame"], c.overlay)]
            if previous in self.map.instances:
                extra.append((f"当前地图裁剪 ID {previous}", self.map.instances[previous].crop))
                extra.extend((f"历史裁剪 ID {previous}", b) for b in self.hypotheses[previous].crops)
            children = [i for event in self.changes for i in event.get("children", [])]
            if previous is not None or children:
                recent = [e["id"] for e in reversed(self.changes) if e["kind"] == "new"]
                recovered = [i for i in dict.fromkeys(children + recent) if i in ids and i != previous]
                extra.extend((f"分裂或新增实体 ID {i}", self.map.instances[i].crop) for i in recovered[:3])
            data = dict(mode=c.mode, diagnostics=c.diagnostics, regions=c.regions, previous_id=previous,
                        entities=[r for r in self.map.summary() if r["id"] in ids],
                        outcomes=self._outcomes(), changes=self.changes[-24:])
            result = self._call("identify", tools.IDENTIFY, tools.identify_args(ids), data, extra)
            key = result["id"]
            if key:
                item = self.map.instances[key]
                item.label, item.description = result["label"], result["description"]
                h = self.hypotheses.setdefault(key, Hypothesis())
                h.record(result, self.step, item.crop)
                if result["action"] == "bind":
                    self.target = key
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
        return audit(self.map.instances[self.target], self.hypotheses[self.target], self.obs,
                     self.proposal, self.step, surface=self.surface, limits=self.limits)

    def _inspect_evidence(self, key, check):
        item = self.map.instances[key]
        h = self.hypotheses.get(key) or Hypothesis(status="unexamined")
        result = dict(id=key, bound=key == self.target, evidence=h.summary(history_size=4),
                      observed_now=self.map.observed_now(key), observations=item.observations)
        if key == self.target:
            result.update(stop_stage=check["stage"], stop_blockers=check["blockers"])
        return result

    def _navigation_marks(self, focus):
        options = []
        self.surface = None
        if self.target is not None:
            self.surface = current_surface(self.map, self.target, self.obs)
            point = self.surface if self.surface is not None else self.map.instances[self.target].center
            options += approach_options(self.obs, point, self.limits, self.failed)
        if focus is not None:
            candidates = observation_waypoints(
                self.obs, self.map.instances, focus, max_step=self.limits.max_step_len,
                radius=self.limits.radius, clearance=self.limits.clearance, max_depth=self.map.max_depth)
            options += [dict(w, action="observe") for w in candidates
                        if w["path_m"] > self.limits.arrival and not repeated_direction(
                            self.obs.position, np.asarray(w["xyz"]), self.failed)]
        else:
            options += travel_options(self.obs, self.limits, self.failed, "observe")
        photos, visible = self._mark(options)
        marks = {}
        for key, opt in visible.items():
            marks.setdefault(opt["action"], []).append(key)
        return photos, visible, marks

    def _navigate(self):
        result, focus = None, None
        photos, visible, marks = self._navigation_marks(focus)
        exchange = []
        query_budget = 4
        for turn in range(query_budget + 1):
            check = self._audit()
            remaining = self.verification_budget - self.rounds
            allowed = list(marks)
            if check and check["stop_allowed"]:
                allowed.append("stop")
            if turn < query_budget:
                allowed += ["query_map", "map_changes", "recalibrate"]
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
            extra = [("校准叠加图 " + self.calibration.diagnostics["overlay_frame"], self.calibration.overlay)]
            response = self._call("navigate", tools.NAVIGATE,
                                  tools.action_args(allowed, self.map.instances, marks), state, extra,
                                  exchange=exchange, photos=photos)
            action, key = response["action"], response["id"]
            if action in ("observe", "approach"):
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

    def decide(self, context, observation, iteration):
        self.step, self.obs = iteration, observation
        self.state = dict(step=iteration, recent=list(context.turns),
                          last_status=context.feedback["status"], last_error=context.feedback.get("error"))
        if self.mapping:
            self.integrate(observation)
        if self.aligned is None:
            move = self._scene()
            if move is not None:
                return move
        if self.proposal and np.linalg.norm(self.proposal.xyz - observation.position) > self.limits.arrival:
            self.proposal = None
        self.hypotheses = {i: h for i, h in self.hypotheses.items() if i in self.map.instances}
        self._identify(retry_pose=bool(context.turns and context.turns[-1]["action"] == "observe"))
        self.changes.clear()
        return self._navigate()

    def execute(self, world, obs, decision, limits, motion, trajectory):
        if decision.action == "stop":
            check = self._audit()
            position = world.position()
            status = "stop_rejected"
            if world.collided():
                status = "collision"
            elif (check and check["stop_allowed"] and self.target == decision.target_id
                  and np.linalg.norm(self.surface - position) <= min(5., limits.stop_distance)):
                if self.proposal is None:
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
                self.failed.append((origin, delta/np.linalg.norm(delta)))
        if decision.action == "observe":
            self.observation_attempts += 1
        if decision.action == "observe" and result["status"] == "reached":
            self.observation_arrivals += 1
            self.rounds = min(self.rounds + 1, self.verification_budget)
        return result

    def summary(self, count):
        if self.mapping:
            snapshot = dict(coordinates="world_ned_m", instances=self.map.summary(),
                            mapping=self.map.diagnostics(), evidence=self._outcomes())
            (self.output / "instance-map.json").write_text(
                json.dumps(snapshot, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
            arrays = {}
            for key, item in self.map.instances.items():
                arrays[f"points_{key}"] = item.points
                arrays[f"features_{key}"] = item.features
            np.savez_compressed(self.output / "instance-map.npz", **arrays)
        return dict(image_goal_version=tools.VERSION, mapped_frames=self.frames,
                    alignment_fallback=self.fallback, calibration_revisions=self.revisions,
                    observation_attempts=self.observation_attempts, observation_arrivals=self.observation_arrivals,
                    verification_rounds=self.rounds, bound_instance_id=self.target)


def run_image_goal(world, model, reference, output, limits, *, segmenter=None, ref_fov=None,
                   alignment_budget=6, verification_budget=3):
    policy = ImageGoalPolicy(model, reference, output, limits, segmenter=segmenter, ref_fov=ref_fov,
                             alignment_budget=alignment_budget, verification_budget=verification_budget)
    hooks = NavigationHooks(context_factory=History, execute_decision=policy.execute, summary_fields=policy.summary)
    return run_agent(world, policy, "", output, limits, hooks=hooks)
