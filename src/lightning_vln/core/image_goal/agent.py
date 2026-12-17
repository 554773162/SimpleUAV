"""双门控 Image-Goal 策略，使用 SimpleUAV 的回合循环、模拟器及运动保护。"""
from collections import deque
import json
from types import SimpleNamespace

import numpy as np

from lightning_vln.core.agent import NavigationHooks, run_agent, write_jsonl
from lightning_vln.core.geometry import destination, horizontal_goal, rotation, segment_clear, vector
from lightning_vln.core.motion_options import repeated_direction

from . import tools
from .calibration import calibrate, live_regions
from .evidence import Hypothesis, Proposal, audit, location, observation_need
from .execution import Action, flight
from .mapping import InstanceMap
from .waypoints import coverage_span, observation_waypoints


class History:
    def __init__(self, instruction, size):
        self.turns = deque(maxlen=size)
        self.feedback = {"status": "initial"}

    def record(self, obs, decision, feedback):
        self.feedback = feedback
        self.turns.append(dict(from_ned=obs.position.tolist(), action=decision.action if decision else None,
                               reason=decision.reason if decision else None, status=feedback["status"],
                               requested_ned=feedback.get("goal_ned_m"), actual_ned=feedback["position_ned_m"]))


def search_choices(obs, limits, visits, failed):
    """只使用当前相机和飞行历史，整图搜索阶段无需任何目标假设。"""
    choices = []
    for name, view in obs.views.items():
        for u in ((500,) if name == "down" else (200, 500, 800)):
            if name == "down":
                direction = np.array([0., 0., 1.])
            else:
                try:
                    direction = horizontal_goal(view, (u-10, 450, u+10, 550), obs.position, 1.)-obs.position
                except ValueError:
                    continue
            for scale in (1., .5, .25):
                goal = obs.position + scale*limits.max_step_len*direction
                if repeated_direction(obs.position, goal, failed):
                    continue
                if segment_clear(obs, goal, limits.radius, limits.clearance)[0]:
                    count = sum(int(np.linalg.norm(goal-p) < 2.) for p in visits)
                    choices.append(dict(camera=name, u_1000=u, xyz=goal.tolist(), visits=count))
                    break
    return sorted(choices, key=lambda x: x["visits"])


class ImageGoalPolicy:
    """一个回合一个实例。仅接收参考 RGB、真实观测和执行反馈。"""

    def __init__(self, model, reference, output, limits, *, segmenter=None, ref_fov=None,
                 alignment_budget=6, verification_budget=3, min_baseline_deg=25.0):
        self.model, self.reference, self.output, self.limits = model, reference, output, limits
        self.ref_fov = ref_fov
        self.alignment_budget, self.verification_budget = alignment_budget, verification_budget
        self.baseline = min_baseline_deg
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
        self.visits, self.failed = deque(maxlen=128), deque(maxlen=8)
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

    def _call(self, phase, prompt, fields, data, extra=(), *, exchange=None):
        images = [("原始参考照片", self.reference), *extra]
        images += [("当前相机 " + name, v.rgb) for name, v in self.obs.views.items()]
        reply = tools.invoke(self.model, phase, self.step, prompt, fields, self.state | data, images,
                             exchange=exchange)
        self.log(phase, call=reply)
        return reply

    def _scene(self):
        response = self._call("scene", tools.SCENE, tools.SCENE_ARGS,
                              {"mapping": self.mapping, "match_steps": self.align_steps,
                               "clear_choices": search_choices(self.obs, self.limits, self.visits, self.failed)})
        if response["scene_shared"]:
            if not self.mapping:
                self.mapping = True
                self.log("mapping_started")
                self.integrate(self.obs)
            candidate = self.obs.views[response["view"]]
            error = response["azimuth_error_deg"]
            if self.best is None or error < self.best[0]:
                self.best = (error, candidate)
            if response["action"] == "align":
                self.aligned = candidate
        if self.mapping and self.aligned is None:
            if self.align_steps >= self.alignment_budget:
                self.fallback = True
                self.aligned = self.best[1]  # 仅回用实际抵达过的帧，不假设某个航点可达。
            else:
                self.align_steps += 1
        if self.aligned is None:
            self.changes.clear()  # 建图事件已逐帧留档，尚无绑定需要重判。
            return self._movement(response)
        self.log("alignment", fallback=self.fallback, timestamp=int(self.aligned.timestamp),
                 best_estimated_error_deg=self.best[0])
        return None

    def _identify(self, *, retry_pose=False):
        previous = self.target
        projected = {r["id"] for r in self.calibration.regions
                     if r.get("status") != "live_only"} if self.calibration else set()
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
        projected.update(r["id"] for r in c.regions)
        # 只把参考视锥或绑定谱系中的变化计入停位稳定性，忽略无关相机的新背景。
        self.unstable |= any(e["id"] in projected or e["id"] == previous
                             or projected.intersection(e.get("children", [])) for e in self.changes)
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
                     self.proposal, self.step, fresh=self.map.observed_now(self.target),
                     unstable=self.unstable, exhausted=self.rounds >= self.verification_budget,
                     baseline=self.baseline, limits=self.limits)

    def _inspect_evidence(self, key, check, *, can_plan):
        item = self.map.instances[key]
        h = self.hypotheses.get(key) or Hypothesis(status="unexamined")
        geometry = location(item, self.obs.position)
        geometry.update(observed_now=self.map.observed_now(key), observations=item.observations,
                        span_deg=coverage_span(geometry["coverage_deg"]))
        result = dict(**geometry, bound=key == self.target, evidence=h.summary(history_size=4),
                      suggested_need=None, candidate_count=0)
        if key == self.target:
            result["stop_blockers"] = check["blockers"]
        if can_plan:
            need = observation_need(h, geometry, baseline=self.baseline,
                                    stop_distance=min(5., self.limits.stop_distance))
            if need:
                # 预检不发布可执行的航点 ID，也不替换已有候选。
                candidates = self._options(key, need, preview=True)
                if candidates:
                    result.update(suggested_need=need, candidate_count=len(candidates))
        return result

    def _options(self, key, need, xyz=None, *, preview=False):
        scene = self.map.instances
        if key == 0:
            # 深度无效时只用于选择视角，不能污染真实地图或进入停止条件。
            p = vector(xyz, 3)
            key = -1
            scene = {**scene, key: SimpleNamespace(id=key, center=p, points=p[None], coverage=[])}
        items = observation_waypoints(self.obs, scene, key, need, max_step=self.limits.max_step_len,
                                      radius=self.limits.radius, clearance=self.limits.clearance,
                                      max_depth=self.map.max_depth)
        items = [w for w in items if w["path_m"] > self.limits.arrival
                 and not repeated_direction(self.obs.position, np.asarray(w["xyz"]), self.failed)]
        if not preview:
            self.log("observation_options", need=need, id=key, candidates=items)
        return items

    def _movement(self, response):
        goal = vector(response["xyz"], 3)
        if np.linalg.norm(goal - self.obs.position) > self.limits.max_step_len + 1e-6:
            raise ValueError("选择的绝对坐标超出单航段上限")
        if repeated_direction(self.obs.position, goal, self.failed):
            raise ValueError("当前位置该方向已受阻，请换向")
        if response["action"] == "propose_stop":
            if np.linalg.norm(goal - self.map.instances[self.target].center) > min(5., self.limits.stop_distance):
                raise ValueError("拟停位不在目标估计位置的 5 米范围内")
        return Action(response["action"], response["reason"], goal.tolist(),
                      response["yaw_deg"], self.target)

    def _navigate(self):
        options, result, observation_id = [], None, None
        # 原生工具的调用 ID 只在本次决策内回传，嵌套的描述或重判使用独立请求。
        exchange = []
        # 工具查询不计作飞行。每个决策回合最多四次只读/重判调用。
        query_budget = 4
        for turn in range(query_budget + 1):
            check = self._audit()
            mandatory = bool(check and check["side_required"])
            if mandatory:
                observation_id = self.target
                options = self._options(self.target, "front")
            remaining = self.verification_budget - self.rounds
            allowed = ["reposition"]
            if not mandatory:
                if self.target:
                    allowed += ["approach", "propose_stop"]
                    if check["stop_allowed"]:
                        allowed.append("stop")
                if turn < query_budget:
                    allowed += ["query_map", "map_changes", "recalibrate"]
                    if self.map.instances:
                        allowed += ["localize", "describe", "inspect_evidence"]
                    if remaining > 0:
                        allowed.append("plan_observation")
                    if self.target:
                        allowed.append("defer")
            if options:
                allowed.append("observe")
                if mandatory:
                    allowed = ["observe"]
            state = dict(binding=self.target, audit=check, remaining_verifications=remaining,
                         observation_id=observation_id,
                         map_ids=list(self.map.instances), previous_result=result,
                         observation_waypoints=options, allowed_actions=allowed,
                         outcomes=self._outcomes())
            if check:
                point = destination(self.obs.position, check["center"], self.limits.target_standoff,
                                    self.limits.max_step_len)
                state.update(suggested_approach_ned=point.tolist(),
                             suggested_path_check=segment_clear(self.obs, point, self.limits.radius,
                                                                self.limits.clearance)[1])
            self.log("audit", binding=self.target, audit=check, allowed=allowed, remaining=remaining)
            extra = [("校准叠加图 " + self.calibration.diagnostics["overlay_frame"], self.calibration.overlay)]
            response = self._call("navigate", tools.NAVIGATE,
                                  tools.action_args(allowed, self.map.instances, options), state, extra,
                                  exchange=exchange)
            action, key = response["action"], response["id"]
            if action == "observe":
                option = next(w for w in options if w["waypoint_id"] == response["waypoint_id"])
                return Action("observe", response["reason"], option["xyz"], option["yaw_deg"],
                              observation_id, option["waypoint_id"])
            if action == "stop":
                return Action("stop", response["reason"], target_id=self.target)
            if action in ("approach", "propose_stop", "reposition"):
                return self._movement(response)
            if action == "plan_observation":
                observation_id = key
                options = self._options(key, response["need"], response["xyz"])
                result = dict(feasible_candidates=len(options))
            elif action == "localize":
                result = location(self.map.instances[key], self.obs.position)
            elif action == "describe":
                result = self._describe(key)
            elif action == "query_map":
                result = self.map.summary()
            elif action == "map_changes":
                result = dict(mapped_frames=self.frames, map_ids=list(self.map.instances),
                              changes=list(self.recent_changes),
                              omitted_events=self.change_count - len(self.recent_changes))
            elif action == "inspect_evidence":
                result = self._inspect_evidence(key, check, can_plan=remaining > 0 and turn + 1 < query_budget)
            elif action == "recalibrate":
                self._identify(retry_pose=True)
                options, observation_id, result = [], None, self.calibration.regions
            elif action == "defer":
                self.hypotheses[self.target].status = "deferred"
                self.target = self.proposal = None
                options, observation_id, result = [], None, self._outcomes()
            self.log("tool_result", action=action, result=result)
        raise ValueError("本次工具查询预算已用尽")

    def decide(self, context, observation, iteration):
        self.step, self.obs = iteration, observation
        self.visits.append(observation.position.copy())
        self.state = dict(step=iteration, position_ned_m=observation.position.tolist(),
                          cameras={name: dict(forward_ned=rotation(v.quaternion)[:, 0].round(4).tolist(),
                                              fov_deg=float(v.fov)) for name, v in observation.views.items()},
                          max_step_m=self.limits.max_step_len, recent=list(context.turns),
                          last_status=context.feedback["status"], last_error=context.feedback.get("error"))
        if self.mapping:
            self.integrate(observation)
        if self.aligned is None:
            move = self._scene()
            if move is not None:
                return move
        self.unstable = False
        self.hypotheses = {i: h for i, h in self.hypotheses.items() if i in self.map.instances}
        self._identify(retry_pose=bool(context.turns and context.turns[-1]["action"] == "observe"))
        self.changes.clear()
        return self._navigate()

    def execute(self, world, obs, decision, limits, motion, trajectory):
        if decision.action == "stop":
            check = self._audit()
            accepted = (check and check["stop_allowed"] and self.target == decision.target_id
                        and np.linalg.norm(self.proposal.xyz-world.position()) <= limits.arrival
                        and np.linalg.norm(self.map.instances[self.target].center-world.position())
                        <= min(5., limits.stop_distance))
            status = "stop" if accepted else "stop_rejected"
            if world.collided():
                status = "collision"
            return dict(status=status, position_ned_m=world.position().tolist(), audit=check)
        previous = self.proposal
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
        if decision.action == "propose_stop" and result["status"] == "reached":
            if previous is not None:
                self.rounds = min(self.rounds + 1, self.verification_budget)
            self.proposal = Proposal(self.target, vector(decision.xyz, 3),
                                     {k: v.timestamp for k, v in obs.views.items()}, self.step)
        return result

    def summary(self, count):
        if self.mapping:
            snapshot = dict(coordinates="world_ned_m", instances=self.map.summary(), evidence=self._outcomes())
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
                   alignment_budget=6, verification_budget=3, min_baseline_deg=25.0):
    policy = ImageGoalPolicy(model, reference, output, limits, segmenter=segmenter, ref_fov=ref_fov,
                             alignment_budget=alignment_budget, verification_budget=verification_budget,
                             min_baseline_deg=min_baseline_deg)
    hooks = NavigationHooks(context_factory=History, execute_decision=policy.execute, summary_fields=policy.summary)
    return run_agent(world, policy, "", output, limits, hooks=hooks)
