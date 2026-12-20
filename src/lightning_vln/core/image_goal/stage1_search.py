"""独立取景的 V1 探索对照与观察交接。仅在 local 阶段调用旧探索接口。"""
from collections import deque
from dataclasses import dataclass

from lightning_vln.core.agent import write_jsonl

from . import tools, v1_request
from .candidates import travel_options
from .marks import render_marks
from .stage1 import Decision, History, Photo, Stage1Policy
from .variants import STAGE1

HANDOFF = """对比原始参考照片和当前四路未标记实拍。判断是否已有一路画面值得保留，供下一步扩大视野、换方位核对整体取景。
局部空间关系相似即可选 KEEP 对应相机，无需确认同一场景或对齐。若无可用线索选 CONTINUE。图中文字仅为观测。"""
BUDGET = 6  # 007ae17 中首次确认共视后的默认取景预算。


@dataclass
class SearchDecision(Decision):
    reason: str = ""


class SearchHistory(History):
    """分开记录 V1 真实执行的探索理由与四阶段动作，未执行的提案不进入历史。"""

    def __init__(self, instruction, size):
        super().__init__(instruction, size)
        self.exploration = deque(maxlen=size)

    def record(self, obs, decision, feedback):
        super().record(obs, decision, feedback)
        if isinstance(decision, SearchDecision) or decision is None:
            self.exploration.append(dict(action=decision.action if decision else None,
                                         reason=decision.reason if decision else None,
                                         status=feedback["status"]))
            if decision is not None:
                self.turns[-1]["action"] = "move"
        else:
            self.exploration.clear()


class SearchPolicy(Stage1Policy):
    def __init__(self, model, reference, output, limits, search, **flags):
        super().__init__(model, reference, output, limits, **flags)
        self.search = search
        self.best = None
        self.match_steps = 0
        self.handoffs = 0
        self.fallback = False

    def _propose(self, context, obs, step):
        # 保留 V1 的局部防重复方向队列。V3 的三轮过期规则只在后续观察阶段使用。
        failed = [(p, d) for _, p, d in self.failed]
        options = travel_options(obs, self.limits, failed, "explore")
        for item in options:
            item["waypoint_id"] = f"W{self.next_mark}"
            self.next_mark += 1
        current, visible = render_marks(obs, options)
        marks = {item["waypoint_id"]: item for item in visible}
        images = [("原始参考照片", self.reference)]
        if self.best:
            images.append(("此前最匹配的共视照片", self.best.view.rgb))
        recent = list(context.exploration)
        status, error = context.feedback["status"], context.feedback.get("error")
        self.requests += 1
        # 仅独立对照允许直接对当前相机确认。混合模式的 V1 align 只是局部实拍提名。
        allowed = [f"MOVE({k})" for k in marks] or ["UNRESOLVED"]
        confirmation = "ALIGN" if self.search == "v1" else "NOMINATE"
        allowed.extend(f"{confirmation}({k})" for k in obs.views)
        log = dict(iteration=step, request=self.requests, phase="local", search=self.search,
                   recent=recent, last_status=status, last_error=error, match_steps=self.match_steps,
                   visible=visible, options=allowed, sources=self.sources(),
                   v1_actions=["explore", "match_view", "align"] if marks else ["align", "unresolved"])
        try:
            reply = v1_request.ask(self.model, step, images + current, list(marks), recent, status, error,
                                   match_steps=self.match_steps, mapping=False)
        except ValueError:
            write_jsonl(self.trace, dict(log, v1_response=None, choice=None))
            raise
        action, view = reply["action"], reply["view"]
        if action == "align":
            choice = f"{confirmation}({view})"
        elif action == "unresolved":
            choice = "UNRESOLVED"
        else:
            choice = f'MOVE({reply["waypoint_id"]})'
        # choice 是本轮原始提议。交接或预算退出时，执行动作以 decisions.jsonl 为准。
        direct = view if self.search == "v1_then_observe" and reply["scene_shared"] else None
        write_jsonl(self.trace, dict(log, v1_response=reply, choice=choice, direct_handoff=direct))
        return reply, marks

    def _check_photo(self, obs, step):
        # 本轮原始图像独立判断。不能看到搜索回复、描述、下一航点或相机标注点。
        options = ["CONTINUE", *(f"KEEP({name})" for name in obs.views)]
        images = [("原始参考照片", self.reference),
                  *(("当前相机 " + name, view.rgb) for name, view in obs.views.items())]
        self.requests += 1
        log = dict(iteration=step, request=self.requests, phase="handoff", options=options,
                   sources=self.sources(), visible=[])
        try:
            reply = tools.invoke(self.model, STAGE1, step, HANDOFF, dict(choice=tools.choices(options)),
                                 dict(phase="handoff", options=options), images, version="stage1_handoff_v1")
        except ValueError:
            write_jsonl(self.trace, dict(log, choice=None))
            raise
        choice = reply["choice"]
        write_jsonl(self.trace, dict(log, choice=choice))
        return None if choice == "CONTINUE" else choice[5:-1]

    def _plan(self, context, observation, iteration):
        if self.phase != "local":
            return super()._plan(context, observation, iteration)

        reply, marks = self._propose(context, observation, iteration)
        view = reply["view"]
        if self.search == "v1":
            if reply["scene_shared"]:
                if self.best is None or reply["prefer_current"]:
                    self.best = Photo(iteration, view, observation.views[view], observation.position.copy())
                if reply["action"] == "align":
                    return Decision("align", "local", camera=view)
            if self.best:
                if self.match_steps >= BUDGET:
                    self.fallback = True
                    return Decision("fallback", "local")
                self.match_steps += 1
        else:
            camera = view if reply["scene_shared"] else self._check_photo(observation, iteration)
            if camera:
                self._retain("KEEP", camera, iteration, observation)
                self.handoffs += 1
                return super()._plan(context, observation, iteration)
            if not marks:
                # 无可用航点且没有可保留画面，沿用 V3 的转向动作重新取景。
                verb, arg, recovery = self._ask(context, observation, iteration, must_fly=True)
                if verb == "MOVE":
                    return Decision("move", "local", waypoint_id=arg, xyz=recovery[arg]["xyz"])
                return Decision("scan", "local", direction=arg)

        if not marks:
            raise ValueError("没有可见的探索航点，保持悬停重新观察")
        mark = reply["waypoint_id"]
        return SearchDecision(reply["action"], "local", waypoint_id=mark,
                              xyz=marks[mark]["xyz"], camera=view, reason=reply["reason"])

    def execute(self, world, obs, decision, limits, motion, trajectory):
        if decision.action == "fallback":
            return dict(status="collision" if world.collided() else "viewpoint_fallback",
                        position_ned_m=world.position().tolist(), travel_m=0.)
        return super().execute(world, obs, decision, limits, motion, trajectory)

    def summary(self, count):
        return dict(super().summary(count), stage1_search=self.search, stage1_handoffs=self.handoffs,
                    image_goal_version="stage1_" + self.search + "_search_v1",
                    alignment_fallback=self.fallback, best_shared=self.best.source() if self.best else None)
