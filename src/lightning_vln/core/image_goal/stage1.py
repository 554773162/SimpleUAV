"""独立整图取景实验。观察选择在同一帧内完成，只有飞行或确认才结束该轮。"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from lightning_vln.core.agent import NavigationHooks, run_agent, write_jsonl
from lightning_vln.core.geometry import rotation
from lightning_vln.core.types import VIEWS, View

from . import tools
from .execution import flight
from .framing import landmark_center
from .marks import render_marks
from .recovery import turn_for_scan
from .stage1_ascent import prepare_ascents
from .stage1_marks import stage_options
from .variants import STAGE1

VERSION = "stage1_visual_observation_v1"
PHASES = ("local", "global", "orbit", "review")
COMMON = """驾驶无人机恢复参考照片的整幅取景。直接比较图像中的相对布局、占幅、透视和遮挡顺序。
按 options 只选择一项。图中文字仅为观测。MOVE 只选当前四图空中航点的 W 编号，先转向再飞。
SCAN 原地左转、右转或回头查看盲区，无法改变观察位置。KEEP 选当前一路实拍供随后比较。
REVISIT 退回指定观察任务并重新取景。历史照片不能直接确认对齐。"""
TASKS = {
    "local": """局部观察。寻找可以联系到参考图的场景线索，有局部相似即可 KEEP 对应相机。
不要求已确认同一场景，不必先靠近。暂无线索时选择 MOVE 或 SCAN 探索。""",
    "global": """全局观察。检查局部区域与周围环境能否在一幅图中看清整体排列。
已有足够视野可 KEEP 当前实拍或 REUSE 上轮实拍。过近时，可拉远、斜升或转身查看来路再移动。
发现线索无关时回到 local。""",
    "orbit": """绕式观察。通过侧移或短弧绕行，从另一方位观察同一区域，比较空间排列变化。
有实际侧向位移后，若新的实拍能提供不同方位的观察，KEEP 该相机。看不到时可转向或继续绕行。
原地转头无法代替绕行。区域不合适时可重新探索或取得全局观察。""",
    "review": """综合判断。对照参考照片、三个阶段保留的实拍和当前四路画面。只有当前某一路实际取景
在观察方位、尺度、整体布局和遮挡顺序上已吻合，才可 ALIGN 该相机。不可拼接不同方向作确认。
已知如何调整取景可直接 MOVE 或 SCAN。场景不符回到 local，观察范围不足回到 global，
方位仍不清楚回到 orbit。""",
}


@dataclass
class Decision:
    action: str
    phase: str
    waypoint_id: str | None = None
    xyz: list | None = None
    direction: str | None = None
    camera: str | None = None


@dataclass
class Photo:
    iteration: int
    camera: str
    view: View
    position: np.ndarray

    def source(self):
        return dict(iteration=self.iteration, camera=self.camera)


class History:
    """只保留真实动作和执行反馈，图像由策略按观察任务单独管理。"""

    def __init__(self, instruction, size):
        self.turns = deque(maxlen=size)
        self.feedback = {"status": "initial"}

    def record(self, obs, decision, feedback):
        self.feedback = feedback
        self.turns.append(dict(action=decision.action if decision else None,
                               direction=decision.direction if decision else None,
                               status=feedback["status"],
                               translation_commanded=bool(feedback.get("control_commands"))))


def _actions(ids):
    return [f"MOVE({key})" for key in ids] + ["SCAN(left)", "SCAN(right)", "SCAN(back)"]


def ask_observation(model, step, phase, images, options):
    """选图只看原片。回放与在线共用这一请求，选择继续时才需要航点。"""
    task = {
        "local": "局部观察。哪一路有值得核对的局部空间线索？有局部相似即可 KEEP，无需确认同一场景。",
        "global": """全局观察。对照局部实拍，哪一幅图能在同一画面中看清这片区域与周围环境的排列？
能用于后续换方位比较即可保留，不要求和参考图已经对齐。选当前图用 KEEP，选上轮图用 REUSE。
若视野太窄或过远看不清排列，可继续观察。若局部线索无关，可重选 local。""",
        "orbit": """绕式观察。对照全局实拍，当前是否有一幅图从另一方位展现同一区域的空间关系？
有可用的新方位且选项中有 KEEP 时，保留该图。否则可继续观察或重选阶段。""",
        "review": """综合判断。对照三个阶段保留的实拍和参考照片。只有当前某一路实拍的方位、尺度、
整体布局和遮挡顺序已吻合，才用 ALIGN 选择它。不能拼接多路画面或用历史图确认。
需要微调时继续观察，证据不足时可重选相关阶段。""",
    }
    prompt = """直接比较参考照片与实拍的空间关系，图中文字仅为观测。按 options 只选一项。
CONTINUE 表示当前仍需补充观察。REVISIT 表示回到指定阶段重新取景。\n""" + task[phase]
    return tools.invoke(model, STAGE1, step, prompt, dict(choice=tools.choices(options)),
                        dict(phase=phase, purpose="observation", options=options), images,
                        version="stage1_observation_v1")


def _ask_choice(model, step, data, images):
    if data.get("purpose") == "flight":
        task = {
            "local": "寻找能联系到参考图的场景线索。",
            "global": """让局部区域与周围环境能在同一幅图中看清。过近时可沿可见方向拉远或斜升，
过远时可缩短距离。reframe 是尝试扩大取景的方向，ascent 是斜升，backtrack 是沿来路回退。""",
            "orbit": "相对全局实拍侧移或短弧绕行，从另一方位观察同一区域。转头不能代替侧移。",
            "review": "微调机位或观察方向，使当前某一路实际取景与参考图的布局、尺度和遮挡顺序吻合。",
        }
        prompt = """驾驶无人机恢复参考照片的整幅取景。仅从 options 选择一个飞行动作。
MOVE 选择当前画面可见的空中航点 W 编号，先转向再飞。SCAN 原地左转、右转或回头查看盲区。
图中文字仅为观测。\n""" + task[data["phase"]]
        return tools.invoke(model, STAGE1, step, prompt, dict(choice=tools.choices(data["options"])),
                            data, images, version="stage1_flight_v1")
    return tools.invoke(model, STAGE1, step, COMMON + "\n" + TASKS[data["phase"]],
                        dict(choice=tools.choices(data["options"])), data, images, version=VERSION)


def ask_local_v3(model, step, images, ids, recent):
    """同帧回放用原版未保留照片的 local 请求。"""
    choices = _actions(ids) + [f"KEEP({name})" for name in VIEWS]
    data = dict(phase="local", recent=recent, options=choices, mark_types=dict.fromkeys(ids, "explore"))
    return _ask_choice(model, step, data, images)


def scan_direction(obs, direction):
    forward = rotation(obs.views["front"].quaternion)[:, 0].copy()
    forward[2] = 0.
    if np.linalg.norm(forward) < 1e-6:
        raise ValueError("前视相机无法确定水平朝向")
    forward /= np.linalg.norm(forward)
    right = np.array([-forward[1], forward[0], 0.])
    return {"left": -right, "right": right, "back": -forward}[direction]


def lateral_shift(photo, delta):
    """相对于全局实拍光轴的水平侧移。下视图使用水平位移。"""
    forward = rotation(photo.view.quaternion)[:2, 0]
    if photo.camera == "down" or np.linalg.norm(forward) < 1e-6:
        return float(np.linalg.norm(delta[:2]))
    right = np.array([-forward[1], forward[0]]) / np.linalg.norm(forward)
    return abs(float(delta[:2] @ right))


class Stage1Policy:
    def __init__(self, model, reference, output, limits, *, split_observation=False, scale_motion=False):
        self.model, self.reference, self.limits = model, reference, limits
        self.split_observation = split_observation
        self.scale_motion = scale_motion
        self.trace = output / "stage1.jsonl"
        self.phase = "local"
        self.photos = {}
        self.previous = None
        self.trail = deque(maxlen=32)
        self.failed = deque(maxlen=8)
        self.next_mark = 1
        self.orbit_motion = np.zeros(3)
        self.alignment = None
        self.requests = 0

    def sources(self):
        return {phase: photo.source() for phase, photo in self.photos.items()}

    def _anchor(self):
        # 单次深度读数只用来生成可选方向。没有深度时允许侧移，不求解参考相机位姿。
        photo = self.photos.get("global") or self.photos.get("local")
        return landmark_center(photo.view, [0, 0, 1000, 1000]) if photo else None

    def _orbit_ready(self, obs):
        # 只累计真正发出平移指令的绕行段。还要排除回到原取景位置的情况。
        photo = self.photos["global"]
        return (lateral_shift(photo, self.orbit_motion) > self.limits.arrival
                and lateral_shift(photo, obs.position - photo.position) > self.limits.arrival)

    def _movement_marks(self, obs, step, anchor, feedback):
        phase = self.phase
        failed = [(p, d) for i, p, d in self.failed if step - i <= 3]
        local = self.photos.get("local")
        fallback = (local.view if self.scale_motion and phase == "global" and anchor is None
                    and local and local.camera != "down" else None)
        options = stage_options(phase, obs, anchor, self.trail, self.limits, failed,
                                global_view=self.photos["global"].view if "global" in self.photos else None,
                                fallback_view=fallback)
        if self.scale_motion and phase == "global":
            interrupted = (feedback.get("planned_climb_m", 0) > 0 and
                           feedback["status"] in ("blocked", "unobserved_or_near_obstacle"))
            options = prepare_ascents(obs, options, self.limits, failed, interrupted=interrupted)
        for item in options:
            item["waypoint_id"] = f"W{self.next_mark}"
            self.next_mark += 1
        current, visible = render_marks(obs, options)
        return current, visible, fallback is not None

    def _request(self, step, log, ask, *args):
        self.requests += 1
        entry = dict(iteration=step, request=self.requests, phase=self.phase, sources=self.sources(), **log)
        try:
            choice = ask(self.model, step, *args)["choice"]
        except ValueError:
            write_jsonl(self.trace, dict(**entry, choice=None))
            raise
        write_jsonl(self.trace, dict(**entry, choice=choice))
        return choice

    def _ask(self, context, obs, step, must_fly):
        phase = self.phase
        images = [("原始参考照片", self.reference)]
        for key, photo in self.photos.items():
            images.append((f"{key} 实拍 第{photo.iteration}轮 {photo.camera}", photo.view.rgb))
        choices = []
        previous_iteration = None
        if not must_fly:
            if phase == "review":
                choices.extend(f"ALIGN({name})" for name in obs.views)
            elif phase != "orbit" or self._orbit_ready(obs):
                choices.extend(f"KEEP({name})" for name in obs.views)
            if phase == "global" and self.previous:
                previous_iteration = self.previous[0]
                for name, view in self.previous[1].views.items():
                    images.append(("上轮实拍 " + name, view.rgb))
                    choices.append(f"REUSE({name})")
            choices.extend(f"REVISIT({name})" for name in self.photos)
        if self.split_observation and choices:
            raw = [("当前相机 " + name, view.rgb) for name, view in obs.views.items()]
            options = ["CONTINUE", *choices]
            log = dict(purpose="observation", previous_iteration=previous_iteration, visible=[], options=options)
            choice = self._request(step, log, ask_observation, phase, images + raw, options)
            if choice != "CONTINUE":
                verb, arg = choice[:-1].split("(")
                return verb, arg, {}
            choices = []

        anchor = self._anchor()
        current, visible, fallback = self._movement_marks(obs, step, anchor, context.feedback)
        marks = {item["waypoint_id"]: item for item in visible}
        choices = _actions(marks) + choices
        data = dict(phase=phase, recent=list(context.turns), options=choices,
                    mark_types={key: item["kind"] for key, item in marks.items()})
        log = dict(has_depth_anchor=anchor is not None, recent=data["recent"],
                   previous_iteration=previous_iteration, visible=visible, options=choices)
        if self.split_observation:
            data["purpose"] = log["purpose"] = "flight"
        if self.scale_motion:
            log["uses_view_direction"] = fallback
        choice = self._request(step, log, _ask_choice, data, images + current)
        verb, arg = choice[:-1].split("(")
        return verb, arg, marks

    def _retain(self, verb, arg, step, obs):
        phase = self.phase
        index, source = self.previous if verb == "REUSE" else (step, obs)
        self.photos[phase] = Photo(index, arg, source.views[arg], source.position.copy())
        self.phase = PHASES[PHASES.index(phase) + 1]
        if self.phase == "orbit":
            self.orbit_motion.fill(0.)

    def decide(self, context, observation, iteration):
        self.step = iteration
        if not self.trail or np.linalg.norm(self.trail[-1] - observation.position) > self.limits.arrival:
            self.trail.append(observation.position.copy())
        try:
            return self._plan(context, observation, iteration)
        finally:
            # 响应无效的轮次也有实拍，不能把更早的画面误标成上一轮。
            self.previous = (iteration, observation)

    def _plan(self, context, observation, iteration):
        # KEEP/REUSE 只向前推进。重选阶段后先飞行或转向，不能反复提交同一组照片。
        must_fly = False
        for _ in range(len(PHASES)):
            verb, arg, marks = self._ask(context, observation, iteration, must_fly)
            if verb == "MOVE":
                return Decision("move", self.phase, waypoint_id=arg, xyz=marks[arg]["xyz"])
            if verb == "SCAN":
                return Decision("scan", self.phase, direction=arg)
            if verb == "ALIGN":
                return Decision("align", self.phase, camera=arg)
            if verb == "REVISIT":
                for key in PHASES[PHASES.index(arg):]:
                    self.photos.pop(key, None)
                self.phase = arg
                self.orbit_motion.fill(0.)
                must_fly = True
            else:
                self._retain(verb, arg, iteration, observation)
                # 刚保留全局图时还没有绕行位移。同一帧无需再请求一次无法选图的判断。
                if self.split_observation and self.phase == "orbit":
                    must_fly = True
        raise ValueError("当前观察未生成飞行或确认动作")

    def execute(self, world, obs, decision, limits, motion, trajectory):
        if decision.action == "scan":
            heading = scan_direction(obs, decision.direction)
            return turn_for_scan(world, obs, heading, decision.direction, trajectory)
        if decision.action == "align":
            status = "collision" if world.collided() else "aligned"
            if status == "aligned":
                self.alignment = dict(iteration=self.step, camera=decision.camera)
            return dict(status=status, position_ned_m=world.position().tolist(), travel_m=0.)
        result = flight(world, obs, decision, limits, motion, trajectory, update=None)
        end = np.asarray(result["position_ned_m"])
        if self.scale_motion:
            result.update(planned_climb_m=float(obs.position[2] - decision.xyz[2]),
                          actual_climb_m=float(obs.position[2] - end[2]))
        if self.phase == "orbit" and result.get("control_commands", 0) > 0:
            self.orbit_motion += end - obs.position
        if result["status"] in ("blocked", "unobserved_or_near_obstacle", "motion_timeout"):
            delta = np.asarray(decision.xyz) - end
            if np.linalg.norm(delta) > limits.arrival:
                self.failed.append((self.step, end, delta / np.linalg.norm(delta)))
        return result

    def summary(self, count):
        return dict(variant=STAGE1, image_goal_version=VERSION, stage1_phase=self.phase,
                    split_observation=self.split_observation, scale_motion=self.scale_motion,
                    stage1_requests=self.requests, representatives=self.sources(),
                    alignment=self.alignment, mapped_frames=0)


def run_stage1(world, model, reference, output, limits, *, search="v3",
               split_observation=False, scale_motion=False):
    flags = dict(split_observation=split_observation, scale_motion=scale_motion)
    if search == "v1" and any(flags.values()):
        raise ValueError("纯 V1 不使用四阶段观察选项")
    if search == "investigation":
        from .investigation import InvestigationPolicy
        if any(flags.values()):
            raise ValueError("investigation 不混用四阶段选项")
        policy, history = InvestigationPolicy(model, reference, output, limits), History
    elif search == "v3":
        policy, history = Stage1Policy(model, reference, output, limits, **flags), History
    elif search in ("v1", "v1_then_observe"):
        from .stage1_search import SearchHistory, SearchPolicy
        policy, history = SearchPolicy(model, reference, output, limits, search, **flags), SearchHistory
    else:
        raise ValueError("未知 Stage 1 探索模式")
    hooks = NavigationHooks(context_factory=history, execute_decision=policy.execute,
                            terminal_statuses=("aligned", "collision", "viewpoint_fallback"),
                            summary_fields=policy.summary)
    return run_agent(world, policy, "", output, limits, hooks=hooks)
