"""纯图 SimpleUAV 对照组，可选先执行整图视角导航。"""
from dataclasses import replace

from lightning_vln.core.agent import NavigationHooks, run_agent
from lightning_vln.core.context import Context


REQUEST = "寻找参考照片中的同一主体实例。"


class _ViewpointFirst:
    """对齐前只请求场景判断。交接后原生决策和执行共用剩余步数。"""

    def __init__(self, viewpoint, model, limits):
        from .agent import History

        self.viewpoint = viewpoint
        self.model = model
        self.native = Context(REQUEST, limits.history_turns)
        self.hooks = NavigationHooks(context_factory=History, execute_decision=viewpoint.execute,
                                     after_execution=self.record, summary_fields=viewpoint.summary,
                                     terminal_statuses=("stop", "collision", "scene_stalled"))

    def decide(self, history, observation, iteration):
        if self.hooks.execute_decision is not None:
            move = self.viewpoint.scene_step(history, observation, iteration)
            if move is not None:
                return move
            # 原生执行器在同一轮内接手，沿用实测运动反馈。W 标记不写入框选动作的历史。
            self.hooks.execute_decision = None
            self.native.feedback = history.feedback
        return self.model.decide(self.native, observation, iteration)

    def record(self, observation, decision, feedback):
        if self.hooks.execute_decision is None:
            self.native.record(observation, decision, feedback)


def run_baseline(world, model, reference, output, limits, *, viewpoint=None):
    """仅把输入照片交给 SimpleUAV 的 goal_image 接口，不传任务文本和标注。"""
    limits = replace(limits, stop_distance=min(5., limits.stop_distance))
    saved = model.goal_image
    model.goal_image = reference
    try:
        if viewpoint is None:
            hooks = NavigationHooks(summary_fields=lambda _: dict(variant="baseline", mapped_frames=0))
            return run_agent(world, model, REQUEST, output, limits, hooks=hooks)
        controller = _ViewpointFirst(viewpoint, model, limits)
        return run_agent(world, controller, REQUEST, output, limits, hooks=controller.hooks)
    finally:
        model.goal_image = saved
