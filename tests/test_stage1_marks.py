"""检查不同观察任务能否在当前四路实拍上提供可执行的平移。"""
import unittest

import numpy as np

from lightning_vln.core.agent import Limits
from lightning_vln.core.geometry import segment_clear
from lightning_vln.core.image_goal.marks import render_marks
from lightning_vln.core.image_goal.stage1_marks import stage_options
from lightning_vln.core.motion_options import repeated_direction
from test_image_replay import StationaryWorld


class StageMarksTests(unittest.TestCase):
    def setUp(self):
        self.start = np.array([3., 1., -4.])
        self.anchor = self.start + [15., 0., 0.]
        self.limits = Limits()
        world = StationaryWorld()
        world.prepare(self.start, None)
        self.obs = world.observe()
        self.obs.views["front"].depth.fill(25.)

    def visible(self, phase, anchor=None, trail=(), failed=(), global_view=None):
        options = stage_options(phase, self.obs, anchor, trail, self.limits, failed, global_view=global_view)
        for i, opt in enumerate(options):
            self.assertEqual(set(opt), {"action", "kind", "xyz"})
            self.assertEqual(opt["action"], "move")
            goal = np.array(opt["xyz"])
            self.assertFalse(repeated_direction(self.start, goal, failed))
            self.assertTrue(segment_clear(self.obs, goal, self.limits.radius, self.limits.clearance)[0])
            self.assertLessEqual(np.linalg.norm(goal - self.start), self.limits.max_step_len + 1e-6)
            opt["waypoint_id"] = f"W{i}"
        _, visible = render_marks(self.obs, options)
        return visible

    def test_exploration_global_reframing_and_integrated_adjustment(self):
        trail = [self.start + [2., 0., 0.]]
        for phase, kinds in (
            ("local", {"explore"}),
            ("global", {"backtrack", "ascent", "reframe", "explore"}),
            ("review", {"backtrack", "ascent", "reframe", "orbit", "explore"}),
        ):
            with self.subTest(phase=phase):
                visible = self.visible(phase, self.anchor, trail)
                self.assertEqual({item["kind"] for item in visible}, kinds)
                if phase != "local":
                    # 同射线的通用探索点不能覆盖较近的历史位置。
                    front = [item for item in visible if item["xyz"][1:] == self.start[1:].tolist()]
                    self.assertEqual([item["xyz"] for item in front], [trail[0].tolist()])

    def test_orbit_changes_position_with_and_without_depth_anchor(self):
        visible = self.visible("orbit", self.anchor)
        arcs = [item for item in visible if item["kind"] == "orbit"]
        self.assertEqual(len(arcs), 2)
        for item in arcs:
            self.assertAlmostEqual(np.linalg.norm(self.anchor - item["xyz"]), 15.)
        for anchor in (None, self.start + [0., 0., 5.]):
            sideways = self.visible("orbit", anchor)
            self.assertEqual({item["kind"] for item in sideways}, {"parallax"})
            self.assertEqual({np.sign(item["xyz"][1] - self.start[1]) for item in sideways}, {-1, 1})

    def test_left_or_right_global_view_without_anchor_uses_current_front(self):
        for name in ("left", "right"):
            with self.subTest(camera=name):
                view = self.obs.views[name]
                view.depth[32, 32] = np.nan
                options = self.visible("orbit", global_view=view)
                self.assertTrue(options)
                for item in options:
                    delta = item["xyz"] - self.start
                    self.assertAlmostEqual(delta[1], 0.)
                    self.assertGreater(delta[0], self.limits.arrival)

    def test_scan_turns_visibility_but_not_global_parallax_axis(self):
        # 沿世界北向取得全局实拍，再原地右转，原先的右侧移应出现在当前前视相机。
        global_view = self.obs.views["front"]
        views = self.obs.views
        views["front"], views["left"], views["right"] = views["right"], global_view, views["left"]
        views["right"].quaternion = np.array([0., 0., 1., 0.])
        options = self.visible("orbit", global_view=global_view)
        self.assertTrue(options)
        for item in options:
            delta = item["xyz"] - self.start
            self.assertAlmostEqual(delta[0], 0.)
            self.assertGreater(delta[1], self.limits.arrival)
        failed = [(self.start, np.array([0., 1., 0.]))]
        self.assertEqual(self.visible("orbit", global_view=global_view, failed=failed), [])

    def test_hidden_or_blocked_return_and_failed_directions(self):
        trail = [self.start + [-4., 0., 0.]]
        self.assertNotIn("backtrack", {item["kind"] for item in self.visible("global", trail=trail)})
        trail += [self.start + [3., 0., 0.], self.start + [0., 4., 0.]]
        failed = [(self.start, np.array([0., 1., 0.]))]
        visible = self.visible("global", self.anchor, trail, failed)
        self.assertEqual([item["xyz"] for item in visible if item["kind"] == "backtrack"],
                         [trail[1].tolist()])
        for view in self.obs.views.values():
            view.depth.fill(np.nan)
        for phase in ("local", "global", "orbit", "review"):
            self.assertEqual(self.visible(phase, self.anchor, trail), [])
